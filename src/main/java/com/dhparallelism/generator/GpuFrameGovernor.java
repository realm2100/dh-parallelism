package com.dhparallelism.generator;

import com.dhparallelism.compiler.WorldShaderAssembler;
import com.dhparallelism.config.DhParallelismConfig;

import java.util.Arrays;
import java.util.Locale;

/**
 * Closed-loop, frame-time-aware AIMD GPU governor that dynamically adapts Vulkan LOD batch sizes
 * and inter-dispatch pacing to protect client frame times (especially under heavy shaders) while
 * accelerating during idle/pause periods when GPU headroom is free.
 *
 * <p><b>Server &amp; Headless Safe:</b> Contains zero {@code net.minecraft.client.*} references.
 * On dedicated servers or headless unit tests where no client frames are fed, it transparently
 * stays neutral ({@code gpuScale = 1.0}, {@code 0 ms} adaptive pause, never pauses queue pull).</p>
 */
public final class GpuFrameGovernor {
    private static final GpuFrameGovernor INSTANCE = new GpuFrameGovernor();

    public static final int WINDOW_SIZE = 60;
    private static final double EMA_ALPHA = 0.15;
    private static final long CONTROL_UPDATE_INTERVAL_NANOS = 50_000_000L; // 50 ms
    private static final long BASELINE_IDLE_WINDOW_NANOS = 1_000_000_000L; // 1.0 s without GPU work
    private static final long FLOOR_CALIBRATE_NANOS = 2_000_000_000L;      // 2.0 s pinned at floor -> learn natural baseline
    private static final long SEVERE_SPIKE_PAUSE_NANOS = 250_000_000L;     // 250 ms max pause
    private static final long STARVATION_RESET_NANOS = 750_000_000L;       // never stall >750 ms continuously
    private static final long MAX_COOLDOWN_MS = 50L;
    private static final double MIN_ACTIVE_SCALE = 0.05;
    private static final double MULTIPLICATIVE_DECREASE = 0.65;
    private static final double ADDITIVE_INCREASE_PER_100MS = 0.02;
    private static final double IDLE_BOOST_INCREASE_PER_100MS = 0.08;

    private final double[] frameWindow = new double[WINDOW_SIZE];
    private final double[] sortScratch = new double[WINDOW_SIZE];
    private int writeIdx = 0;
    private int sampleCount = 0;

    // Written on render thread (single writer), read lock-free by GPU batcher & HUD threads
    private volatile double emaFrameMs = 0.0;
    private volatile double p95FrameMs = 0.0;
    private volatile double baselineFrameMs = 0.0;
    private volatile int effectiveTargetFps = 60;
    private volatile double gpuScale = 1.0;
    private volatile boolean idleBoostActive = false;
    private volatile boolean hasClientSamples = false;

    private long lastControlUpdateNanos = 0L;
    private volatile long severeSpikeUntilNanos = 0L;
    private long pauseStreakStartNanos = 0L;
    private long floorStreakStartNanos = 0L;
    private int idleBaselineSamples = 0;

    // Written by GPU batcher threads whenever a Vulkan compute dispatch completes
    private volatile long lastGpuDispatchNanos = 0L;
    private volatile double lastGpuDispatchMs = 0.0;

    public static GpuFrameGovernor getInstance() {
        return INSTANCE;
    }

    /** Public constructor for isolated deterministic unit testing without global state leakage. */
    public GpuFrameGovernor() {}

    /** Resets all rolling metrics and restores neutral {@code gpuScale = 1.0}. */
    public void reset() {
        writeIdx = 0;
        sampleCount = 0;
        emaFrameMs = 0.0;
        p95FrameMs = 0.0;
        baselineFrameMs = 0.0;
        effectiveTargetFps = 60;
        gpuScale = 1.0;
        idleBoostActive = false;
        hasClientSamples = false;
        lastControlUpdateNanos = 0L;
        severeSpikeUntilNanos = 0L;
        pauseStreakStartNanos = 0L;
        floorStreakStartNanos = 0L;
        idleBaselineSamples = 0;
        lastGpuDispatchNanos = 0L;
        lastGpuDispatchMs = 0.0;
    }

    /** Called by {@link GpuLodWorldGenerator} after each Vulkan compute submission. */
    public void recordGpuDispatch(long nowNanos, long gpuNanos) {
        this.lastGpuDispatchNanos = nowNanos;
        this.lastGpuDispatchMs = Math.max(0.0, gpuNanos * 1e-6);
    }

    /**
     * Records a single rendered client frame (zero heap allocations). Intended to be called once
     * per frame from the client render loop or from synthetic unit tests.
     *
     * @param rawFrameMs     measured frame duration in milliseconds
     * @param nowNanos       monotonic timestamp in nanoseconds
     * @param autoTargetFps  detected monitor/VSync/FPS-cap target FPS (fallback 60)
     * @param isPausedOrIdle true if the game is paused, in a menu, or the camera/player is stationary &gt;5s
     * @param config         live DH Parallelism config
     */
    public void recordFrame(
            double rawFrameMs,
            long nowNanos,
            int autoTargetFps,
            boolean isPausedOrIdle,
            DhParallelismConfig config
    ) {
        // Ignore negative/zero or huge alt-tab/world-load stalls (>500 ms) so EMA stays clean
        if (Double.isNaN(rawFrameMs) || rawFrameMs <= 0.1 || rawFrameMs > 500.0) {
            return;
        }
        double clampedMs = Math.min(250.0, rawFrameMs);

        frameWindow[writeIdx] = clampedMs;
        writeIdx = (writeIdx + 1) % WINDOW_SIZE;
        if (sampleCount < WINDOW_SIZE) {
            sampleCount++;
        }

        if (!hasClientSamples) {
            emaFrameMs = clampedMs;
            p95FrameMs = clampedMs;
            hasClientSamples = true;
            lastControlUpdateNanos = nowNanos;
        } else {
            emaFrameMs = emaFrameMs * (1.0 - EMA_ALPHA) + clampedMs * EMA_ALPHA;
        }

        int targetFps = resolveTargetFps(autoTargetFps);
        this.effectiveTargetFps = targetFps;

        // Baseline auto-calibration: when no DH Parallelism GPU work occurred in the last 1.0s
        // during active play (!pausedOrIdle), measure the player's true natural frame time
        // (Minecraft + shaders) without letting MC's pause/AFK/unfocused FPS caps poison baselineFrameMs.
        boolean noRecentGpuWork = (lastGpuDispatchNanos == 0L)
                || (nowNanos - lastGpuDispatchNanos >= BASELINE_IDLE_WINDOW_NANOS);
        if (noRecentGpuWork && !isPausedOrIdle) {
            idleBaselineSamples++;
            if (baselineFrameMs <= 0.0 || idleBaselineSamples <= 5) {
                baselineFrameMs = emaFrameMs;
            } else {
                baselineFrameMs = baselineFrameMs * 0.90 + emaFrameMs * 0.10;
            }
        } else if (!noRecentGpuWork) {
            idleBaselineSamples = 0;
        }

        // Bypass completely when throttle mode is UNLIMITED
        if (config == null || !config.isGpuThrottled()) {
            gpuScale = 1.0;
            idleBoostActive = false;
            severeSpikeUntilNanos = 0L;
            pauseStreakStartNanos = 0L;
            floorStreakStartNanos = 0L;
            return;
        }

        long dtNanos = nowNanos - lastControlUpdateNanos;
        // Immediate reaction on extreme single-frame spikes, otherwise update control loop every ~50 ms
        double rawBudgetMs = 1000.0 / targetFps;
        double severeLimitMs = Math.max(rawBudgetMs * 1.50, baselineFrameMs * 1.60);
        boolean immediateSevere = clampedMs > severeLimitMs * 1.25 && sampleCount >= 5;
        if (dtNanos < CONTROL_UPDATE_INTERVAL_NANOS && !immediateSevere) {
            return;
        }
        double dtMs = Math.max(10.0, Math.min(500.0, dtNanos * 1e-6));
        lastControlUpdateNanos = nowNanos;

        // Compute P95 over the recent 60-frame window (zero allocations)
        double p95 = computeP95();
        this.p95FrameMs = p95;

        // Note: frameWindow measures total frame-to-frame wall time (including VSync / FPS-cap sleep!),
        // so a healthy locked 60/120/144 Hz VSync game naturally measures emaFrameMs == rawBudgetMs.
        // Therefore recovery allows hitting the VSync budget cleanly (<= 1.03x budget, p95 <= 1.08x),
        // while multiplicative backoff triggers only when frames actually drop past the preset margin!
        double emaMargin = emaDropMargin(config.gpuThrottleMode);
        double p95Margin = p95DropMargin(config.gpuThrottleMode);
        double targetLimitMs = Math.max(rawBudgetMs * (1.0 + emaMargin), baselineFrameMs * 1.10);
        double p95DecreaseLimitMs = Math.max(rawBudgetMs * (1.0 + p95Margin), baselineFrameMs * 1.18);
        double recoveryEmaLimitMs = Math.max(rawBudgetMs * 1.03, baselineFrameMs * 1.05);
        double recoveryP95LimitMs = Math.max(rawBudgetMs * 1.08, baselineFrameMs * 1.10);

        double curScale = gpuScale;

        // 1. Severe frame spike -> rapid cut + temporary pause (with starvation safeguard!)
        if (p95 > severeLimitMs || immediateSevere) {
            if (pauseStreakStartNanos == 0L) {
                pauseStreakStartNanos = nowNanos;
            }
            boolean starvationCapHit = (nowNanos - pauseStreakStartNanos) >= STARVATION_RESET_NANOS;
            if (starvationCapHit) {
                // Allow a brief trickle & let baseline auto-calibrate rather than starving forever
                curScale = Math.max(MIN_ACTIVE_SCALE, curScale * 0.5);
                severeSpikeUntilNanos = 0L;
                maybeCalibrateFloorBaseline(nowNanos, curScale);
            } else {
                curScale = 0.0;
                severeSpikeUntilNanos = nowNanos + SEVERE_SPIKE_PAUSE_NANOS;
                floorStreakStartNanos = 0L;
            }
            idleBoostActive = false;
            gpuScale = curScale;
            return;
        }

        pauseStreakStartNanos = 0L;
        if (nowNanos >= severeSpikeUntilNanos) {
            severeSpikeUntilNanos = 0L;
        }

        // 2. Multiplicative Decrease (fast backoff on actual frame drops / micro-stutter)
        if (p95 > p95DecreaseLimitMs || emaFrameMs > targetLimitMs) {
            double base = curScale <= 0.0 ? MIN_ACTIVE_SCALE : curScale;
            curScale = Math.max(MIN_ACTIVE_SCALE, base * MULTIPLICATIVE_DECREASE);
            idleBoostActive = false;
            gpuScale = curScale;
            maybeCalibrateFloorBaseline(nowNanos, curScale);
            return;
        }
        floorStreakStartNanos = 0L;

        // 3. Idle / Pause Boost (accelerate smoothly to 1.0 while AFK or paused with free headroom)
        if (isPausedOrIdle) {
            double step = IDLE_BOOST_INCREASE_PER_100MS * (dtMs / 100.0);
            curScale = Math.min(1.0, Math.max(MIN_ACTIVE_SCALE, curScale) + step);
            idleBoostActive = true;
            gpuScale = curScale;
            return;
        }

        idleBoostActive = false;

        // 4. Additive Increase (smooth recovery when meeting target FPS / VSync; deadband prevents oscillation)
        if (p95 <= recoveryP95LimitMs && emaFrameMs <= recoveryEmaLimitMs) {
            double step = ADDITIVE_INCREASE_PER_100MS * (dtMs / 100.0);
            curScale = Math.min(1.0, Math.max(MIN_ACTIVE_SCALE, curScale) + step);
            gpuScale = curScale;
        } else if (curScale <= 0.0) {
            // Exited severe spike into deadband: restore minimal floor cleanly
            gpuScale = MIN_ACTIVE_SCALE;
        }
    }

    /**
     * Returns the effective maximum batch size (1..16 tiles per Vulkan dispatch) combining the
     * active throttle preset with live frame-time governor scaling and idle boost.
     */
    public int getEffectiveMaxBatchTiles(DhParallelismConfig config) {
        if (config == null) {
            return 4;
        }
        int presetMax = Math.max(1, Math.min(WorldShaderAssembler.MAX_BATCH_TILES, config.getThrottleMaxBatchTiles()));
        if (!isActivelyGoverning(config)) {
            return presetMax;
        }
        double scale = gpuScale;
        if (idleBoostActive) {
            int boostCap = WorldShaderAssembler.MAX_BATCH_TILES;
            int target = (int) Math.round(presetMax + (boostCap - presetMax) * Math.max(0.0, Math.min(1.0, scale)));
            return Math.max(presetMax, Math.min(boostCap, target));
        }
        return Math.max(1, Math.min(presetMax, (int) Math.round(presetMax * scale)));
    }

    /**
     * Computes adaptive inter-dispatch cooldown in milliseconds (0..50 ms) based on {@code gpuScale}
     * and the most recent Vulkan dispatch duration. Returns {@code 0} when bypassed, in UNLIMITED
     * mode, on dedicated servers, or when {@code gpuScale >= 0.99}.
     */
    public long computeAdaptiveCooldownMs(DhParallelismConfig config, long lastDispatchGpuNanos) {
        if (!isActivelyGoverning(config)) {
            return 0L;
        }
        double scale = gpuScale;
        if (scale >= 0.99) {
            return 0L;
        }
        if (scale <= 0.001) {
            return MAX_COOLDOWN_MS;
        }
        double gpuMs = Math.max(0.5, lastDispatchGpuNanos > 0L ? lastDispatchGpuNanos * 1e-6 : lastGpuDispatchMs);
        double pauseMs = gpuMs * (1.0 - scale) / Math.max(MIN_ACTIVE_SCALE, scale);
        return Math.max(0L, Math.min(MAX_COOLDOWN_MS, Math.round(pauseMs)));
    }

    /**
     * Returns {@code true} only during a bounded severe frame-spike pause (max 250 ms) so
     * background GPU generation yields briefly during shader compiles or heavy frame spikes
     * without starving generation.
     */
    public boolean shouldPauseQueuePull(DhParallelismConfig config) {
        return shouldPauseQueuePull(config, System.nanoTime());
    }

    /** Package/test overload accepting an explicit monotonic timestamp. */
    public boolean shouldPauseQueuePull(DhParallelismConfig config, long nowNanos) {
        if (!isActivelyGoverning(config)) {
            return false;
        }
        long until = severeSpikeUntilNanos;
        return gpuScale <= 0.001 && until > 0L && nowNanos < until;
    }

    public boolean isActivelyGoverning(DhParallelismConfig config) {
        return config != null
                && config.isGpuThrottled()
                && hasClientSamples;
    }

    public double getGpuScale() {
        return gpuScale;
    }

    public double getEmaFrameMs() {
        return emaFrameMs;
    }

    public double getP95FrameMs() {
        return p95FrameMs;
    }

    public double getBaselineFrameMs() {
        return baselineFrameMs;
    }

    public int getEffectiveTargetFps() {
        return effectiveTargetFps;
    }

    public boolean isIdleBoostActive() {
        return idleBoostActive;
    }

    public boolean hasClientSamples() {
        return hasClientSamples;
    }

    /** Compact status summary for `/dhp status` and F3 debug overlay. */
    public String formatStatusSummary(DhParallelismConfig config) {
        if (config == null || !config.isGpuThrottled()) {
            return "BYPASSED (UNLIMITED)";
        }
        String targetLabel = "Auto/" + effectiveTargetFps + " fps";
        if (!hasClientSamples) {
            return "STANDBY (target=" + targetLabel + ")";
        }
        int pct = (int) Math.round(Math.max(0.0, Math.min(1.0, gpuScale)) * 100.0);
        int curFps = emaFrameMs > 0.1 ? (int) Math.round(1000.0 / emaFrameMs) : effectiveTargetFps;
        if (idleBoostActive) {
            return String.format(Locale.ROOT, "IDLE BOOST %d%% (%d/%s, p95=%.1f ms)",
                    pct, curFps, targetLabel, p95FrameMs);
        }
        return String.format(Locale.ROOT, "%d%% (%d/%s, p95=%.1f ms, base=%.1f ms)",
                pct, curFps, targetLabel, p95FrameMs, baselineFrameMs);
    }

    /**
     * If we've been pinned at the 5% trickle floor for >=2s while our own GPU dispatches are tiny
     * (<25% of frame time), Minecraft + shaders itself is naturally running slower than monitor Hz
     * (e.g. 75 FPS on a 144/240 Hz screen with continuous LOD gen since world join). Learn that
     * natural baseline so generation doesn't stay trapped at 1 tile / 50 ms sleep forever!
     */
    private void maybeCalibrateFloorBaseline(long nowNanos, double curScale) {
        if (curScale <= MIN_ACTIVE_SCALE + 1e-6 && lastGpuDispatchMs < emaFrameMs * 0.25) {
            if (floorStreakStartNanos == 0L) {
                floorStreakStartNanos = nowNanos;
            } else if (nowNanos - floorStreakStartNanos >= FLOOR_CALIBRATE_NANOS) {
                baselineFrameMs = (baselineFrameMs <= 0.0)
                        ? emaFrameMs
                        : Math.max(baselineFrameMs, baselineFrameMs * 0.80 + emaFrameMs * 0.20);
            }
        } else {
            floorStreakStartNanos = 0L;
        }
    }

    private double computeP95() {
        int n = sampleCount;
        if (n <= 0) {
            return emaFrameMs;
        }
        System.arraycopy(frameWindow, 0, sortScratch, 0, n);
        Arrays.sort(sortScratch, 0, n);
        int idx = Math.min(n - 1, (int) Math.floor((n - 1) * 0.95));
        return sortScratch[idx];
    }

    public static int resolveTargetFps(int autoTargetFps) {
        return Math.max(30, Math.min(240, autoTargetFps > 0 ? autoTargetFps : 60));
    }

    public static double emaDropMargin(String throttleMode) {
        if ("SMOOTH".equals(throttleMode)) {
            return 0.05;
        }
        if ("FAST".equals(throttleMode)) {
            return 0.15;
        }
        return 0.08; // BALANCED default
    }

    public static double p95DropMargin(String throttleMode) {
        if ("SMOOTH".equals(throttleMode)) {
            return 0.12;
        }
        if ("FAST".equals(throttleMode)) {
            return 0.28;
        }
        return 0.18; // BALANCED default
    }
}
