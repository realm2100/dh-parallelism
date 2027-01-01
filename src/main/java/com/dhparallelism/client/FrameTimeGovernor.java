package com.dhparallelism.client;

import com.dhparallelism.DhParallelismMod;
import com.dhparallelism.config.DhParallelismConfig;
import com.dhparallelism.generator.GpuFrameGovernor;
import com.dhparallelism.generator.WorldGeneratorManager;
import com.mojang.blaze3d.platform.VideoMode;
import com.mojang.blaze3d.platform.Window;
import com.seibel.distanthorizons.core.render.CameraZoom;
import net.minecraft.client.Minecraft;
import net.minecraft.client.Options;
import net.minecraft.client.player.LocalPlayer;

/**
 * Zero-allocation client render-loop frame-time sampler feeding {@link GpuFrameGovernor}.
 *
 * <p>Loaded ONLY on the client (via {@code MinecraftFrameTimeMixin}); dedicated servers never
 * load this class.</p>
 */
public final class FrameTimeGovernor {
    private static final long AUTO_FPS_REFRESH_NANOS = 500_000_000L; // refresh monitor/cap every 500 ms
    private static final long IDLE_STATIONARY_NANOS = 5_000_000_000L; // 5 seconds stationary -> AFK idle boost

    private static long lastFrameNanos = 0L;
    private static long lastAutoFpsQueryNanos = 0L;
    private static int cachedAutoTargetFps = 60;

    // Primitive stationary-camera detector (zero allocations per frame)
    private static double lastPlayerX = Double.NaN;
    private static double lastPlayerY = Double.NaN;
    private static double lastPlayerZ = Double.NaN;
    private static float lastYaw = Float.NaN;
    private static float lastPitch = Float.NaN;
    private static long lastMovementNanos = 0L;

    private FrameTimeGovernor() {}

    public static void reset() {
        lastFrameNanos = 0L;
        lastAutoFpsQueryNanos = 0L;
        lastPlayerX = Double.NaN;
        lastMovementNanos = 0L;
        GpuFrameGovernor.getInstance().reset();
    }

    /**
     * Invoked at the tail of {@code Minecraft.runTick(boolean)} once per rendered frame.
     * Uses strictly primitive arithmetic (zero allocations).
     */
    public static void onFrameEnd(Minecraft mc) {
        long now = System.nanoTime();
        long prev = lastFrameNanos;
        lastFrameNanos = now;
        if (prev == 0L || mc == null) {
            lastMovementNanos = now;
            return;
        }

        WorldGeneratorManager manager = DhParallelismMod.getManager();
        DhParallelismConfig cfg = manager != null ? manager.getConfig() : null;
        if (cfg == null || !cfg.enabled) {
            return;
        }

        // Skip title/loading screens (capped at 60 FPS by MC) so they never poison active-play baseline
        if (mc.level == null) {
            return;
        }

        double frameMs = (now - prev) * 1e-6;

        if (now - lastAutoFpsQueryNanos >= AUTO_FPS_REFRESH_NANOS) {
            cachedAutoTargetFps = queryAutoTargetFps(mc);
            lastAutoFpsQueryNanos = now;
        }

        boolean windowActive = mc.isWindowActive();
        boolean pausedOrIdle = !windowActive || detectPausedOrIdle(mc, now);
        // When MC's FramerateLimitTracker intentionally caps FPS (unfocused/minimized or pause menu),
        // clamp reported frame time to the nominal target budget so idle boost engages instead of
        // triggering false severe-spike throttling at 10-30 FPS.
        if (!windowActive || mc.isPaused()) {
            double nominalMs = 1000.0 / Math.max(30, cachedAutoTargetFps);
            if (frameMs > nominalMs) {
                frameMs = nominalMs * 0.85;
            }
        }
        GpuFrameGovernor.getInstance().recordFrame(frameMs, now, cachedAutoTargetFps, pausedOrIdle, cfg);
    }

    private static boolean detectPausedOrIdle(Minecraft mc, long now) {
        if (mc.isPaused() || mc.level == null) {
            return true;
        }
        LocalPlayer player = mc.player;
        if (player == null) {
            return true;
        }
        // Actively zooming (spyglass / zoom mods) is interactive inspection, never AFK/idle
        CameraZoom zoom = CameraZoom.INSTANCE;
        if (zoom != null && zoom.magnification > 1.0) {
            lastMovementNanos = now;
            return false;
        }
        double px = player.getX();
        double py = player.getY();
        double pz = player.getZ();
        float yaw = player.getYRot();
        float pitch = player.getXRot();

        boolean moved = Double.isNaN(lastPlayerX)
                || Math.abs(px - lastPlayerX) > 0.01
                || Math.abs(py - lastPlayerY) > 0.01
                || Math.abs(pz - lastPlayerZ) > 0.01
                || Math.abs(yaw - lastYaw) > 0.15f
                || Math.abs(pitch - lastPitch) > 0.15f;

        if (moved) {
            lastPlayerX = px;
            lastPlayerY = py;
            lastPlayerZ = pz;
            lastYaw = yaw;
            lastPitch = pitch;
            lastMovementNanos = now;
            return false;
        }
        return (now - lastMovementNanos) >= IDLE_STATIONARY_NANOS;
    }

    private static int queryAutoTargetFps(Minecraft mc) {
        int refreshHz = 0;
        try {
            Window window = mc.getWindow();
            if (window != null) {
                VideoMode mode = window.getActiveVideoMode();
                if (mode != null && mode.getRefreshRate() >= 24.0f) {
                    refreshHz = Math.round(mode.getRefreshRate());
                }
            }
        } catch (Throwable ignored) {
        }

        int fpsLimit = 0;
        boolean vsync = false;
        try {
            Options opts = mc.options;
            if (opts != null) {
                Integer limitVal = opts.framerateLimit().get();
                if (limitVal != null && limitVal > 0 && limitVal < Options.UNLIMITED_FRAMERATE_CUTOFF) {
                    fpsLimit = limitVal;
                }
                Boolean vsyncVal = opts.enableVsync().get();
                vsync = Boolean.TRUE.equals(vsyncVal);
            }
        } catch (Throwable ignored) {
        }

        int target;
        if (vsync && refreshHz > 0) {
            target = (fpsLimit > 0) ? Math.min(refreshHz, fpsLimit) : refreshHz;
        } else if (fpsLimit > 0 && refreshHz > 0) {
            target = Math.min(refreshHz, fpsLimit);
        } else if (fpsLimit > 0) {
            target = fpsLimit;
        } else if (refreshHz > 0) {
            target = refreshHz;
        } else {
            target = 60;
        }
        return Math.max(30, Math.min(240, target));
    }
}
