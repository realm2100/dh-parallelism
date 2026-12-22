package com.dhparallelism.client;

import com.dhparallelism.DhParallelismMod;
import com.dhparallelism.config.DhParallelismConfig;
import com.dhparallelism.generator.GpuLodWorldGenerator;
import com.dhparallelism.generator.WorldGeneratorManager;
import com.dhparallelism.stats.GenerationMetrics;
import com.seibel.distanthorizons.core.util.FormatUtil;
import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.Font;
import net.minecraft.client.gui.GuiGraphicsExtractor;

import java.time.Duration;
import java.util.Locale;

/**
 * Clean, auto-fading top-right HUD indicator shown only while DH Parallelism is compiling a
 * dimension's GPU worldgen shader or actively generating LODs, then smoothly fading out once ready.
 */
public final class DhParallelismLoadingHud {
    private static final long DONE_HOLD_NANOS = 1_400_000_000L;
    private static final long FADE_OUT_NANOS = 700_000_000L;

    private static volatile boolean wasActive = false;
    private static volatile long burstStartDone = 0L;
    private static volatile long burstHighWaterTotal = 0L;
    private static volatile long lastReadyNanos = 0L;
    private static volatile String lastGpuTitle = "DH Parallelism";
    private static volatile String lastReadyDetail = "LODs up to date";

    private DhParallelismLoadingHud() {}

    public static void reset() {
        wasActive = false;
        burstStartDone = 0L;
        burstHighWaterTotal = 0L;
        lastReadyNanos = 0L;
    }

    public static void render(GuiGraphicsExtractor gui) {
        Minecraft mc = Minecraft.getInstance();
        if (mc == null || mc.level == null) {
            return;
        }
        WorldGeneratorManager manager = DhParallelismMod.getManager();
        if (manager == null) {
            return;
        }
        DhParallelismConfig config = manager.getConfig();
        if (config == null || !config.enabled || !"HUD".equals(config.progressDisplayMode)) {
            return;
        }

        HudState state = computeState(mc, manager);
        if (state == null || state.alpha() <= 0.02f) {
            return;
        }

        Font font = mc.font;
        String title = state.title();
        String detail = state.detail();
        int titleW = font.width(title);
        int detailW = font.width(detail);
        int boxW = Math.max(164, Math.max(titleW, detailW) + 16);
        int boxH = 30;
        int x = gui.guiWidth() - boxW - 8;
        int y = 8;

        float a = Math.clamp(state.alpha(), 0.0f, 1.0f);
        int bgAlpha = (int) (a * 175);
        int borderAlpha = (int) (a * 220);
        int textAlpha = (int) (a * 255);
        int barBgAlpha = (int) (a * 120);
        int barFgAlpha = (int) (a * 240);

        int bgCol = (bgAlpha << 24) | 0x10141C;
        int accentRgb = state.compiling() ? 0x58B4FF : (state.ready() ? 0x56E39F : 0x4FD1C5);
        int borderCol = (borderAlpha << 24) | accentRgb;

        // Translucent dark card + top accent strip
        gui.fill(x, y, x + boxW, y + boxH, bgCol);
        gui.fill(x, y, x + boxW, y + 1, borderCol);

        // Text
        gui.text(font, title, x + 8, y + 5, (textAlpha << 24) | 0xF0F4F8, true);
        gui.text(font, detail, x + 8, y + 15, (textAlpha << 24) | 0xA8B8CC, true);

        // Progress bar (animated shimmer while compiling / indeterminate, exact fill when remaining known)
        int barX0 = x + 8;
        int barX1 = x + boxW - 8;
        int barY0 = y + boxH - 4;
        int barY1 = y + boxH - 2;
        int barW = barX1 - barX0;
        gui.fill(barX0, barY0, barX1, barY1, (barBgAlpha << 24) | 0x263242);

        if (state.indeterminate()) {
            double t = (System.nanoTime() / 1_000_000_000.0) % 1.4;
            float phase = (float) (t / 1.4);
            int segW = Math.max(24, barW / 3);
            int sx0 = barX0 + (int) ((barW + segW) * phase) - segW;
            int sx1 = sx0 + segW;
            int cx0 = Math.max(barX0, sx0);
            int cx1 = Math.min(barX1, sx1);
            if (cx1 > cx0) {
                gui.fill(cx0, barY0, cx1, barY1, (barFgAlpha << 24) | accentRgb);
            }
        } else {
            int fillW = Math.round(barW * Math.clamp(state.progress(), 0.0f, 1.0f));
            if (fillW > 0) {
                gui.fill(barX0, barY0, barX0 + fillW, barY1, (barFgAlpha << 24) | accentRgb);
            }
        }
    }

    private record HudState(
            String title,
            String detail,
            float progress,
            boolean compiling,
            boolean indeterminate,
            boolean ready,
            float alpha
    ) {}

    private static HudState computeState(Minecraft mc, WorldGeneratorManager manager) {
        long now = System.nanoTime();

        // 1. Active Vulkan shader compilation
        String compileDim = WorldGeneratorManager.getActiveCompileDimension();
        if (compileDim != null) {
            double elapsed = WorldGeneratorManager.getActiveCompileElapsedSeconds();
            wasActive = true;
            lastReadyNanos = 0L;
            String title = "DH Parallelism · Compiling";
            String detail = String.format(Locale.ROOT, "%s Vulkan shader · %.1fs", compileDim, elapsed);
            lastGpuTitle = "DH Parallelism";
            lastReadyDetail = compileDim + " GPU shader ready";
            return new HudState(title, detail, 0.0f, true, true, false, 1.0f);
        }

        // 2. Active singleplayer or multiplayer GPU LOD generation
        String dimId = mc.level.dimension().identifier().toString();
        boolean isSingleplayer = mc.hasSingleplayerServer();
        GpuLodWorldGenerator activeGen = null;
        boolean isMp = false;
        if (isSingleplayer) {
            activeGen = manager.getGeneratorFor(dimId);
        } else {
            ClientMultiplayerLodManager mpMgr = DhParallelismClientMod.getMultiplayerManager();
            if (mpMgr != null) {
                activeGen = mpMgr.getActiveMultiplayerGenerator();
                isMp = activeGen != null;
            }
        }

        if (activeGen != null && activeGen.isGpuActive()) {
            GenerationMetrics metrics = activeGen.getMetrics();
            long done = metrics.getTotalChunksEquivalent();
            double cps = metrics.getRecentChunksPerSecond();
            GpuLodWorldGenerator.DhQueueSnapshot snap = isMp
                    ? GpuLodWorldGenerator.DhQueueSnapshot.EMPTY
                    : activeGen.getLastDhQueueSnapshot();
            long liveRem = snap.liveRemaining(done);
            long activeWindowMs = liveRem > 0L ? 2_500L : 900L;
            boolean recentlyActive = metrics.isActivelyGenerating(activeWindowMs);

            if (recentlyActive || liveRem > 0L) {
                if (!wasActive || done < burstStartDone) {
                    burstStartDone = done;
                    burstHighWaterTotal = snap.targetTotal(done);
                    wasActive = true;
                } else {
                    long snapTarget = snap.targetTotal(done);
                    if (snap.totalRemainingAtSnapshot() > 0L) {
                        // Trust DH's latest non-zero snapshot (monotonic floor = done) so downward
                        // estimate refinements converge cleanly without mid-second inflation.
                        burstHighWaterTotal = snapTarget;
                    } else if (done > burstHighWaterTotal) {
                        burstHighWaterTotal = done;
                    }
                }
                lastReadyNanos = 0L;

                String title = isMp
                        ? ("GPU: " + activeGen.getShortGpuName() + " · MP")
                        : ("GPU: " + activeGen.getShortGpuName());
                lastGpuTitle = title;

                long total = Math.max(done, burstHighWaterTotal);
                long displayRem = Math.max(0L, total - done);
                long burstSpan = Math.max(0L, total - burstStartDone);
                long burstDone = Math.max(0L, done - burstStartDone);

                float progress = 0.0f;
                boolean indeterminate = true;
                if (burstSpan > 0L) {
                    indeterminate = false;
                    float maxFill = displayRem > 0L ? 0.99f : 1.0f;
                    progress = Math.clamp((float) burstDone / (float) burstSpan, 0.02f, maxFill);
                }

                String detail;
                if (displayRem > 0L && cps > 0.0 && displayRem >= cps * 1.5) {
                    long etaSec = Math.max(1L, (long) Math.ceil(displayRem / cps));
                    detail = String.format(Locale.ROOT, "%,d / %,d · ETA %s · %,.0f ch/s",
                            done, total, FormatUtil.formatEta(Duration.ofSeconds(etaSec)), cps);
                } else if (cps > 0.0) {
                    detail = String.format(Locale.ROOT, "%,d / %,d · %,.0f ch/s", done, total, cps);
                } else {
                    detail = String.format(Locale.ROOT, "%,d / %,d chunks", done, total);
                }
                lastReadyDetail = String.format(Locale.ROOT, "Ready · %,d chunks", done);
                return new HudState(title, detail, progress, false, indeterminate, false, 1.0f);
            }
        }

        // 3. Smooth hold + fade-out after finishing a generation burst
        if (wasActive) {
            wasActive = false;
            burstHighWaterTotal = 0L;
            lastReadyNanos = now;
        }
        if (lastReadyNanos > 0L) {
            long elapsed = now - lastReadyNanos;
            if (elapsed <= DONE_HOLD_NANOS) {
                return new HudState(lastGpuTitle, lastReadyDetail, 1.0f, false, false, true, 1.0f);
            }
            long fadeElapsed = elapsed - DONE_HOLD_NANOS;
            if (fadeElapsed < FADE_OUT_NANOS) {
                float alpha = 1.0f - ((float) fadeElapsed / (float) FADE_OUT_NANOS);
                return new HudState(lastGpuTitle, lastReadyDetail, 1.0f, false, false, true, alpha);
            }
            lastReadyNanos = 0L;
        }
        return null;
    }
}
