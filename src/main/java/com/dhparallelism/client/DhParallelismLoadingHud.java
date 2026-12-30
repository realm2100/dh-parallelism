package com.dhparallelism.client;

import com.dhparallelism.DhParallelismMod;
import com.dhparallelism.config.DhParallelismConfig;
import com.dhparallelism.generator.GpuFrameGovernor;
import com.dhparallelism.generator.GpuLodWorldGenerator;
import com.dhparallelism.generator.WorldGeneratorManager;
import com.dhparallelism.stats.GenerationMetrics;
import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.Font;
import net.minecraft.client.gui.GuiGraphicsExtractor;
import net.minecraft.client.resources.language.I18n;
import org.joml.Matrix3x2fStack;

import java.util.Locale;

/**
 * Clean, auto-fading top-right HUD indicator shown while DH Parallelism is compiling a
 * dimension's GPU worldgen shader or actively streaming virtual LODs.
 *
 * <p>Visualizes live {@link GpuFrameGovernor} throttle via a compact car-dashboard speedometer
 * gauge on the left side of the card and conveys Idle Boost through a subtle, smooth color shift
 * rather than text clutter.</p>
 */
public final class DhParallelismLoadingHud {
    private static final long DONE_HOLD_NANOS = 1_400_000_000L;
    private static final long FADE_OUT_NANOS = 700_000_000L;

    private static final int GAUGE_SEGMENTS = 20;
    private static final float GAUGE_START_DEG = -125.0f;
    private static final float GAUGE_SWEEP_DEG = 250.0f;

    // Subtle color palette (normal streaming vs slight luminous shift during Idle Boost)
    private static final int BG_NORMAL_RGB = 0x10141C;
    private static final int BG_BOOST_RGB = 0x151D29;
    private static final int ACCENT_COMPILE_RGB = 0x58B4FF;
    private static final int ACCENT_STREAM_RGB = 0x4FD1C5;
    private static final int ACCENT_BOOST_RGB = 0x74D4F7;
    private static final int ACCENT_THROTTLED_RGB = 0xE8B454;
    private static final int ACCENT_READY_RGB = 0x56E39F;
    private static final int TITLE_NORMAL_RGB = 0xF0F4F8;
    private static final int TITLE_BOOST_RGB = 0xEBF6FF;
    private static final int DETAIL_NORMAL_RGB = 0xA8B8CC;
    private static final int DETAIL_BOOST_RGB = 0xB4CDE0;
    private static final int TRACK_RGB = 0x263242;

    private static volatile boolean wasActive = false;
    private static volatile long lastReadyNanos = 0L;
    private static volatile String lastGpuTitle = "DH Parallelism";
    private static volatile String lastReadyDetail = null;
    private static volatile float lastGovScale = 1.0f;

    // Render-thread animation state for smooth needle sweep, boost color tint, and activity pulse
    private static long lastRenderNanos = 0L;
    private static float displayedGovScale = 1.0f;
    private static float boostBlend = 0.0f;
    private static float pulsePhase = 0.0f;

    private DhParallelismLoadingHud() {}

    public static void reset() {
        wasActive = false;
        lastReadyNanos = 0L;
        lastReadyDetail = null;
        lastGovScale = 1.0f;
        lastRenderNanos = 0L;
        displayedGovScale = 1.0f;
        boostBlend = 0.0f;
        pulsePhase = 0.0f;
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
        if (config == null || !config.enabled || !config.showProgressHud) {
            return;
        }

        HudState state = computeState(mc, manager, config);
        if (state == null || state.alpha() <= 0.02f) {
            lastRenderNanos = 0L;
            return;
        }

        // Smooth frame-rate-independent animations
        long now = System.nanoTime();
        float dt = (lastRenderNanos > 0L)
                ? Math.clamp((now - lastRenderNanos) * 1e-9f, 0.001f, 0.1f)
                : 0.016f;
        lastRenderNanos = now;

        float needleLerp = 1.0f - (float) Math.exp(-dt * 9.0);
        displayedGovScale += (state.govScale() - displayedGovScale) * needleLerp;

        float boostTarget = state.idleBoost() ? 1.0f : 0.0f;
        float boostLerp = 1.0f - (float) Math.exp(-dt * 4.5);
        boostBlend += (boostTarget - boostBlend) * boostLerp;

        float pulseSpeed = state.compiling()
                ? 0.72f
                : (0.48f + 0.42f * Math.clamp(displayedGovScale, 0.0f, 1.0f) + 0.18f * boostBlend);
        pulsePhase = (pulsePhase + dt * pulseSpeed) % 1.0f;

        Font font = mc.font;
        String title = state.title();
        String detail = state.detail();
        int titleW = font.width(title);
        int detailW = font.width(detail);

        boolean showGauge = state.showGauge();
        int textOffsetX = showGauge ? 34 : 8;
        int boxW = Math.max(showGauge ? 148 : 156, textOffsetX + Math.max(titleW, detailW) + 10);
        int boxH = showGauge ? 32 : 30;
        int x = gui.guiWidth() - boxW - 8;
        int y = 8;

        float a = Math.clamp(state.alpha(), 0.0f, 1.0f);
        int bgAlpha = (int) (a * 178);
        int borderAlpha = (int) (a * 224);
        int textAlpha = (int) (a * 255);
        int barBgAlpha = (int) (a * 120);
        int barFgAlpha = (int) (a * 240);

        float boostVis = state.compiling() ? 0.0f : boostBlend;
        int bgRgb = lerpRgb(BG_NORMAL_RGB, BG_BOOST_RGB, boostVis);
        int titleRgb = lerpRgb(TITLE_NORMAL_RGB, TITLE_BOOST_RGB, boostVis);
        int detailRgb = lerpRgb(DETAIL_NORMAL_RGB, DETAIL_BOOST_RGB, boostVis);
        int streamAccentRgb = lerpRgb(ACCENT_STREAM_RGB, ACCENT_BOOST_RGB, boostVis);
        int accentRgb = state.compiling()
                ? ACCENT_COMPILE_RGB
                : (state.ready() ? ACCENT_READY_RGB : streamAccentRgb);

        // Translucent dark card + subtle top accent strip
        gui.fill(x, y, x + boxW, y + boxH, argb(bgAlpha, bgRgb));
        gui.fill(x, y, x + boxW, y + 1, argb(borderAlpha, accentRgb));

        // Car-dashboard speedometer gauge on the left side during streaming / ready hold
        if (showGauge) {
            float gaugeCx = x + 17.5f;
            float gaugeCy = y + 18.8f;
            drawSpeedometer(gui, gaugeCx, gaugeCy, displayedGovScale, accentRgb, boostVis, a);
        }

        // Clean title & streaming telemetry
        int textX = x + textOffsetX;
        gui.text(font, title, textX, y + 5, argb(textAlpha, titleRgb), true);
        gui.text(font, detail, textX, y + 15, argb(textAlpha, detailRgb), true);

        // Bottom activity bar: animated streaming pulse while active, crisp emerald fill when ready
        int barX0 = textX;
        int barX1 = x + boxW - 8;
        int barY0 = y + boxH - 4;
        int barY1 = y + boxH - 2;
        int barW = barX1 - barX0;
        gui.fill(barX0, barY0, barX1, barY1, argb(barBgAlpha, TRACK_RGB));

        if (state.streaming()) {
            int segW = Math.max(24, barW / 3);
            int sx0 = barX0 + (int) ((barW + segW) * pulsePhase) - segW;
            int sx1 = sx0 + segW;
            int cx0 = Math.max(barX0, sx0);
            int cx1 = Math.min(barX1, sx1);
            if (cx1 > cx0) {
                gui.fill(cx0, barY0, cx1, barY1, argb(barFgAlpha, accentRgb));
            }
        } else {
            gui.fill(barX0, barY0, barX1, barY1, argb(barFgAlpha, accentRgb));
        }
    }

    /**
     * Renders a compact 250-degree car-dashboard speedometer gauge showing live governor throttle
     * (0% bottom-left to 100% bottom-right) using smooth 2D matrix transforms.
     */
    private static void drawSpeedometer(
            GuiGraphicsExtractor gui,
            float cx,
            float cy,
            float rawScale,
            int accentRgb,
            float boostVis,
            float alpha
    ) {
        float scale = Math.clamp(rawScale, 0.0f, 1.0f);
        Matrix3x2fStack pose = gui.pose();

        int trackCol = argb((int) (alpha * 150), TRACK_RGB);
        int tickCol = argb((int) (alpha * 135), 0x8A9BB0);

        // Blend dial fill subtly toward warm amber when frame-time governor throttles down
        float throttleWarn = Math.clamp((0.60f - scale) / 0.50f, 0.0f, 1.0f);
        int activeDialRgb = lerpRgb(accentRgb, ACCENT_THROTTLED_RGB, throttleWarn * 0.78f);
        int activeCol = argb((int) (alpha * 235), activeDialRgb);
        int peakCol = argb((int) (alpha * 245), lerpRgb(activeDialRgb, 0xFFFFFF, 0.22f + 0.14f * boostVis));

        // 1. Segmented 250° outer tachometer arc (drawn at 0.5x for crisp sub-pixel smoothness)
        float segStepDeg = GAUGE_SWEEP_DEG / GAUGE_SEGMENTS;
        for (int i = 0; i < GAUGE_SEGMENTS; i++) {
            float segFrac = (i + 0.5f) / (float) GAUGE_SEGMENTS;
            float angleRad = (float) Math.toRadians(GAUGE_START_DEG + (i + 0.5f) * segStepDeg);
            boolean lit = scale > 0.01f && segFrac <= scale + (0.5f / GAUGE_SEGMENTS);
            int col = !lit ? trackCol : (i >= GAUGE_SEGMENTS - 3 ? peakCol : activeCol);

            pose.pushMatrix();
            pose.translate(cx, cy);
            pose.rotate(angleRad);
            pose.scale(0.5f, 0.5f);
            gui.fill(-2, -22, 2, -18, col);
            pose.popMatrix();
        }

        // 2. Five subtle major dashboard ticks (0%, 25%, 50%, 75%, 100%)
        for (int t = 0; t <= 4; t++) {
            float angleRad = (float) Math.toRadians(GAUGE_START_DEG + (t * 0.25f) * GAUGE_SWEEP_DEG);
            pose.pushMatrix();
            pose.translate(cx, cy);
            pose.rotate(angleRad);
            pose.scale(0.5f, 0.5f);
            gui.fill(-1, -16, 1, -13, tickCol);
            pose.popMatrix();
        }

        // 3. Smoothly rotated analog needle
        float needleRad = (float) Math.toRadians(GAUGE_START_DEG + scale * GAUGE_SWEEP_DEG);
        int needleBodyCol = argb((int) (alpha * 245), lerpRgb(0xEDF3FA, 0xD6F4FF, boostVis));
        int needleTipCol = argb((int) (alpha * 255), lerpRgb(activeDialRgb, 0xFFFFFF, 0.45f));

        pose.pushMatrix();
        pose.translate(cx, cy);
        pose.rotate(needleRad);
        pose.scale(0.5f, 0.5f);
        gui.fill(-1, -15, 1, 3, needleBodyCol);
        gui.fill(-1, -18, 1, -14, needleTipCol);
        pose.popMatrix();

        // 4. Center needle hub cap
        int hubOuter = argb((int) (alpha * 230), 0x1D2736);
        int hubInner = argb((int) (alpha * 245), lerpRgb(0xDCE6F2, activeDialRgb, 0.35f));
        pose.pushMatrix();
        pose.translate(cx, cy);
        pose.scale(0.5f, 0.5f);
        gui.fill(-3, -3, 3, 3, hubOuter);
        gui.fill(-1, -1, 1, 1, hubInner);
        pose.popMatrix();
    }

    private static int lerpRgb(int rgbA, int rgbB, float t) {
        float c = Math.clamp(t, 0.0f, 1.0f);
        int rA = (rgbA >>> 16) & 0xFF;
        int gA = (rgbA >>> 8) & 0xFF;
        int bA = rgbA & 0xFF;
        int rB = (rgbB >>> 16) & 0xFF;
        int gB = (rgbB >>> 8) & 0xFF;
        int bB = rgbB & 0xFF;
        int r = Math.round(rA + (rB - rA) * c);
        int g = Math.round(gA + (gB - gA) * c);
        int b = Math.round(bA + (bB - bA) * c);
        return (r << 16) | (g << 8) | b;
    }

    private static int argb(int alpha, int rgb) {
        return (Math.clamp(alpha, 0, 255) << 24) | (rgb & 0x00FFFFFF);
    }

    private record HudState(
            String title,
            String detail,
            float govScale,
            boolean showGauge,
            boolean idleBoost,
            boolean compiling,
            boolean streaming,
            boolean ready,
            float alpha
    ) {}

    private static HudState computeState(Minecraft mc, WorldGeneratorManager manager, DhParallelismConfig config) {
        long now = System.nanoTime();

        // 1. Active Vulkan shader compilation
        String compileDim = WorldGeneratorManager.getActiveCompileDimension();
        if (compileDim != null) {
            String localizedDim = localizeDimensionName(compileDim);
            double elapsed = WorldGeneratorManager.getActiveCompileElapsedSeconds();
            wasActive = true;
            lastReadyNanos = 0L;
            String title = I18n.get("dhparallelism.hud.compiling_title");
            String detail = I18n.get("dhparallelism.hud.compiling_detail",
                    localizedDim, String.format(Locale.ROOT, "%.1f", elapsed));
            lastGpuTitle = "DH Parallelism";
            lastReadyDetail = I18n.get("dhparallelism.hud.shader_ready", localizedDim);
            return new HudState(title, detail, 0.0f, false, false, true, true, false, 1.0f);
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
            if (metrics.isActivelyGenerating(900L)) {
                wasActive = true;
                lastReadyNanos = 0L;

                double cps = metrics.getRecentChunksPerSecond();

                String title = isMp
                        ? I18n.get("dhparallelism.hud.gpu_title_mp", activeGen.getShortGpuName())
                        : I18n.get("dhparallelism.hud.gpu_title", activeGen.getShortGpuName());
                lastGpuTitle = title;

                GpuFrameGovernor gov = GpuFrameGovernor.getInstance();
                boolean governing = gov.isActivelyGoverning(config);
                float govScale = governing ? (float) Math.clamp(gov.getGpuScale(), 0.0, 1.0) : 1.0f;
                boolean idleBoost = governing && gov.isIdleBoostActive();
                lastGovScale = govScale;

                String detail = cps > 0.0
                        ? I18n.get("dhparallelism.hud.detail_speed", formatSpeed(cps))
                        : I18n.get("dhparallelism.hud.streaming");
                lastReadyDetail = I18n.get("dhparallelism.hud.up_to_date");
                return new HudState(title, detail, govScale, true, idleBoost, false, true, false, 1.0f);
            }
        }

        // 3. Smooth hold + fade-out after finishing a generation burst
        if (wasActive) {
            wasActive = false;
            lastReadyNanos = now;
        }
        if (lastReadyNanos > 0L) {
            long elapsed = now - lastReadyNanos;
            String readyLine = lastReadyDetail != null ? lastReadyDetail : I18n.get("dhparallelism.hud.up_to_date");
            boolean showReadyGauge = !lastGpuTitle.equals("DH Parallelism");
            if (elapsed <= DONE_HOLD_NANOS) {
                return new HudState(lastGpuTitle, readyLine, lastGovScale, showReadyGauge, false, false, false, true, 1.0f);
            }
            long fadeElapsed = elapsed - DONE_HOLD_NANOS;
            if (fadeElapsed < FADE_OUT_NANOS) {
                float alpha = 1.0f - ((float) fadeElapsed / (float) FADE_OUT_NANOS);
                return new HudState(lastGpuTitle, readyLine, lastGovScale, showReadyGauge, false, false, false, true, alpha);
            }
            lastReadyNanos = 0L;
        }
        return null;
    }

    static String formatSpeed(double cps) {
        if (cps >= 1_000_000_000_000.0) {
            return String.format(Locale.ROOT, "%.1fT", cps / 1_000_000_000_000.0);
        }
        if (cps >= 1_000_000_000.0) {
            return String.format(Locale.ROOT, "%.1fB", cps / 1_000_000_000.0);
        }
        if (cps >= 10_000_000.0) {
            return String.format(Locale.ROOT, "%.1fM", cps / 1_000_000.0);
        }
        return String.format(Locale.ROOT, "%,.0f", cps);
    }

    public static String localizeDimensionName(String dimName) {
        if (dimName == null) {
            return "";
        }
        return switch (dimName) {
            case "Overworld", "minecraft:overworld" -> I18n.get("dhparallelism.dimension.overworld");
            case "Nether", "minecraft:the_nether" -> I18n.get("dhparallelism.dimension.nether");
            case "The End", "minecraft:the_end" -> I18n.get("dhparallelism.dimension.end");
            default -> dimName;
        };
    }
}
