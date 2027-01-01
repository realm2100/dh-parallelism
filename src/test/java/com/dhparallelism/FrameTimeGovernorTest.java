package com.dhparallelism;

import com.dhparallelism.compiler.WorldShaderAssembler;
import com.dhparallelism.config.DhParallelismConfig;
import com.dhparallelism.generator.GpuFrameGovernor;
import com.dhparallelism.generator.WorldGeneratorManager;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Deterministic unit tests for the closed-loop Frame-Time-Aware GPU Governor ({@link GpuFrameGovernor}).
 * Runs 100% headless with zero client classloading or wall-clock sleeps.
 */
public class FrameTimeGovernorTest {

    private static DhParallelismConfig balancedConfig() {
        DhParallelismConfig cfg = new DhParallelismConfig();
        cfg.gpuThrottleMode = "BALANCED";
        return cfg;
    }

    @Test
    void testMultiplicativeBackoffAndSmoothAdditiveRecovery() {
        GpuFrameGovernor gov = new GpuFrameGovernor();
        DhParallelismConfig cfg = balancedConfig();
        long t = 1_000_000_000L;

        // 1. Warm up at comfortable 120 FPS (6.0 ms frames < 8.33 ms budget) with active GPU dispatches
        for (int i = 0; i < 40; i++) {
            t += 6_000_000L;
            gov.recordGpuDispatch(t, 2_000_000L);
            gov.recordFrame(6.0, t, 120, false, cfg);
        }
        assertEquals(1.0, gov.getGpuScale(), 1e-6, "Comfortable frames should keep gpuScale at 1.0");
        assertEquals(0L, gov.computeAdaptiveCooldownMs(cfg, 2_000_000L));
        assertEquals(cfg.getThrottleMaxBatchTiles(), gov.getEffectiveMaxBatchTiles(cfg));

        // 2. Inject heavy shader load pushing frame times to 10.5 ms (p95 > 8.33 * 1.05 = 8.75 ms)
        for (int i = 0; i < 30; i++) {
            t += 10_500_000L;
            gov.recordGpuDispatch(t, 3_000_000L);
            gov.recordFrame(10.5, t, 120, false, cfg);
        }
        double backedOffScale = gov.getGpuScale();
        assertTrue(backedOffScale < 0.40,
                "Multiplicative decrease should rapidly cut gpuScale under budget pressure, got " + backedOffScale);
        assertTrue(gov.getEffectiveMaxBatchTiles(cfg) < cfg.getThrottleMaxBatchTiles(),
                "Batch size must shrink when gpuScale drops");
        assertTrue(gov.computeAdaptiveCooldownMs(cfg, 3_000_000L) > 0L,
                "Adaptive inter-dispatch cooldown must activate when gpuScale < 1.0");

        // 3. Return frames to comfortable 6.0 ms and verify smooth, monotonic additive recovery (no oscillation)
        double prevScale = backedOffScale;
        int monotonicDrops = 0;
        for (int i = 0; i < 400; i++) {
            t += 6_000_000L;
            gov.recordGpuDispatch(t, 1_500_000L);
            gov.recordFrame(6.0, t, 120, false, cfg);
            double cur = gov.getGpuScale();
            if (i > 60 && cur < prevScale - 1e-9) {
                monotonicDrops++;
            }
            prevScale = cur;
        }
        assertEquals(0, monotonicDrops, "Additive recovery must be smooth and non-oscillating");
        assertTrue(gov.getGpuScale() > backedOffScale + 0.25,
                "gpuScale must smoothly recover once frames return comfortably below budget; final=" + gov.getGpuScale());
    }

    @Test
    void testSevereSpikeBoundedPauseAndStarvationSafeguard() {
        GpuFrameGovernor gov = new GpuFrameGovernor();
        DhParallelismConfig cfg = balancedConfig();
        long t = 1_000_000_000L;

        // Warm up healthy 120 Hz frames (baseline ~5 ms)
        for (int i = 0; i < 20; i++) {
            t += 5_000_000L;
            gov.recordGpuDispatch(t, 1_500_000L);
            gov.recordFrame(5.0, t, 120, false, cfg);
        }
        assertFalse(gov.shouldPauseQueuePull(cfg, t));

        // Inject severe 28 ms shader-compile frame spike (> 1.5 * 8.33 ms = 12.5 ms)
        t += 28_000_000L;
        gov.recordGpuDispatch(t, 2_000_000L);
        gov.recordFrame(28.0, t, 120, false, cfg);

        assertEquals(0.0, gov.getGpuScale(), 1e-6, "Severe spike must immediately cut gpuScale to 0.0");
        assertTrue(gov.shouldPauseQueuePull(cfg, t), "Severe spike must briefly pause DH queue pull");
        assertFalse(gov.shouldPauseQueuePull(cfg, t + 300_000_000L),
                "Queue pull pause must expire after 250 ms safeguard");

        // Sustained spikes > 750 ms trigger starvation safeguard so generation never stalls forever
        for (int i = 0; i < 40; i++) {
            t += 28_000_000L;
            gov.recordGpuDispatch(t, 2_000_000L);
            gov.recordFrame(28.0, t, 120, false, cfg);
        }
        assertTrue(gov.getGpuScale() >= 0.05,
                "Starvation safeguard must restore >= 0.05 trickle scale under sustained extreme spikes");
        assertFalse(gov.shouldPauseQueuePull(cfg, t),
                "Starvation safeguard must release queue-pull pause");
    }

    @Test
    void testLowFpsBaselineAutoCalibrationPreventsStarvation() {
        GpuFrameGovernor gov = new GpuFrameGovernor();
        DhParallelismConfig cfg = balancedConfig();
        // 144 Hz monitor target (6.94 ms), while weak PC + heavy shaders only gets 45 FPS (22.2 ms)!
        long t = 1_000_000_000L;

        // First simulate initial GPU work active while PC runs at 45 FPS -> governor backs off
        for (int i = 0; i < 30; i++) {
            t += 22_200_000L;
            gov.recordGpuDispatch(t, 2_000_000L);
            gov.recordFrame(22.2, t, 144, false, cfg);
        }
        assertTrue(gov.getGpuScale() < 0.25, "Before idle calibration, governor should throttle down");

        // Now pause GPU work for 3.5 seconds while Minecraft still naturally runs at 45 FPS (22.2 ms).
        // Governor MUST calibrate baselineFrameMs to ~22.2 ms and recover gpuScale instead of staying locked at 0!
        for (int i = 0; i < 200; i++) {
            t += 22_200_000L;
            gov.recordFrame(22.2, t, 144, false, cfg);
        }
        assertEquals(22.2, gov.getBaselineFrameMs(), 0.8,
                "Baseline frame time must auto-calibrate to the player's natural 45 FPS (~22.2 ms)");
        assertTrue(gov.getGpuScale() > 0.50,
                "After calibrating to 45 FPS baseline + 10% tolerance, gpuScale must recover above 0.50; got "
                        + gov.getGpuScale());

        // Now push frames to 27.5 ms (+24% above 22.2 ms baseline) with GPU active -> governor backs off again!
        double scaleBefore = gov.getGpuScale();
        for (int i = 0; i < 25; i++) {
            t += 27_500_000L;
            gov.recordGpuDispatch(t, 3_000_000L);
            gov.recordFrame(27.5, t, 144, false, cfg);
        }
        assertTrue(gov.getGpuScale() < scaleBefore * 0.5,
                "Governor must still protect the calibrated 45 FPS baseline when GPU load pushes frame time +24%");
    }

    @Test
    void testUnlimitedBypassAndDedicatedServerNeutrality() {
        // Dedicated server / headless state: zero client frames recorded
        GpuFrameGovernor serverGov = new GpuFrameGovernor();
        DhParallelismConfig cfg = balancedConfig();
        assertFalse(serverGov.hasClientSamples());
        assertEquals(1.0, serverGov.getGpuScale(), 1e-6);
        assertEquals(0L, serverGov.computeAdaptiveCooldownMs(cfg, 4_000_000L));
        assertFalse(serverGov.shouldPauseQueuePull(cfg, 1_000_000_000L));
        assertEquals(cfg.getThrottleMaxBatchTiles(), serverGov.getEffectiveMaxBatchTiles(cfg));

        // UNLIMITED preset: always bypassed even with terrible frame times
        GpuFrameGovernor unlimGov = new GpuFrameGovernor();
        DhParallelismConfig unlimCfg = balancedConfig();
        unlimCfg.gpuThrottleMode = "UNLIMITED";
        long t = 1_000_000_000L;
        for (int i = 0; i < 40; i++) {
            t += 40_000_000L;
            unlimGov.recordGpuDispatch(t, 5_000_000L);
            unlimGov.recordFrame(40.0, t, 144, false, unlimCfg);
        }
        assertEquals(1.0, unlimGov.getGpuScale(), 1e-6, "UNLIMITED preset must keep gpuScale = 1.0");
        assertEquals(0L, unlimGov.computeAdaptiveCooldownMs(unlimCfg, 5_000_000L));
        assertFalse(unlimGov.shouldPauseQueuePull(unlimCfg, t));
        assertEquals(WorldShaderAssembler.MAX_BATCH_TILES, unlimGov.getEffectiveMaxBatchTiles(unlimCfg));
        assertTrue(unlimGov.formatStatusSummary(unlimCfg).contains("UNLIMITED"));
    }

    @Test
    void testIdlePauseBoostAndImmediateDropOnResume() {
        GpuFrameGovernor gov = new GpuFrameGovernor();
        DhParallelismConfig cfg = balancedConfig(); // BALANCED presetMax = 8
        long t = 1_000_000_000L;

        // Throttle down first via brief 12 ms spikes on 120 Hz target
        for (int i = 0; i < 20; i++) {
            t += 12_000_000L;
            gov.recordGpuDispatch(t, 2_000_000L);
            gov.recordFrame(12.0, t, 120, false, cfg);
        }
        double throttled = gov.getGpuScale();
        assertTrue(throttled < 0.5, "Expected throttled scale before idle boost, got " + throttled);

        // Player hits Pause / goes AFK -> frames drop to 5.0 ms and isPausedOrIdle = true (~1.6s pause)
        for (int i = 0; i < 320; i++) {
            t += 5_000_000L;
            gov.recordGpuDispatch(t, 1_500_000L);
            gov.recordFrame(5.0, t, 120, true, cfg);
        }
        assertTrue(gov.isIdleBoostActive(), "Idle / pause boost must engage while paused with free headroom");
        assertTrue(gov.getGpuScale() >= 0.90, "Idle boost must ramp gpuScale smoothly toward 1.0, got " + gov.getGpuScale());
        assertTrue(gov.getEffectiveMaxBatchTiles(cfg) > cfg.getThrottleMaxBatchTiles(),
                "Idle boost must expand batch size above BALANCED preset (8) toward MAX_BATCH_TILES (16)");
        assertTrue(gov.formatStatusSummary(cfg).contains("IDLE BOOST"),
                "Status summary should still note idle boost for /dhp status & F3");

        // Player resumes & turns camera under shader load -> idle boost immediately disengages
        for (int i = 0; i < 15; i++) {
            t += 11_000_000L;
            gov.recordGpuDispatch(t, 2_000_000L);
            gov.recordFrame(11.0, t, 120, false, cfg);
        }
        assertFalse(gov.isIdleBoostActive(), "Idle boost must disengage immediately upon resuming active play");
        assertTrue(gov.getGpuScale() < 0.75, "Governor must immediately back off when active play exceeds budget");
    }

    @Test
    void testConfigV14MigrationAndClamping() {
        DhParallelismConfig oldCfg = new DhParallelismConfig();
        oldCfg.configVersion = 11;
        oldCfg.showProgressHud = false;
        oldCfg.virtualLodCacheMemoryMb = 16;
        oldCfg.gpuThrottleMode = "INVALID";

        assertTrue(oldCfg.migrate(), "v11 config must migrate to current version");
        assertEquals(DhParallelismConfig.CURRENT_CONFIG_VERSION, oldCfg.configVersion);
        assertTrue(oldCfg.showProgressHud);
        assertFalse(oldCfg.migrate(), "Second migrate() on current version must be a no-op");

        oldCfg.clamp();
        assertEquals(64, oldCfg.virtualLodCacheMemoryMb, "Cache below 64 MB must clamp to 64 MB");
        assertEquals("BALANCED", oldCfg.gpuThrottleMode, "Invalid throttle preset must normalize to BALANCED");
    }

    @Test
    void testLockedVsyncDoesNotSelfThrottle() {
        DhParallelismConfig cfg = balancedConfig();

        // 1. Locked 60 Hz VSync (16.67 ms frame-to-frame interval with active GPU dispatches)
        GpuFrameGovernor gov60 = new GpuFrameGovernor();
        long t = 1_000_000_000L;
        for (int i = 0; i < 180; i++) {
            t += 16_670_000L;
            gov60.recordGpuDispatch(t, 2_000_000L);
            gov60.recordFrame(16.67, t, 60, false, cfg);
        }
        assertEquals(1.0, gov60.getGpuScale(), 1e-6,
                "Locked 60 Hz VSync frames must never self-throttle gpuScale below 1.0");
        assertEquals(0L, gov60.computeAdaptiveCooldownMs(cfg, 2_000_000L));
        assertEquals(cfg.getThrottleMaxBatchTiles(), gov60.getEffectiveMaxBatchTiles(cfg));

        // 2. Locked 144 Hz VSync (6.94 ms frame-to-frame interval with slight +/- 0.15 ms jitter)
        GpuFrameGovernor gov144 = new GpuFrameGovernor();
        t = 1_000_000_000L;
        for (int i = 0; i < 300; i++) {
            double jittered = (i % 5 == 0) ? 7.09 : 6.94;
            t += Math.round(jittered * 1_000_000.0);
            gov144.recordGpuDispatch(t, 1_500_000L);
            gov144.recordFrame(jittered, t, 144, false, cfg);
        }
        assertEquals(1.0, gov144.getGpuScale(), 1e-6,
                "Locked 144 Hz VSync frames must never self-throttle gpuScale below 1.0");
        assertEquals(0L, gov144.computeAdaptiveCooldownMs(cfg, 1_500_000L));
        assertEquals(cfg.getThrottleMaxBatchTiles(), gov144.getEffectiveMaxBatchTiles(cfg));
    }

    @Test
    void testContinuousLoadFloorBaselineCalibration() {
        // Player on a 144 Hz monitor whose shaders naturally run at 75 FPS (13.33 ms)
        // while LOD generation runs continuously from Frame 1 (no 1-second idle gap!)
        GpuFrameGovernor gov = new GpuFrameGovernor();
        DhParallelismConfig cfg = balancedConfig();
        long t = 1_000_000_000L;

        // First ~600 ms: backs off toward floor
        for (int i = 0; i < 45; i++) {
            t += 13_330_000L;
            gov.recordGpuDispatch(t, 1_000_000L);
            gov.recordFrame(13.33, t, 144, false, cfg);
        }
        assertTrue(gov.getGpuScale() < 0.25, "Expected initial backoff before floor calibration");

        // Over the next ~6 seconds of continuous trickle generation (1 ms GPU dispatch << 13.33 ms),
        // governor detects frame time is Minecraft's own baseline and auto-calibrates instead of staying stuck at 5%!
        for (int i = 0; i < 450; i++) {
            t += 13_330_000L;
            gov.recordGpuDispatch(t, 1_000_000L);
            gov.recordFrame(13.33, t, 144, false, cfg);
        }
        assertEquals(13.33, gov.getBaselineFrameMs(), 0.8,
                "Floor calibration must learn natural ~13.33 ms baseline under continuous LOD load");
        assertTrue(gov.getGpuScale() > 0.50,
                "After floor baseline calibration, gpuScale must recover above 0.50; got " + gov.getGpuScale());
    }

    @Test
    void testCompileStatusTracksDimensionsCleanly() {
        WorldGeneratorManager.endCompileStatus();
        assertFalse(WorldGeneratorManager.isDimensionCompiling("minecraft:overworld"));
        assertFalse(WorldGeneratorManager.isDimensionCompiling("minecraft:the_nether"));
        assertNull(WorldGeneratorManager.getActiveCompileDimension());

        WorldGeneratorManager.beginCompileStatus("minecraft:overworld");
        assertTrue(WorldGeneratorManager.isDimensionCompiling("minecraft:overworld"));
        assertFalse(WorldGeneratorManager.isDimensionCompiling("minecraft:the_nether"));
        assertEquals("Overworld", WorldGeneratorManager.getActiveCompileDimension());

        WorldGeneratorManager.beginCompileStatus("minecraft:the_nether");
        assertTrue(WorldGeneratorManager.isDimensionCompiling("minecraft:overworld"));
        assertTrue(WorldGeneratorManager.isDimensionCompiling("minecraft:the_nether"));

        WorldGeneratorManager.endCompileStatus("minecraft:overworld");
        assertFalse(WorldGeneratorManager.isDimensionCompiling("minecraft:overworld"));
        assertTrue(WorldGeneratorManager.isDimensionCompiling("minecraft:the_nether"));

        WorldGeneratorManager.endCompileStatus("minecraft:the_nether");
        assertFalse(WorldGeneratorManager.isDimensionCompiling("minecraft:the_nether"));
        assertNull(WorldGeneratorManager.getActiveCompileDimension());
    }
}
