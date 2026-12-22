package com.dhparallelism.command;

import com.dhparallelism.generator.DhCpuBackpressure;
import com.dhparallelism.generator.GpuLodWorldGenerator;
import com.dhparallelism.generator.WorldGeneratorManager;
import com.dhparallelism.stats.GenerationMetrics;
import com.mojang.brigadier.CommandDispatcher;
import net.minecraft.commands.CommandSourceStack;
import net.minecraft.commands.Commands;
import net.minecraft.commands.arguments.IntegerArgument;
import net.minecraft.network.chat.Component;

import java.util.Locale;

/**
 * In-game /dhparallelism command for inspecting GPU status, throughput telemetry, toggling GPU gen,
 * and running live GPU LOD throughput benchmarks.
 */
public final class DhParallelismCommand {
    private DhParallelismCommand() {}

    public static void register(CommandDispatcher<CommandSourceStack> dispatcher, WorldGeneratorManager manager) {
        dispatcher.register(Commands.literal("dhparallelism")
                .then(Commands.literal("status")
                        .executes(ctx -> showStatus(ctx.getSource(), manager)))
                .then(Commands.literal("stats")
                        .executes(ctx -> showStats(ctx.getSource(), manager)))
                .then(Commands.literal("toggle")
                        .executes(ctx -> toggleEnabled(ctx.getSource(), manager)))
                .then(Commands.literal("mode")
                        .then(Commands.literal("fast")
                                .executes(ctx -> setMode(ctx.getSource(), manager, false)))
                        .then(Commands.literal("parity")
                                .executes(ctx -> setMode(ctx.getSource(), manager, true))))
                .then(Commands.literal("throttle")
                        .then(Commands.literal("smooth")
                                .executes(ctx -> setThrottle(ctx.getSource(), manager, "SMOOTH")))
                        .then(Commands.literal("balanced")
                                .executes(ctx -> setThrottle(ctx.getSource(), manager, "BALANCED")))
                        .then(Commands.literal("fast")
                                .executes(ctx -> setThrottle(ctx.getSource(), manager, "FAST")))
                        .then(Commands.literal("unlimited")
                                .executes(ctx -> setThrottle(ctx.getSource(), manager, "UNLIMITED"))))
                .then(Commands.literal("detail0")
                        .then(Commands.literal("zoom")
                                .executes(ctx -> setDetail0Radius(ctx.getSource(), manager, 0)))
                        .then(Commands.literal("default")
                                .executes(ctx -> setDetail0Radius(ctx.getSource(), manager, -1)))
                        .then(Commands.argument("radiusChunks", IntegerArgument.integer(4, 128))
                                .executes(ctx -> setDetail0Radius(
                                        ctx.getSource(), manager, IntegerArgument.getInteger(ctx, "radiusChunks")))))
                .then(Commands.literal("reset")
                        .executes(ctx -> {
                            manager.getMetrics().reset();
                            ctx.getSource().sendSuccess(() -> Component.literal("[DH Parallelism] Metrics reset."), false);
                            return 1;
                        }))
                .then(Commands.literal("benchmark")
                        .executes(ctx -> runBenchmark(ctx.getSource(), manager, 0, 8))
                        .then(Commands.argument("detailLevel", IntegerArgument.integer(0, 4))
                                .executes(ctx -> runBenchmark(
                                        ctx.getSource(),
                                        manager,
                                        IntegerArgument.getInteger(ctx, "detailLevel"),
                                        8
                                ))))
                .executes(ctx -> showStatus(ctx.getSource(), manager))
        );
    }

    private static int showStatus(CommandSourceStack source, WorldGeneratorManager manager) {
        source.sendSuccess(() -> Component.literal(formatStatus(manager)), false);
        return 1;
    }

    public static String formatStatus(WorldGeneratorManager manager) {
        StringBuilder sb = new StringBuilder();
        sb.append("[DH Parallelism] Status\n");
        sb.append("  Enabled: ").append(manager.getConfig().enabled).append("\n");
        sb.append("  Vulkan GPU: ").append(manager.getGpuSummary()).append("\n");
        sb.append("  Active dimensions: ");
        if (manager.getActiveGenerators().isEmpty()) {
            sb.append("none");
        } else {
            boolean first = true;
            for (GpuLodWorldGenerator gen : manager.getActiveGenerators()) {
                if (!first) sb.append(", ");
                sb.append(gen.getDimensionId());
                first = false;
            }
        }
        sb.append("\n  Mode: ").append(manager.getConfig().parityMode ? "parity (GPU surface + GPU/CPU detail-0 chunks)" : "fast (100% GPU all details w/ upright 3D trees & icebergs)");
        int d0r = manager.getConfig().lazyDetail0RadiusChunks;
        String d0Desc = manager.getConfig().forceDetail0Everywhere ? "forced everywhere"
                : (d0r == 0 ? "zoom-only" : (d0r < 0 ? "DH default" : d0r + " ch + zoom"));
        sb.append("\n  Config: maxDetail=").append(manager.getConfig().forceDetail0Everywhere ? "0 (forced)" : manager.getConfig().maxDetailLevel)
                .append(", detail0Radius=").append(d0Desc)
                .append(", throttle=").append(manager.getConfig().gpuThrottleMode)
                .append(" (").append(manager.getConfig().getThrottleDutyCyclePercent()).append("%)")
                .append(", cpuBackpressure=").append(manager.getConfig().dhCpuBackpressure ? "ON" : "OFF")
                .append(" (DH backlog=").append(DhCpuBackpressure.getTotalCpuBacklog()).append(")")
                .append(", stepY=").append(manager.getConfig().verticalSampleStep)
                .append(", slots=").append(manager.getConfig().computeSlots);
        return sb.toString();
    }

    private static int showStats(CommandSourceStack source, WorldGeneratorManager manager) {
        source.sendSuccess(() -> Component.literal(formatStats(manager)), false);
        return 1;
    }

    public static String formatStats(WorldGeneratorManager manager) {
        GenerationMetrics m = manager.getMetrics();
        return String.format(
                Locale.ROOT,
                "[DH Parallelism] Stats: %,d sections (%,d chunks eq.) | Recent: %,.0f chunks/s | Peak: %,.0f chunks/s | Avg GPU: %.2f ms | Avg CPU unpack: %.2f ms",
                m.getTotalSections(),
                m.getTotalChunksEquivalent(),
                m.getRecentChunksPerSecond(),
                m.getPeakChunksPerSecond(),
                m.getAvgGpuMs(),
                m.getAvgCpuUnpackMs()
        );
    }

    private static int toggleEnabled(CommandSourceStack source, WorldGeneratorManager manager) {
        source.sendSuccess(() -> Component.literal(toggleEnabledAction(manager)), false);
        return 1;
    }

    public static String toggleEnabledAction(WorldGeneratorManager manager) {
        boolean next = !manager.getConfig().enabled;
        manager.getConfig().enabled = next;
        manager.getConfig().save();
        manager.onConfigUpdated();
        return "[DH Parallelism] GPU LOD generation " + (next ? "ENABLED" : "DISABLED");
    }

    private static int setMode(CommandSourceStack source, WorldGeneratorManager manager, boolean parityMode) {
        source.sendSuccess(() -> Component.literal(setModeAction(manager, parityMode)), false);
        return 1;
    }

    public static String setModeAction(WorldGeneratorManager manager, boolean parityMode) {
        var cfg = manager.getConfig();
        cfg.parityMode = parityMode;
        cfg.enableProceduralTrees = !parityMode;
        cfg.enableProceduralIceFeatures = !parityMode;
        cfg.enableSnowAndIce = true;
        cfg.save();
        manager.onConfigUpdated();
        String label = parityMode
                ? "PARITY (GPU distant surface + real vanilla detail-0 chunks with GPU StepBiomes/StepTerrain)"
                : "FAST (100% GPU all details w/ 99.2% exact biomes, 3D icebergs, 3D trees & lighting)";
        return "[DH Parallelism] Mode set to " + label + " (active immediately for newly generated LODs).";
    }

    private static int setThrottle(CommandSourceStack source, WorldGeneratorManager manager, String mode) {
        source.sendSuccess(() -> Component.literal(setThrottleAction(manager, mode)), false);
        return 1;
    }

    public static String setThrottleAction(WorldGeneratorManager manager, String mode) {
        var cfg = manager.getConfig();
        cfg.gpuThrottleMode = mode;
        cfg.save();
        manager.onConfigUpdated();
        return String.format(
                Locale.ROOT,
                "[DH Parallelism] GPU throttle preset set to %s (%d%% GPU duty cycle, max %d tiles/dispatch, DH CPU backlog limit %s).",
                mode,
                cfg.getThrottleDutyCyclePercent(),
                cfg.getThrottleMaxBatchTiles(),
                cfg.getDhCpuBacklogLimit() == Integer.MAX_VALUE ? "OFF" : String.valueOf(cfg.getDhCpuBacklogLimit())
        );
    }

    private static int setDetail0Radius(CommandSourceStack source, WorldGeneratorManager manager, int radiusChunks) {
        source.sendSuccess(() -> Component.literal(setDetail0RadiusAction(manager, radiusChunks)), false);
        return 1;
    }

    public static String setDetail0RadiusAction(WorldGeneratorManager manager, int radiusChunks) {
        var cfg = manager.getConfig();
        cfg.lazyDetail0RadiusChunks = radiusChunks;
        cfg.clamp();
        cfg.save();
        manager.onConfigUpdated();
        String desc = cfg.lazyDetail0RadiusChunks == 0
                ? "ZOOM ONLY (defers distant Detail-0 LODs until zoomed in or approached)"
                : (cfg.lazyDetail0RadiusChunks < 0
                ? "DH DEFAULT (no Detail-0 distance clamping)"
                : cfg.lazyDetail0RadiusChunks + " chunks (+ instant zoom-in refinement)");
        return "[DH Parallelism] Detail-0 LOD radius set to " + desc + ".";
    }

    public static String resetMetricsAction(WorldGeneratorManager manager) {
        manager.getMetrics().reset();
        return "[DH Parallelism] Metrics reset.";
    }

    private static int runBenchmark(CommandSourceStack source, WorldGeneratorManager manager, int detailLevel, int batches) {
        String dimId = source.getLevel().dimension().identifier().toString();
        GpuLodWorldGenerator gen = manager.getGeneratorFor(dimId);
        if (gen == null) {
            source.sendFailure(Component.literal("[DH Parallelism] No active GPU generator for dimension " + dimId));
            return 0;
        }

        source.sendSuccess(() -> Component.literal(
                "[DH Parallelism] Running GPU benchmark for " + dimId + " (detailLevel=" + detailLevel + ")..."), false);

        String result = formatBenchmarkResult(gen.runGpuBenchmark(batches, detailLevel));
        source.sendSuccess(() -> Component.literal(result), false);
        return 1;
    }

    public static String formatBenchmarkResult(GpuLodWorldGenerator.BenchmarkResult res) {
        return String.format(
                Locale.ROOT,
                "[DH Parallelism] Benchmark (%s, detail=%d): %,d chunks across %,d sections in %.1f ms (GPU %.1f ms) -> %,.0f chunks/s!",
                res.dimensionId(),
                res.detailLevel(),
                res.totalChunks(),
                res.totalSections(),
                res.wallMs(),
                res.gpuMs(),
                res.chunksPerSecond()
        );
    }
}
