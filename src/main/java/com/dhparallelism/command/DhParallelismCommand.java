package com.dhparallelism.command;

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
        sb.append("\n  Mode: ").append(manager.getConfig().parityMode ? "parity (GPU surface + GPU/CPU detail-0 chunks)" : "fast (100% GPU all details w/ trees & icebergs)");
        sb.append("\n  Config: maxDetail=").append(manager.getConfig().forceDetail0Everywhere ? "0 (forced)" : manager.getConfig().maxDetailLevel)
                .append(", stepY=").append(manager.getConfig().verticalSampleStep)
                .append(", slots=").append(manager.getConfig().computeSlots);

        source.sendSuccess(() -> Component.literal(sb.toString()), false);
        return 1;
    }

    private static int showStats(CommandSourceStack source, WorldGeneratorManager manager) {
        GenerationMetrics m = manager.getMetrics();
        String msg = String.format(
                Locale.ROOT,
                "[DH Parallelism] Stats: %,d sections (%,d chunks eq.) | Recent: %,.0f chunks/s | Peak: %,.0f chunks/s | Avg GPU: %.2f ms | Avg CPU unpack: %.2f ms",
                m.getTotalSections(),
                m.getTotalChunksEquivalent(),
                m.getRecentChunksPerSecond(),
                m.getPeakChunksPerSecond(),
                m.getAvgGpuMs(),
                m.getAvgCpuUnpackMs()
        );
        source.sendSuccess(() -> Component.literal(msg), false);
        return 1;
    }

    private static int toggleEnabled(CommandSourceStack source, WorldGeneratorManager manager) {
        boolean next = !manager.getConfig().enabled;
        manager.getConfig().enabled = next;
        manager.getConfig().save();
        manager.onConfigUpdated();
        source.sendSuccess(() -> Component.literal("[DH Parallelism] GPU LOD generation " + (next ? "ENABLED" : "DISABLED")), false);
        return 1;
    }

    private static int setMode(CommandSourceStack source, WorldGeneratorManager manager, boolean parityMode) {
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
        source.sendSuccess(() -> Component.literal("[DH Parallelism] Mode set to " + label
                + " (active immediately for newly generated LODs)."), false);
        return 1;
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

        GpuLodWorldGenerator.BenchmarkResult res = gen.runGpuBenchmark(batches, detailLevel);
        String msg = String.format(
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
        source.sendSuccess(() -> Component.literal(msg), false);
        return 1;
    }
}
