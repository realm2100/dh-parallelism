package com.dhparallelism.command;

import com.dhparallelism.generator.GpuFrameGovernor;
import com.dhparallelism.generator.GpuLodWorldGenerator;
import com.dhparallelism.generator.WorldGeneratorManager;
import com.dhparallelism.stats.GenerationMetrics;
import com.mojang.brigadier.CommandDispatcher;
import net.minecraft.commands.CommandSourceStack;
import net.minecraft.commands.Commands;
import net.minecraft.network.chat.Component;

import java.util.Locale;

/**
 * Server-side /dhparallelism command (status, toggle, clearcache) plus shared localized formatters
 * used by the client /dhp command.
 */
public final class DhParallelismCommand {
    private DhParallelismCommand() {}

    public static void register(CommandDispatcher<CommandSourceStack> dispatcher, WorldGeneratorManager manager) {
        dispatcher.register(Commands.literal("dhparallelism")
                .then(Commands.literal("status")
                        .executes(ctx -> {
                            ctx.getSource().sendSuccess(() -> formatStatus(manager), false);
                            return 1;
                        }))
                .then(Commands.literal("toggle")
                        .executes(ctx -> {
                            ctx.getSource().sendSuccess(() -> toggleEnabledAction(manager), false);
                            return 1;
                        }))
                .then(Commands.literal("clearcache")
                        .executes(ctx -> {
                            ctx.getSource().sendSuccess(() -> clearVirtualCacheAction(manager), false);
                            return 1;
                        }))
                .executes(ctx -> {
                    ctx.getSource().sendSuccess(() -> formatStatus(manager), false);
                    return 1;
                })
        );
    }

    public static Component formatStatus(WorldGeneratorManager manager) {
        var cfg = manager.getConfig();
        StringBuilder dims = new StringBuilder();
        if (manager.getActiveGenerators().isEmpty()) {
            dims.append("none");
        } else {
            boolean first = true;
            for (GpuLodWorldGenerator gen : manager.getActiveGenerators()) {
                if (!first) dims.append(", ");
                dims.append(gen.getDimensionId());
                first = false;
            }
        }
        GenerationMetrics m = manager.getMetrics();
        int d0r = cfg.lazyDetail0RadiusChunks;
        String d0Desc = d0r == 0 ? "zoom-only" : (d0r < 0 ? "DH default" : d0r + " ch + zoom");

        return Component.translatable(
                "dhparallelism.cmd.status",
                cfg.enabled,
                manager.getGpuSummary(),
                dims.toString(),
                manager.getVirtualLodService().formatStatusLine(null),
                String.format(Locale.ROOT, "%,d", m.getTotalSections()),
                String.format(Locale.ROOT, "%,.0f", m.getRecentChunksPerSecond()),
                String.format(Locale.ROOT, "%.2f", m.getAvgGpuMs()),
                GpuFrameGovernor.getInstance().formatStatusSummary(cfg),
                cfg.gpuThrottleMode,
                cfg.getThrottleDutyCyclePercent(),
                cfg.virtualLodCacheMemoryMb,
                d0Desc
        );
    }

    public static Component toggleEnabledAction(WorldGeneratorManager manager) {
        boolean next = !manager.getConfig().enabled;
        manager.getConfig().enabled = next;
        manager.getConfig().save();
        manager.onConfigUpdated();
        return Component.translatable(next ? "dhparallelism.cmd.toggle.on" : "dhparallelism.cmd.toggle.off");
    }

    public static Component clearVirtualCacheAction(WorldGeneratorManager manager) {
        manager.getVirtualLodService().clearCacheOnly();
        return Component.translatable("dhparallelism.cmd.virtual.cleared");
    }
}
