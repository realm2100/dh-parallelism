package com.dhparallelism.client;

import com.dhparallelism.DhParallelismMod;
import com.dhparallelism.command.DhParallelismCommand;
import com.dhparallelism.generator.GpuLodWorldGenerator;
import com.dhparallelism.generator.WorldGeneratorManager;
import com.mojang.brigadier.builder.LiteralArgumentBuilder;
import net.fabricmc.api.ClientModInitializer;
import net.fabricmc.fabric.api.client.command.v2.ClientCommandRegistrationCallback;
import net.fabricmc.fabric.api.client.command.v2.ClientCommands;
import net.fabricmc.fabric.api.client.command.v2.FabricClientCommandSource;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientTickEvents;
import net.fabricmc.fabric.api.client.networking.v1.ClientPlayConnectionEvents;
import net.fabricmc.fabric.api.client.rendering.v1.hud.HudElementRegistry;
import net.fabricmc.fabric.api.client.rendering.v1.hud.VanillaHudElements;
import net.minecraft.client.Minecraft;
import net.minecraft.commands.arguments.IntegerArgument;
import net.minecraft.commands.arguments.StringArgument;
import net.minecraft.network.chat.Component;
import net.minecraft.resources.Identifier;

/**
 * Client-only entrypoint registering the auto-fading HUD card, /dhparallelism &amp; /dhp commands,
 * multiplayer seed verification, lookahead pre-generation, and high render distance warnings.
 */
public final class DhParallelismClientMod implements ClientModInitializer {
    private static ClientMultiplayerLodManager multiplayerManager;

    @Override
    public void onInitializeClient() {
        multiplayerManager = new ClientMultiplayerLodManager();

        ClientTickEvents.END_CLIENT_TICK.register(client -> {
            if (multiplayerManager != null) {
                multiplayerManager.onClientTick(client);
            }
        });

        ClientPlayConnectionEvents.DISCONNECT.register((handler, client) -> {
            DhParallelismLoadingHud.reset();
            if (multiplayerManager != null) {
                multiplayerManager.onDisconnect();
            }
        });

        HudElementRegistry.attachElementAfter(
                VanillaHudElements.OVERLAY_MESSAGE,
                Identifier.fromNamespaceAndPath(DhParallelismMod.MOD_ID, "loading_hud"),
                DhParallelismLoadingHud::render
        );

        ClientCommandRegistrationCallback.EVENT.register((dispatcher, registryAccess) -> {
            dispatcher.register(buildClientCommandRoot("dhparallelism"));
            dispatcher.register(buildClientCommandRoot("dhp"));
        });

        DhParallelismMod.LOGGER.info("DH Parallelism client hooks initialized (HUD card, /dhp config, multiplayer seed gen, lookahead buffer).");
    }

    private static LiteralArgumentBuilder<FabricClientCommandSource> buildClientCommandRoot(String rootName) {
        return ClientCommands.literal(rootName)
                .executes(ctx -> withManager(ctx.getSource(), m -> DhParallelismCommand.formatStatus(m)))
                .then(ClientCommands.literal("status")
                        .executes(ctx -> withManager(ctx.getSource(), m -> DhParallelismCommand.formatStatus(m))))
                .then(ClientCommands.literal("stats")
                        .executes(ctx -> withManager(ctx.getSource(), m -> DhParallelismCommand.formatStats(m))))
                .then(ClientCommands.literal("toggle")
                        .executes(ctx -> withManager(ctx.getSource(), m -> DhParallelismCommand.toggleEnabledAction(m))))
                .then(ClientCommands.literal("mode")
                        .then(ClientCommands.literal("fast")
                                .executes(ctx -> withManager(ctx.getSource(), m -> DhParallelismCommand.setModeAction(m, false))))
                        .then(ClientCommands.literal("parity")
                                .executes(ctx -> withManager(ctx.getSource(), m -> DhParallelismCommand.setModeAction(m, true)))))
                .then(ClientCommands.literal("throttle")
                        .then(ClientCommands.literal("smooth")
                                .executes(ctx -> withManager(ctx.getSource(), m -> DhParallelismCommand.setThrottleAction(m, "SMOOTH"))))
                        .then(ClientCommands.literal("balanced")
                                .executes(ctx -> withManager(ctx.getSource(), m -> DhParallelismCommand.setThrottleAction(m, "BALANCED"))))
                        .then(ClientCommands.literal("fast")
                                .executes(ctx -> withManager(ctx.getSource(), m -> DhParallelismCommand.setThrottleAction(m, "FAST"))))
                        .then(ClientCommands.literal("unlimited")
                                .executes(ctx -> withManager(ctx.getSource(), m -> DhParallelismCommand.setThrottleAction(m, "UNLIMITED")))))
                .then(ClientCommands.literal("detail0")
                        .then(ClientCommands.literal("zoom")
                                .executes(ctx -> withManager(ctx.getSource(), m -> DhParallelismCommand.setDetail0RadiusAction(m, 0))))
                        .then(ClientCommands.literal("default")
                                .executes(ctx -> withManager(ctx.getSource(), m -> DhParallelismCommand.setDetail0RadiusAction(m, -1))))
                        .then(ClientCommands.argument("radiusChunks", IntegerArgument.integer(4, 128))
                                .executes(ctx -> withManager(ctx.getSource(), m -> DhParallelismCommand.setDetail0RadiusAction(
                                        m, IntegerArgument.getInteger(ctx, "radiusChunks"))))))
                .then(ClientCommands.literal("reset")
                        .executes(ctx -> withManager(ctx.getSource(), m -> DhParallelismCommand.resetMetricsAction(m))))
                .then(ClientCommands.literal("benchmark")
                        .executes(ctx -> runClientBenchmark(ctx.getSource(), 0, 8))
                        .then(ClientCommands.argument("detailLevel", IntegerArgument.integer(0, 4))
                                .executes(ctx -> runClientBenchmark(
                                        ctx.getSource(),
                                        IntegerArgument.getInteger(ctx, "detailLevel"),
                                        8
                                ))))
                .then(ClientCommands.literal("config")
                        .executes(ctx -> {
                            Minecraft mc = ctx.getSource().getClient();
                            mc.execute(() -> mc.setScreenAndShow(new DhParallelismConfigScreen(null)));
                            return 1;
                        }))
                .then(ClientCommands.literal("clearlods")
                        .executes(ctx -> {
                            multiplayerManager.handleClearLodsCommand(ctx.getSource().getClient(), false);
                            return 1;
                        })
                        .then(ClientCommands.literal("all")
                                .executes(ctx -> {
                                    multiplayerManager.handleClearLodsCommand(ctx.getSource().getClient(), true);
                                    return 1;
                                })))
                .then(ClientCommands.literal("seed")
                        .then(ClientCommands.argument("value", StringArgument.string())
                                .suggests((ctx, builder) -> {
                                    builder.suggest("clear");
                                    builder.suggest("status");
                                    return builder.buildFuture();
                                })
                                .executes(ctx -> {
                                    String raw = StringArgument.getString(ctx, "value");
                                    Minecraft mc = ctx.getSource().getClient();
                                    if ("clear".equalsIgnoreCase(raw)) {
                                        multiplayerManager.handleSeedClearCommand(mc);
                                    } else if ("status".equalsIgnoreCase(raw)) {
                                        multiplayerManager.handleSeedStatusCommand(mc);
                                    } else {
                                        multiplayerManager.handleSeedCommand(mc, raw, false);
                                    }
                                    return 1;
                                })
                                .then(ClientCommands.literal("force")
                                        .executes(ctx -> {
                                            String raw = StringArgument.getString(ctx, "value");
                                            multiplayerManager.handleSeedCommand(ctx.getSource().getClient(), raw, true);
                                            return 1;
                                        }))));
    }

    @FunctionalInterface
    private interface ManagerAction {
        String run(WorldGeneratorManager manager);
    }

    private static int withManager(FabricClientCommandSource source, ManagerAction action) {
        WorldGeneratorManager manager = DhParallelismMod.getManager();
        if (manager == null) {
            source.sendError(Component.literal("[DH Parallelism] Generator manager is not initialized."));
            return 0;
        }
        source.sendFeedback(Component.literal(action.run(manager)));
        return 1;
    }

    private static int runClientBenchmark(FabricClientCommandSource source, int detailLevel, int batches) {
        WorldGeneratorManager manager = DhParallelismMod.getManager();
        if (manager == null) {
            source.sendError(Component.literal("[DH Parallelism] Generator manager is not initialized."));
            return 0;
        }
        Minecraft mc = source.getClient();
        String dimId = (mc != null && mc.level != null)
                ? mc.level.dimension().identifier().toString()
                : "minecraft:overworld";
        GpuLodWorldGenerator gen = manager.getGeneratorFor(dimId);
        if (gen == null) {
            source.sendError(Component.literal("[DH Parallelism] No active GPU generator for dimension " + dimId));
            return 0;
        }
        source.sendFeedback(Component.literal(
                "[DH Parallelism] Running GPU benchmark for " + dimId + " (detailLevel=" + detailLevel + ")..."));
        String result = DhParallelismCommand.formatBenchmarkResult(gen.runGpuBenchmark(batches, detailLevel));
        source.sendFeedback(Component.literal(result));
        return 1;
    }

    public static ClientMultiplayerLodManager getMultiplayerManager() {
        return multiplayerManager;
    }
}
