package com.dhparallelism.client;

import com.dhparallelism.DhParallelismMod;
import com.dhparallelism.command.DhParallelismCommand;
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
import net.minecraft.commands.arguments.StringArgument;
import net.minecraft.network.chat.Component;
import net.minecraft.resources.Identifier;

import java.util.Locale;

/**
 * Client-only entrypoint registering the auto-fading HUD card, /dhparallelism &amp; /dhp commands,
 * multiplayer seed verification, and disconnect fast-abort hooks.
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
            FrameTimeGovernor.reset();
            WorldGeneratorManager manager = DhParallelismMod.getManager();
            if (manager != null) {
                manager.beginDisconnectFastAbort();
            }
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

        DhParallelismMod.LOGGER.info("DH Parallelism client hooks initialized (HUD card, /dhp config, multiplayer seed gen).");
    }

    private static LiteralArgumentBuilder<FabricClientCommandSource> buildClientCommandRoot(String rootName) {
        return ClientCommands.literal(rootName)
                .executes(ctx -> withManager(ctx.getSource(), DhParallelismCommand::formatStatus))
                .then(ClientCommands.literal("status")
                        .executes(ctx -> withManager(ctx.getSource(), DhParallelismCommand::formatStatus)))
                .then(ClientCommands.literal("toggle")
                        .executes(ctx -> withManager(ctx.getSource(), DhParallelismCommand::toggleEnabledAction)))
                .then(ClientCommands.literal("clearcache")
                        .executes(ctx -> withManager(ctx.getSource(), DhParallelismCommand::clearVirtualCacheAction)))
                .then(ClientCommands.literal("config")
                        .executes(ctx -> {
                            Minecraft mc = ctx.getSource().getClient();
                            mc.execute(() -> mc.setScreenAndShow(new DhParallelismConfigScreen(null)));
                            return 1;
                        }))
                .then(ClientCommands.literal("clearlods")
                        .executes(ctx -> {
                            multiplayerManager.handleClearLodsCommand(ctx.getSource().getClient(), null);
                            return 1;
                        })
                        .then(ClientCommands.argument("dimension", StringArgument.greedyString())
                                .suggests((ctx, builder) -> {
                                    for (String option : multiplayerManager.getClearLodsDimensionSuggestions()) {
                                        if (option.toLowerCase(Locale.ROOT)
                                                .startsWith(builder.getRemainingLowerCase())) {
                                            builder.suggest(option);
                                        }
                                    }
                                    return builder.buildFuture();
                                })
                                .executes(ctx -> {
                                    String dimArg = StringArgument.getString(ctx, "dimension");
                                    multiplayerManager.handleClearLodsCommand(ctx.getSource().getClient(), dimArg);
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
        Component run(WorldGeneratorManager manager);
    }

    private static int withManager(FabricClientCommandSource source, ManagerAction action) {
        WorldGeneratorManager manager = DhParallelismMod.getManager();
        if (manager == null) {
            source.sendError(Component.translatable("dhparallelism.cmd.not_initialized"));
            return 0;
        }
        source.sendFeedback(action.run(manager));
        return 1;
    }

    public static ClientMultiplayerLodManager getMultiplayerManager() {
        return multiplayerManager;
    }
}
