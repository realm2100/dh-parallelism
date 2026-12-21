package com.dhparallelism.client;

import com.dhparallelism.DhParallelismMod;
import com.mojang.brigadier.builder.LiteralArgumentBuilder;
import net.fabricmc.api.ClientModInitializer;
import net.fabricmc.fabric.api.client.command.v2.ClientCommandRegistrationCallback;
import net.fabricmc.fabric.api.client.command.v2.ClientCommands;
import net.fabricmc.fabric.api.client.command.v2.FabricClientCommandSource;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientTickEvents;
import net.fabricmc.fabric.api.client.networking.v1.ClientPlayConnectionEvents;
import net.minecraft.commands.arguments.StringArgument;

/**
 * Client-only entrypoint registering multiplayer seed verification commands,
 * lookahead pre-generation, and high render distance warnings.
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
            if (multiplayerManager != null) {
                multiplayerManager.onDisconnect();
            }
        });

        ClientCommandRegistrationCallback.EVENT.register((dispatcher, registryAccess) -> {
            dispatcher.register(buildSeedCommandRoot("dhparallelism"));
            dispatcher.register(buildSeedCommandRoot("dhp"));
        });

        DhParallelismMod.LOGGER.info("DH Parallelism client hooks initialized (multiplayer seed gen + lookahead buffer).");
    }

    private static LiteralArgumentBuilder<FabricClientCommandSource> buildSeedCommandRoot(String rootName) {
        return ClientCommands.literal(rootName)
                .then(ClientCommands.literal("seed")
                        .then(ClientCommands.literal("clear")
                                .executes(ctx -> {
                                    multiplayerManager.handleSeedClearCommand(ctx.getSource().getClient());
                                    return 1;
                                }))
                        .then(ClientCommands.literal("status")
                                .executes(ctx -> {
                                    multiplayerManager.handleSeedStatusCommand(ctx.getSource().getClient());
                                    return 1;
                                }))
                        .then(ClientCommands.argument("seed", StringArgument.string())
                                .executes(ctx -> {
                                    String raw = StringArgument.getString(ctx, "seed");
                                    multiplayerManager.handleSeedCommand(ctx.getSource().getClient(), raw, false);
                                    return 1;
                                })
                                .then(ClientCommands.literal("force")
                                        .executes(ctx -> {
                                            String raw = StringArgument.getString(ctx, "seed");
                                            multiplayerManager.handleSeedCommand(ctx.getSource().getClient(), raw, true);
                                            return 1;
                                        }))));
    }

    public static ClientMultiplayerLodManager getMultiplayerManager() {
        return multiplayerManager;
    }
}
