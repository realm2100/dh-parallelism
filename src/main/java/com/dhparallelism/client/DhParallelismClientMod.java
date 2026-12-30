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
import net.fabricmc.fabric.api.client.screen.v1.ScreenEvents;
import net.fabricmc.fabric.api.client.screen.v1.Screens;
import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.components.AbstractWidget;
import net.minecraft.client.gui.components.Button;
import net.minecraft.client.gui.components.Tooltip;
import net.minecraft.client.gui.screens.Screen;
import net.minecraft.client.gui.screens.options.OptionsScreen;
import net.minecraft.commands.arguments.StringArgument;
import net.minecraft.network.chat.Component;
import net.minecraft.resources.Identifier;

import java.util.List;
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

        // Expose DH Parallelism's config screen directly in Minecraft's Options screen (next to DH's button)
        // and inside Distant Horizons' own config screen so Mod Menu is completely optional.
        ScreenEvents.AFTER_INIT.register(DhParallelismClientMod::attachConfigButtonToScreen);

        // Non-blocking one-time GitHub release check (notifies in chat after joining a world)
        UpdateChecker.checkAsyncIfEnabled();

        DhParallelismMod.LOGGER.info("DH Parallelism client hooks initialized (HUD card, Options/DH UI button, /dhp config, multiplayer seed gen).");
    }

    private static void attachConfigButtonToScreen(Minecraft client, Screen screen, int scaledWidth, int scaledHeight) {
        if (screen == null) {
            return;
        }
        try {
            if (screen instanceof OptionsScreen) {
                List<AbstractWidget> widgets = Screens.getWidgets(screen);
                AbstractWidget dhButton = null;
                for (AbstractWidget w : widgets) {
                    if (w != null
                            && w.getWidth() == 20
                            && w.getHeight() == 20
                            && w.getClass().getName().equals("com.seibel.distanthorizons.common.wrappers.gui.TexturedButtonWidget")) {
                        dhButton = w;
                        break;
                    }
                }
                Button configBtn;
                if (dhButton != null) {
                    int bx = dhButton.getX() + dhButton.getWidth() + 4;
                    if (bx + 20 > scaledWidth - 4) {
                        bx = dhButton.getX() - 24;
                    }
                    if (bx < 4) {
                        bx = scaledWidth - 26;
                    }
                    int by = dhButton.getY();
                    configBtn = Button.builder(
                                    Component.translatable("dhparallelism.config.open_button.short"),
                                    btn -> client.setScreenAndShow(new DhParallelismConfigScreen(screen)))
                            .pos(bx, by)
                            .size(20, 20)
                            .tooltip(Tooltip.create(Component.translatable("dhparallelism.config.open_button.tooltip")))
                            .build();
                } else {
                    configBtn = Button.builder(
                                    Component.translatable("dhparallelism.config.open_button"),
                                    btn -> client.setScreenAndShow(new DhParallelismConfigScreen(screen)))
                            .pos(Math.max(4, scaledWidth - 102), 6)
                            .size(96, 20)
                            .tooltip(Tooltip.create(Component.translatable("dhparallelism.config.open_button.tooltip")))
                            .build();
                }
                widgets.add(configBtn);
            } else if ("com.seibel.distanthorizons.common.wrappers.gui.classicConfig.DhConfigScreen"
                    .equals(screen.getClass().getName())) {
                List<AbstractWidget> widgets = Screens.getWidgets(screen);
                Button configBtn = Button.builder(
                                Component.translatable("dhparallelism.config.open_button"),
                                btn -> client.setScreenAndShow(new DhParallelismConfigScreen(screen)))
                        .pos(Math.max(4, scaledWidth - 102), 6)
                        .size(96, 20)
                        .tooltip(Tooltip.create(Component.translatable("dhparallelism.config.open_button.tooltip")))
                        .build();
                widgets.add(configBtn);
            }
        } catch (Throwable t) {
            DhParallelismMod.LOGGER.debug("Skipping Options/DH config button attachment on {}: {}",
                    screen.getClass().getSimpleName(), t.getMessage());
        }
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
