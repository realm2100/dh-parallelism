package com.dhparallelism;

import com.dhparallelism.command.DhParallelismCommand;
import com.dhparallelism.config.DhParallelismConfig;
import com.dhparallelism.generator.WorldGeneratorManager;
import net.fabricmc.api.ModInitializer;
import net.fabricmc.fabric.api.command.v2.CommandRegistrationCallback;
import net.fabricmc.fabric.api.event.lifecycle.v1.ServerLifecycleEvents;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

public final class DhParallelismMod implements ModInitializer {
    public static final String MOD_ID = "dh-parallelism";
    public static final Logger LOGGER = LoggerFactory.getLogger(MOD_ID);

    private static WorldGeneratorManager manager;

    @Override
    public void onInitialize() {
        DhParallelismConfig config = DhParallelismConfig.load();
        manager = new WorldGeneratorManager(config);
        manager.registerDhEvents();

        CommandRegistrationCallback.EVENT.register((dispatcher, registryAccess, environment) ->
                DhParallelismCommand.register(dispatcher, manager));

        ServerLifecycleEvents.SERVER_STOPPING.register(server -> {
            if (manager != null) {
                manager.shutdownWorldGenerators();
            }
        });

        Runtime.getRuntime().addShutdownHook(new Thread(() -> {
            if (manager != null) {
                manager.destroyVulkanContext();
            }
        }, "DH-Parallelism-VulkanShutdown"));

        LOGGER.info("DH Parallelism initialized (enabled={}, maxDetailLevel={}, verticalStep={}, computeSlots={}).",
                config.enabled, config.maxDetailLevel, config.verticalSampleStep, config.computeSlots);
    }

    public static WorldGeneratorManager getManager() {
        return manager;
    }
}
