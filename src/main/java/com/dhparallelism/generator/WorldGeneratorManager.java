package com.dhparallelism.generator;

import com.dhparallelism.DhParallelismMod;
import com.dhparallelism.compiler.WorldShaderAssembler;
import com.dhparallelism.config.DhParallelismConfig;
import com.dhparallelism.stats.GenerationMetrics;
import com.dhparallelism.vulkan.VulkanComputeContext;
import com.seibel.distanthorizons.api.DhApi;
import com.seibel.distanthorizons.api.enums.worldGeneration.EDhApiLevelType;
import com.seibel.distanthorizons.api.interfaces.world.IDhApiLevelWrapper;
import com.seibel.distanthorizons.api.methods.events.abstractEvents.DhApiLevelLoadEvent;
import com.seibel.distanthorizons.api.methods.events.abstractEvents.DhApiLevelUnloadEvent;
import com.seibel.distanthorizons.api.methods.events.sharedParameterObjects.DhApiEventParam;
import com.seibel.distanthorizons.api.objects.DhApiResult;
import com.seibel.distanthorizons.core.api.internal.SharedApi;
import com.seibel.distanthorizons.core.file.fullDatafile.V2.FullDataSourceProviderV2;
import com.seibel.distanthorizons.core.level.ClientLevelModule;
import com.seibel.distanthorizons.core.level.DhClientLevel;
import com.seibel.distanthorizons.core.level.DhClientServerLevel;
import com.seibel.distanthorizons.core.level.IDhClientLevel;
import com.seibel.distanthorizons.core.level.IDhLevel;
import com.seibel.distanthorizons.core.render.QuadTree.LodQuadTree;
import com.seibel.distanthorizons.core.world.AbstractDhWorld;
import com.seibel.distanthorizons.coreapi.DependencyInjection.WorldGeneratorInjector;
import net.fabricmc.loader.api.FabricLoader;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.level.chunk.ChunkGenerator;
import net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator;
import net.minecraft.world.level.levelgen.NoiseGeneratorSettings;
import net.minecraft.world.level.levelgen.RandomState;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Collection;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Manages the shared VulkanComputeContext and registers/unregisters per-dimension GpuLodWorldGenerator
 * overrides with Distant Horizons whenever a Minecraft ServerLevel loads or unloads.
 */
public final class WorldGeneratorManager {
    private final DhParallelismConfig config;
    private final GenerationMetrics metrics = new GenerationMetrics();
    private final VirtualLodService virtualLodService;
    private final Map<String, GpuLodWorldGenerator> activeGenerators = new ConcurrentHashMap<>();
    private final Map<String, GpuLodWorldGenerator> clientVirtualGenerators = new ConcurrentHashMap<>();
    private final Map<String, String> fallbackReasons = new ConcurrentHashMap<>();
    private volatile int lastVisualConfigHash;

    private volatile VulkanComputeContext vulkanContext;
    private volatile String vulkanInitError;

    private static volatile String activeCompileDimension = null;
    private static volatile long activeCompileStartNanos = 0L;
    private static final Set<String> COMPILING_DIMENSION_IDS = ConcurrentHashMap.newKeySet();

    public static void beginCompileStatus(String dimId) {
        if (dimId != null && !dimId.isBlank()) {
            COMPILING_DIMENSION_IDS.add(dimId);
        }
        activeCompileStartNanos = System.nanoTime();
        activeCompileDimension = formatDimensionName(dimId);
    }

    public static void endCompileStatus() {
        COMPILING_DIMENSION_IDS.clear();
        activeCompileDimension = null;
        activeCompileStartNanos = 0L;
    }

    public static void endCompileStatus(String dimId) {
        if (dimId != null) {
            COMPILING_DIMENSION_IDS.remove(dimId);
        }
        if (COMPILING_DIMENSION_IDS.isEmpty()) {
            activeCompileDimension = null;
            activeCompileStartNanos = 0L;
        }
    }

    /**
     * Returns {@code true} while DH Parallelism is actively compiling a Vulkan compute shader
     * for {@code dimId}. Used by {@code LodQuadTreeMixin} to defer wasteful throwaway DH render
     * section meshing during the brief compile window.
     */
    public static boolean isDimensionCompiling(String dimId) {
        return dimId != null && COMPILING_DIMENSION_IDS.contains(dimId);
    }

    public static String getActiveCompileDimension() {
        return activeCompileDimension;
    }

    public static double getActiveCompileElapsedSeconds() {
        long start = activeCompileStartNanos;
        return (activeCompileDimension == null || start == 0L) ? 0.0
                : Math.max(0.0, (System.nanoTime() - start) / 1_000_000_000.0);
    }

    private static String formatDimensionName(String dimId) {
        return switch (dimId) {
            case "minecraft:overworld" -> "Overworld";
            case "minecraft:the_nether" -> "Nether";
            case "minecraft:the_end" -> "The End";
            default -> dimId;
        };
    }

    public WorldGeneratorManager(DhParallelismConfig config) {
        this.config = config;
        this.virtualLodService = new VirtualLodService(this, config);
        this.lastVisualConfigHash = computeVisualConfigHash(config);
    }

    private static int computeVisualConfigHash(DhParallelismConfig c) {
        int h = 17;
        h = 31 * h + (c.enabled ? 1 : 0);
        h = 31 * h + (c.enableProceduralTrees ? 1 : 0);
        h = 31 * h + (c.enableProceduralIceFeatures ? 1 : 0);
        h = 31 * h + (c.enableSnowAndIce ? 1 : 0);
        h = 31 * h + (c.enableSurfaceFoliage ? 1 : 0);
        h = 31 * h + (c.enableSurfaceLakes ? 1 : 0);
        h = 31 * h + (c.enableSurfaceRavines ? 1 : 0);
        h = 31 * h + (c.enableOverworldStructures ? 1 : 0);
        h = 31 * h + (c.enableVillageStructures ? 1 : 0);
        h = 31 * h + (c.enableNetherStructures ? 1 : 0);
        h = 31 * h + (c.enableEndStructures ? 1 : 0);
        return h;
    }

    public void registerDhEvents() {
        DhApi.events.bind(DhApiLevelLoadEvent.class, new DhApiLevelLoadEvent() {
            @Override
            public void onLevelLoad(DhApiEventParam<EventParam> event) {
                ensureGeneratorBound(event.value.levelWrapper);
            }
        });

        DhApi.events.bind(DhApiLevelUnloadEvent.class, new DhApiLevelUnloadEvent() {
            @Override
            public void onLevelUnload(DhApiEventParam<EventParam> event) {
                handleLevelUnload(event.value.levelWrapper);
            }
        });

        DhParallelismMod.LOGGER.info("Registered Distant Horizons level load/unload hooks for GPU LOD generation.");
    }

    public synchronized VulkanComputeContext getOrInitVulkan() {
        if (vulkanContext != null && !vulkanContext.isClosed()) {
            return vulkanContext;
        }
        if (vulkanInitError != null) {
            return null;
        }
        try {
            vulkanContext = VulkanComputeContext.create(config.preferredGpuIndex);
            return vulkanContext;
        } catch (Throwable t) {
            vulkanInitError = t.getMessage();
            DhParallelismMod.LOGGER.error("Failed to initialize Vulkan compute context; falling back to vanilla DH CPU worldgen", t);
            return null;
        }
    }

    /**
     * Synchronously ensures our GPU LOD generator is compiled and bound in DH's WorldGeneratorInjector
     * for {@code levelWrapper}. Called from both ServerLevelModule$LodRequestState.createRetrievalQueue
     * (guaranteed before DH constructs WorldGenerationQueue) and DhApiLevelLoadEvent.
     */
    public synchronized void ensureGeneratorBound(IDhApiLevelWrapper levelWrapper) {
        if (levelWrapper == null || levelWrapper.getLevelType() != EDhApiLevelType.SERVER_LEVEL) {
            return;
        }

        Object rawLevel = levelWrapper.getWrappedMcObject();
        if (!(rawLevel instanceof ServerLevel serverLevel)) {
            return;
        }

        String dimId = serverLevel.dimension().identifier().toString();
        if (!config.enabled) {
            fallbackReasons.put(dimId, "disabled in config");
            return;
        }

        if (WorldGeneratorInjector.INSTANCE.get(levelWrapper) instanceof GpuLodWorldGenerator) {
            return;
        }

        // If already compiled and active for this dimension, bind it and return immediately
        GpuLodWorldGenerator existing = activeGenerators.get(dimId);
        if (existing != null && existing.isGpuActive()) {
            DhApi.worldGenOverrides.registerWorldGeneratorOverride(levelWrapper, existing);
            return;
        }

        ChunkGenerator chunkGenerator = serverLevel.getChunkSource().getGenerator();
        if (!(chunkGenerator instanceof NoiseBasedChunkGenerator noiseGen)) {
            String reason = "non-noise generator: " + chunkGenerator.getClass().getSimpleName();
            fallbackReasons.put(dimId, reason);
            DhParallelismMod.LOGGER.info("Skipping GPU LOD generator for {} ({})", dimId, reason);
            return;
        }

        VulkanComputeContext vk = getOrInitVulkan();
        if (vk == null) {
            fallbackReasons.put(dimId, "Vulkan unavailable");
            return;
        }

        long compileStart = System.nanoTime();
        beginCompileStatus(dimId);
        boolean activated = false;
        try {
            NoiseGeneratorSettings settings = noiseGen.generatorSettings().value();
            RandomState randomState = serverLevel.getChunkSource().randomState();

            WorldShaderAssembler.CompiledDimensionShader compiled = WorldShaderAssembler.assemble(
                    settings,
                    randomState,
                    noiseGen.getBiomeSource(),
                    levelWrapper.hasSkyLight(),
                    levelWrapper.hasCeiling(),
                    config,
                    serverLevel.registryAccess(),
                    serverLevel.getStructureTemplateManager()
            );

            if (Boolean.getBoolean("dhp.dumpShaders")) {
                dumpShader(dimId, compiled.glslSource());
            }

            GpuLodWorldGenerator generator = new GpuLodWorldGenerator(
                    dimId, levelWrapper, compiled, vk, config, metrics);

            DhApiResult<Void> result = DhApi.worldGenOverrides.registerWorldGeneratorOverride(levelWrapper, generator);
            if (!result.success) {
                generator.close();
                fallbackReasons.put(dimId, "DH rejected override");
                DhParallelismMod.LOGGER.warn("Distant Horizons rejected GPU worldgen override for {}: {}",
                        dimId, result.message);
                return;
            }

            fallbackReasons.remove(dimId);
            GpuLodWorldGenerator previous = activeGenerators.put(dimId, generator);
            if (previous != null) {
                previous.close();
            }
            activated = true;

            double compileMs = (System.nanoTime() - compileStart) / 1_000_000.0;
            DhParallelismMod.LOGGER.info(
                    "Activated Vulkan GPU LOD generator for {} on {} in {} ms ({} noise octaves, {} biomes, {} blocks, detail 0..{})",
                    dimId,
                    vk.getDeviceName(),
                    String.format("%.1f", compileMs),
                    compiled.noiseTable().getOctaveCount(),
                    compiled.biomes().biomePalette().size(),
                    compiled.materials().blockPalette().size(),
                    DhParallelismConfig.MAX_SUPPORTED_DETAIL_LEVEL
            );
        } catch (Throwable t) {
            fallbackReasons.put(dimId, "shader compile error");
            DhParallelismMod.LOGGER.error(
                    "Failed to compile GPU LOD compute shader for {}; DH will use its default CPU generator",
                    dimId, t);
        } finally {
            endCompileStatus(dimId);
        }

        // Refresh any non-COMPLETE_LIGHT sections that may have loaded in the brief window before
        // shader compilation began, without disturbing already-rendered visited chunks.
        if (activated) {
            reloadLoadedClientLevelsForDimension(dimId);
        }
    }

    /**
     * Called when config values are modified live via Mod Menu or /dhparallelism commands.
     */
    public synchronized void onConfigUpdated() {
        virtualLodService.updateMemoryBudgetMb(config.virtualLodCacheMemoryMb);

        int newVisualHash = computeVisualConfigHash(config);
        boolean visualChanged = (newVisualHash != lastVisualConfigHash);
        lastVisualConfigHash = newVisualHash;

        if (visualChanged) {
            virtualLodService.clearCacheOnly();
            if (config.enabled) {
                scheduleRebindLoadedServerLevelsIfNeeded();
            }
            refreshLoadedDhLevelsForConfigChange(config.enabled);
        }
    }

    /**
     * Handles live config transitions where {@code config.enabled} was toggled {@code false -> true}
     * after worlds loaded, or where structure toggles were enabled after initially compiling without
     * landmark structures. Compiles/binds asynchronously so the Mod Menu UI thread never stalls.
     */
    private void scheduleRebindLoadedServerLevelsIfNeeded() {
        java.util.List<IDhApiLevelWrapper> toBind = new java.util.ArrayList<>();
        java.util.Set<String> dimsNeedingRecompile = new java.util.HashSet<>();
        boolean wantsLandmarks = config.getLandmarkFamilyMask() != 0;
        try {
            AbstractDhWorld dhWorld = SharedApi.getAbstractDhWorld();
            if (dhWorld == null) {
                return;
            }
            for (IDhLevel lvl : dhWorld.getAllLoadedLevels()) {
                if (lvl == null) {
                    continue;
                }
                IDhApiLevelWrapper wrapper = lvl.getLevelWrapper();
                if (wrapper == null || wrapper.getLevelType() != EDhApiLevelType.SERVER_LEVEL) {
                    continue;
                }
                if (!(wrapper.getWrappedMcObject() instanceof ServerLevel serverLevel)) {
                    continue;
                }
                String dimId = serverLevel.dimension().identifier().toString();
                GpuLodWorldGenerator existing = activeGenerators.get(dimId);
                if (existing == null || !existing.isGpuActive()) {
                    toBind.add(wrapper);
                } else if (wantsLandmarks && !existing.hasLandmarksCompiled()) {
                    toBind.add(wrapper);
                    dimsNeedingRecompile.add(dimId);
                }
            }
        } catch (Throwable ignored) {
            return;
        }

        if (toBind.isEmpty()) {
            return;
        }

        Thread rebindThread = new Thread(() -> {
            for (IDhApiLevelWrapper wrapper : toBind) {
                if (!config.enabled) {
                    return;
                }
                synchronized (WorldGeneratorManager.this) {
                    if (wrapper.getWrappedMcObject() instanceof ServerLevel sl) {
                        String dimId = sl.dimension().identifier().toString();
                        if (dimsNeedingRecompile.contains(dimId)) {
                            GpuLodWorldGenerator old = activeGenerators.remove(dimId);
                            if (old != null) {
                                old.beginFastShutdown();
                                try {
                                    old.close();
                                } catch (Throwable ignored) {
                                }
                            }
                            try {
                                WorldGeneratorInjector.INSTANCE.unbind(wrapper);
                            } catch (Throwable ignored) {
                            }
                        }
                    }
                    ensureGeneratorBound(wrapper);
                }
            }
            virtualLodService.clearCacheOnly();
            refreshLoadedDhLevelsForConfigChange(true);
        }, "DH-Parallelism-ConfigRebind");
        rebindThread.setDaemon(true);
        rebindThread.start();
    }

    private void refreshLoadedDhLevelsForConfigChange(boolean cancelPendingRetrievals) {
        try {
            AbstractDhWorld dhWorld = SharedApi.getAbstractDhWorld();
            if (dhWorld == null) {
                return;
            }
            for (IDhLevel lvl : dhWorld.getAllLoadedLevels()) {
                if (lvl == null) {
                    continue;
                }
                if (cancelPendingRetrievals) {
                    FullDataSourceProviderV2 provider = lvl.getFullDataProvider();
                    if (provider != null) {
                        try {
                            // Safely drains waiting retrieval tasks without nulling DH's worldGenQueueRef
                            provider.removeRetrievalRequestIf(pos -> true);
                        } catch (Throwable ignored) {
                        }
                    }
                }
                if (lvl instanceof IDhClientLevel cl) {
                    reloadNonCompleteLightSections(cl, virtualLodService);
                }
            }
        } catch (Throwable ignored) {
        }
    }

    private void reloadLoadedClientLevelsForDimension(String dimId) {
        if (dimId == null) {
            return;
        }
        try {
            AbstractDhWorld dhWorld = SharedApi.getAbstractDhWorld();
            if (dhWorld == null) {
                return;
            }
            for (IDhLevel lvl : dhWorld.getAllLoadedLevels()) {
                if (lvl instanceof IDhClientLevel cl) {
                    String lvlDim = VirtualLodService.resolveDimensionId(cl.getLevelWrapper());
                    if (dimId.equals(lvlDim)) {
                        reloadNonCompleteLightSections(cl, virtualLodService);
                    }
                }
            }
        } catch (Throwable ignored) {
        }
    }

    /**
     * Selectively reloads only non-{@code COMPLETE_LIGHT} render sections in {@code clientLevel}'s
     * QuadTree (preserving visited real-chunk VBOs untouched and avoiding visual black-flash clears).
     * Falls back to {@code clientLevel.clearRenderCache(false)} if the QuadTree is unavailable.
     */
    public static void reloadNonCompleteLightSections(IDhClientLevel clientLevel, VirtualLodService virtualLodService) {
        if (clientLevel == null) {
            return;
        }
        try {
            ClientLevelModule clientside = null;
            if (clientLevel instanceof DhClientLevel dcl) {
                clientside = dcl.clientside;
            } else if (clientLevel instanceof DhClientServerLevel dcsl) {
                clientside = dcsl.clientside;
            }
            if (clientside != null) {
                ClientLevelModule.ClientRenderState renderState = clientside.ClientRenderStateRef.get();
                LodQuadTree quadtree = (renderState != null) ? renderState.quadtree : null;
                if (quadtree instanceof LodQuadTreeSelectiveReload selective) {
                    selective.dhParallelism$reloadNonCompleteLightSections(virtualLodService);
                    return;
                }
            }
        } catch (Throwable ignored) {
        }
        try {
            clientLevel.clearRenderCache(false);
        } catch (Throwable ignored) {
        }
    }

    private synchronized void handleLevelUnload(IDhApiLevelWrapper levelWrapper) {
        if (levelWrapper == null) {
            return;
        }
        Object rawLevel = levelWrapper.getWrappedMcObject();
        if (rawLevel instanceof ServerLevel serverLevel) {
            String dimId = serverLevel.dimension().identifier().toString();
            fallbackReasons.remove(dimId);
            virtualLodService.clearDimension(dimId);
            GpuLodWorldGenerator gen = activeGenerators.remove(dimId);
            if (gen != null) {
                gen.close();
            }
            if (vulkanContext != null && !vulkanContext.isClosed()) {
                vulkanContext.savePipelineCache();
            }
        } else {
            String dimId = VirtualLodService.resolveDimensionId(levelWrapper);
            if (dimId != null) {
                virtualLodService.clearDimension(dimId);
            }
        }
    }

    private static void dumpShader(String dimId, String glsl) {
        try {
            Path dir = FabricLoader.getInstance().getConfigDir().resolve("dh-parallelism-shaders");
            Files.createDirectories(dir);
            String fileName = dimId.replace(':', '_').replace('/', '_') + ".comp";
            Files.writeString(dir.resolve(fileName), glsl);
        } catch (Throwable ignored) {
        }
    }

    /**
     * Non-blocking fast abort called when the client starts disconnecting (Save &amp; Quit):
     * immediately completes all pending virtual LOD &amp; GPU batch futures and wakes pacing sleeps
     * so Distant Horizons' client/server shutdown never stalls waiting on background LOD tasks.
     */
    public void beginDisconnectFastAbort() {
        endCompileStatus();
        virtualLodService.clearAll();
        for (GpuLodWorldGenerator gen : activeGenerators.values()) {
            gen.beginFastShutdown();
        }
        for (GpuLodWorldGenerator gen : clientVirtualGenerators.values()) {
            gen.beginFastShutdown();
        }
    }

    /**
     * Closes all per-world GPU pipelines cleanly when leaving a world while keeping the shared
     * VulkanComputeContext alive for the lifetime of the JVM (prevents vkDestroyDevice/Instance
     * driver races during world quit and makes subsequent world loads instant).
     */
    public synchronized void shutdownWorldGenerators() {
        endCompileStatus();
        virtualLodService.clearAll();
        java.util.List<GpuLodWorldGenerator> allGenerators = new java.util.ArrayList<>(
                activeGenerators.size() + clientVirtualGenerators.size());
        allGenerators.addAll(activeGenerators.values());
        allGenerators.addAll(clientVirtualGenerators.values());
        activeGenerators.clear();
        clientVirtualGenerators.clear();

        // Phase 1: signal ALL generators (server + client multiplayer) to abort & wake sleepers in parallel
        for (GpuLodWorldGenerator gen : allGenerators) {
            gen.beginFastShutdown();
        }
        // Phase 2: await worker termination & destroy Vulkan pipelines BEFORE context teardown
        for (GpuLodWorldGenerator gen : allGenerators) {
            try {
                gen.close();
            } catch (Throwable ignored) {
            }
        }
        fallbackReasons.clear();

        if (vulkanContext != null && !vulkanContext.isClosed()) {
            vulkanContext.savePipelineCache();
        }
    }

    /**
     * Full teardown called only when the JVM / game process is shutting down.
     */
    public synchronized void destroyVulkanContext() {
        shutdownWorldGenerators();
        if (vulkanContext != null) {
            try {
                vulkanContext.close();
            } catch (Throwable ignored) {
            }
            vulkanContext = null;
        }
    }

    public synchronized void shutdownAll() {
        shutdownWorldGenerators();
    }

    public DhParallelismConfig getConfig() {
        return config;
    }

    public GenerationMetrics getMetrics() {
        return metrics;
    }

    public VirtualLodService getVirtualLodService() {
        return virtualLodService;
    }

    public void registerClientVirtualGenerator(String dimId, GpuLodWorldGenerator generator) {
        if (dimId != null && generator != null) {
            clientVirtualGenerators.put(dimId, generator);
        }
    }

    public void unregisterClientVirtualGenerator(String dimId, GpuLodWorldGenerator generator) {
        if (dimId != null && generator != null) {
            clientVirtualGenerators.remove(dimId, generator);
        }
    }

    public GpuLodWorldGenerator getVirtualGeneratorFor(String dimId) {
        if (dimId == null) {
            return null;
        }
        GpuLodWorldGenerator serverGen = activeGenerators.get(dimId);
        if (serverGen != null && serverGen.isGpuActive()) {
            return serverGen;
        }
        GpuLodWorldGenerator clientGen = clientVirtualGenerators.get(dimId);
        if (clientGen != null && clientGen.isGpuActive()) {
            return clientGen;
        }
        return null;
    }

    public Collection<GpuLodWorldGenerator> getActiveGenerators() {
        return activeGenerators.values();
    }

    public GpuLodWorldGenerator getGeneratorFor(String dimId) {
        return activeGenerators.get(dimId);
    }

    public String getFallbackReason(String dimId) {
        if (!config.enabled) {
            return "disabled";
        }
        if (dimId != null) {
            String r = fallbackReasons.get(dimId);
            if (r != null) {
                return r;
            }
        }
        if (vulkanInitError != null) {
            return "Vulkan unavailable";
        }
        return "not overridden";
    }

    public String getGpuSummary() {
        if (vulkanContext != null && !vulkanContext.isClosed()) {
            String prioTag = vulkanContext.isLowGlobalPriorityEnabled() ? ", low-prio" : "";
            return vulkanContext.getDeviceName() + " ("
                    + VulkanComputeContext.deviceTypeName(vulkanContext.getDeviceType())
                    + prioTag + ")";
        }
        if (vulkanInitError != null) {
            return "Unavailable (" + vulkanInitError + ")";
        }
        return "Not yet initialized";
    }
}
