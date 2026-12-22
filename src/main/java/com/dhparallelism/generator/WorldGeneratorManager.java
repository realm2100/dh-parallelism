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
import com.seibel.distanthorizons.core.level.IDhServerLevel;
import com.seibel.distanthorizons.coreapi.DependencyInjection.WorldGeneratorInjector;
import net.fabricmc.loader.api.FabricLoader;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.level.biome.BiomeSource;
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
import java.util.concurrent.atomic.AtomicLong;

/**
 * Manages the shared VulkanComputeContext and registers/unregisters per-dimension GpuLodWorldGenerator
 * overrides with Distant Horizons whenever a Minecraft ServerLevel loads or unloads.
 */
public final class WorldGeneratorManager {
    private final DhParallelismConfig config;
    private final GenerationMetrics metrics = new GenerationMetrics();
    private final Map<String, GpuLodWorldGenerator> activeGenerators = new ConcurrentHashMap<>();
    private final Map<String, GpuChunkStepAccelerator> chunkAccelerators = new ConcurrentHashMap<>();
    private final Map<String, ChunkAccelInitSpec> accelInitSpecs = new ConcurrentHashMap<>();
    private final Set<String> accelInitializing = ConcurrentHashMap.newKeySet();
    private final Map<String, String> fallbackReasons = new ConcurrentHashMap<>();
    private final AtomicLong lifecycleEpoch = new AtomicLong(0);

    private volatile VulkanComputeContext vulkanContext;
    private volatile String vulkanInitError;

    private static volatile String activeCompileDimension = null;
    private static volatile long activeCompileStartNanos = 0L;

    public static void beginCompileStatus(String dimId) {
        activeCompileStartNanos = System.nanoTime();
        activeCompileDimension = formatDimensionName(dimId);
    }

    public static void endCompileStatus() {
        activeCompileDimension = null;
        activeCompileStartNanos = 0L;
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

    private record ChunkAccelInitSpec(
            String dimId,
            NoiseGeneratorSettings settings,
            RandomState randomState,
            BiomeSource biomeSource,
            boolean hasSkyLight,
            boolean hasCeiling
    ) {}

    public WorldGeneratorManager(DhParallelismConfig config) {
        this.config = config;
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
        ensureGeneratorBound(null, levelWrapper);
    }

    public synchronized void ensureGeneratorBound(IDhServerLevel dhServerLevel, IDhApiLevelWrapper levelWrapper) {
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

        // If already bound for this levelWrapper, just ensure chunkDelegate is attached
        if (WorldGeneratorInjector.INSTANCE.get(levelWrapper) instanceof GpuLodWorldGenerator bound) {
            if (dhServerLevel != null) {
                bound.attachChunkDelegate(dhServerLevel);
            }
            return;
        }

        // If already compiled and active for this dimension, bind it and return immediately
        GpuLodWorldGenerator existing = activeGenerators.get(dimId);
        if (existing != null && existing.isGpuActive()) {
            if (dhServerLevel != null) {
                existing.attachChunkDelegate(dhServerLevel);
            }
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
        activeCompileStartNanos = compileStart;
        activeCompileDimension = formatDimensionName(dimId);
        try {
            NoiseGeneratorSettings settings = noiseGen.generatorSettings().value();
            RandomState randomState = serverLevel.getChunkSource().randomState();

            WorldShaderAssembler.CompiledDimensionShader compiled = WorldShaderAssembler.assemble(
                    settings,
                    randomState,
                    noiseGen.getBiomeSource(),
                    levelWrapper.hasSkyLight(),
                    levelWrapper.hasCeiling(),
                    config
            );

            if (config.dumpGeneratedShaders) {
                dumpShader(dimId, compiled.glslSource());
            }

            GpuLodWorldGenerator generator = new GpuLodWorldGenerator(
                    dimId, levelWrapper, compiled, vk, config, metrics);
            if (dhServerLevel != null) {
                generator.attachChunkDelegate(dhServerLevel);
            }

            ChunkAccelInitSpec accelSpec = new ChunkAccelInitSpec(
                    dimId, settings, randomState, noiseGen.getBiomeSource(),
                    levelWrapper.hasSkyLight(), levelWrapper.hasCeiling());
            accelInitSpecs.put(dimId, accelSpec);

            DhApiResult<Void> result = DhApi.worldGenOverrides.registerWorldGeneratorOverride(levelWrapper, generator);
            if (!result.success) {
                accelInitSpecs.remove(dimId);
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

            // Build GPU accelerator for real detail-0 chunk generation (StepBiomes + StepTerrain)
            // asynchronously on a background daemon thread so world load never stalls!
            if (config.parityMode && config.gpuAccelerateChunkSteps) {
                scheduleChunkAcceleratorInit(accelSpec, vk, lifecycleEpoch.get());
            }

            double compileMs = (System.nanoTime() - compileStart) / 1_000_000.0;
            DhParallelismMod.LOGGER.info(
                    "Activated Vulkan GPU LOD generator for {} on {} in {} ms ({} noise octaves, {} biomes, {} blocks, detail 0..{})",
                    dimId,
                    vk.getDeviceName(),
                    String.format("%.1f", compileMs),
                    compiled.noiseTable().getOctaveCount(),
                    compiled.biomes().biomePalette().size(),
                    compiled.materials().blockPalette().size(),
                    config.maxDetailLevel
            );
        } catch (Throwable t) {
            fallbackReasons.put(dimId, "shader compile error");
            DhParallelismMod.LOGGER.error(
                    "Failed to compile GPU LOD compute shader for {}; DH will use its default CPU generator",
                    dimId, t);
        } finally {
            activeCompileDimension = null;
        }
    }

    private void scheduleChunkAcceleratorInit(ChunkAccelInitSpec spec, VulkanComputeContext vk, long epoch) {
        if (vk == null || vk.isClosed() || chunkAccelerators.containsKey(spec.dimId())) {
            return;
        }
        if (!accelInitializing.add(spec.dimId())) {
            return;
        }
        Thread initThread = new Thread(() -> {
            try {
                if (epoch != lifecycleEpoch.get() || !activeGenerators.containsKey(spec.dimId()) || vk.isClosed()) {
                    return;
                }
                long t0 = System.nanoTime();
                GpuChunkStepAccelerator accel = new GpuChunkStepAccelerator(
                        spec.dimId(), spec.settings(), spec.randomState(), spec.biomeSource(),
                        spec.hasSkyLight(), spec.hasCeiling(), vk, config);
                boolean installed = false;
                synchronized (WorldGeneratorManager.this) {
                    if (epoch == lifecycleEpoch.get() && activeGenerators.containsKey(spec.dimId()) && !vk.isClosed()) {
                        GpuChunkStepAccelerator oldAccel = chunkAccelerators.put(spec.dimId(), accel);
                        if (oldAccel != null) {
                            oldAccel.close();
                        }
                        installed = true;
                    }
                }
                if (!installed) {
                    accel.close();
                    return;
                }
                DhParallelismMod.LOGGER.info("Ready: GPU StepBiomes + StepTerrain accelerator for {} in {} ms",
                        spec.dimId(), String.format("%.1f", (System.nanoTime() - t0) / 1_000_000.0));
            } catch (Throwable accelErr) {
                DhParallelismMod.LOGGER.warn(
                        "Failed to initialize GPU chunk-step accelerator for {}; detail-0 chunks will run on CPU",
                        spec.dimId(), accelErr);
            } finally {
                accelInitializing.remove(spec.dimId());
            }
        }, "DH-Parallelism-ChunkInit-" + spec.dimId().replace(':', '_'));
        initThread.setDaemon(true);
        initThread.setPriority(Thread.MIN_PRIORITY);
        initThread.start();
    }

    /**
     * Called when config values are modified live via Mod Menu or /dhparallelism commands.
     */
    public synchronized void onConfigUpdated() {
        if (config.enabled && config.parityMode && config.gpuAccelerateChunkSteps) {
            VulkanComputeContext vk = vulkanContext;
            if (vk != null && !vk.isClosed()) {
                long epoch = lifecycleEpoch.get();
                for (ChunkAccelInitSpec spec : accelInitSpecs.values()) {
                    if (activeGenerators.containsKey(spec.dimId()) && !chunkAccelerators.containsKey(spec.dimId())) {
                        scheduleChunkAcceleratorInit(spec, vk, epoch);
                    }
                }
            }
        }
    }

    private synchronized void handleLevelUnload(IDhApiLevelWrapper levelWrapper) {
        if (levelWrapper == null) {
            return;
        }
        Object rawLevel = levelWrapper.getWrappedMcObject();
        if (rawLevel instanceof ServerLevel serverLevel) {
            String dimId = serverLevel.dimension().identifier().toString();
            lifecycleEpoch.incrementAndGet();
            fallbackReasons.remove(dimId);
            accelInitSpecs.remove(dimId);
            GpuLodWorldGenerator gen = activeGenerators.remove(dimId);
            if (gen != null) {
                gen.close();
            }
            GpuChunkStepAccelerator accel = chunkAccelerators.remove(dimId);
            if (accel != null) {
                accel.close();
            }
            if (vulkanContext != null && !vulkanContext.isClosed()) {
                vulkanContext.savePipelineCache();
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
     * Closes all per-world GPU pipelines cleanly when leaving a world while keeping the shared
     * VulkanComputeContext alive for the lifetime of the JVM (prevents vkDestroyDevice/Instance
     * driver races during world quit and makes subsequent world loads instant).
     */
    public synchronized void shutdownWorldGenerators() {
        lifecycleEpoch.incrementAndGet();
        accelInitSpecs.clear();
        for (GpuLodWorldGenerator gen : activeGenerators.values()) {
            try {
                gen.close();
            } catch (Throwable ignored) {
            }
        }
        activeGenerators.clear();

        for (GpuChunkStepAccelerator accel : chunkAccelerators.values()) {
            try {
                accel.close();
            } catch (Throwable ignored) {
            }
        }
        chunkAccelerators.clear();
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

    public Collection<GpuLodWorldGenerator> getActiveGenerators() {
        return activeGenerators.values();
    }

    public GpuLodWorldGenerator getGeneratorFor(String dimId) {
        return activeGenerators.get(dimId);
    }

    public GpuChunkStepAccelerator getChunkAccelerator(ServerLevel serverLevel) {
        if (!config.enabled || !config.gpuAccelerateChunkSteps || serverLevel == null) {
            return null;
        }
        String dimId = serverLevel.dimension().identifier().toString();
        GpuChunkStepAccelerator accel = chunkAccelerators.get(dimId);
        return (accel != null && !accel.isClosed()) ? accel : null;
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
