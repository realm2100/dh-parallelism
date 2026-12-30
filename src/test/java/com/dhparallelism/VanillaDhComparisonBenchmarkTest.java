package com.dhparallelism;

import com.dhparallelism.compiler.WorldShaderAssembler;
import com.dhparallelism.config.DhParallelismConfig;
import com.dhparallelism.generator.GpuLodWorldGenerator;
import com.dhparallelism.generator.VirtualLodCache;
import com.dhparallelism.stats.GenerationMetrics;
import com.dhparallelism.vulkan.VulkanComputeContext;
import com.mojang.authlib.GameProfile;
import com.mojang.authlib.services.ServicesKeySet;
import com.mojang.serialization.Lifecycle;
import com.seibel.distanthorizons.api.DhApi;
import com.seibel.distanthorizons.api.enums.worldGeneration.EDhApiDistantGeneratorMode;
import com.seibel.distanthorizons.api.enums.worldGeneration.EDhApiGeneratorPlan;
import com.seibel.distanthorizons.common.wrappers.DependencySetup;
import com.seibel.distanthorizons.common.wrappers.WrapperFactory;
import com.seibel.distanthorizons.common.wrappers.world.ServerLevelWrapper;
import com.seibel.distanthorizons.core.config.Config;
import com.seibel.distanthorizons.core.config.ConfigHandler;
import com.seibel.distanthorizons.core.dataObjects.fullData.sources.FullDataSourceV2;
import com.seibel.distanthorizons.core.dependencyInjection.SingletonInjector;
import com.seibel.distanthorizons.core.generation.DhWorldGenerator;
import com.seibel.distanthorizons.core.level.IDhServerLevel;
import com.seibel.distanthorizons.core.pos.DhSectionPos;
import com.seibel.distanthorizons.core.wrapperInterfaces.IWrapperFactory;
import com.seibel.distanthorizons.core.wrapperInterfaces.minecraft.IMinecraftSharedWrapper;
import com.seibel.distanthorizons.core.wrapperInterfaces.modAccessor.IModChecker;
import com.seibel.distanthorizons.core.wrapperInterfaces.world.IServerLevelWrapper;
import net.minecraft.SharedConstants;
import net.minecraft.SystemReport;
import net.minecraft.commands.Commands;
import net.minecraft.core.MappedRegistry;
import net.minecraft.core.Registry;
import net.minecraft.core.registries.Registries;
import net.minecraft.gizmos.GizmoCollector;
import net.minecraft.gizmos.Gizmos;
import net.minecraft.resources.ResourceKey;
import net.minecraft.server.Bootstrap;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.Services;
import net.minecraft.server.WorldLoader;
import net.minecraft.server.WorldStem;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.progress.LoggingLevelLoadListener;
import net.minecraft.server.notifications.EmptyNotificationService;
import net.minecraft.server.notifications.NotificationManager;
import net.minecraft.server.packs.repository.PackRepository;
import net.minecraft.server.packs.repository.ServerPacksSource;
import net.minecraft.server.permissions.LevelBasedPermissionSet;
import net.minecraft.server.permissions.PermissionSet;
import net.minecraft.server.players.NameAndId;
import net.minecraft.server.players.PlayerList;
import net.minecraft.server.players.ProfileResolver;
import net.minecraft.server.players.UserNameToIdResolver;
import net.minecraft.util.Util;
import net.minecraft.util.datafix.DataFixers;
import net.minecraft.util.debugchart.LocalSampleLogger;
import net.minecraft.util.debugchart.SampleLogger;
import net.minecraft.world.flag.FeatureFlagSet;
import net.minecraft.world.flag.FeatureFlags;
import net.minecraft.world.level.DataPackConfig;
import net.minecraft.world.level.GameType;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.LevelSettings;
import net.minecraft.world.level.WorldDataConfiguration;
import net.minecraft.world.level.dimension.LevelStem;
import net.minecraft.world.level.gamerules.GameRules;
import net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator;
import net.minecraft.world.level.levelgen.NoiseGeneratorSettings;
import net.minecraft.world.level.levelgen.RandomState;
import net.minecraft.world.level.levelgen.WorldDimensions;
import net.minecraft.world.level.levelgen.WorldGenSettings;
import net.minecraft.world.level.levelgen.WorldOptions;
import net.minecraft.world.level.levelgen.presets.WorldPresets;
import net.minecraft.world.level.storage.LevelDataAndDimensions;
import net.minecraft.world.level.storage.LevelStorageSource;
import net.minecraft.world.level.storage.PrimaryLevelData;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.MethodOrderer;
import org.junit.jupiter.api.Order;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestMethodOrder;

import java.io.File;
import java.io.IOException;
import java.lang.reflect.Proxy;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.UUID;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Apples-to-apples performance benchmark comparing real, unmodified <b>Vanilla Distant Horizons 3.5.0</b>
 * ({@link DhWorldGenerator}: both {@code DhChunkGenerator} and {@code DhRoughSurfaceGenerator})
 * directly against <b>DH Parallelism</b> ({@link GpuLodWorldGenerator}: both {@code FullDataSourceV2}
 * and stateless LZ4 {@link VirtualLodCache.CachedSection} pipelines) on the exact same live
 * Minecraft 26.4 {@link ServerLevel}s, seed, and {@code 64x64}-column DH section workload.
 *
 * <p>Run standalone via:
 * <pre>
 *   ./gradlew benchmarkVanillaDh
 *   # or:
 *   ./gradlew test --tests com.dhparallelism.VanillaDhComparisonBenchmarkTest
 * </pre>
 */
@Tag("benchmark")
@TestMethodOrder(MethodOrderer.OrderAnnotation.class)
public class VanillaDhComparisonBenchmarkTest {
    private static final long TEST_SEED = 123456789012345L;
    private static final int LOGICAL_CPUS = Runtime.getRuntime().availableProcessors();
    private static final int BALANCED_CPU_THREADS = Math.max(1, LOGICAL_CPUS / 2);
    private static final int MAX_CPU_THREADS = LOGICAL_CPUS;

    private record BenchResult(
            String key,
            String dimension,
            int detail,
            String label,
            int sections,
            long totalChunks,
            double wallMs,
            double sectionsPerSec,
            double chunksPerSec,
            double avgRunsPerCol,
            String notes
    ) {}

    private static Path tempRoot;
    private static BenchmarkServer server;
    private static LevelStorageSource.LevelStorageAccess storageAccess;
    private static VulkanComputeContext vulkan;

    private static final Map<ResourceKey<Level>, DhWorldGenerator> VANILLA_GENS = new LinkedHashMap<>();
    private static final Map<ResourceKey<Level>, GpuLodWorldGenerator> PARALLEL_UNLIMITED_GENS = new LinkedHashMap<>();
    private static final Map<ResourceKey<Level>, GenerationMetrics> PARALLEL_UNLIMITED_METRICS = new LinkedHashMap<>();
    private static final Map<ResourceKey<Level>, GpuLodWorldGenerator> PARALLEL_BALANCED_GENS = new LinkedHashMap<>();
    private static final Map<ResourceKey<Level>, GenerationMetrics> PARALLEL_BALANCED_METRICS = new LinkedHashMap<>();
    private static final List<BenchResult> ALL_RESULTS = new ArrayList<>();
    private static final Map<String, BenchResult> RESULT_BY_KEY = new LinkedHashMap<>();
    private static final AtomicInteger REGION_BLOCK_CURSOR = new AtomicInteger(10_000);

    @BeforeAll
    static void setup() throws Exception {
        SharedConstants.tryDetectVersion();
        Bootstrap.bootStrap();

        tempRoot = Files.createTempDirectory("dhp-vanilla-dh-bench-");
        Files.createDirectories(tempRoot.resolve("config"));
        initDhServerSingletons(tempRoot.toFile());
        ConfigHandler.tryRunFirstTimeSetup();

        // Boot a real headless Minecraft 26.4 server with vanilla Overworld, Nether, and End
        LevelStorageSource storageSource = LevelStorageSource.createDefault(tempRoot.resolve("worlds"));
        storageAccess = storageSource.createAccess("bench_world");
        PackRepository packRepo = ServerPacksSource.createPackRepository(storageAccess);

        CountDownLatch ready = new CountDownLatch(1);
        server = MinecraftServer.spin(thread -> BenchmarkServer.create(thread, storageAccess, packRepo, TEST_SEED, ready));
        assertTrue(ready.await(90, TimeUnit.SECONDS), "Headless MC 26.4 BenchmarkServer failed to boot within 90s");

        vulkan = VulkanComputeContext.create(-1);

        System.out.println("\n=========================================================================================================================");
        System.out.println("  VANILLA DISTANT HORIZONS 3.5.0 vs DH PARALLELISM — HEAD-TO-HEAD HARDWARE BENCHMARK");
        System.out.println("=========================================================================================================================");
        System.out.printf(Locale.ROOT, "  CPU Threads : %d logical (%d Balanced / %d Max CPU)%n",
                LOGICAL_CPUS, BALANCED_CPU_THREADS, MAX_CPU_THREADS);
        System.out.printf(Locale.ROOT, "  Vulkan GPU  : %s (%s)%n",
                vulkan.getDeviceName(), VulkanComputeContext.deviceTypeName(vulkan.getDeviceType()));
        System.out.printf(Locale.ROOT, "  World       : MC 26.4 Normal preset, Seed=%d (Overworld, Nether, End)%n", TEST_SEED);
        System.out.println("=========================================================================================================================\n");

        // Disable DH's chunk-hash persistence callback so vanilla DH isn't penalized by mock DB writes
        Config.Common.LodBuilding.disableUnchangedChunkCheck.set(true);

        ALL_RESULTS.clear();
        RESULT_BY_KEY.clear();

        // Pre-initialize real vanilla DH + DH Parallelism generators for all 3 dimensions
        for (ResourceKey<Level> dimKey : List.of(Level.OVERWORLD, Level.NETHER, Level.END)) {
            ServerLevel level = server.getLevel(dimKey);
            assertNotNull(level, "Expected ServerLevel for " + dimKey.identifier());

            ServerLevelWrapper levelWrapper = ServerLevelWrapper.getWrapper(level);
            IDhServerLevel dhLevelProxy = createDhServerLevelProxy(levelWrapper);
            VANILLA_GENS.put(dimKey, new DhWorldGenerator(dhLevelProxy));

            NoiseBasedChunkGenerator noiseGen = (NoiseBasedChunkGenerator) level.getChunkSource().getGenerator();
            NoiseGeneratorSettings settings = noiseGen.generatorSettings().value();
            RandomState randomState = level.getChunkSource().randomState();

            DhParallelismConfig unlimitedCfg = new DhParallelismConfig();
            unlimitedCfg.gpuThrottleMode = "UNLIMITED";

            WorldShaderAssembler.CompiledDimensionShader compiled = WorldShaderAssembler.assemble(
                    settings,
                    randomState,
                    noiseGen.getBiomeSource(),
                    levelWrapper.hasSkyLight(),
                    levelWrapper.hasCeiling(),
                    unlimitedCfg,
                    level.registryAccess(),
                    level.getStructureTemplateManager()
            );

            GenerationMetrics unlimMetrics = new GenerationMetrics();
            PARALLEL_UNLIMITED_METRICS.put(dimKey, unlimMetrics);
            PARALLEL_UNLIMITED_GENS.put(dimKey, new GpuLodWorldGenerator(
                    dimKey.identifier().toString(), levelWrapper, compiled, vulkan, unlimitedCfg, unlimMetrics
            ));

            if (dimKey == Level.OVERWORLD) {
                DhParallelismConfig balancedCfg = new DhParallelismConfig();
                balancedCfg.gpuThrottleMode = "BALANCED";
                GenerationMetrics balMetrics = new GenerationMetrics();
                PARALLEL_BALANCED_METRICS.put(dimKey, balMetrics);
                PARALLEL_BALANCED_GENS.put(dimKey, new GpuLodWorldGenerator(
                        dimKey.identifier().toString(), levelWrapper, compiled, vulkan, balancedCfg, balMetrics
                ));
            }
        }
    }

    @AfterAll
    static void teardown() throws Exception {
        for (GpuLodWorldGenerator g : PARALLEL_UNLIMITED_GENS.values()) {
            g.close();
        }
        PARALLEL_UNLIMITED_GENS.clear();
        for (GpuLodWorldGenerator g : PARALLEL_BALANCED_GENS.values()) {
            g.close();
        }
        PARALLEL_BALANCED_GENS.clear();
        for (DhWorldGenerator g : VANILLA_GENS.values()) {
            g.close();
        }
        VANILLA_GENS.clear();

        if (vulkan != null) {
            vulkan.close();
            vulkan = null;
        }
        if (server != null) {
            server.halt(true);
            server = null;
        }
        if (storageAccess != null) {
            try {
                storageAccess.close();
            } catch (Exception ignored) {
            }
            storageAccess = null;
        }
        if (tempRoot != null && Files.exists(tempRoot)) {
            try (Stream<Path> walk = Files.walk(tempRoot)) {
                walk.sorted(Comparator.reverseOrder()).forEach(p -> {
                    try {
                        Files.deleteIfExists(p);
                    } catch (IOException ignored) {
                    }
                });
            }
        }
    }

    // =========================================================================
    // 1. Overworld Detail 0 (1x1 blocks/col, 16 chunks/section) Head-to-Head
    // =========================================================================

    @Test
    @Order(1)
    void benchmark01_overworldDetail0HeadToHead() throws Exception {
        System.out.println("=== [1] Overworld Detail 0 (1x1 blocks/col, 64x64 cols = 16 chunks/section) ===");
        DhWorldGenerator vanilla = VANILLA_GENS.get(Level.OVERWORLD);
        GpuLodWorldGenerator parUnlimited = PARALLEL_UNLIMITED_GENS.get(Level.OVERWORLD);
        GenerationMetrics parUnlimMetrics = PARALLEL_UNLIMITED_METRICS.get(Level.OVERWORLD);
        GpuLodWorldGenerator parBalanced = PARALLEL_BALANCED_GENS.get(Level.OVERWORLD);
        GenerationMetrics parBalMetrics = PARALLEL_BALANCED_METRICS.get(Level.OVERWORLD);

        // Warmup all pipelines on disjoint regions
        runVanillaDhBatch(vanilla, EDhApiGeneratorPlan.CHUNKS_ONLY, EDhApiDistantGeneratorMode.FEATURES,
                0, 4, BALANCED_CPU_THREADS);
        runVanillaDhBatch(vanilla, EDhApiGeneratorPlan.SURFACE_ONLY, EDhApiDistantGeneratorMode.FEATURES,
                0, 8, BALANCED_CPU_THREADS);
        runParallelFullDataBatch(parUnlimited, parUnlimMetrics, 0, 32);
        runParallelVirtualBatch(parUnlimited, parUnlimMetrics, 0, 32);

        // 1A. Vanilla DH 3.5 Full Chunk Generator (DhChunkGenerator + LodDataBuilder -> FullDataSourceV2)
        BenchResult dhChunkFeatBal = recordAndPrint("ow.d0.chunk.feat.bal", "Overworld", 0,
                "Vanilla DH ChunkGen (FEATURES, " + BALANCED_CPU_THREADS + "T)",
                runVanillaDhBatch(vanilla, EDhApiGeneratorPlan.CHUNKS_ONLY, EDhApiDistantGeneratorMode.FEATURES,
                        0, 24, BALANCED_CPU_THREADS));
        BenchResult dhChunkFeatMax = recordAndPrint("ow.d0.chunk.feat.max", "Overworld", 0,
                "Vanilla DH ChunkGen (FEATURES, " + MAX_CPU_THREADS + "T)",
                runVanillaDhBatch(vanilla, EDhApiGeneratorPlan.CHUNKS_ONLY, EDhApiDistantGeneratorMode.FEATURES,
                        0, 24, MAX_CPU_THREADS));
        BenchResult dhChunkSurfMax = recordAndPrint("ow.d0.chunk.surf.max", "Overworld", 0,
                "Vanilla DH ChunkGen (SURFACE, " + MAX_CPU_THREADS + "T)",
                runVanillaDhBatch(vanilla, EDhApiGeneratorPlan.CHUNKS_ONLY, EDhApiDistantGeneratorMode.SURFACE,
                        0, 24, MAX_CPU_THREADS));

        // 1B. Vanilla DH 3.5 Rough Surface Generator at Detail 0 (SURFACE_ONLY plan)
        BenchResult dhRoughFeatBal = recordAndPrint("ow.d0.rough.feat.bal", "Overworld", 0,
                "Vanilla DH RoughSurface (FEATURES, " + BALANCED_CPU_THREADS + "T)",
                runVanillaDhBatch(vanilla, EDhApiGeneratorPlan.SURFACE_ONLY, EDhApiDistantGeneratorMode.FEATURES,
                        0, 64, BALANCED_CPU_THREADS));
        BenchResult dhRoughFeatMax = recordAndPrint("ow.d0.rough.feat.max", "Overworld", 0,
                "Vanilla DH RoughSurface (FEATURES, " + MAX_CPU_THREADS + "T)",
                runVanillaDhBatch(vanilla, EDhApiGeneratorPlan.SURFACE_ONLY, EDhApiDistantGeneratorMode.FEATURES,
                        0, 64, MAX_CPU_THREADS));
        BenchResult dhRoughSurfMax = recordAndPrint("ow.d0.rough.surf.max", "Overworld", 0,
                "Vanilla DH RoughSurface (SURFACE, " + MAX_CPU_THREADS + "T)",
                runVanillaDhBatch(vanilla, EDhApiGeneratorPlan.SURFACE_ONLY, EDhApiDistantGeneratorMode.SURFACE,
                        0, 64, MAX_CPU_THREADS));

        // 1C. DH Parallelism end-to-end (GPU compute + readback + FullDataSourceV2 / LZ4 VirtualLodCache)
        BenchResult parFullBal = recordAndPrint("ow.d0.par.full.bal", "Overworld", 0,
                "DH Parallelism FullDataV2 (BALANCED)",
                runParallelFullDataBatch(parBalanced, parBalMetrics, 0, 128));
        BenchResult parFullUnlim = recordAndPrint("ow.d0.par.full.unlim", "Overworld", 0,
                "DH Parallelism FullDataV2 (UNLIMITED)",
                runParallelFullDataBatch(parUnlimited, parUnlimMetrics, 0, 256));
        BenchResult parVirtBal = recordAndPrint("ow.d0.par.virt.bal", "Overworld", 0,
                "DH Parallelism VirtualLOD+LZ4 (BALANCED)",
                runParallelVirtualBatch(parBalanced, parBalMetrics, 0, 128));
        BenchResult parVirtUnlim = recordAndPrint("ow.d0.par.virt.unlim", "Overworld", 0,
                "DH Parallelism VirtualLOD+LZ4 (UNLIMITED)",
                runParallelVirtualBatch(parUnlimited, parUnlimMetrics, 0, 256));

        System.out.printf(Locale.ROOT,
                "%n  >> Overworld D0 Speedups (VirtualLOD UNLIMITED): %.1fx vs Vanilla ChunkGen (%dT), "
                        + "%.1fx vs Vanilla ChunkGen (%dT), %.1fx vs Vanilla RoughSurface (%dT), %.1fx vs Vanilla RoughSurface (%dT)%n%n",
                parVirtUnlim.chunksPerSec / dhChunkFeatBal.chunksPerSec, BALANCED_CPU_THREADS,
                parVirtUnlim.chunksPerSec / dhChunkFeatMax.chunksPerSec, MAX_CPU_THREADS,
                parVirtUnlim.chunksPerSec / dhRoughFeatBal.chunksPerSec, BALANCED_CPU_THREADS,
                parVirtUnlim.chunksPerSec / dhRoughFeatMax.chunksPerSec, MAX_CPU_THREADS);

        assertTrue(parVirtUnlim.chunksPerSec > dhChunkFeatMax.chunksPerSec,
                "DH Parallelism VirtualLOD should significantly outperform Vanilla DH ChunkGen at Detail 0");
        assertTrue(parFullUnlim.chunksPerSec > dhChunkFeatMax.chunksPerSec,
                "DH Parallelism FullDataV2 should significantly outperform Vanilla DH ChunkGen at Detail 0");
        assertTrue(parFullBal.chunksPerSec > 0 && parVirtBal.chunksPerSec > 0
                && dhChunkSurfMax.chunksPerSec > 0 && dhRoughSurfMax.chunksPerSec > 0);
    }

    // =========================================================================
    // 2. Overworld Multi-Detail Scaling (Detail 1..4: Rough Surface vs GPU)
    // =========================================================================

    @Test
    @Order(2)
    void benchmark02_overworldMultiDetailScaling() throws Exception {
        System.out.println("=== [2] Overworld Multi-Detail Scaling (Detail 1..4: Vanilla DH RoughSurface vs DH Parallelism) ===");
        DhWorldGenerator vanilla = VANILLA_GENS.get(Level.OVERWORLD);
        GpuLodWorldGenerator parUnlimited = PARALLEL_UNLIMITED_GENS.get(Level.OVERWORLD);
        GenerationMetrics parUnlimMetrics = PARALLEL_UNLIMITED_METRICS.get(Level.OVERWORLD);
        GpuLodWorldGenerator parBalanced = PARALLEL_BALANCED_GENS.get(Level.OVERWORLD);
        GenerationMetrics parBalMetrics = PARALLEL_BALANCED_METRICS.get(Level.OVERWORLD);

        for (int detail = 1; detail <= 4; detail++) {
            int vanillaSections = (detail <= 2) ? 64 : 96;
            int gpuSections = 256;

            // Warmup for this detail level
            runVanillaDhBatch(vanilla, EDhApiGeneratorPlan.SURFACE_ONLY, EDhApiDistantGeneratorMode.FEATURES,
                    detail, 8, MAX_CPU_THREADS);
            runParallelVirtualBatch(parUnlimited, parUnlimMetrics, detail, 16);

            BenchResult vanBal = recordAndPrint("ow.d" + detail + ".rough.feat.bal", "Overworld", detail,
                    "Vanilla DH RoughSurface (FEATURES, " + BALANCED_CPU_THREADS + "T)",
                    runVanillaDhBatch(vanilla, EDhApiGeneratorPlan.SURFACE_ONLY, EDhApiDistantGeneratorMode.FEATURES,
                            detail, vanillaSections, BALANCED_CPU_THREADS));
            BenchResult vanMax = recordAndPrint("ow.d" + detail + ".rough.feat.max", "Overworld", detail,
                    "Vanilla DH RoughSurface (FEATURES, " + MAX_CPU_THREADS + "T)",
                    runVanillaDhBatch(vanilla, EDhApiGeneratorPlan.SURFACE_ONLY, EDhApiDistantGeneratorMode.FEATURES,
                            detail, vanillaSections, MAX_CPU_THREADS));
            BenchResult parFullBal = recordAndPrint("ow.d" + detail + ".par.full.bal", "Overworld", detail,
                    "DH Parallelism FullDataV2 (BALANCED)",
                    runParallelFullDataBatch(parBalanced, parBalMetrics, detail, 128));
            BenchResult parFullUnlim = recordAndPrint("ow.d" + detail + ".par.full.unlim", "Overworld", detail,
                    "DH Parallelism FullDataV2 (UNLIMITED)",
                    runParallelFullDataBatch(parUnlimited, parUnlimMetrics, detail, gpuSections));
            BenchResult parVirtUnlim = recordAndPrint("ow.d" + detail + ".par.virt.unlim", "Overworld", detail,
                    "DH Parallelism VirtualLOD+LZ4 (UNLIMITED)",
                    runParallelVirtualBatch(parUnlimited, parUnlimMetrics, detail, gpuSections));

            System.out.printf(Locale.ROOT,
                    "  >> Detail %d (%dx%d blk/col): VirtualLOD UNLIMITED = %.2fx vs Vanilla Rough (%dT) | %.2fx vs Vanilla Rough (%dT) | FullDataV2 UNLIMITED = %.2fx vs Vanilla (%dT)%n%n",
                    detail, 1 << detail, 1 << detail,
                    parVirtUnlim.chunksPerSec / vanBal.chunksPerSec, BALANCED_CPU_THREADS,
                    parVirtUnlim.chunksPerSec / vanMax.chunksPerSec, MAX_CPU_THREADS,
                    parFullUnlim.chunksPerSec / vanMax.chunksPerSec, MAX_CPU_THREADS);

            assertTrue(vanBal.chunksPerSec > 0 && vanMax.chunksPerSec > 0
                    && parFullBal.chunksPerSec > 0 && parFullUnlim.chunksPerSec > 0 && parVirtUnlim.chunksPerSec > 0);
        }
    }

    // =========================================================================
    // 3. Nether & The End Comparison (Detail 0 & Detail 2)
    // =========================================================================

    @Test
    @Order(3)
    void benchmark03_netherAndEndComparison() throws Exception {
        System.out.println("=== [3] The Nether & The End (Detail 0 & Detail 2) ===");
        for (ResourceKey<Level> dimKey : List.of(Level.NETHER, Level.END)) {
            String dimName = (dimKey == Level.NETHER) ? "The Nether" : "The End";
            String dimTag = (dimKey == Level.NETHER) ? "nether" : "end";
            DhWorldGenerator vanilla = VANILLA_GENS.get(dimKey);
            GpuLodWorldGenerator parUnlimited = PARALLEL_UNLIMITED_GENS.get(dimKey);
            GenerationMetrics parMetrics = PARALLEL_UNLIMITED_METRICS.get(dimKey);

            // Warmup
            runVanillaDhBatch(vanilla, EDhApiGeneratorPlan.CHUNKS_ONLY, EDhApiDistantGeneratorMode.FEATURES,
                    0, 4, MAX_CPU_THREADS);
            runVanillaDhBatch(vanilla, EDhApiGeneratorPlan.SURFACE_ONLY, EDhApiDistantGeneratorMode.FEATURES,
                    2, 8, MAX_CPU_THREADS);
            runParallelVirtualBatch(parUnlimited, parMetrics, 0, 16);

            // Detail 0
            BenchResult vanChunkD0Bal = recordAndPrint(dimTag + ".d0.chunk.feat.bal", dimName, 0,
                    "Vanilla DH ChunkGen (FEATURES, " + BALANCED_CPU_THREADS + "T)",
                    runVanillaDhBatch(vanilla, EDhApiGeneratorPlan.CHUNKS_ONLY, EDhApiDistantGeneratorMode.FEATURES,
                            0, 24, BALANCED_CPU_THREADS));
            BenchResult vanChunkD0Max = recordAndPrint(dimTag + ".d0.chunk.feat.max", dimName, 0,
                    "Vanilla DH ChunkGen (FEATURES, " + MAX_CPU_THREADS + "T)",
                    runVanillaDhBatch(vanilla, EDhApiGeneratorPlan.CHUNKS_ONLY, EDhApiDistantGeneratorMode.FEATURES,
                            0, 24, MAX_CPU_THREADS));
            BenchResult vanRoughD0Max = recordAndPrint(dimTag + ".d0.rough.feat.max", dimName, 0,
                    "Vanilla DH RoughSurface (FEATURES, " + MAX_CPU_THREADS + "T)",
                    runVanillaDhBatch(vanilla, EDhApiGeneratorPlan.SURFACE_ONLY, EDhApiDistantGeneratorMode.FEATURES,
                            0, 64, MAX_CPU_THREADS));
            BenchResult parFullD0 = recordAndPrint(dimTag + ".d0.par.full.unlim", dimName, 0,
                    "DH Parallelism FullDataV2 (UNLIMITED)",
                    runParallelFullDataBatch(parUnlimited, parMetrics, 0, 256));
            BenchResult parVirtD0 = recordAndPrint(dimTag + ".d0.par.virt.unlim", dimName, 0,
                    "DH Parallelism VirtualLOD+LZ4 (UNLIMITED)",
                    runParallelVirtualBatch(parUnlimited, parMetrics, 0, 256));

            System.out.printf(Locale.ROOT,
                    "  >> %s D0: VirtualLOD UNLIMITED = %.1fx vs Vanilla ChunkGen (%dT) | %.1fx vs Vanilla ChunkGen (%dT) | %.2fx vs Vanilla Rough (%dT)%n",
                    dimName,
                    parVirtD0.chunksPerSec / vanChunkD0Bal.chunksPerSec, BALANCED_CPU_THREADS,
                    parVirtD0.chunksPerSec / vanChunkD0Max.chunksPerSec, MAX_CPU_THREADS,
                    parVirtD0.chunksPerSec / vanRoughD0Max.chunksPerSec, MAX_CPU_THREADS);

            // Detail 2
            BenchResult vanRoughD2Bal = recordAndPrint(dimTag + ".d2.rough.feat.bal", dimName, 2,
                    "Vanilla DH RoughSurface (FEATURES, " + BALANCED_CPU_THREADS + "T)",
                    runVanillaDhBatch(vanilla, EDhApiGeneratorPlan.SURFACE_ONLY, EDhApiDistantGeneratorMode.FEATURES,
                            2, 64, BALANCED_CPU_THREADS));
            BenchResult vanRoughD2Max = recordAndPrint(dimTag + ".d2.rough.feat.max", dimName, 2,
                    "Vanilla DH RoughSurface (FEATURES, " + MAX_CPU_THREADS + "T)",
                    runVanillaDhBatch(vanilla, EDhApiGeneratorPlan.SURFACE_ONLY, EDhApiDistantGeneratorMode.FEATURES,
                            2, 64, MAX_CPU_THREADS));
            BenchResult parFullD2 = recordAndPrint(dimTag + ".d2.par.full.unlim", dimName, 2,
                    "DH Parallelism FullDataV2 (UNLIMITED)",
                    runParallelFullDataBatch(parUnlimited, parMetrics, 2, 256));
            BenchResult parVirtD2 = recordAndPrint(dimTag + ".d2.par.virt.unlim", dimName, 2,
                    "DH Parallelism VirtualLOD+LZ4 (UNLIMITED)",
                    runParallelVirtualBatch(parUnlimited, parMetrics, 2, 256));

            System.out.printf(Locale.ROOT,
                    "  >> %s D2: VirtualLOD UNLIMITED = %.2fx vs Vanilla Rough (%dT) | %.2fx vs Vanilla Rough (%dT)%n%n",
                    dimName,
                    parVirtD2.chunksPerSec / vanRoughD2Bal.chunksPerSec, BALANCED_CPU_THREADS,
                    parVirtD2.chunksPerSec / vanRoughD2Max.chunksPerSec, MAX_CPU_THREADS);

            assertTrue(parVirtD0.chunksPerSec > vanChunkD0Max.chunksPerSec,
                    dimName + " D0 GPU VirtualLOD should outperform Vanilla DH ChunkGen");
            assertTrue(parFullD0.chunksPerSec > 0 && parFullD2.chunksPerSec > 0 && parVirtD2.chunksPerSec > 0);
        }
    }

    // =========================================================================
    // 4. Consolidated Markdown Summary & Speedup Matrix
    // =========================================================================

    @Test
    @Order(4)
    void benchmark04_printSummaryTable() {
        System.out.println("\n=========================================================================================================================================");
        System.out.println("  CONSOLIDATED BENCHMARK SUMMARY (Vanilla Distant Horizons 3.5.0 vs DH Parallelism)");
        System.out.println("=========================================================================================================================================");
        System.out.printf(Locale.ROOT,
                "| %-10s | %-3s | %-44s | %4s | %8s | %8s | %11s | %5s | %-28s |%n",
                "Dimension", "LOD", "Generator / Mode", "Sec", "Wall(ms)", "Sec/sec", "Chunks/sec", "Runs", "Telemetry / Notes");
        System.out.println("|------------|-----|----------------------------------------------|------|----------|----------|-------------|-------|------------------------------|");
        for (BenchResult r : ALL_RESULTS) {
            System.out.printf(Locale.ROOT,
                    "| %-10s | D%-2d | %-44s | %4d | %8.1f | %8.1f | %,11.0f | %5.1f | %-28s |%n",
                    r.dimension, r.detail, r.label, r.sections, r.wallMs, r.sectionsPerSec,
                    r.chunksPerSec, r.avgRunsPerCol, r.notes);
        }
        System.out.println("=========================================================================================================================================\n");

        // Direct Speedup Matrix
        System.out.println("=== HEAD-TO-HEAD SPEEDUP MATRIX (DH Parallelism VirtualLOD+LZ4 UNLIMITED vs Vanilla DH 3.5.0) ===");
        System.out.printf(Locale.ROOT,
                "| %-10s | %-3s | %13s | %15s | %14s | %15s | %14s |%n",
                "Dimension", "LOD", "Parallelism", "vs Chunk (" + BALANCED_CPU_THREADS + "T)",
                "vs Chunk (" + MAX_CPU_THREADS + "T)", "vs Rough (" + BALANCED_CPU_THREADS + "T)",
                "vs Rough (" + MAX_CPU_THREADS + "T)");
        System.out.println("|------------|-----|---------------|-----------------|----------------|-----------------|----------------|");
        printMatrixRow("Overworld", 0, "ow.d0.par.virt.unlim", "ow.d0.chunk.feat.bal", "ow.d0.chunk.feat.max", "ow.d0.rough.feat.bal", "ow.d0.rough.feat.max");
        for (int d = 1; d <= 4; d++) {
            printMatrixRow("Overworld", d, "ow.d" + d + ".par.virt.unlim", null, null, "ow.d" + d + ".rough.feat.bal", "ow.d" + d + ".rough.feat.max");
        }
        printMatrixRow("The Nether", 0, "nether.d0.par.virt.unlim", "nether.d0.chunk.feat.bal", "nether.d0.chunk.feat.max", null, "nether.d0.rough.feat.max");
        printMatrixRow("The Nether", 2, "nether.d2.par.virt.unlim", null, null, "nether.d2.rough.feat.bal", "nether.d2.rough.feat.max");
        printMatrixRow("The End", 0, "end.d0.par.virt.unlim", "end.d0.chunk.feat.bal", "end.d0.chunk.feat.max", null, "end.d0.rough.feat.max");
        printMatrixRow("The End", 2, "end.d2.par.virt.unlim", null, null, "end.d2.rough.feat.bal", "end.d2.rough.feat.max");
        System.out.println();

        assertFalse(ALL_RESULTS.isEmpty());
    }

    private static void printMatrixRow(String dim, int detail, String parKey, String cBalKey, String cMaxKey, String rBalKey, String rMaxKey) {
        BenchResult par = RESULT_BY_KEY.get(parKey);
        if (par == null) return;
        System.out.printf(Locale.ROOT,
                "| %-10s | D%-2d | %,9.0f ch/s | %15s | %14s | %15s | %14s |%n",
                dim, detail, par.chunksPerSec,
                fmtRatio(par, cBalKey), fmtRatio(par, cMaxKey),
                fmtRatio(par, rBalKey), fmtRatio(par, rMaxKey));
    }

    private static String fmtRatio(BenchResult par, String baseKey) {
        if (baseKey == null) return "—";
        BenchResult base = RESULT_BY_KEY.get(baseKey);
        if (base == null || base.chunksPerSec <= 0) return "—";
        return String.format(Locale.ROOT, "%.2fx", par.chunksPerSec / base.chunksPerSec);
    }

    // =========================================================================
    // Benchmark Execution Helpers
    // =========================================================================

    private record RawTiming(int sections, long totalChunks, double wallMs, double avgRunsPerCol, String notes) {}

    /**
     * Benchmarks real vanilla Distant Horizons 3.5.0 {@link DhWorldGenerator#generateLod} on a fresh,
     * disjoint region of {@code sectionCount} 64x64-column DH sections using {@code threadCount} worker threads.
     */
    private static RawTiming runVanillaDhBatch(
            DhWorldGenerator dhGen,
            EDhApiGeneratorPlan plan,
            EDhApiDistantGeneratorMode mode,
            int detailLevel,
            int sectionCount,
            int threadCount
    ) throws Exception {
        Config.Common.WorldGenerator.generatorPlan.set(plan);
        Config.Common.WorldGenerator.chunkGeneratorMode.set(mode);

        byte sectionDetail = (byte) (DhSectionPos.SECTION_MINIMUM_DETAIL_LEVEL + detailLevel);
        int blockStep = 1 << detailLevel;
        int sectionWidthBlocks = 64 * blockStep;
        int gridSide = (int) Math.ceil(Math.sqrt(sectionCount));
        int baseSectionCoord = nextDisjointSectionOrigin(detailLevel, gridSide + 2);

        AtomicInteger threadId = new AtomicInteger(1);
        ExecutorService pool = Executors.newFixedThreadPool(threadCount, r -> {
            // Must start with "DH-" so DhApi.isDhThread() returns true (required by DH's synchronous worldgen hooks)
            Thread t = new Thread(r, "DH-VanillaBench-" + threadCount + "T-" + threadId.getAndIncrement());
            t.setDaemon(true);
            return t;
        });

        try {
            AtomicLong populatedSections = new AtomicLong();
            AtomicLong totalRuns = new AtomicLong();
            AtomicLong totalCols = new AtomicLong();
            List<CompletableFuture<Void>> futures = new ArrayList<>(sectionCount);

            long startNanos = System.nanoTime();
            for (int i = 0; i < sectionCount; i++) {
                int sx = baseSectionCoord + (i % gridSide);
                int sz = baseSectionCoord + (i / gridSide);
                long sectionPos = DhSectionPos.encode(sectionDetail, sx, sz);
                int minBlockX = DhSectionPos.getMinCornerBlockX(sectionPos);
                int minBlockZ = DhSectionPos.getMinCornerBlockZ(sectionPos);
                int chunkMinX = minBlockX >> 4;
                int chunkMinZ = minBlockZ >> 4;

                FullDataSourceV2 dataSource = FullDataSourceV2.createEmpty(sectionPos);
                dhGen.preGeneratorTaskStart();
                CompletableFuture<Void> f = dhGen.generateLod(
                        chunkMinX,
                        chunkMinZ,
                        sx,
                        sz,
                        (byte) detailLevel,
                        dataSource,
                        mode,
                        pool,
                        result -> {
                            FullDataSourceV2 ds = (FullDataSourceV2) result;
                            try {
                                long runs = countSampledRuns(ds);
                                if (runs > 0) {
                                    populatedSections.incrementAndGet();
                                    totalRuns.addAndGet(runs);
                                    totalCols.addAndGet(64); // sampled 64 columns per section
                                }
                            } finally {
                                ds.close();
                            }
                        }
                );
                futures.add(f);
            }
            CompletableFuture.allOf(futures.toArray(new CompletableFuture[0])).get(5, TimeUnit.MINUTES);
            long wallNanos = System.nanoTime() - startNanos;
            dhGen.preGeneratorTaskStart();

            assertEquals(sectionCount, populatedSections.get(),
                    "Expected all " + sectionCount + " vanilla DH sections to be populated");
            double avgRuns = totalCols.get() > 0 ? (double) totalRuns.get() / totalCols.get() : 0.0;
            long chunksPerSection = (long) (sectionWidthBlocks / 16) * (sectionWidthBlocks / 16);
            long totalChunks = sectionCount * chunksPerSection;
            return new RawTiming(sectionCount, totalChunks, wallNanos / 1_000_000.0, avgRuns,
                    populatedSections.get() + "/" + sectionCount + " populated");
        } finally {
            pool.shutdownNow();
            pool.awaitTermination(10, TimeUnit.SECONDS);
        }
    }

    /**
     * Benchmarks real DH Parallelism {@link GpuLodWorldGenerator#generateLod} end-to-end
     * (GPU micro-batch dispatch + PCIe readback + direct fast-path {@link FullDataSourceV2} packing).
     */
    private static RawTiming runParallelFullDataBatch(
            GpuLodWorldGenerator gpuGen,
            GenerationMetrics metrics,
            int detailLevel,
            int sectionCount
    ) throws Exception {
        byte sectionDetail = (byte) (DhSectionPos.SECTION_MINIMUM_DETAIL_LEVEL + detailLevel);
        int blockStep = 1 << detailLevel;
        int sectionWidthBlocks = 64 * blockStep;
        int gridSide = (int) Math.ceil(Math.sqrt(sectionCount));
        int baseSectionCoord = nextDisjointSectionOrigin(detailLevel, gridSide + 2);

        metrics.reset();
        AtomicLong populatedSections = new AtomicLong();
        AtomicLong totalRuns = new AtomicLong();
        AtomicLong totalCols = new AtomicLong();
        List<CompletableFuture<Void>> futures = new ArrayList<>(sectionCount);

        long startNanos = System.nanoTime();
        for (int i = 0; i < sectionCount; i++) {
            int sx = baseSectionCoord + (i % gridSide);
            int sz = baseSectionCoord + (i / gridSide);
            long sectionPos = DhSectionPos.encode(sectionDetail, sx, sz);
            int chunkMinX = DhSectionPos.getMinCornerBlockX(sectionPos) >> 4;
            int chunkMinZ = DhSectionPos.getMinCornerBlockZ(sectionPos) >> 4;

            FullDataSourceV2 dataSource = FullDataSourceV2.createEmpty(sectionPos);
            CompletableFuture<Void> f = gpuGen.generateLod(
                    chunkMinX,
                    chunkMinZ,
                    sx,
                    sz,
                    (byte) detailLevel,
                    dataSource,
                    EDhApiDistantGeneratorMode.FEATURES,
                    null,
                    result -> {
                        FullDataSourceV2 ds = (FullDataSourceV2) result;
                        try {
                            long runs = countSampledRuns(ds);
                            if (runs > 0) {
                                populatedSections.incrementAndGet();
                                totalRuns.addAndGet(runs);
                                totalCols.addAndGet(64);
                            }
                        } finally {
                            ds.close();
                        }
                    }
            );
            futures.add(f);
        }
        CompletableFuture.allOf(futures.toArray(new CompletableFuture[0])).get(2, TimeUnit.MINUTES);
        long wallNanos = System.nanoTime() - startNanos;

        assertEquals(sectionCount, populatedSections.get(),
                "Expected all " + sectionCount + " DH Parallelism FullDataV2 sections to be populated");
        double avgRuns = totalCols.get() > 0 ? (double) totalRuns.get() / totalCols.get() : 0.0;
        long chunksPerSection = (long) (sectionWidthBlocks / 16) * (sectionWidthBlocks / 16);
        long totalChunks = sectionCount * chunksPerSection;
        String notes = String.format(Locale.ROOT, "gpu=%.2fms unpk=%.2fms",
                metrics.getAvgGpuMs(), metrics.getAvgCpuUnpackMs());
        return new RawTiming(sectionCount, totalChunks, wallNanos / 1_000_000.0, avgRuns, notes);
    }

    /**
     * Benchmarks real DH Parallelism {@link GpuLodWorldGenerator#generateVirtualSectionAsync} end-to-end
     * (GPU micro-batch dispatch + PCIe readback + LZ4-compressed immutable {@link VirtualLodCache.CachedSection}).
     */
    private static RawTiming runParallelVirtualBatch(
            GpuLodWorldGenerator gpuGen,
            GenerationMetrics metrics,
            int detailLevel,
            int sectionCount
    ) throws Exception {
        byte sectionDetail = (byte) (DhSectionPos.SECTION_MINIMUM_DETAIL_LEVEL + detailLevel);
        int blockStep = 1 << detailLevel;
        int sectionWidthBlocks = 64 * blockStep;
        int gridSide = (int) Math.ceil(Math.sqrt(sectionCount));
        int baseSectionCoord = nextDisjointSectionOrigin(detailLevel, gridSide + 2);

        metrics.reset();
        List<CompletableFuture<VirtualLodCache.CachedSection>> futures = new ArrayList<>(sectionCount);

        long startNanos = System.nanoTime();
        for (int i = 0; i < sectionCount; i++) {
            int sx = baseSectionCoord + (i % gridSide);
            int sz = baseSectionCoord + (i / gridSide);
            long sectionPos = DhSectionPos.encode(sectionDetail, sx, sz);
            futures.add(gpuGen.generateVirtualSectionAsync(sectionPos));
        }
        CompletableFuture.allOf(futures.toArray(new CompletableFuture[0])).get(2, TimeUnit.MINUTES);
        long wallNanos = System.nanoTime() - startNanos;

        long totalLz4Bytes = 0;
        long totalRuns = 0;
        for (CompletableFuture<VirtualLodCache.CachedSection> f : futures) {
            VirtualLodCache.CachedSection sec = f.get();
            assertNotNull(sec, "Virtual section should not be null");
            totalLz4Bytes += sec.getEstimatedBytes();
            totalRuns += sec.getTotalRuns();
        }
        double avgKb = (totalLz4Bytes / (double) sectionCount) / 1024.0;
        double avgRuns = totalRuns / (sectionCount * 4096.0);
        long chunksPerSection = (long) (sectionWidthBlocks / 16) * (sectionWidthBlocks / 16);
        long totalChunks = sectionCount * chunksPerSection;
        String notes = String.format(Locale.ROOT, "%.1fKB gpu=%.2f unpk=%.2f",
                avgKb, metrics.getAvgGpuMs(), metrics.getAvgCpuUnpackMs());
        return new RawTiming(sectionCount, totalChunks, wallNanos / 1_000_000.0, avgRuns, notes);
    }

    /** Samples 64 evenly-spaced columns (stride 64 over 4,096 cols) to verify population & average RLE depth cheaply. */
    private static long countSampledRuns(FullDataSourceV2 ds) {
        if (ds == null || ds.dataPoints == null) {
            return 0;
        }
        long runs = 0;
        for (int i = 0; i < ds.dataPoints.length; i += 64) {
            var col = ds.dataPoints[i];
            if (col != null) {
                runs += col.size();
            }
        }
        return runs;
    }

    private static int nextDisjointSectionOrigin(int detailLevel, int sectionsNeeded) {
        int sectionWidthBlocks = 64 << detailLevel;
        int strideBlocks = (sectionsNeeded + 4) * sectionWidthBlocks;
        int blockOrigin = REGION_BLOCK_CURSOR.getAndAdd(strideBlocks);
        return Math.floorDiv(blockOrigin, sectionWidthBlocks);
    }

    private static BenchResult recordAndPrint(String key, String dimension, int detail, String label, RawTiming t) {
        double secs = t.wallMs / 1000.0;
        double sps = t.sections / secs;
        double cps = t.totalChunks / secs;
        BenchResult r = new BenchResult(key, dimension, detail, label, t.sections, t.totalChunks, t.wallMs, sps, cps, t.avgRunsPerCol, t.notes);
        ALL_RESULTS.add(r);
        RESULT_BY_KEY.put(key, r);
        System.out.printf(Locale.ROOT,
                "  %-44s | D%d | %3d sec (%,9d ch) | %7.1f ms | %7.1f sec/s | %,11.0f ch/s | %4.1f runs | %s%n",
                label, detail, t.sections, t.totalChunks, t.wallMs, sps, cps, t.avgRunsPerCol, t.notes);
        return r;
    }

    // =========================================================================
    // DH Server Singleton & Minimal Headless MC 26.4 Server Harness
    // =========================================================================

    private static void initDhServerSingletons(File installDir) {
        if (SingletonInjector.INSTANCE.get(IWrapperFactory.class) == null) {
            DependencySetup.INSTANCE.createSharedBindings();
        }
        if (SingletonInjector.INSTANCE.get(IModChecker.class) == null) {
            SingletonInjector.INSTANCE.bind(IModChecker.class, new IModChecker() {
                @Override
                public boolean isModLoaded(String modName) {
                    return false;
                }

                @Override
                public File modLocation(String modName) {
                    return installDir;
                }
            });
        }
        if (SingletonInjector.INSTANCE.get(IMinecraftSharedWrapper.class) == null) {
            SingletonInjector.INSTANCE.bind(IMinecraftSharedWrapper.class, new IMinecraftSharedWrapper() {
                @Override
                public boolean isDedicatedServer() {
                    return true;
                }

                @Override
                public File getInstallationDirectory() {
                    return installDir;
                }

                @Override
                public int getPlayerCount() {
                    return 0;
                }

                @Override
                public IServerLevelWrapper getLevelWrapper(String levelId) {
                    return null;
                }

                @Override
                public boolean isServerThreadHealthy() {
                    return true;
                }

                @Override
                public boolean supportsSurfaceGeneration() {
                    return true;
                }
            });
        }
        DhApi.Delayed.wrapperFactory = WrapperFactory.INSTANCE;
    }

    private static IDhServerLevel createDhServerLevelProxy(ServerLevelWrapper levelWrapper) {
        return (IDhServerLevel) Proxy.newProxyInstance(
                IDhServerLevel.class.getClassLoader(),
                new Class<?>[]{IDhServerLevel.class},
                (proxy, method, args) -> switch (method.getName()) {
                    case "getServerLevelWrapper", "getLevelWrapper" -> levelWrapper;
                    case "saveChunkHashes", "close" -> null;
                    case "getMinY" -> levelWrapper.getMinHeight();
                    case "toString" -> "BenchmarkDhServerLevel[" + levelWrapper.getDhIdentifier() + "]";
                    case "hashCode" -> System.identityHashCode(proxy);
                    case "equals" -> proxy == args[0];
                    default -> {
                        Class<?> rt = method.getReturnType();
                        if (rt == boolean.class) yield false;
                        if (rt == int.class) yield 0;
                        if (rt == long.class) yield 0L;
                        if (rt == double.class) yield 0.0;
                        if (rt == float.class) yield 0.0f;
                        if (rt == byte.class) yield (byte) 0;
                        yield null;
                    }
                }
        );
    }

    /**
     * Minimal headless {@link MinecraftServer} modeled after Mojang's {@code GameTestServer},
     * using {@link WorldPresets#NORMAL} with structures enabled so vanilla DH and DH Parallelism
     * run against authentic Minecraft 26.4 Overworld, Nether, and End {@link ServerLevel}s.
     */
    private static final class BenchmarkServer extends MinecraftServer {
        private static final FeatureFlagSet ENABLED_FEATURES = FeatureFlags.REGISTRY.allFlags()
                .subtract(FeatureFlagSet.of(FeatureFlags.REDSTONE_EXPERIMENTS, FeatureFlags.MINECART_IMPROVEMENTS));

        private static final Services NO_SERVICES = new Services(
                null,
                ServicesKeySet.EMPTY,
                null,
                new UserNameToIdResolver() {
                    @Override public void add(NameAndId nameAndId) {}
                    @Override public Optional<NameAndId> get(String name) { return Optional.empty(); }
                    @Override public Optional<NameAndId> get(UUID id) { return Optional.empty(); }
                    @Override public void resolveOfflineUsers(boolean resolve) {}
                    @Override public void save() {}
                },
                new ProfileResolver() {
                    @Override public Optional<GameProfile> fetchByName(String name) { return Optional.empty(); }
                    @Override public Optional<GameProfile> fetchById(UUID id) { return Optional.empty(); }
                }
        );

        private final LocalSampleLogger sampleLogger = new LocalSampleLogger(4);
        private final CountDownLatch readyLatch;

        static BenchmarkServer create(
                Thread thread,
                LevelStorageSource.LevelStorageAccess storageAccess,
                PackRepository packRepository,
                long seed,
                CountDownLatch readyLatch
        ) {
            packRepository.reload();
            List<String> enabledPacks = new ArrayList<>(packRepository.getAvailableIds());
            enabledPacks.remove("vanilla");
            enabledPacks.addFirst("vanilla");

            WorldDataConfiguration dataConfig = new WorldDataConfiguration(
                    new DataPackConfig(enabledPacks, List.of()), ENABLED_FEATURES);
            LevelSettings levelSettings = new LevelSettings(
                    "Benchmark Level",
                    GameType.CREATIVE,
                    LevelSettings.DifficultySettings.DEFAULT,
                    true,
                    dataConfig
            );
            WorldLoader.PackConfig packConfig = new WorldLoader.PackConfig(packRepository, dataConfig, false, true);
            WorldLoader.InitConfig initConfig = new WorldLoader.InitConfig(
                    packConfig, Commands.CommandSelection.DEDICATED, LevelBasedPermissionSet.OWNER);
            WorldOptions worldOptions = new WorldOptions(seed, true, false);

            try {
                WorldStem stem = Util.blockUntilDone(executor -> WorldLoader.load(
                        initConfig,
                        context -> {
                            Registry<LevelStem> emptyDims = new MappedRegistry<>(Registries.LEVEL_STEM, Lifecycle.stable()).freeze();
                            WorldDimensions dimensions = context.datapackWorldRegistries()
                                    .lookupOrThrow(Registries.WORLD_PRESET)
                                    .getOrThrow(WorldPresets.NORMAL)
                                    .value()
                                    .createWorldDimensions();
                            WorldDimensions.Complete baked = dimensions.bake(emptyDims);
                            PrimaryLevelData levelData = new PrimaryLevelData(
                                    levelSettings, baked.specialWorldProperty(), baked.lifecycle());
                            return new WorldLoader.DataLoadOutput<>(
                                    new LevelDataAndDimensions.WorldDataAndGenSettings(
                                            levelData, new WorldGenSettings(worldOptions, dimensions)),
                                    baked.dimensionsRegistryAccess()
                            );
                        },
                        WorldStem::new,
                        Util.backgroundExecutor(),
                        executor
                )).get();
                return new BenchmarkServer(thread, storageAccess, packRepository, stem, readyLatch);
            } catch (Exception e) {
                throw new RuntimeException("Failed to initialize headless BenchmarkServer", e);
            }
        }

        private BenchmarkServer(
                Thread thread,
                LevelStorageSource.LevelStorageAccess storageAccess,
                PackRepository packRepository,
                WorldStem worldStem,
                CountDownLatch readyLatch
        ) {
            super(
                    thread,
                    storageAccess,
                    packRepository,
                    worldStem,
                    Optional.of(new GameRules(ENABLED_FEATURES)),
                    java.net.Proxy.NO_PROXY,
                    DataFixers.getDataFixer(),
                    NO_SERVICES,
                    LoggingLevelLoadListener.forDedicatedServer(),
                    false,
                    new NotificationManager(),
                    DEFAULT_MIN_REKEY_TIME_MS
            );
            this.readyLatch = readyLatch;
        }

        @Override
        protected boolean initServer() {
            setPlayerList(new PlayerList(this, registries(), playerDataStorage, new EmptyNotificationService()) {});
            Gizmos.withCollector(GizmoCollector.NOOP);
            loadLevel();
            readyLatch.countDown();
            return true;
        }

        @Override public LevelBasedPermissionSet operatorUserPermissions() { return LevelBasedPermissionSet.OWNER; }
        @Override public PermissionSet getFunctionCompilationPermissions() { return LevelBasedPermissionSet.OWNER; }
        @Override public boolean shouldRconBroadcast() { return false; }
        @Override protected SampleLogger getTickTimeLogger() { return sampleLogger; }
        @Override public boolean isTickTimeLoggingEnabled() { return false; }
        @Override public SystemReport fillServerSystemReport(SystemReport report) { return report; }
        @Override public boolean isDedicatedServer() { return true; }
        @Override public int getRateLimitPacketsPerSecond() { return 0; }
        @Override public int getCommandSpamThresholdSeconds() { return 0; }
        @Override public int getChatSpamThresholdSeconds() { return 0; }
        @Override public boolean useNativeTransport() { return false; }
        @Override public boolean isPublished() { return false; }
        @Override public boolean shouldInformAdmins() { return false; }
        @Override public boolean isSingleplayerOwner(NameAndId profile) { return false; }
        @Override public int getMaxPlayers() { return 0; }
    }
}
