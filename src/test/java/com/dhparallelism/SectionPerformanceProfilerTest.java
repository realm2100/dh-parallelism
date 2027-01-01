package com.dhparallelism;

import com.dhparallelism.compiler.BiomeTreeCompiler;
import com.dhparallelism.compiler.DensityGlslCompiler;
import com.dhparallelism.compiler.LandmarkStructureCompiler;
import com.dhparallelism.compiler.MaterialRuleGlslCompiler;
import com.dhparallelism.compiler.NoiseLayerTable;
import com.dhparallelism.compiler.RavineCarverPlanner;
import com.dhparallelism.compiler.WorldShaderAssembler;
import com.dhparallelism.config.DhParallelismConfig;
import com.dhparallelism.generator.GpuFrameGovernor;
import com.dhparallelism.generator.GpuLodWorldGenerator;
import com.dhparallelism.generator.VirtualLodCache;
import com.dhparallelism.generator.VirtualLodService;
import com.dhparallelism.stats.GenerationMetrics;
import com.dhparallelism.vulkan.GlslToSpirvCompiler;
import com.dhparallelism.vulkan.VulkanComputeContext;
import com.dhparallelism.vulkan.VulkanComputePipeline;
import com.mojang.authlib.GameProfile;
import com.mojang.authlib.services.ServicesKeySet;
import com.mojang.serialization.Lifecycle;
import com.seibel.distanthorizons.api.DhApi;
import com.seibel.distanthorizons.api.enums.config.EDhApiWorldCompressionMode;
import com.seibel.distanthorizons.api.enums.worldGeneration.EDhApiDistantGeneratorMode;
import com.seibel.distanthorizons.api.enums.worldGeneration.EDhApiWorldGenerationStep;
import com.seibel.distanthorizons.common.wrappers.DependencySetup;
import com.seibel.distanthorizons.common.wrappers.WrapperFactory;
import com.seibel.distanthorizons.common.wrappers.world.ServerLevelWrapper;
import com.seibel.distanthorizons.core.config.ConfigHandler;
import com.seibel.distanthorizons.core.dataObjects.fullData.sources.FullDataSourceV2;
import com.seibel.distanthorizons.core.dependencyInjection.SingletonInjector;
import com.seibel.distanthorizons.core.enums.EDhDirection;
import com.seibel.distanthorizons.core.pos.DhSectionPos;
import com.seibel.distanthorizons.core.wrapperInterfaces.IWrapperFactory;
import com.seibel.distanthorizons.core.wrapperInterfaces.minecraft.IMinecraftSharedWrapper;
import com.seibel.distanthorizons.core.wrapperInterfaces.modAccessor.IModChecker;
import com.seibel.distanthorizons.core.wrapperInterfaces.world.IServerLevelWrapper;
import it.unimi.dsi.fastutil.longs.LongArrayList;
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
import net.minecraft.world.level.biome.BiomeSource;
import net.minecraft.world.level.dimension.LevelStem;
import net.minecraft.world.level.gamerules.GameRules;
import net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator;
import net.minecraft.world.level.levelgen.NoiseGeneratorSettings;
import net.minecraft.world.level.levelgen.RandomState;
import net.minecraft.world.level.levelgen.WorldDimensions;
import net.minecraft.world.level.levelgen.WorldGenSettings;
import net.minecraft.world.level.levelgen.WorldOptions;
import net.minecraft.world.level.levelgen.presets.WorldPresets;
import net.minecraft.world.level.levelgen.structure.templatesystem.StructureTemplateManager;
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
import org.lwjgl.system.MemoryUtil;

import java.io.File;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.IntBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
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
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Comprehensive per-section performance profiler across every stage of DH Parallelism's
 * generator, compiler, Vulkan compute shader, host pre-dispatch prep, readback/LZ4/cache,
 * materialization, overlay compositing, and runtime/compile-time configuration options.
 *
 * <p>Run via:
 * <pre>
 *   ./gradlew test --tests com.dhparallelism.SectionPerformanceProfilerTest
 * </pre>
 */
@Tag("benchmark")
@TestMethodOrder(MethodOrderer.OrderAnnotation.class)
public class SectionPerformanceProfilerTest {
    private static final long TEST_SEED = 123456789012345L;

    private static Path tempRoot;
    private static ProfilerServer server;
    private static LevelStorageSource.LevelStorageAccess storageAccess;
    private static VulkanComputeContext vulkan;

    private static final Map<ResourceKey<Level>, DimContext> DIMS = new LinkedHashMap<>();

    private record DimContext(
            String id,
            String label,
            ServerLevel level,
            ServerLevelWrapper levelWrapper,
            NoiseGeneratorSettings settings,
            RandomState randomState,
            BiomeSource biomeSource,
            boolean hasSkyLight,
            boolean hasCeiling,
            StructureTemplateManager templateManager
    ) {}

    @BeforeAll
    static void setup() throws Exception {
        SharedConstants.tryDetectVersion();
        Bootstrap.bootStrap();

        tempRoot = Files.createTempDirectory("dhp-section-profiler-");
        Files.createDirectories(tempRoot.resolve("config"));
        initDhServerSingletons(tempRoot.toFile());
        ConfigHandler.tryRunFirstTimeSetup();

        LevelStorageSource storageSource = LevelStorageSource.createDefault(tempRoot.resolve("worlds"));
        storageAccess = storageSource.createAccess("prof_world");
        PackRepository packRepo = ServerPacksSource.createPackRepository(storageAccess);

        CountDownLatch ready = new CountDownLatch(1);
        server = MinecraftServer.spin(thread -> ProfilerServer.create(thread, storageAccess, packRepo, TEST_SEED, ready));
        assertTrue(ready.await(90, TimeUnit.SECONDS), "Headless MC 26.4 ProfilerServer failed to boot within 90s");

        long tVk = System.nanoTime();
        vulkan = VulkanComputeContext.create(-1);
        double vkInitMs = (System.nanoTime() - tVk) / 1e6;

        for (ResourceKey<Level> key : List.of(Level.OVERWORLD, Level.NETHER, Level.END)) {
            ServerLevel level = server.getLevel(key);
            assertNotNull(level);
            ServerLevelWrapper wrapper = ServerLevelWrapper.getWrapper(level);
            NoiseBasedChunkGenerator noiseGen = (NoiseBasedChunkGenerator) level.getChunkSource().getGenerator();
            String label = key == Level.OVERWORLD ? "Overworld" : (key == Level.NETHER ? "Nether" : "End");
            DIMS.put(key, new DimContext(
                    key.identifier().toString(),
                    label,
                    level,
                    wrapper,
                    noiseGen.generatorSettings().value(),
                    level.getChunkSource().randomState(),
                    noiseGen.getBiomeSource(),
                    wrapper.hasSkyLight(),
                    wrapper.hasCeiling(),
                    level.getStructureTemplateManager()
            ));
        }

        System.out.println("\n=========================================================================================================================");
        System.out.println("  DH PARALLELISM — COMPREHENSIVE PER-SECTION PERFORMANCE PROFILER");
        System.out.println("=========================================================================================================================");
        System.out.printf(Locale.ROOT, "  CPU        : %d logical threads%n", Runtime.getRuntime().availableProcessors());
        System.out.printf(Locale.ROOT, "  Vulkan GPU : %s (%s, lowPrio=%s, init=%.1f ms)%n",
                vulkan.getDeviceName(),
                VulkanComputeContext.deviceTypeName(vulkan.getDeviceType()),
                vulkan.isLowGlobalPriorityEnabled(),
                vkInitMs);
        System.out.printf(Locale.ROOT, "  Seed       : %d (MC 26.4 Normal Overworld, Nether, End)%n", TEST_SEED);
        System.out.println("=========================================================================================================================\n");
    }

    @AfterAll
    static void teardown() throws Exception {
        if (vulkan != null) {
            vulkan.close();
            vulkan = null;
        }
        if (server != null) {
            server.halt(true);
            server = null;
        }
        if (storageAccess != null) {
            try { storageAccess.close(); } catch (Exception ignored) {}
            storageAccess = null;
        }
        if (tempRoot != null && Files.exists(tempRoot)) {
            try (Stream<Path> walk = Files.walk(tempRoot)) {
                walk.sorted(Comparator.reverseOrder()).forEach(p -> {
                    try { Files.deleteIfExists(p); } catch (IOException ignored) {}
                });
            }
        }
    }

    // =========================================================================
    // SUITE 1: Startup / World-Load Compilation Pipeline Breakdown
    // =========================================================================

    @Test
    @Order(1)
    void profile01_startupCompilationPipeline() {
        System.out.println("=== [SUITE 1] STARTUP & SHADER COMPILATION PIPELINE BREAKDOWN ===");
        System.out.printf(Locale.ROOT,
                "%-10s | %-28s | %9s | %-42s%n",
                "Dimension", "Stage", "Time (ms)", "Details");
        System.out.println("-----------|------------------------------|-----------|-------------------------------------------");

        DhParallelismConfig fullCfg = new DhParallelismConfig();

        for (DimContext dim : DIMS.values()) {
            long t0 = System.nanoTime();
            NoiseLayerTable nt = new NoiseLayerTable();
            BiomeTreeCompiler.CompiledBiomes biomes = BiomeTreeCompiler.compile(dim.biomeSource);
            double biomeMs = elapsedMs(t0);

            long t1 = System.nanoTime();
            DensityGlslCompiler dc = new DensityGlslCompiler(dim.randomState, nt);
            DensityGlslCompiler.CompiledRouter router = dc.compile(dim.settings.noiseRouter());
            double densityMs = elapsedMs(t1);

            // Material rules only
            long t2a = System.nanoTime();
            NoiseLayerTable ntMatOnly = new NoiseLayerTable();
            MaterialRuleGlslCompiler.compile(
                    dim.settings, dim.randomState, ntMatOnly, dim.biomeSource, biomes,
                    true, false, false, dim.level.registryAccess(), dim.templateManager, false);
            double matOnlyMs = elapsedMs(t2a);

            // Material rules + deterministic features + snow (no landmarks)
            long t2b = System.nanoTime();
            NoiseLayerTable ntMatFeat = new NoiseLayerTable();
            MaterialRuleGlslCompiler.compile(
                    dim.settings, dim.randomState, ntMatFeat, dim.biomeSource, biomes,
                    true, true, true, dim.level.registryAccess(), dim.templateManager, false);
            double matFeatMs = elapsedMs(t2b);

            // Material rules + features + snow + landmarks
            long t2c = System.nanoTime();
            MaterialRuleGlslCompiler.CompiledMaterials mats = MaterialRuleGlslCompiler.compile(
                    dim.settings, dim.randomState, nt, dim.biomeSource, biomes,
                    true, true, true, dim.level.registryAccess(), dim.templateManager, true);
            double matFullMs = elapsedMs(t2c);

            long t3 = System.nanoTime();
            RavineCarverPlanner.CompiledRavines ravines = RavineCarverPlanner.compile(
                    dim.settings, dim.randomState, dim.biomeSource, biomes, true);
            double ravineMs = elapsedMs(t3);

            long t4 = System.nanoTime();
            WorldShaderAssembler.CompiledDimensionShader assembled = WorldShaderAssembler.assemble(
                    dim.settings, dim.randomState, dim.biomeSource,
                    dim.hasSkyLight, dim.hasCeiling, fullCfg,
                    dim.level.registryAccess(), dim.templateManager);
            double assembleMs = elapsedMs(t4);

            System.out.printf(Locale.ROOT, "%-10s | %-28s | %9.2f | biomes=%d, rTreeInts=%d%n",
                    dim.label, "1. BiomeTreeCompiler", biomeMs, biomes.biomePalette().size(), biomes.rTreeBufferData().length);
            System.out.printf(Locale.ROOT, "%-10s | %-28s | %9.2f | octaves=%d, cellGrid=%s, cellAux=%s%n",
                    dim.label, "2. DensityGlslCompiler", densityMs, nt.getOctaveCount(), router.hasCellGrid(), router.hasCellAux());
            System.out.printf(Locale.ROOT, "%-10s | %-28s | %9.2f | material rules AST only%n",
                    dim.label, "3a. MaterialRule (rules only)", matOnlyMs);
            System.out.printf(Locale.ROOT, "%-10s | %-28s | %9.2f | +detFeatures+snow delta=+%.2f ms%n",
                    dim.label, "3b. MaterialRule (+features)", matFeatMs, matFeatMs - matOnlyMs);
            int tmplCnt = mats.landmarks() != null ? mats.landmarks().templateCount() : 0;
            int atlasKb = mats.landmarks() != null ? (mats.landmarks().atlasData().length * 4) / 1024 : 0;
            System.out.printf(Locale.ROOT, "%-10s | %-28s | %9.2f | +landmarks delta=+%.2f ms (%d tmpls, %d KB)%n",
                    dim.label, "3c. MaterialRule (+landmarks)", matFullMs, matFullMs - matFeatMs, tmplCnt, atlasKb);
            System.out.printf(Locale.ROOT, "%-10s | %-28s | %9.2f | active=%s%n",
                    dim.label, "4. RavineCarverPlanner", ravineMs, ravines != null);
            System.out.printf(Locale.ROOT, "%-10s | %-28s | %9.2f | fine=%d chars, coarse=%d chars%n",
                    dim.label, "5. WorldShaderAssembler(all)", assembleMs,
                    assembled.glslSource().length(),
                    assembled.hasCoarseShader() ? assembled.coarseGlslSource().length() : 0);

            int[] permData = assembled.noiseTable().buildPermTableArray();
            int[] biomeTreeData = assembled.biomes().rTreeBufferData();
            int[] clayBandsData = assembled.materials().clayBandBlockIds();

            for (GlslToSpirvCompiler.OptLevel opt : GlslToSpirvCompiler.OptLevel.values()) {
                long tsFine = System.nanoTime();
                ByteBuffer spvFine = GlslToSpirvCompiler.compileUncached(
                        assembled.glslSource(), "prof_" + dim.label + "_fine_" + opt.name() + ".comp", opt);
                double spvFineMs = elapsedMs(tsFine);
                int spvFineBytes = spvFine.remaining();

                long tpFine = System.nanoTime();
                try (VulkanComputePipeline pipe = new VulkanComputePipeline(
                        vulkan, spvFine, permData, biomeTreeData, clayBandsData,
                        assembled.structureAtlasData(), assembled.maxStructurePieceInts(),
                        3, 64, 16, assembled.maxRunsPerColumn(), assembled.paramsBufferInts()
                )) {
                    double vkPipeMs = elapsedMs(tpFine);
                    System.out.printf(Locale.ROOT, "%-10s | %-28s | %9.2f | SPIR-V=%d B | vkPipeline=%.2f ms (maxRuns=%d)%n",
                            dim.label, "6. Shaderc Fine (" + opt.name() + ")", spvFineMs, spvFineBytes, vkPipeMs, assembled.maxRunsPerColumn());
                } finally {
                    MemoryUtil.memFree(spvFine);
                }

                if (assembled.hasCoarseShader()) {
                    long tsCoarse = System.nanoTime();
                    ByteBuffer spvCoarse = GlslToSpirvCompiler.compileUncached(
                            assembled.coarseGlslSource(), "prof_" + dim.label + "_coarse_" + opt.name() + ".comp", opt);
                    double spvCoarseMs = elapsedMs(tsCoarse);
                    int spvCoarseBytes = spvCoarse.remaining();

                    long tpCoarse = System.nanoTime();
                    try (VulkanComputePipeline pipe = new VulkanComputePipeline(
                            vulkan, spvCoarse, permData, biomeTreeData, clayBandsData,
                            assembled.coarseStructureAtlasData(), assembled.coarseMaxStructurePieceInts(),
                            2, 64, 16, assembled.coarseMaxRunsPerColumn(), assembled.paramsBufferInts()
                    )) {
                        double vkPipeMs = elapsedMs(tpCoarse);
                        System.out.printf(Locale.ROOT, "%-10s | %-28s | %9.2f | SPIR-V=%d B | vkPipeline=%.2f ms (maxRuns=%d)%n",
                                dim.label, "7. Shaderc Coarse (" + opt.name() + ")", spvCoarseMs, spvCoarseBytes, vkPipeMs, assembled.coarseMaxRunsPerColumn());
                    } finally {
                        MemoryUtil.memFree(spvCoarse);
                    }
                }
            }
            System.out.println("-----------|------------------------------|-----------|-------------------------------------------");
        }
        System.out.println();
    }
    // SUITE 2: Host Pre-Dispatch Preparation Breakdown (CPU Side)
    // =========================================================================

    @Test
    @Order(2)
    void profile02_hostPreDispatchBreakdown() {
        System.out.println("=== [SUITE 2] HOST PRE-DISPATCH PREPARATION BREAKDOWN (COLD vs WARM REGION CACHES) ===");
        System.out.printf(Locale.ROOT,
                "%-10s | %-3s | %-34s | %10s | %10s | %-24s%n",
                "Dimension", "LOD", "Host Prep Section (16-tile batch)", "Cold (ms)", "Warm (ms)", "Notes / Output Count");
        System.out.println("-----------|-----|------------------------------------|------------|------------|-------------------------");

        DhParallelismConfig fullCfg = new DhParallelismConfig();

        for (DimContext dim : DIMS.values()) {
            WorldShaderAssembler.CompiledDimensionShader compiled = WorldShaderAssembler.assemble(
                    dim.settings, dim.randomState, dim.biomeSource,
                    dim.hasSkyLight, dim.hasCeiling, fullCfg,
                    dim.level.registryAccess(), dim.templateManager);

            int octCount = Math.max(1, compiled.noiseTable().getOctaveCount());
            IntBuffer paramsScratch = ByteBuffer.allocateDirect(compiled.paramsBufferInts() * 4).asIntBuffer();
            IntBuffer piecesScratch = ByteBuffer.allocateDirect(Math.max(64, compiled.maxStructurePieceInts()) * 4).asIntBuffer();

            int[] details = dim.label.equals("Overworld") ? new int[]{0, 1, 2, 3, 4} : new int[]{0, 2, 4};

            // Measure writeOctavePhases once
            int phaseIters = 200;
            long tpStart = System.nanoTime();
            for (int it = 0; it < phaseIters; it++) {
                for (int t = 0; t < 16; t++) {
                    compiled.noiseTable().writeOctavePhases(paramsScratch, WorldShaderAssembler.PARAMS_HEADER_INTS + t * octCount * 4,
                            it * 1024 + t * 64, t * 64);
                }
            }
            double phaseBatchMs = elapsedMs(tpStart) / phaseIters;
            System.out.printf(Locale.ROOT, "%-10s | %-3s | %-34s | %10.4f | %10.4f | %d octaves x 16 tiles%n",
                    dim.label, "ALL", "NoiseLayerTable.writeOctavePhases", phaseBatchMs, phaseBatchMs, octCount);

            int baseCursor = 300_000;
            for (int detail : details) {
                int step = 1 << detail;
                int[] ox = new int[16];
                int[] oz = new int[16];
                int[] steps = new int[16];
                int originX = baseCursor + detail * 200_000;
                int originZ = -150_000 + detail * 100_000;
                for (int t = 0; t < 16; t++) {
                    ox[t] = originX + (t % 4) * 64 * step;
                    oz[t] = originZ + (t / 4) * 64 * step;
                    steps[t] = step;
                }

                // Landmarks
                var lm = compiled.landmarks();
                if (lm != null) {
                    int[] masks;
                    String[] maskNames;
                    if (dim.label.equals("Overworld")) {
                        masks = new int[]{
                                LandmarkStructureCompiler.MASK_OVERWORLD_LANDMARKS,
                                LandmarkStructureCompiler.MASK_VILLAGES,
                                LandmarkStructureCompiler.MASK_OVERWORLD_LANDMARKS | LandmarkStructureCompiler.MASK_VILLAGES
                        };
                        maskNames = new String[]{"Landmarks (Major only)", "Landmarks (Villages only)", "Landmarks (Major + Villages)"};
                    } else if (dim.label.equals("Nether")) {
                        masks = new int[]{LandmarkStructureCompiler.MASK_NETHER_LANDMARKS};
                        maskNames = new String[]{"Landmarks (Fortress + Bastion)"};
                    } else {
                        masks = new int[]{LandmarkStructureCompiler.MASK_END_LANDMARKS};
                        maskNames = new String[]{"Landmarks (End Cities + Ships)"};
                    }

                    for (int mi = 0; mi < masks.length; mi++) {
                        int mask = masks[mi];
                        // Use distinct untouched coordinates per mask so cold cache is genuinely cold!
                        int[] mOx = new int[16];
                        int[] mOz = new int[16];
                        int shift = mi * 400_000 + 800_000;
                        for (int t = 0; t < 16; t++) {
                            mOx[t] = ox[t] + shift;
                            mOz[t] = oz[t] - shift;
                        }
                        int[] metaW = new int[16];
                        long tc0 = System.nanoTime();
                        for (int t = 0; t < 16; t++) {
                            lm.prewarmTileRegions(mOx[t], mOz[t], step, 64, mask);
                        }
                        lm.writeBatchPieces(piecesScratch, mOx, mOz, steps, 64, 16, mask, metaW);
                        double coldMs = elapsedMs(tc0);

                        int totalPieces = 0;
                        for (int w : metaW) totalPieces += (w >>> 16) & 0xFFFF;

                        int warmIters = 20;
                        long tw0 = System.nanoTime();
                        for (int it = 0; it < warmIters; it++) {
                            lm.writeBatchPieces(piecesScratch, mOx, mOz, steps, 64, 16, mask, metaW);
                        }
                        double warmMs = elapsedMs(tw0) / warmIters;

                        System.out.printf(Locale.ROOT, "%-10s | D%-2d | %-34s | %10.2f | %10.4f | pieces=%d%n",
                                dim.label, detail, maskNames[mi], coldMs, warmMs, totalPieces);
                    }
                }

                // Ravines (Detail 0..2 only)
                var rav = compiled.ravines();
                if (rav != null && detail <= 2) {
                    int[] rOx = new int[16];
                    int[] rOz = new int[16];
                    for (int t = 0; t < 16; t++) {
                        rOx[t] = ox[t] + 1_600_000;
                        rOz[t] = oz[t] + 1_600_000;
                    }
                    long tc0 = System.nanoTime();
                    for (int t = 0; t < 16; t++) {
                        rav.prewarmTileRegions(rOx[t], rOz[t], step, 64, true);
                    }
                    int segs = rav.writeBatchRavines(piecesScratch, compiled.ravineDataBaseInts(),
                            rOx, rOz, steps, 64, 16, 16, true);
                    double coldMs = elapsedMs(tc0);

                    int warmIters = 20;
                    long tw0 = System.nanoTime();
                    for (int it = 0; it < warmIters; it++) {
                        rav.writeBatchRavines(piecesScratch, compiled.ravineDataBaseInts(),
                                rOx, rOz, steps, 64, 16, 16, true);
                    }
                    double warmMs = elapsedMs(tw0) / warmIters;

                    System.out.printf(Locale.ROOT, "%-10s | D%-2d | %-34s | %10.2f | %10.4f | segments=%d%n",
                            dim.label, detail, "RavineCarverPlanner (8x8 reg)", coldMs, warmMs, segs);
                }
            }
            System.out.println("-----------|-----|------------------------------------|------------|------------|-------------------------");
        }
        System.out.println();
    }
    // SUITE 3: Runtime Option / Feature Toggle Matrix (ON vs OFF)
    // =========================================================================

    @Test
    @Order(3)
    void profile03_runtimeFeatureToggleMatrix() {
        System.out.println("=== [SUITE 3] RUNTIME FEATURE TOGGLE MATRIX (GPU TIME FOR 256 SECTIONS = 16x16 TILES) ===");
        DhParallelismConfig fullCfg = new DhParallelismConfig();
        DimContext ow = DIMS.get(Level.OVERWORLD);

        WorldShaderAssembler.CompiledDimensionShader compiled = WorldShaderAssembler.assemble(
                ow.settings, ow.randomState, ow.biomeSource,
                ow.hasSkyLight, ow.hasCeiling, fullCfg,
                ow.level.registryAccess(), ow.templateManager);

        ByteBuffer fineSpv = GlslToSpirvCompiler.compileComputeShader(compiled.glslSource(), "prof3_ow_fine.comp");
        ByteBuffer coarseSpv = GlslToSpirvCompiler.compileComputeShader(compiled.coarseGlslSource(), "prof3_ow_coarse.comp");

        try (VulkanComputePipeline finePipe = buildPipeline(compiled, fineSpv, false, 2);
             VulkanComputePipeline coarsePipe = buildPipeline(compiled, coarseSpv, true, 2)) {

            // Pre-warm regions for the benchmark coordinates so we measure pure GPU + warm host dispatch
            int batches = 16; // 256 sections
            for (int detail : new int[]{0, 1, 2, 3}) {
                int step = 1 << detail;
                for (int b = 0; b < batches; b++) {
                    int baseOx = b * 4 * 64 * step;
                    for (int t = 0; t < 16; t++) {
                        int tx = baseOx + (t % 4) * 64 * step;
                        int tz = (t / 4) * 64 * step;
                        if (compiled.landmarks() != null) {
                            compiled.landmarks().prewarmTileRegions(tx, tz, step, 64, LandmarkStructureCompiler.MASK_ALL);
                        }
                        if (compiled.ravines() != null && detail <= 2) {
                            compiled.ravines().prewarmTileRegions(tx, tz, step, 64, true);
                        }
                    }
                }
            }

            // Feature flag bit layout (GpuLodWorldGenerator.currentFeatureFlags):
            // bit0=1 (use flags), bit1=2 (trees), bit2=4 (snow/ice), bit3=8 (iceFeatures),
            // bit4=16 (foliage), bit5=32 (landmarks), bit6=64 (lakes), bit7=128 (ravines)
            record ToggleCase(String name, int flags, int landmarkMask, boolean ravines) {}
            int ALL_FLAGS = 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128;
            int OW_LM = LandmarkStructureCompiler.MASK_OVERWORLD_LANDMARKS;
            int VIL_LM = LandmarkStructureCompiler.MASK_VILLAGES;
            int ALL_LM = OW_LM | VIL_LM;

            List<ToggleCase> cases = List.of(
                    new ToggleCase("ALL OFF (bare terrain+materials)", 1, 0, false),
                    new ToggleCase("+ Trees ONLY", 1 | 2, 0, false),
                    new ToggleCase("+ Snow & Ice ONLY", 1 | 4, 0, false),
                    new ToggleCase("+ Ice Features ONLY", 1 | 8, 0, false),
                    new ToggleCase("+ Surface Foliage ONLY", 1 | 16, 0, false),
                    new ToggleCase("+ Surface Lakes ONLY", 1 | 64, 0, false),
                    new ToggleCase("+ Surface Ravines ONLY", 1 | 128, 0, true),
                    new ToggleCase("+ Major Landmarks ONLY", 1 | 32, OW_LM, false),
                    new ToggleCase("+ Villages ONLY", 1 | 32, VIL_LM, false),
                    new ToggleCase("+ All Structures (Major+Villages)", 1 | 32, ALL_LM, false),
                    new ToggleCase("ALL ON (Default Config)", ALL_FLAGS, ALL_LM, true),
                    new ToggleCase("ALL ON minus Trees", ALL_FLAGS & ~2, ALL_LM, true),
                    new ToggleCase("ALL ON minus Snow & Ice", ALL_FLAGS & ~4, ALL_LM, true),
                    new ToggleCase("ALL ON minus Ice Features", ALL_FLAGS & ~8, ALL_LM, true),
                    new ToggleCase("ALL ON minus Surface Foliage", ALL_FLAGS & ~16, ALL_LM, true),
                    new ToggleCase("ALL ON minus Surface Lakes", ALL_FLAGS & ~64, ALL_LM, true),
                    new ToggleCase("ALL ON minus Surface Ravines", ALL_FLAGS & ~128, ALL_LM, false),
                    new ToggleCase("ALL ON minus Villages", ALL_FLAGS, OW_LM, true),
                    new ToggleCase("ALL ON minus All Structures", ALL_FLAGS & ~32, 0, true)
            );

            System.out.printf(Locale.ROOT,
                    "%-34s | %10s | %10s | %10s | %10s | %10s%n",
                    "Overworld Option Config", "D0 (Fine)", "D1 (Fine)", "D2 (Fine)", "D3 (Fine)", "D3 (Coarse)");
            System.out.println("-----------------------------------|------------|------------|------------|------------|------------");

            double[] baseOff = new double[5];
            for (int ci = 0; ci < cases.size(); ci++) {
                ToggleCase tc = cases.get(ci);
                double d0 = measureGpuBatchMs(finePipe, compiled, 0, batches, tc.flags, tc.landmarkMask, tc.ravines, false);
                double d1 = measureGpuBatchMs(finePipe, compiled, 1, batches, tc.flags, tc.landmarkMask, tc.ravines, false);
                double d2 = measureGpuBatchMs(finePipe, compiled, 2, batches, tc.flags, tc.landmarkMask, tc.ravines, false);
                double d3f = measureGpuBatchMs(finePipe, compiled, 3, batches, tc.flags, tc.landmarkMask, false, false);
                double d3c = measureGpuBatchMs(coarsePipe, compiled, 3, batches, tc.flags, tc.landmarkMask, false, true);
                if (ci == 0) {
                    baseOff = new double[]{d0, d1, d2, d3f, d3c};
                }
                System.out.printf(Locale.ROOT,
                        "%-34s | %7.2f ms | %7.2f ms | %7.2f ms | %7.2f ms | %7.2f ms%n",
                        tc.name, d0, d1, d2, d3f, d3c);
            }
            System.out.printf(Locale.ROOT,
                    "  (Baseline ALL OFF per-section: D0=%.3f ms, D1=%.3f ms, D2=%.3f ms, D3-Fine=%.3f ms, D3-Coarse=%.3f ms)%n%n",
                    baseOff[0] / 256.0, baseOff[1] / 256.0, baseOff[2] / 256.0, baseOff[3] / 256.0, baseOff[4] / 256.0);
        } finally {
            MemoryUtil.memFree(fineSpv);
            MemoryUtil.memFree(coarseSpv);
        }

        // Also profile Nether & End runtime toggles (ALL OFF vs Trees/Fungi/Chorus vs Lakes/Deltas vs Structures vs ALL ON)
        for (ResourceKey<Level> key : List.of(Level.NETHER, Level.END)) {
            DimContext dim = DIMS.get(key);
            WorldShaderAssembler.CompiledDimensionShader comp = WorldShaderAssembler.assemble(
                    dim.settings, dim.randomState, dim.biomeSource,
                    dim.hasSkyLight, dim.hasCeiling, fullCfg,
                    dim.level.registryAccess(), dim.templateManager);
            ByteBuffer fSpv = GlslToSpirvCompiler.compileComputeShader(comp.glslSource(), "prof3_" + dim.label + "_fine.comp");
            ByteBuffer cSpv = GlslToSpirvCompiler.compileComputeShader(comp.coarseGlslSource(), "prof3_" + dim.label + "_coarse.comp");
            try (VulkanComputePipeline fPipe = buildPipeline(comp, fSpv, false, 2);
                 VulkanComputePipeline cPipe = buildPipeline(comp, cSpv, true, 2)) {
                int mask = key == Level.NETHER ? LandmarkStructureCompiler.MASK_NETHER_LANDMARKS : LandmarkStructureCompiler.MASK_END_LANDMARKS;
                int batches = 16;
                for (int detail : new int[]{0, 2, 3}) {
                    int step = 1 << detail;
                    for (int b = 0; b < batches; b++) {
                        int baseOx = (key == Level.END ? 2048 : 0) + b * 4 * 64 * step;
                        for (int t = 0; t < 16; t++) {
                            if (comp.landmarks() != null) {
                                comp.landmarks().prewarmTileRegions(baseOx + (t % 4) * 64 * step, (t / 4) * 64 * step, step, 64, mask);
                            }
                        }
                    }
                }
                int originOffset = (key == Level.END) ? 2048 : 0;
                int ALL = 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128;
                System.out.printf(Locale.ROOT,
                        "%-34s | %10s | %10s | %10s | %10s%n",
                        dim.label + " Option Config (256 sec)", "D0 (Fine)", "D2 (Fine)", "D3 (Fine)", "D3 (Coarse)");
                System.out.println("-----------------------------------|------------|------------|------------|------------");
                Object[][] rows = {
                        {"ALL OFF (bare terrain)", 1, 0},
                        {"+ Trees/Fungi/Chorus ONLY", 1 | 2, 0},
                        {"+ Surface Foliage ONLY", 1 | 16, 0},
                        {"+ Surface Lakes/Deltas ONLY", 1 | 64, 0},
                        {"+ Structures ONLY", 1 | 32, mask},
                        {"ALL ON (Default Config)", ALL, mask}
                };
                for (Object[] row : rows) {
                    String name = (String) row[0];
                    int fl = (int) row[1];
                    int lmMask = (int) row[2];
                    double d0 = measureGpuBatchMsAt(fPipe, comp, originOffset, 0, batches, fl, lmMask, false, false);
                    double d2 = measureGpuBatchMsAt(fPipe, comp, originOffset, 2, batches, fl, lmMask, false, false);
                    double d3f = measureGpuBatchMsAt(fPipe, comp, originOffset, 3, batches, fl, lmMask, false, false);
                    double d3c = measureGpuBatchMsAt(cPipe, comp, originOffset, 3, batches, fl, lmMask, false, true);
                    System.out.printf(Locale.ROOT, "%-34s | %7.2f ms | %7.2f ms | %7.2f ms | %7.2f ms%n",
                            name, d0, d2, d3f, d3c);
                }
                System.out.println();
            } finally {
                MemoryUtil.memFree(fSpv);
                MemoryUtil.memFree(cSpv);
            }
        }
    }

    // =========================================================================
    // SUITE 4: Compile-Time Stripping, Shaderc OptLevel, Coarse vs Fine, Batch Size
    // =========================================================================

    @Test
    @Order(4)
    void profile04_compileTimeVariantsOptLevelsAndBatchScaling() {
        System.out.println("=== [SUITE 4A] SHADERC OPT LEVEL (ZERO vs SIZE vs PERFORMANCE) — GPU RUNTIME (256 SECTIONS, OVERWORLD) ===");
        DhParallelismConfig fullCfg = new DhParallelismConfig();
        DimContext ow = DIMS.get(Level.OVERWORLD);
        WorldShaderAssembler.CompiledDimensionShader fullComp = WorldShaderAssembler.assemble(
                ow.settings, ow.randomState, ow.biomeSource,
                ow.hasSkyLight, ow.hasCeiling, fullCfg,
                ow.level.registryAccess(), ow.templateManager);
        int ALL_FLAGS = 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128;
        int ALL_LM = LandmarkStructureCompiler.MASK_OVERWORLD_LANDMARKS | LandmarkStructureCompiler.MASK_VILLAGES;

        // Prewarm benchmark coords
        for (int detail : new int[]{0, 1, 2, 3, 4}) {
            int step = 1 << detail;
            for (int b = 0; b < 16; b++) {
                int baseOx = b * 4 * 64 * step;
                for (int t = 0; t < 16; t++) {
                    fullComp.landmarks().prewarmTileRegions(baseOx + (t % 4) * 64 * step, (t / 4) * 64 * step, step, 64, ALL_LM);
                    if (detail <= 2) {
                        fullComp.ravines().prewarmTileRegions(baseOx + (t % 4) * 64 * step, (t / 4) * 64 * step, step, 64, true);
                    }
                }
            }
        }

        System.out.printf(Locale.ROOT,
                "%-22s | %10s | %10s | %10s | %10s | %10s | %10s%n",
                "Shaderc OptLevel", "D0 (Fine)", "D1 (Fine)", "D2 (Fine)", "D3 (Fine)", "D3(Coarse)", "D4(Coarse)");
        System.out.println("-----------------------|------------|------------|------------|------------|------------|------------");
        for (GlslToSpirvCompiler.OptLevel opt : GlslToSpirvCompiler.OptLevel.values()) {
            ByteBuffer fSpv = GlslToSpirvCompiler.compileUncached(fullComp.glslSource(), "prof4_f_" + opt.name() + ".comp", opt);
            ByteBuffer cSpv = GlslToSpirvCompiler.compileUncached(fullComp.coarseGlslSource(), "prof4_c_" + opt.name() + ".comp", opt);
            try (VulkanComputePipeline fPipe = buildPipeline(fullComp, fSpv, false, 2);
                 VulkanComputePipeline cPipe = buildPipeline(fullComp, cSpv, true, 2)) {
                double d0 = measureGpuBatchMs(fPipe, fullComp, 0, 16, ALL_FLAGS, ALL_LM, true, false);
                double d1 = measureGpuBatchMs(fPipe, fullComp, 1, 16, ALL_FLAGS, ALL_LM, true, false);
                double d2 = measureGpuBatchMs(fPipe, fullComp, 2, 16, ALL_FLAGS, ALL_LM, true, false);
                double d3f = measureGpuBatchMs(fPipe, fullComp, 3, 16, ALL_FLAGS, ALL_LM, false, false);
                double d3c = measureGpuBatchMs(cPipe, fullComp, 3, 16, ALL_FLAGS, ALL_LM, false, true);
                double d4c = measureGpuBatchMs(cPipe, fullComp, 4, 16, ALL_FLAGS, ALL_LM, false, true);
                System.out.printf(Locale.ROOT, "%-22s | %7.2f ms | %7.2f ms | %7.2f ms | %7.2f ms | %7.2f ms | %7.2f ms%n",
                        opt.name(), d0, d1, d2, d3f, d3c, d4c);
            } finally {
                MemoryUtil.memFree(fSpv);
                MemoryUtil.memFree(cSpv);
            }
        }

        System.out.println("\n=== [SUITE 4B] COMPILE-TIME SHADER STRIPPING (REGISTER / SHARED-MEM / OCCUPANCY IMPACT, 256 SEC OVERWORLD) ===");
        System.out.printf(Locale.ROOT,
                "%-36s | %7s | %8s | %10s | %10s | %10s%n",
                "Compile-Time Shader Variant", "MaxRuns", "GLSL KB", "D0 (256s)", "D1 (256s)", "D2 (256s)");
        System.out.println("-------------------------------------|---------|----------|------------|------------|------------");

        record CompileVariant(String name, boolean matRules, boolean trees, boolean snow, boolean foliage,
                              boolean lakes, boolean ravines, boolean structs, boolean steep, int maxBatch) {}
        List<CompileVariant> variants = List.of(
                new CompileVariant("Full Production Shader (All ON)", true, true, true, true, true, true, true, true, 16),
                new CompileVariant("No Structures (maxRuns=16)", true, true, true, true, true, true, false, true, 16),
                new CompileVariant("No Structures & No Ravines", true, true, true, true, true, false, false, true, 16),
                new CompileVariant("No Structs/Ravines/Lakes", true, true, true, true, false, false, false, true, 16),
                new CompileVariant("No Structs/Ravines/Lakes/Features", true, false, false, false, false, false, false, true, 1),
                new CompileVariant("Terrain Only (No MaterialRules)", false, false, false, false, false, false, false, false, 1)
        );
        for (CompileVariant v : variants) {
            WorldShaderAssembler.CompiledDimensionShader vc = WorldShaderAssembler.assemble(
                    ow.settings, ow.randomState, ow.biomeSource, ow.hasSkyLight, ow.hasCeiling,
                    DhParallelismConfig.VERTICAL_SAMPLE_STEP, DhParallelismConfig.MAX_RUNS_PER_COLUMN, 16,
                    v.matRules, true, v.trees, v.snow, v.foliage, v.lakes, v.ravines, v.structs,
                    ow.level.registryAccess(), ow.templateManager, v.steep, true);
            // Note: maxBatch=16 forces compileFeatures & compileRavines in assemble(); for truly stripped variants use maxBatch=15
            if (v.maxBatch == 1) {
                vc = WorldShaderAssembler.assemble(
                        ow.settings, ow.randomState, ow.biomeSource, ow.hasSkyLight, ow.hasCeiling,
                        DhParallelismConfig.VERTICAL_SAMPLE_STEP, DhParallelismConfig.MAX_RUNS_PER_COLUMN, 15,
                        v.matRules, true, v.trees, v.snow, v.foliage, v.lakes, v.ravines, v.structs,
                        ow.level.registryAccess(), ow.templateManager, v.steep, true);
            }
            ByteBuffer spv = GlslToSpirvCompiler.compileComputeShader(vc.glslSource(), "prof4b_" + v.name.hashCode() + ".comp");
            int tilesPerDispatch = vc.maxBatchTiles();
            int dispatches = 256 / tilesPerDispatch; // ~240 or 256 sections, normalize to 256
            int totalSecs = dispatches * tilesPerDispatch;
            try (VulkanComputePipeline pipe = new VulkanComputePipeline(
                    vulkan, spv,
                    vc.noiseTable().buildPermTableArray(),
                    vc.biomes().rTreeBufferData(),
                    vc.materials().clayBandBlockIds(),
                    vc.structureAtlasData(),
                    vc.maxStructurePieceInts(),
                    2, 64, tilesPerDispatch, vc.maxRunsPerColumn(), vc.paramsBufferInts()
            )) {
                int fl = 1 | (v.trees ? 2 : 0) | (v.snow ? 4 : 0) | (v.trees ? 8 : 0)
                        | (v.foliage ? 16 : 0) | (v.structs ? 32 : 0) | (v.lakes ? 64 : 0) | (v.ravines ? 128 : 0);
                int lmMask = v.structs ? ALL_LM : 0;
                double d0 = measureGpuBatchMsFlexible(pipe, vc, 0, dispatches, tilesPerDispatch, fl, lmMask, v.ravines, false) * (256.0 / totalSecs);
                double d1 = measureGpuBatchMsFlexible(pipe, vc, 1, dispatches, tilesPerDispatch, fl, lmMask, v.ravines, false) * (256.0 / totalSecs);
                double d2 = measureGpuBatchMsFlexible(pipe, vc, 2, dispatches, tilesPerDispatch, fl, lmMask, v.ravines, false) * (256.0 / totalSecs);
                System.out.printf(Locale.ROOT, "%-36s | %7d | %6.1f KB | %7.2f ms | %7.2f ms | %7.2f ms%n",
                        v.name, vc.maxRunsPerColumn(), vc.glslSource().length() / 1024.0, d0, d1, d2);
            } finally {
                MemoryUtil.memFree(spv);
            }
        }

        System.out.println("\n=== [SUITE 4C] BATCH SIZE SCALING (1..16 TILES/DISPATCH — GPU EFFICIENCY & THROTTLE PRESET IMPACT) ===");
        ByteBuffer fSpv = GlslToSpirvCompiler.compileComputeShader(fullComp.glslSource(), "prof4c_ow_fine.comp");
        ByteBuffer cSpv = GlslToSpirvCompiler.compileComputeShader(fullComp.coarseGlslSource(), "prof4c_ow_coarse.comp");
        try (VulkanComputePipeline fPipe = buildPipeline(fullComp, fSpv, false, 2);
             VulkanComputePipeline cPipe = buildPipeline(fullComp, cSpv, true, 2)) {
            System.out.printf(Locale.ROOT,
                    "%-12s | %-14s | %11s | %11s | %11s | %11s%n",
                    "Tiles/Batch", "Preset Match", "D0 ms/sec", "D1 ms/sec", "D2 ms/sec", "D3C ms/sec");
            System.out.println("-------------|----------------|-----------|-----------|-----------|-----------");
            int[] batchSizes = {1, 2, 4, 8, 12, 16};
            String[] presetLabels = {"Single-tile", "SMOOTH (2)", "BALANCED (4)", "FAST (8)", "12-tile", "UNLIMITED (16)"};
            for (int i = 0; i < batchSizes.length; i++) {
                int bs = batchSizes[i];
                int nBatches = Math.max(8, 128 / bs);
                int totalSecs = nBatches * bs;
                double d0 = measureGpuBatchMsFlexible(fPipe, fullComp, 0, nBatches, bs, ALL_FLAGS, ALL_LM, true, false) / totalSecs;
                double d1 = measureGpuBatchMsFlexible(fPipe, fullComp, 1, nBatches, bs, ALL_FLAGS, ALL_LM, true, false) / totalSecs;
                double d2 = measureGpuBatchMsFlexible(fPipe, fullComp, 2, nBatches, bs, ALL_FLAGS, ALL_LM, true, false) / totalSecs;
                double d3c = measureGpuBatchMsFlexible(cPipe, fullComp, 3, nBatches, bs, ALL_FLAGS, ALL_LM, false, true) / totalSecs;
                System.out.printf(Locale.ROOT, "%-12d | %-14s | %8.4f ms | %8.4f ms | %8.4f ms | %8.4f ms%n",
                        bs, presetLabels[i], d0, d1, d2, d3c);
            }

            System.out.println("\n=== [SUITE 4D] FINE vs COARSE PIPELINE ACROSS DETAIL 0..12 (OVERWORLD, 256 SECTIONS) ===");
            System.out.printf(Locale.ROOT, "%-8s | %12s | %12s | %10s%n", "Detail", "Fine (ms)", "Coarse (ms)", "Speedup");
            System.out.println("---------|--------------|--------------|-----------");
            for (int d : new int[]{0, 1, 2, 3, 4, 6, 8, 12}) {
                double fMs = measureGpuBatchMs(fPipe, fullComp, d, 16, ALL_FLAGS, d <= 4 ? ALL_LM : 0, d <= 2, false);
                double cMs = measureGpuBatchMs(cPipe, fullComp, d, 16, ALL_FLAGS, d <= 4 ? ALL_LM : 0, false, true);
                System.out.printf(Locale.ROOT, "D%-7d | %9.2f ms | %9.2f ms | %8.2fx%n", d, fMs, cMs, fMs / Math.max(0.01, cMs));
            }
            System.out.println();
        } finally {
            MemoryUtil.memFree(fSpv);
            MemoryUtil.memFree(cSpv);
        }
    }

    // =========================================================================
    // SUITE 5: Internal GPU Compute Shader Stage-by-Stage Profiler
    // =========================================================================

    @Test
    @Order(5)
    void profile05_gpuShaderInternalStageBreakdown() {
        System.out.println("=== [SUITE 5] INTERNAL GPU COMPUTE SHADER STAGE-BY-STAGE BREAKDOWN (256 SECTIONS) ===");
        DhParallelismConfig fullCfg = new DhParallelismConfig();
        int ALL_FLAGS = 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128;

        // Profile Overworld Fine (D0=cellGrid, D1=coarseTopDown, D2=coarseTopDown), Overworld Coarse (D3),
        // Nether Fine (D0), and End Fine (D0)
        DimContext ow = DIMS.get(Level.OVERWORLD);
        WorldShaderAssembler.CompiledDimensionShader owComp = WorldShaderAssembler.assemble(
                ow.settings, ow.randomState, ow.biomeSource, ow.hasSkyLight, ow.hasCeiling, fullCfg,
                ow.level.registryAccess(), ow.templateManager);
        int owLm = LandmarkStructureCompiler.MASK_OVERWORLD_LANDMARKS | LandmarkStructureCompiler.MASK_VILLAGES;
        for (int detail : new int[]{0, 1, 2, 3}) {
            int step = 1 << detail;
            for (int b = 0; b < 16; b++) {
                int baseOx = b * 4 * 64 * step;
                for (int t = 0; t < 16; t++) {
                    owComp.landmarks().prewarmTileRegions(baseOx + (t % 4) * 64 * step, (t / 4) * 64 * step, step, 64, owLm);
                    if (detail <= 2) owComp.ravines().prewarmTileRegions(baseOx + (t % 4) * 64 * step, (t / 4) * 64 * step, step, 64, true);
                }
            }
        }

        profileShaderStages("Overworld Fine", owComp, owComp.glslSource(), new int[]{0, 1, 2}, 0, ALL_FLAGS, owLm, true, false);
        profileShaderStages("Overworld Coarse", owComp, owComp.coarseGlslSource(), new int[]{3, 4}, 0, ALL_FLAGS, owLm, false, true);

        DimContext ne = DIMS.get(Level.NETHER);
        WorldShaderAssembler.CompiledDimensionShader neComp = WorldShaderAssembler.assemble(
                ne.settings, ne.randomState, ne.biomeSource, ne.hasSkyLight, ne.hasCeiling, fullCfg,
                ne.level.registryAccess(), ne.templateManager);
        int neLm = LandmarkStructureCompiler.MASK_NETHER_LANDMARKS;
        for (int b = 0; b < 16; b++) {
            for (int t = 0; t < 16; t++) {
                neComp.landmarks().prewarmTileRegions(b * 256 + (t % 4) * 64, (t / 4) * 64, 1, 64, neLm);
            }
        }
        profileShaderStages("Nether Fine", neComp, neComp.glslSource(), new int[]{0, 2}, 0, ALL_FLAGS, neLm, false, false);

        DimContext end = DIMS.get(Level.END);
        WorldShaderAssembler.CompiledDimensionShader endComp = WorldShaderAssembler.assemble(
                end.settings, end.randomState, end.biomeSource, end.hasSkyLight, end.hasCeiling, fullCfg,
                end.level.registryAccess(), end.templateManager);
        int endLm = LandmarkStructureCompiler.MASK_END_LANDMARKS;
        for (int b = 0; b < 16; b++) {
            for (int t = 0; t < 16; t++) {
                endComp.landmarks().prewarmTileRegions(2048 + b * 256 + (t % 4) * 64, (t / 4) * 64, 1, 64, endLm);
            }
        }
        profileShaderStages("End Fine", endComp, endComp.glslSource(), new int[]{0, 2}, 2048, ALL_FLAGS, endLm, false, false);
    }

    private void profileShaderStages(
            String title,
            WorldShaderAssembler.CompiledDimensionShader compiled,
            String fullGlsl,
            int[] details,
            int originOffset,
            int flags,
            int lmMask,
            boolean ravines,
            boolean isCoarse
    ) {
        System.out.println("\n--- GPU Internal Stage Breakdown: " + title + " (256 sections = 16 dispatches x 16 tiles) ---");

        record StageDef(String name, String glsl) {}
        List<StageDef> stages = new ArrayList<>();

        // Stage 0: Null kernel (dispatch + sync + 1-uint write overhead)
        stages.add(new StageDef("S0: Dispatch & Sync Overhead",
                truncateMainAt(fullGlsl, "// 1. SINGLE call site for evalColumn2D",
                        "if (activeCol) { int idx = ((tileIdx * params.gridWidth + colZ) * params.gridWidth + colX) * INTS_PER_COL; outBuf.data[idx] = 1u; outBuf.data[idx+1] = uint(wx ^ wz); }")));

        // Stage 1: + 2D Column Noise (evalColumn2D + lakes pre-roll)
        stages.add(new StageDef("S1: + evalColumn2D (2D Noise)",
                truncateMainAt(fullGlsl, "// 2. SINGLE call site for evalCellCore3D + evalCellAux3D",
                        "if (activeCol) { int idx = ((tileIdx * params.gridWidth + colZ) * params.gridWidth + colX) * INTS_PER_COL; outBuf.data[idx] = 1u; outBuf.data[idx+1] = floatBitsToUint(useCellGrid ? s_cornerCol2D[0].prelimSurface : col2d.prelimSurface); }")));

        // Stage 2a: + 3D Density Core ONLY (force HAS_CELL_AUX=false, truncated at exact same marker as S2b)
        String ravMarker = fullGlsl.contains("// 2b. Surface-breaking Ravine / Canyon carving pass")
                ? "// 2b. Surface-breaking Ravine / Canyon carving pass"
                : "// Share surface heights across the 8x8 workgroup";
        String noAuxGlsl = fullGlsl.replace("const bool HAS_CELL_AUX = true;", "const bool HAS_CELL_AUX = false;");
        if (fullGlsl.contains("const bool HAS_CELL_AUX = true;")) {
            stages.add(new StageDef("S2a: + 3D Density Core (no Aux)",
                    truncateMainAt(noAuxGlsl, ravMarker,
                            "if (activeCol) { int idx = ((tileIdx * params.gridWidth + colZ) * params.gridWidth + colX) * INTS_PER_COL; outBuf.data[idx] = 1u; outBuf.data[idx+1] = uint(spanCount > 0 ? spanTop[spanCount-1] : 0); }")));
        }

        // Stage 2b: + 3D Density Core + Aux (noodle caves) + Trilinear Spans + Ravines
        if (fullGlsl.contains("// 2b. Surface-breaking Ravine / Canyon carving pass")) {
            stages.add(new StageDef("S2b: + 3D Aux (Noodles) + Spans",
                    truncateMainAt(fullGlsl, ravMarker,
                            "if (activeCol) { int idx = ((tileIdx * params.gridWidth + colZ) * params.gridWidth + colX) * INTS_PER_COL; outBuf.data[idx] = 1u; outBuf.data[idx+1] = uint(spanCount > 0 ? spanTop[spanCount-1] : 0); }")));
            stages.add(new StageDef("S2c: + Ravine Carving (2b)",
                    truncateMainAt(fullGlsl, "// Share surface heights across the 8x8 workgroup",
                            "if (activeCol) { int idx = ((tileIdx * params.gridWidth + colZ) * params.gridWidth + colX) * INTS_PER_COL; outBuf.data[idx] = 1u; outBuf.data[idx+1] = uint((spanCount > 0 ? spanTop[spanCount-1] : 0) + (colCarvedByRavine ? 1 : 0)); }")));
        } else {
            stages.add(new StageDef("S2: + 3D Density + Spans",
                    truncateMainAt(fullGlsl, "// Share surface heights across the 8x8 workgroup",
                            "if (activeCol) { int idx = ((tileIdx * params.gridWidth + colZ) * params.gridWidth + colX) * INTS_PER_COL; outBuf.data[idx] = 1u; outBuf.data[idx+1] = uint(spanCount > 0 ? spanTop[spanCount-1] : 0); }")));
        }

        // Stage 3: + Surface Slope / Steep + Surface Depth & Secondary Noise
        stages.add(new StageDef("S3: + Slope & SurfaceDepth Noise",
                truncateMainAt(fullGlsl, "// Base biome + per-span biomes",
                        "if (activeCol) { int idx = ((tileIdx * params.gridWidth + colZ) * params.gridWidth + colX) * INTS_PER_COL; outBuf.data[idx] = 1u; outBuf.data[idx+1] = uint(surfaceDepth) ^ floatBitsToUint(surfaceSecondary) ^ uint(isSteepCol ? 1 : 0); }")));

        // Stage 4: + 6D Biome R-Tree / End Biome Classification
        stages.add(new StageDef("S4: + Biome Classification (RTree)",
                truncateMainAt(fullGlsl, "// Pre-evaluate ALL solid span materials via ONE SINGLE evalMaterialBlock call site",
                        "if (activeCol) { int idx = ((tileIdx * params.gridWidth + colZ) * params.gridWidth + colX) * INTS_PER_COL; outBuf.data[idx] = 1u; outBuf.data[idx+1] = spanBiomes[spanCount]; }")));

        // Stage 5: + Material Rules (evalMaterialBlock)
        String postMatMarker = fullGlsl.contains("// Workgroup-uniform fast path: skip all fine-LOD shared-memory")
                ? "// Workgroup-uniform fast path: skip all fine-LOD shared-memory"
                : "s_topMeta[lidX][lidY] = packedTopMeta;";
        stages.add(new StageDef("S5: + Material Rules (evalMaterial)",
                truncateMainAt(fullGlsl, postMatMarker,
                        "if (activeCol) { int idx = ((tileIdx * params.gridWidth + colZ) * params.gridWidth + colX) * INTS_PER_COL; outBuf.data[idx] = 1u; outBuf.data[idx+1] = packedTopMeta ^ uint(totalSegs); }")));

        // Stage 6: + Deterministic Features & Landmark WG Culling
        stages.add(new StageDef("S6: + DetFeatures & Landmark Cull",
                truncateMainAt(fullGlsl, "// 3. Top-down RLE emission",
                        "if (activeCol) { int idx = ((tileIdx * params.gridWidth + colZ) * params.gridWidth + colX) * INTS_PER_COL; outBuf.data[idx] = 1u; outBuf.data[idx+1] = packedTopMeta ^ uint(s_topMeta[lidX][lidY]); }")));

        // Stage 7: Full Production Shader (+ Trees/Icebergs/Foliage/Snow/Landmarks Compositor + RLE Output Write)
        stages.add(new StageDef("S7: + Emit/Trees/Foliage/Landmarks", fullGlsl));

        double[][] results = new double[stages.size()][details.length];
        for (int si = 0; si < stages.size(); si++) {
            StageDef st = stages.get(si);
            ByteBuffer spv = GlslToSpirvCompiler.compileUncached(st.glsl, "prof5_" + title.hashCode() + "_" + si + ".comp",
                    GlslToSpirvCompiler.OptLevel.SIZE);
            try (VulkanComputePipeline pipe = buildPipeline(compiled, spv, isCoarse, 2)) {
                for (int di = 0; di < details.length; di++) {
                    int d = details[di];
                    results[si][di] = measureGpuBatchMsAt(pipe, compiled, originOffset, d, 16, flags, lmMask, ravines && d <= 2, isCoarse);
                }
            } finally {
                MemoryUtil.memFree(spv);
            }
        }

        // Print table with cumulative ms, delta ms, and % share for each detail level
        StringBuilder hdr = new StringBuilder(String.format(Locale.ROOT, "%-36s", "Shader Stage"));
        StringBuilder sep = new StringBuilder("------------------------------------");
        for (int d : details) {
            hdr.append(String.format(Locale.ROOT, " | %9s %9s %6s", "D" + d + " Cum", "D" + d + " Delta", "%Tot"));
            sep.append("-|---------------------------");
        }
        System.out.println(hdr);
        System.out.println(sep);

        for (int si = 0; si < stages.size(); si++) {
            StringBuilder row = new StringBuilder(String.format(Locale.ROOT, "%-36s", stages.get(si).name));
            for (int di = 0; di < details.length; di++) {
                double cum = results[si][di];
                double prev = si == 0 ? 0.0 : results[si - 1][di];
                double delta = cum - prev;
                double tot = Math.max(0.01, results[stages.size() - 1][di]);
                double pct = (delta / tot) * 100.0;
                row.append(String.format(Locale.ROOT, " | %6.2f ms %+6.2f ms %5.1f%%", cum, delta, pct));
            }
            System.out.println(row);
        }
    }

    private static String truncateMainAt(String glsl, String marker, String tailCode) {
        int mainIdx = glsl.indexOf("void main()");
        assertTrue(mainIdx >= 0, "Could not find void main() in GLSL");
        int markerIdx = glsl.indexOf(marker, mainIdx);
        assertTrue(markerIdx > mainIdx, "Could not find marker '" + marker + "' in GLSL");
        // Keep everything before the marker, insert tailCode and close main()
        // If marker is inside an open block (e.g. if (activeCol)), handle cleanly:
        String prefix = glsl.substring(0, markerIdx);
        // Count unclosed braces inside void main()
        int openBraces = 0;
        for (int i = mainIdx; i < markerIdx; i++) {
            char c = glsl.charAt(i);
            if (c == '{') openBraces++;
            else if (c == '}') openBraces--;
        }
        StringBuilder sb = new StringBuilder(prefix.length() + tailCode.length() + 64);
        sb.append(prefix);
        sb.append("\n");
        // Close any inner block before emitting top-level tailCode in main()
        while (openBraces > 1) {
            sb.append("}\n");
            openBraces--;
        }
        sb.append(tailCode).append("\n}\n");
        return sb.toString();
    }

    // =========================================================================
    // SUITE 6: CPU Post-GPU, Unpack, LZ4, Cache & Materialization Breakdown
    // =========================================================================

    @Test
    @Order(6)
    void profile06_cpuPostGpuUnpackLz4CacheAndMaterialization() throws Exception {
        System.out.println("\n=== [SUITE 6] CPU POST-GPU READBACK, LZ4 PACK, CACHE, MATERIALIZATION & OVERLAY BREAKDOWN ===");
        DhParallelismConfig cfg = new DhParallelismConfig();
        cfg.gpuThrottleMode = "UNLIMITED";
        DimContext ow = DIMS.get(Level.OVERWORLD);

        WorldShaderAssembler.CompiledDimensionShader compiled = WorldShaderAssembler.assemble(
                ow.settings, ow.randomState, ow.biomeSource, ow.hasSkyLight, ow.hasCeiling, cfg,
                ow.level.registryAccess(), ow.templateManager);
        GenerationMetrics metrics = new GenerationMetrics();
        try (GpuLodWorldGenerator gen = new GpuLodWorldGenerator(
                ow.id, ow.levelWrapper, compiled, vulkan, cfg, metrics)) {

            // Generate 64 real Overworld sections at Detail 0 and Detail 3 via Vulkan
            System.out.println("\n--- 6A. Raw Vulkan Mapped Output Readback vs CachedSection Pack vs LZ4 ---");
            ByteBuffer fSpv = GlslToSpirvCompiler.compileComputeShader(compiled.glslSource(), "prof6_ow_fine.comp");
            try (VulkanComputePipeline pipe = buildPipeline(compiled, fSpv, false, 1)) {
                int intsPerCol = pipe.getIntsPerColumn();
                int maxRuns = compiled.maxRunsPerColumn();
                int tileInts = 64 * 64 * intsPerCol;
                int[] bulkCopyBuf = new int[tileInts];
                int ALL_FLAGS = 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128;
                int ALL_LM = LandmarkStructureCompiler.MASK_OVERWORLD_LANDMARKS | LandmarkStructureCompiler.MASK_VILLAGES;

                for (int detail : new int[]{0, 2, 3}) {
                    int step = 1 << detail;
                    // Run one dispatch to populate the persistently-mapped output buffer, then benchmark readback methods on it
                    final double[] times = new double[5];
                    final long[] sizes = new long[3];
                    int iters = 200;
                    long pos = DhSectionPos.encode((byte) (6 + detail), 0, 0);

                    pipe.dispatchAndRead(
                            64, 1,
                            (p, pieces) -> writeBatchParamsExplicit(p, pieces, compiled, 0, 0, step, 64, 1, 1, ALL_FLAGS, ALL_LM, detail <= 2, false),
                            out -> {
                                // Warmup
                                for (int w = 0; w < 20; w++) {
                                    VirtualLodCache.CachedSection.packFromVulkanOutput(pos, out, 0, intsPerCol, maxRuns);
                                }
                                // 1. Element-wise IntBuffer.get() (two-pass scan like packFromVulkanOutput without LZ4)
                                long t0 = System.nanoTime();
                                long sink = 0;
                                for (int it = 0; it < iters; it++) {
                                    int tr = 0;
                                    for (int c = 0; c < 4096; c++) {
                                        int rc = out.get(c * intsPerCol);
                                        if (rc > 0) tr += Math.min(rc, maxRuns);
                                    }
                                    for (int c = 0; c < 4096; c++) {
                                        int base = c * intsPerCol;
                                        int rc = Math.min(out.get(base), maxRuns);
                                        for (int r = 0; r < rc; r++) {
                                            sink += out.get(base + 1 + r * 2) + out.get(base + 2 + r * 2);
                                        }
                                    }
                                    sink += tr;
                                }
                                times[0] = elapsedMs(t0) / iters;

                                // 2. Bulk IntBuffer.get(int[]) copy (copies entire stride including unused run slots)
                                long t1 = System.nanoTime();
                                for (int it = 0; it < iters; it++) {
                                    out.get(0, bulkCopyBuf, 0, tileInts);
                                    sink += bulkCopyBuf[0];
                                }
                                times[1] = elapsedMs(t1) / iters;

                                // 3. Full packFromVulkanOutput (2-pass mapped read + SoA encode + LZ4 compress + alloc)
                                VirtualLodCache.CachedSection sample = null;
                                long t2 = System.nanoTime();
                                for (int it = 0; it < iters; it++) {
                                    sample = VirtualLodCache.CachedSection.packFromVulkanOutput(pos, out, 0, intsPerCol, maxRuns);
                                    sink += sample.getPayloadBytes();
                                }
                                times[2] = elapsedMs(t2) / iters;

                                // 4. packFromRawIntArray (after bulk copy into heap int[])
                                long t3 = System.nanoTime();
                                for (int it = 0; it < iters; it++) {
                                    out.get(0, bulkCopyBuf, 0, tileInts);
                                    VirtualLodCache.CachedSection cs = VirtualLodCache.CachedSection.packFromRawIntArray(pos, bulkCopyBuf, 0, intsPerCol, maxRuns);
                                    sink += cs.getPayloadBytes();
                                }
                                times[3] = elapsedMs(t3) / iters;

                                // 5. decompressToScratch (LZ4 decompress)
                                long t4 = System.nanoTime();
                                for (int it = 0; it < iters * 5; it++) {
                                    byte[] raw = sample.decompressToScratch();
                                    sink += raw[0];
                                }
                                times[4] = elapsedMs(t4) / (iters * 5.0);

                                sizes[0] = sample.getTotalRuns();
                                sizes[1] = sample.getUncompressedBytes();
                                sizes[2] = sample.getPayloadBytes();
                                if (sink == Long.MIN_VALUE) throw new AssertionError();
                            }
                    );

                    System.out.printf(Locale.ROOT,
                            "  D%d (avgRuns=%.2f, raw=%.1fKB, LZ4=%.1fKB, %.2fx): 2passRead=%.3fms | bulkCopy=%.3fms | packFromVk=%.3fms | bulk+pack=%.3fms | LZ4decomp=%.4fms%n",
                            detail, sizes[0] / 4096.0, sizes[1] / 1024.0, sizes[2] / 1024.0,
                            (double) sizes[1] / Math.max(1, sizes[2]),
                            times[0], times[1], times[2], times[3], times[4]);
                }
            } finally {
                MemoryUtil.memFree(fSpv);
            }

            // 6B. Materialization: Full vs Adj (N/S/E/W) + FullDataSourceV2.createEmpty cost
            System.out.println("\n--- 6B. Renderer Feed: materializeFullDataSource (Full 64x64 vs Adjacent Edge Strips) ---");
            long posD0 = DhSectionPos.encode((byte) 6, 4, 4);
            VirtualLodCache.CachedSection cachedD0 = gen.generateVirtualSectionAsync(posD0).get(30, TimeUnit.SECONDS);
            assertNotNull(cachedD0);

            int matIters = 500;
            // Warmup
            for (int i = 0; i < 50; i++) {
                try (FullDataSourceV2 ds = gen.materializeFullDataSource(cachedD0, null)) {
                    assertNotNull(ds);
                }
            }

            long tEmpty = System.nanoTime();
            for (int i = 0; i < matIters; i++) {
                try (FullDataSourceV2 ds = FullDataSourceV2.createEmpty(posD0)) {
                    if (ds.isEmpty) { /* keep live */ }
                }
            }
            double createEmptyUs = (elapsedMs(tEmpty) * 1000.0) / matIters;

            long tFull = System.nanoTime();
            for (int i = 0; i < matIters; i++) {
                try (FullDataSourceV2 ds = gen.materializeFullDataSource(cachedD0, null)) {
                    if (ds.isEmpty) throw new AssertionError();
                }
            }
            double matFullUs = (elapsedMs(tFull) * 1000.0) / matIters;

            System.out.printf(Locale.ROOT, "  FullDataSourceV2.createEmpty + close : %7.1f us%n", createEmptyUs);
            System.out.printf(Locale.ROOT, "  materializeFullDataSource (FULL 64x64): %7.1f us (unpack delta = %.1f us)%n",
                    matFullUs, matFullUs - createEmptyUs);

            for (EDhDirection dir : EDhDirection.CARDINAL_COMPASS) {
                long tDir = System.nanoTime();
                for (int i = 0; i < matIters; i++) {
                    try (FullDataSourceV2 ds = gen.materializeFullDataSource(cachedD0, dir)) {
                        if (ds.isEmpty) throw new AssertionError();
                    }
                }
                double matDirUs = (elapsedMs(tDir) * 1000.0) / matIters;
                System.out.printf(Locale.ROOT, "  materializeFullDataSource (ADJ %-5s) : %7.1f us (unpack delta = %.1f us)%n",
                        dir.name(), matDirUs, matDirUs - createEmptyUs);
            }

            // 6C. SQLite LIGHT Overlay Scanning & Compositing
            System.out.println("\n--- 6C. SQLite LIGHT Overlay Classification & Compositing ---");
            try (FullDataSourceV2 baseDs = gen.materializeFullDataSource(cachedD0, null);
                 FullDataSourceV2 overlay25 = gen.materializeFullDataSource(cachedD0, null);
                 FullDataSourceV2 overlay100 = gen.materializeFullDataSource(cachedD0, null)) {
                for (int i = 0; i < 1024; i++) {
                    overlay25.columnGenerationSteps.set(i, EDhApiWorldGenerationStep.LIGHT.value);
                }
                for (int i = 0; i < 4096; i++) {
                    overlay100.columnGenerationSteps.set(i, EDhApiWorldGenerationStep.LIGHT.value);
                }

                int ovIters = 500;
                long tCount = System.nanoTime();
                int cntSink = 0;
                for (int i = 0; i < ovIters; i++) {
                    cntSink += VirtualLodService.countLightColumns(overlay25, null);
                }
                double countFullUs = (elapsedMs(tCount) * 1000.0) / ovIters;

                long tComp25 = System.nanoTime();
                for (int i = 0; i < ovIters; i++) {
                    cntSink += VirtualLodService.compositeLightOverlay(baseDs, overlay25, null);
                }
                double comp25Us = (elapsedMs(tComp25) * 1000.0) / ovIters;

                long tComp100 = System.nanoTime();
                for (int i = 0; i < ovIters; i++) {
                    cntSink += VirtualLodService.compositeLightOverlay(baseDs, overlay100, null);
                }
                double comp100Us = (elapsedMs(tComp100) * 1000.0) / ovIters;

                long tCompAdj = System.nanoTime();
                for (int i = 0; i < ovIters; i++) {
                    cntSink += VirtualLodService.compositeLightOverlay(baseDs, overlay100, EDhDirection.NORTH);
                }
                double compAdjUs = (elapsedMs(tCompAdj) * 1000.0) / ovIters;

                if (cntSink == Integer.MIN_VALUE) throw new AssertionError();
                System.out.printf(Locale.ROOT,
                        "  countLightColumns(full)=%.1f us | composite(25%% LIGHT)=%.1f us | composite(100%% LIGHT)=%.1f us | composite(ADJ)=%.1f us%n",
                        countFullUs, comp25Us, comp100Us, compAdjUs);
            }

            // 6D. VirtualLodCache Concurrency & LRU Contention (1T vs 8T)
            System.out.println("\n--- 6D. VirtualLodCache Hit Latency & Eviction Contention (1T vs 8T) ---");
            VirtualLodCache cache = VirtualLodCache.withMemoryMb(64);
            int numEntries = 512;
            long[] keys = new long[numEntries];
            for (int i = 0; i < numEntries; i++) {
                keys[i] = DhSectionPos.encode((byte) 6, i, i);
                cache.put(ow.id, keys[i], cachedD0);
            }
            for (int threads : new int[]{1, 8}) {
                ExecutorService pool = Executors.newFixedThreadPool(threads);
                int opsPerThread = 100_000;
                long tcStart = System.nanoTime();
                List<Future<?>> futs = new ArrayList<>();
                for (int t = 0; t < threads; t++) {
                    final int tid = t;
                    futs.add(pool.submit(() -> {
                        long s = 0;
                        for (int i = 0; i < opsPerThread; i++) {
                            var cs = cache.getIfPresent(ow.id, keys[(i * 17 + tid * 31) & (numEntries - 1)]);
                            if (cs != null) s += cs.getTotalRuns();
                        }
                        if (s == Long.MIN_VALUE) throw new AssertionError();
                    }));
                }
                for (Future<?> f : futs) f.get();
                double ms = elapsedMs(tcStart);
                long totalOps = (long) threads * opsPerThread;
                System.out.printf(Locale.ROOT,
                        "  VirtualLodCache.getIfPresent (%dT): %,d ops in %.2f ms (%.1f ns/op, %.2f M ops/s)%n",
                        threads, totalOps, ms, (ms * 1e6) / totalOps, (totalOps / (ms / 1000.0)) / 1e6);
                pool.shutdownNow();
            }

            // 6E. GpuFrameGovernor per-frame overhead
            GpuFrameGovernor gov = new GpuFrameGovernor();
            DhParallelismConfig balCfg = new DhParallelismConfig();
            int govIters = 1_000_000;
            long tg0 = System.nanoTime();
            long fakeNow = 1_000_000_000L;
            for (int i = 0; i < govIters; i++) {
                fakeNow += 8_333_333L;
                gov.recordFrame(8.33 + (i & 3) * 0.1, fakeNow, 120, false, balCfg);
            }
            double govMs = elapsedMs(tg0);
            System.out.printf(Locale.ROOT, "  GpuFrameGovernor.recordFrame: %,d frames in %.2f ms (%.1f ns/frame)%n%n",
                    govIters, govMs, (govMs * 1e6) / govIters);
        }
    }

    // =========================================================================
    // SUITE 7: End-to-End GpuLodWorldGenerator Queue, Burst & Throttle Profiles
    // =========================================================================

    @Test
    @Order(7)
    void profile07_endToEndQueueBurstAndThrottleModes() throws Exception {
        System.out.println("=== [SUITE 7] END-TO-END GpuLodWorldGenerator QUEUE, BURST PATTERNS & THROTTLE MODES ===");
        DimContext ow = DIMS.get(Level.OVERWORLD);
        DhParallelismConfig baseCfg = new DhParallelismConfig();
        WorldShaderAssembler.CompiledDimensionShader compiled = WorldShaderAssembler.assemble(
                ow.settings, ow.randomState, ow.biomeSource, ow.hasSkyLight, ow.hasCeiling, baseCfg,
                ow.level.registryAccess(), ow.templateManager);

        // 7A. Sustained 128-section VirtualLOD streaming across all 4 throttle modes (Detail 0 & Detail 3)
        System.out.println("\n--- 7A. Throttle Mode Matrix (128 Sections Flood, Overworld D0 & D3, Warm Regions) ---");
        System.out.printf(Locale.ROOT,
                "%-12s | %-3s | %9s | %9s | %11s | %8s | %8s | %7s%n",
                "Mode", "LOD", "Wall (ms)", "Sec/sec", "Chunks/sec", "AvgGPU", "AvgUnpk", "GPU %");
        System.out.println("-------------|-----|-----------|-----------|-------------|----------|----------|--------");

        for (String mode : new String[]{"SMOOTH", "BALANCED", "FAST", "UNLIMITED"}) {
            DhParallelismConfig cfg = new DhParallelismConfig();
            cfg.gpuThrottleMode = mode;
            GenerationMetrics metrics = new GenerationMetrics();
            GpuFrameGovernor.getInstance().reset();
            try (GpuLodWorldGenerator gen = new GpuLodWorldGenerator(
                    ow.id, ow.levelWrapper, compiled, vulkan, cfg, metrics)) {

                for (int detail : new int[]{0, 3}) {
                    int secCount = 128;
                    byte secDetail = (byte) (6 + detail);
                    // Warmup + prewarm
                    List<CompletableFuture<VirtualLodCache.CachedSection>> warm = new ArrayList<>();
                    for (int i = 0; i < 16; i++) {
                        warm.add(gen.generateVirtualSectionAsync(DhSectionPos.encode(secDetail, i, 0)));
                    }
                    CompletableFuture.allOf(warm.toArray(new CompletableFuture[0])).get(60, TimeUnit.SECONDS);

                    // Prewarm target region for warm test
                    int baseSx = 100;
                    int step = 1 << detail;
                    for (int i = 0; i < secCount; i++) {
                        int sx = baseSx + (i % 16);
                        int sz = i / 16;
                        if (compiled.landmarks() != null) {
                            compiled.landmarks().prewarmTileRegions(sx * 64 * step, sz * 64 * step, step, 64, cfg.getLandmarkFamilyMask());
                        }
                        if (compiled.ravines() != null && detail <= 2) {
                            compiled.ravines().prewarmTileRegions(sx * 64 * step, sz * 64 * step, step, 64, true);
                        }
                    }

                    metrics.reset();
                    long t0 = System.nanoTime();
                    List<CompletableFuture<VirtualLodCache.CachedSection>> futs = new ArrayList<>(secCount);
                    for (int i = 0; i < secCount; i++) {
                        long pos = DhSectionPos.encode(secDetail, baseSx + (i % 16), i / 16);
                        futs.add(gen.generateVirtualSectionAsync(pos));
                    }
                    CompletableFuture.allOf(futs.toArray(new CompletableFuture[0])).get(60, TimeUnit.SECONDS);
                    double wallMs = elapsedMs(t0);

                    double sps = secCount / (wallMs / 1000.0);
                    long chPerSec = ((64L << detail) / 16L) * ((64L << detail) / 16L);
                    double cps = sps * chPerSec;
                    double totalGpuMs = metrics.getAvgGpuMs() * secCount;
                    double gpuDutyPct = (totalGpuMs / Math.max(0.01, wallMs)) * 100.0;

                    System.out.printf(Locale.ROOT,
                            "%-12s | D%-2d | %9.1f | %9.1f | %,11.0f | %6.2fms | %6.2fms | %6.1f%%%n",
                            mode, detail, wallMs, sps, cps, metrics.getAvgGpuMs(), metrics.getAvgCpuUnpackMs(), gpuDutyPct);
                }
            }
        }

        // 7B. Realistic Latency Patterns: 5-Tile Neighborhood Burst (Cold vs Warm), 1-Tile Trickle, Mixed-Detail Interleave
        System.out.println("\n--- 7B. Realistic Client Latency Patterns (BALANCED vs UNLIMITED, Overworld D0 & D1) ---");
        for (String mode : new String[]{"BALANCED", "UNLIMITED"}) {
            DhParallelismConfig cfg = new DhParallelismConfig();
            cfg.gpuThrottleMode = mode;
            GenerationMetrics metrics = new GenerationMetrics();
            GpuFrameGovernor.getInstance().reset();
            try (GpuLodWorldGenerator gen = new GpuLodWorldGenerator(
                    ow.id, ow.levelWrapper, compiled, vulkan, cfg, metrics)) {
                // Warmup pipeline
                gen.generateVirtualSectionAsync(DhSectionPos.encode((byte) 6, 0, 0)).get(30, TimeUnit.SECONDS);

                // 1. 5-tile neighborhood burst (center + 4 cardinal) on COLD distant Detail 0 (simulates sudden zoom!)
                int coldSx = mode.equals("BALANCED") ? 25000 : 35000;
                int coldSz = -25000;
                long centerPos = DhSectionPos.encode((byte) 6, coldSx, coldSz);
                long[] neigh5 = new long[]{
                        centerPos,
                        DhSectionPos.getAdjacentPos(centerPos, EDhDirection.NORTH),
                        DhSectionPos.getAdjacentPos(centerPos, EDhDirection.SOUTH),
                        DhSectionPos.getAdjacentPos(centerPos, EDhDirection.EAST),
                        DhSectionPos.getAdjacentPos(centerPos, EDhDirection.WEST)
                };
                long tCold5 = System.nanoTime();
                List<CompletableFuture<VirtualLodCache.CachedSection>> fCold = new ArrayList<>();
                for (long p : neigh5) fCold.add(gen.generateVirtualSectionAsync(p));
                CompletableFuture.allOf(fCold.toArray(new CompletableFuture[0])).get(30, TimeUnit.SECONDS);
                double cold5Ms = elapsedMs(tCold5);

                // 2. Same 5-tile neighborhood burst on WARM region cache (measures coalesce + GPU + LZ4)
                double warm5Sum = 0.0;
                int warmRuns = 10;
                for (int r = 0; r < warmRuns; r++) {
                    long tw = System.nanoTime();
                    List<CompletableFuture<VirtualLodCache.CachedSection>> fw = new ArrayList<>();
                    for (long p : neigh5) fw.add(gen.generateVirtualSectionAsync(p));
                    CompletableFuture.allOf(fw.toArray(new CompletableFuture[0])).get(30, TimeUnit.SECONDS);
                    warm5Sum += elapsedMs(tw);
                }
                double warm5Ms = warm5Sum / warmRuns;

                // 3. 1-tile sequential trickle (measures BATCH_COALESCE wait + single-tile latency)
                double trickleD0Sum = 0.0;
                double trickleD1Sum = 0.0;
                int trickRuns = 15;
                for (int r = 0; r < trickRuns; r++) {
                    long t1 = System.nanoTime();
                    gen.generateVirtualSectionAsync(DhSectionPos.encode((byte) 6, coldSx, coldSz)).get(30, TimeUnit.SECONDS);
                    trickleD0Sum += elapsedMs(t1);
                    long t2 = System.nanoTime();
                    gen.generateVirtualSectionAsync(DhSectionPos.encode((byte) 7, coldSx / 2, coldSz / 2)).get(30, TimeUnit.SECONDS);
                    trickleD1Sum += elapsedMs(t2);
                }

                // 4. Mixed-detail interleave (D0, D3, D1, D4 alternating — tests batch breaking on isCoarseDetail)
                int mixCount = 64;
                long tMix = System.nanoTime();
                List<CompletableFuture<VirtualLodCache.CachedSection>> fMix = new ArrayList<>(mixCount);
                for (int i = 0; i < mixCount; i++) {
                    int d = (i % 2 == 0) ? 0 : 3; // alternates Fine and Coarse!
                    long p = DhSectionPos.encode((byte) (6 + d), (coldSx >> d) + (i & 3), (coldSz >> d));
                    fMix.add(gen.generateVirtualSectionAsync(p));
                }
                CompletableFuture.allOf(fMix.toArray(new CompletableFuture[0])).get(30, TimeUnit.SECONDS);
                double mixMs = elapsedMs(tMix);

                System.out.printf(Locale.ROOT,
                        "  %-10s | 5-tile Cold D0=%.2f ms | 5-tile Warm D0=%.2f ms | 1-tile D0=%.2f ms | 1-tile D1=%.2f ms | Mixed D0/D3 (64s)=%.2f ms%n",
                        mode, cold5Ms, warm5Ms, trickleD0Sum / trickRuns, trickleD1Sum / trickRuns, mixMs);
            }
        }
        System.out.println();
    }

    // =========================================================================
    // SUITE 8: Deep-Dive Bottleneck Isolation (S7, MAX_RUNS, 3a VGPR, Structures)
    // =========================================================================

    @Test
    @Order(8)
    void profile08_deepDiveBottleneckIsolation() {
        System.out.println("=== [SUITE 8] DEEP-DIVE BOTTLENECK ISOLATION (VGPR/3a vs MAX_RUNS vs OUTPUT WRITE vs DENSE STRUCTURES) ===");
        DhParallelismConfig fullCfg = new DhParallelismConfig();
        int ALL_FLAGS = 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128;

        // 8A. Overworld & Nether S7 Decomposition:
        // Compare:
        //   (1) Full Production Shader (with 3a compositor, MAX_RUNS=24, OptLevel.SIZE)
        //   (2) Full Production Shader with OptLevel.ZERO
        //   (3) Same shader with 3a Landmark/Lake compositor stripped (keeping MAX_RUNS=24) -> isolates VGPR/occupancy hit of 3a!
        //   (4) Same shader with 3a stripped AND MAX_RUNS=16 -> isolates output SSBO stride cost (49 ints vs 33 ints)!
        //   (5) Pure RLE Output Write only (3a stripped + trees/ice/foliage/snow compile-time false, MAX_RUNS=24) -> isolates emitRun + SSBO write!
        System.out.println("\n--- 8A. Decomposing S7 (3a Compositor VGPR vs MAX_RUNS Stride vs Trees/Snow/Foliage vs RLE Write, 256 sec) ---");
        System.out.printf(Locale.ROOT, "%-10s | %-44s | %10s | %10s | %10s%n",
                "Dimension", "Variant", "D0 (256s)", "D1 (256s)", "D2 (256s)");
        System.out.println("-----------|----------------------------------------------|------------|------------|------------");

        for (ResourceKey<Level> key : List.of(Level.OVERWORLD, Level.NETHER)) {
            DimContext dim = DIMS.get(key);
            WorldShaderAssembler.CompiledDimensionShader comp = WorldShaderAssembler.assemble(
                    dim.settings, dim.randomState, dim.biomeSource, dim.hasSkyLight, dim.hasCeiling, fullCfg,
                    dim.level.registryAccess(), dim.templateManager);
            int lmMask = key == Level.OVERWORLD
                    ? (LandmarkStructureCompiler.MASK_OVERWORLD_LANDMARKS | LandmarkStructureCompiler.MASK_VILLAGES)
                    : LandmarkStructureCompiler.MASK_NETHER_LANDMARKS;
            boolean hasRav = key == Level.OVERWORLD;

            // Prewarm
            for (int d : new int[]{0, 1, 2}) {
                int step = 1 << d;
                for (int b = 0; b < 16; b++) {
                    for (int t = 0; t < 16; t++) {
                        comp.landmarks().prewarmTileRegions(b * 4 * 64 * step + (t % 4) * 64 * step, (t / 4) * 64 * step, step, 64, lmMask);
                        if (hasRav) comp.ravines().prewarmTileRegions(b * 4 * 64 * step + (t % 4) * 64 * step, (t / 4) * 64 * step, step, 64, true);
                    }
                }
            }

            String fullGlsl = comp.glslSource();
            String no3aGlsl = stripSection3a(fullGlsl);
            String no3aMax16Glsl = no3aGlsl
                    .replace("const int MAX_RUNS = 24;", "const int MAX_RUNS = 16;")
                    .replace("const int INTS_PER_COL = 49;", "const int INTS_PER_COL = 33;");
            String no3aPureRleGlsl = no3aGlsl
                    .replace("const bool ENABLE_TREES = true;", "const bool ENABLE_TREES = false;")
                    .replace("const bool ENABLE_SNOW_ICE = true;", "const bool ENABLE_SNOW_ICE = false;")
                    .replace("const bool ENABLE_FOLIAGE = true;", "const bool ENABLE_FOLIAGE = false;");

            record Var(String label, String glsl, GlslToSpirvCompiler.OptLevel opt, int maxRuns, int flags, int mask) {}
            List<Var> vars = List.of(
                    new Var("1. Full Prod (3a ON, MAX_RUNS=24, PERF)", fullGlsl, GlslToSpirvCompiler.OptLevel.PERFORMANCE, 24, ALL_FLAGS, lmMask),
                    new Var("2. Full Prod (3a ON, MAX_RUNS=24, SIZE)", fullGlsl, GlslToSpirvCompiler.OptLevel.SIZE, 24, ALL_FLAGS, lmMask),
                    new Var("3. Full Prod (3a ON, MAX_RUNS=24, ZERO)", fullGlsl, GlslToSpirvCompiler.OptLevel.ZERO, 24, ALL_FLAGS, lmMask),
                    new Var("4. Strip 3a Compositor (MAX_RUNS=24, PERF)", no3aGlsl, GlslToSpirvCompiler.OptLevel.PERFORMANCE, 24, ALL_FLAGS & ~32 & ~64, 0),
                    new Var("5. Strip 3a + MAX_RUNS=16 (PERF)", no3aMax16Glsl, GlslToSpirvCompiler.OptLevel.PERFORMANCE, 16, ALL_FLAGS & ~32 & ~64, 0),
                    new Var("6. Strip 3a + Pure RLE Emit Only (PERF)", no3aPureRleGlsl, GlslToSpirvCompiler.OptLevel.PERFORMANCE, 24, 1, 0)
            );

            for (Var v : vars) {
                ByteBuffer spv = GlslToSpirvCompiler.compileUncached(v.glsl, "prof8_" + dim.label + "_" + v.label.hashCode() + ".comp", v.opt);
                try (VulkanComputePipeline pipe = new VulkanComputePipeline(
                        vulkan, spv,
                        comp.noiseTable().buildPermTableArray(),
                        comp.biomes().rTreeBufferData(),
                        comp.materials().clayBandBlockIds(),
                        comp.structureAtlasData(),
                        comp.maxStructurePieceInts(),
                        2, 64, 16, v.maxRuns, comp.paramsBufferInts()
                )) {
                    double d0 = measureGpuBatchMs(pipe, comp, 0, 16, v.flags, v.mask, hasRav, false);
                    double d1 = measureGpuBatchMs(pipe, comp, 1, 16, v.flags, v.mask, hasRav, false);
                    double d2 = measureGpuBatchMs(pipe, comp, 2, 16, v.flags, v.mask, hasRav, false);
                    System.out.printf(Locale.ROOT, "%-10s | %-44s | %7.2f ms | %7.2f ms | %7.2f ms%n",
                            dim.label, v.label, d0, d1, d2);
                } finally {
                    MemoryUtil.memFree(spv);
                }
            }
            System.out.println("-----------|----------------------------------------------|------------|------------|------------");
        }

        // 8B. Structure-Dense Tile vs Empty Tile Profiling (Overworld, Nether, End)
        System.out.println("\n--- 8B. Structure-Dense Tiles vs Empty Terrain Tiles (16x same tile repeated 16x = 256 sec, D0) ---");
        System.out.printf(Locale.ROOT, "%-10s | %-34s | %8s | %11s | %11s | %8s%n",
                "Dimension", "Tile Region", "Pieces", "Structs OFF", "Structs ON", "Overhead");
        System.out.println("-----------|------------------------------------|----------|-------------|-------------|---------");

        for (ResourceKey<Level> key : List.of(Level.OVERWORLD, Level.NETHER, Level.END)) {
            DimContext dim = DIMS.get(key);
            WorldShaderAssembler.CompiledDimensionShader comp = WorldShaderAssembler.assemble(
                    dim.settings, dim.randomState, dim.biomeSource, dim.hasSkyLight, dim.hasCeiling, fullCfg,
                    dim.level.registryAccess(), dim.templateManager);
            int lmMask = key == Level.OVERWORLD
                    ? (LandmarkStructureCompiler.MASK_OVERWORLD_LANDMARKS | LandmarkStructureCompiler.MASK_VILLAGES)
                    : (key == Level.NETHER ? LandmarkStructureCompiler.MASK_NETHER_LANDMARKS : LandmarkStructureCompiler.MASK_END_LANDMARKS);
            // Scan to find 1 empty tile and 1 structure-dense tile
            int emptyOx = (key == Level.END) ? 2048 : 0;
            int emptyOz = 0;
            int denseOx = emptyOx;
            int denseOz = 0;
            int maxPieces = 0;
            IntBuffer tmpPieces = ByteBuffer.allocateDirect(Math.max(64, comp.maxStructurePieceInts()) * 4).asIntBuffer();
            int[] meta = new int[1];
            int scanBase = (key == Level.END) ? 1024 : 0;
            for (int gx = 0; gx < 32 && maxPieces < 40; gx++) {
                for (int gz = 0; gz < 32 && maxPieces < 40; gz++) {
                    int tx = scanBase + gx * 128;
                    int tz = scanBase + gz * 128;
                    comp.landmarks().writeBatchPieces(tmpPieces, new int[]{tx}, new int[]{tz}, new int[]{1}, 64, 1, lmMask, meta);
                    int cnt = (meta[0] >>> 16) & 0xFFFF;
                    if (cnt == 0 && emptyOx == ((key == Level.END) ? 2048 : 0)) {
                        emptyOx = tx;
                        emptyOz = tz;
                    }
                    if (cnt > maxPieces) {
                        maxPieces = cnt;
                        denseOx = tx;
                        denseOz = tz;
                    }
                }
            }

            ByteBuffer fSpv = GlslToSpirvCompiler.compileComputeShader(comp.glslSource(), "prof8b_" + dim.label + ".comp");
            try (VulkanComputePipeline pipe = buildPipeline(comp, fSpv, false, 2)) {
                int[] coords = {emptyOx, emptyOz, denseOx, denseOz};
                String[] names = {"Empty Terrain (" + emptyOx + "," + emptyOz + ")", "Dense Structure (" + denseOx + "," + denseOz + ")"};
                int[] pcs = {0, maxPieces};
                for (int i = 0; i < 2; i++) {
                    int cx = coords[i * 2];
                    int cz = coords[i * 2 + 1];
                    double offMs = measureSameTile256(pipe, comp, cx, cz, 1, ALL_FLAGS & ~32, 0);
                    double onMs = measureSameTile256(pipe, comp, cx, cz, 1, ALL_FLAGS, lmMask);
                    System.out.printf(Locale.ROOT, "%-10s | %-34s | %8d | %8.2f ms | %8.2f ms | %7.2fx%n",
                            dim.label, names[i], pcs[i], offMs, onMs, onMs / Math.max(0.01, offMs));
                }
            } finally {
                MemoryUtil.memFree(fSpv);
            }
        }
        System.out.println();
    }

    private static double measureSameTile256(
            VulkanComputePipeline pipe,
            WorldShaderAssembler.CompiledDimensionShader comp,
            int ox, int oz, int step, int flags, int lmMask
    ) {
        int[] oxArr = new int[16];
        int[] ozArr = new int[16];
        int[] stepArr = new int[16];
        Arrays.fill(oxArr, ox);
        Arrays.fill(ozArr, oz);
        Arrays.fill(stepArr, step);
        int octCount = Math.max(1, comp.noiseTable().getOctaveCount());
        int headerInts = comp.paramsHeaderInts();

        java.util.function.BiConsumer<IntBuffer, IntBuffer> writer = (params, pieces) -> {
            params.put(0, 64);
            params.put(1, 16);
            params.put(2, octCount);
            params.put(3, flags);
            int[] tileMetaW = new int[16];
            if (pieces != null && comp.landmarks() != null && lmMask != 0) {
                comp.landmarks().writeBatchPieces(pieces, oxArr, ozArr, stepArr, 64, 16, lmMask, tileMetaW);
            }
            for (int t = 0; t < 16; t++) {
                int metaBase = 4 + t * 4;
                params.put(metaBase, ox);
                params.put(metaBase + 1, oz);
                params.put(metaBase + 2, step);
                params.put(metaBase + 3, tileMetaW[t]);
                comp.noiseTable().writeOctavePhases(params, headerInts + t * octCount * 4, ox, oz);
            }
        };
        for (int w = 0; w < 8; w++) pipe.dispatchAndRead(64, 16, writer, out -> {});
        double[] samples = new double[3];
        for (int s = 0; s < 3; s++) {
            long ns = 0L;
            for (int b = 0; b < 16; b++) ns += pipe.dispatchAndRead(64, 16, writer, out -> {});
            samples[s] = ns / 1e6;
        }
        Arrays.sort(samples);
        return samples[1];
    }

    private static String stripSection3a(String glsl) {
        int start = glsl.indexOf("// 3a. Exact Landmarks");
        int end = glsl.indexOf("int cursorRel = WORLD_HEIGHT;", start);
        assertTrue(start > 0 && end > start, "Could not locate section 3a bounds in GLSL");
        return glsl.substring(0, start) + glsl.substring(end);
    }

    // =========================================================================
    // Helper Methods
    // =========================================================================

    private static double elapsedMs(long startNanos) {
        return (System.nanoTime() - startNanos) / 1_000_000.0;
    }

    private static VulkanComputePipeline buildPipeline(
            WorldShaderAssembler.CompiledDimensionShader compiled,
            ByteBuffer spirv,
            boolean coarse,
            int slots
    ) {
        return new VulkanComputePipeline(
                vulkan,
                spirv,
                compiled.noiseTable().buildPermTableArray(),
                compiled.biomes().rTreeBufferData(),
                compiled.materials().clayBandBlockIds(),
                coarse ? compiled.coarseStructureAtlasData() : compiled.structureAtlasData(),
                coarse ? compiled.coarseMaxStructurePieceInts() : compiled.maxStructurePieceInts(),
                slots,
                64,
                compiled.maxBatchTiles(),
                coarse ? compiled.coarseMaxRunsPerColumn() : compiled.maxRunsPerColumn(),
                compiled.paramsBufferInts()
        );
    }

    private static double measureGpuBatchMs(
            VulkanComputePipeline pipeline,
            WorldShaderAssembler.CompiledDimensionShader compiled,
            int detail,
            int batches,
            int flags,
            int landmarkMask,
            boolean includeRavines,
            boolean isCoarse
    ) {
        return measureGpuBatchMsAt(pipeline, compiled, 0, detail, batches, flags, landmarkMask, includeRavines, isCoarse);
    }

    private static double measureGpuBatchMsAt(
            VulkanComputePipeline pipeline,
            WorldShaderAssembler.CompiledDimensionShader compiled,
            int originOffset,
            int detail,
            int batches,
            int flags,
            int landmarkMask,
            boolean includeRavines,
            boolean isCoarse
    ) {
        int step = 1 << detail;
        // Clock-stabilization warmup (minimum ~8 dispatches so RTX GPU reaches steady P0 boost clock)
        for (int w = 0; w < 8; w++) {
            final int wOx = originOffset + (w & 3) * 4 * 64 * step;
            pipeline.dispatchAndRead(
                    64, 16,
                    (p, pieces) -> writeBatchParamsExplicit(p, pieces, compiled, wOx, 0, step, 64, 4, 16, flags, landmarkMask, includeRavines, isCoarse),
                    out -> {}
            );
        }
        // Take median of 3 full sweeps to reject OS scheduler / boost-clock outliers
        double[] samples = new double[3];
        for (int s = 0; s < 3; s++) {
            long gpuNanos = 0L;
            for (int b = 0; b < batches; b++) {
                final int ox = originOffset + b * 4 * 64 * step;
                gpuNanos += pipeline.dispatchAndRead(
                        64, 16,
                        (p, pieces) -> writeBatchParamsExplicit(p, pieces, compiled, ox, 0, step, 64, 4, 16, flags, landmarkMask, includeRavines, isCoarse),
                        out -> {}
                );
            }
            samples[s] = gpuNanos / 1_000_000.0;
        }
        Arrays.sort(samples);
        return samples[1];
    }

    private static double measureGpuBatchMsFlexible(
            VulkanComputePipeline pipeline,
            WorldShaderAssembler.CompiledDimensionShader compiled,
            int detail,
            int batches,
            int tilesPerBatch,
            int flags,
            int landmarkMask,
            boolean includeRavines,
            boolean isCoarse
    ) {
        int step = 1 << detail;
        int tilesPerRow = Math.max(1, (int) Math.ceil(Math.sqrt(tilesPerBatch)));
        for (int w = 0; w < 8; w++) {
            pipeline.dispatchAndRead(
                    64, tilesPerBatch,
                    (p, pieces) -> writeBatchParamsExplicit(p, pieces, compiled, 0, 0, step, 64, tilesPerRow, tilesPerBatch, flags, landmarkMask, includeRavines, isCoarse),
                    out -> {}
            );
        }
        double[] samples = new double[3];
        for (int s = 0; s < 3; s++) {
            long gpuNanos = 0L;
            for (int b = 0; b < batches; b++) {
                final int ox = b * tilesPerRow * 64 * step;
                gpuNanos += pipeline.dispatchAndRead(
                        64, tilesPerBatch,
                        (p, pieces) -> writeBatchParamsExplicit(p, pieces, compiled, ox, 0, step, 64, tilesPerRow, tilesPerBatch, flags, landmarkMask, includeRavines, isCoarse),
                        out -> {}
                );
            }
            samples[s] = gpuNanos / 1_000_000.0;
        }
        Arrays.sort(samples);
        return samples[1];
    }

    private static void writeBatchParamsExplicit(
            IntBuffer params,
            IntBuffer pieces,
            WorldShaderAssembler.CompiledDimensionShader compiled,
            int originX,
            int originZ,
            int blockStep,
            int gridWidth,
            int tilesPerRow,
            int tileCount,
            int featureFlags,
            int landmarkMask,
            boolean includeRavines,
            boolean isCoarse
    ) {
        int octCount = Math.max(1, compiled.noiseTable().getOctaveCount());
        params.put(0, gridWidth);
        params.put(1, tileCount);
        params.put(2, octCount);
        params.put(3, featureFlags);

        int[] oxArr = new int[tileCount];
        int[] ozArr = new int[tileCount];
        int[] stepArr = new int[tileCount];
        for (int t = 0; t < tileCount; t++) {
            oxArr[t] = originX + (t % tilesPerRow) * gridWidth * blockStep;
            ozArr[t] = originZ + (t / tilesPerRow) * gridWidth * blockStep;
            stepArr[t] = blockStep;
        }
        int[] tileMetaW = new int[tileCount];
        if (pieces != null) {
            if (compiled.landmarks() != null) {
                compiled.landmarks().writeBatchPieces(pieces, oxArr, ozArr, stepArr, gridWidth, tileCount, landmarkMask, tileMetaW);
            }
            if (!isCoarse && compiled.ravines() != null) {
                compiled.ravines().writeBatchRavines(pieces, compiled.ravineDataBaseInts(),
                        oxArr, ozArr, stepArr, gridWidth, tileCount, compiled.maxBatchTiles(), includeRavines);
            }
        }
        int headerInts = compiled.paramsHeaderInts();
        for (int t = 0; t < tileCount; t++) {
            int metaBase = 4 + t * 4;
            params.put(metaBase, oxArr[t]);
            params.put(metaBase + 1, ozArr[t]);
            params.put(metaBase + 2, blockStep);
            params.put(metaBase + 3, tileMetaW[t]);
            compiled.noiseTable().writeOctavePhases(params, headerInts + t * octCount * 4, oxArr[t], ozArr[t]);
        }
    }

    // =========================================================================
    // Minimal Headless MC 26.4 Server + DH Server Singletons
    // =========================================================================

    private static void initDhServerSingletons(File installDir) {
        if (SingletonInjector.INSTANCE.get(IWrapperFactory.class) == null) {
            DependencySetup.INSTANCE.createSharedBindings();
        }
        if (SingletonInjector.INSTANCE.get(IModChecker.class) == null) {
            SingletonInjector.INSTANCE.bind(IModChecker.class, new IModChecker() {
                @Override public boolean isModLoaded(String modName) { return false; }
                @Override public File modLocation(String modName) { return installDir; }
            });
        }
        if (SingletonInjector.INSTANCE.get(IMinecraftSharedWrapper.class) == null) {
            SingletonInjector.INSTANCE.bind(IMinecraftSharedWrapper.class, new IMinecraftSharedWrapper() {
                @Override public boolean isDedicatedServer() { return true; }
                @Override public File getInstallationDirectory() { return installDir; }
                @Override public int getPlayerCount() { return 0; }
                @Override public IServerLevelWrapper getLevelWrapper(String levelId) { return null; }
                @Override public boolean isServerThreadHealthy() { return true; }
                @Override public boolean supportsSurfaceGeneration() { return true; }
            });
        }
        DhApi.Delayed.wrapperFactory = WrapperFactory.INSTANCE;
    }

    private static final class ProfilerServer extends MinecraftServer {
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

        static ProfilerServer create(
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
                    "Profiler Level", GameType.CREATIVE, LevelSettings.DifficultySettings.DEFAULT, true, dataConfig);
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
                return new ProfilerServer(thread, storageAccess, packRepository, stem, readyLatch);
            } catch (Exception e) {
                throw new RuntimeException("Failed to initialize headless ProfilerServer", e);
            }
        }

        private ProfilerServer(
                Thread thread,
                LevelStorageSource.LevelStorageAccess storageAccess,
                PackRepository packRepository,
                WorldStem worldStem,
                CountDownLatch readyLatch
        ) {
            super(
                    thread, storageAccess, packRepository, worldStem,
                    Optional.of(new GameRules(ENABLED_FEATURES)),
                    java.net.Proxy.NO_PROXY, DataFixers.getDataFixer(), NO_SERVICES,
                    LoggingLevelLoadListener.forDedicatedServer(), false,
                    new NotificationManager(), DEFAULT_MIN_REKEY_TIME_MS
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
