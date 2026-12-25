package com.dhparallelism;

import com.dhparallelism.compiler.DeterministicFeatureCompiler;
import com.dhparallelism.compiler.LandmarkStructureCompiler;
import com.dhparallelism.compiler.LandmarkStructureCompiler.CompiledLandmarks;
import com.dhparallelism.compiler.LandmarkStructureCompiler.PlacedLandmarkPiece;
import com.dhparallelism.compiler.LandmarkStructureCompiler.StructureFamily;
import com.dhparallelism.compiler.NetherFortressLayoutSolver;
import com.dhparallelism.compiler.RavineCarverPlanner;
import com.dhparallelism.compiler.WorldShaderAssembler;
import com.dhparallelism.config.DhParallelismConfig;
import com.dhparallelism.vulkan.GlslToSpirvCompiler;
import com.dhparallelism.vulkan.VulkanComputeContext;
import com.dhparallelism.vulkan.VulkanComputePipeline;
import net.minecraft.SharedConstants;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Holder;
import net.minecraft.core.HolderLookup;
import net.minecraft.core.IdMap;
import net.minecraft.core.QuartPos;
import net.minecraft.core.registries.Registries;
import net.minecraft.data.registries.VanillaRegistries;
import net.minecraft.resources.ResourceKey;
import net.minecraft.server.Bootstrap;
import net.minecraft.util.context.ContextMap;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.LevelHeightAccessor;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.biome.BiomeResolver;
import net.minecraft.world.level.biome.BiomeSource;
import net.minecraft.world.level.biome.Biomes;
import net.minecraft.world.level.biome.Climate;
import net.minecraft.world.level.biome.MultiNoiseBiomeSource;
import net.minecraft.world.level.biome.MultiNoiseBiomeSourceParameterLists;
import net.minecraft.world.level.biome.NoiseBiomeResolver;
import net.minecraft.world.level.biome.TheEndBiomeSource;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.PipeBlock;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.chunk.CarvingMask;
import net.minecraft.world.level.chunk.PalettedContainerFactory;
import net.minecraft.world.level.chunk.ProtoChunk;
import net.minecraft.world.level.chunk.Strategy;
import net.minecraft.world.level.chunk.UpgradeData;
import net.minecraft.world.level.levelgen.Aquifer;
import net.minecraft.world.level.levelgen.Beardifier;
import net.minecraft.world.level.levelgen.ChunkTerrainBuilder;
import net.minecraft.world.level.levelgen.Heightmap;
import net.minecraft.world.level.levelgen.LegacyRandomSource;
import net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator;
import net.minecraft.world.level.levelgen.NoiseChunk;
import net.minecraft.world.level.levelgen.NoiseGeneratorSettings;
import net.minecraft.world.level.levelgen.NoiseSettings;
import net.minecraft.world.level.levelgen.RandomState;
import net.minecraft.world.level.levelgen.WorldgenRandom;
import net.minecraft.world.level.levelgen.XoroshiroRandomSource;
import net.minecraft.world.level.levelgen.carver.CanyonWorldCarver;
import net.minecraft.world.level.levelgen.carver.WorldCarver;
import net.minecraft.world.level.levelgen.densityfunction.DensityVolume;
import net.minecraft.world.level.levelgen.structure.BuiltinStructureSets;
import net.minecraft.world.level.levelgen.structure.StructurePiece;
import net.minecraft.world.level.levelgen.structure.StructureSet;
import net.minecraft.world.level.levelgen.structure.pieces.StructurePiecesBuilder;
import net.minecraft.world.level.levelgen.structure.placement.RandomSpreadStructurePlacement;
import net.minecraft.world.level.levelgen.structure.structures.NetherFortressPieces;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.MethodOrderer;
import org.junit.jupiter.api.Order;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestMethodOrder;
import org.lwjgl.system.MemoryUtil;

import java.nio.ByteBuffer;
import java.nio.IntBuffer;
import java.util.*;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Comprehensive Vanilla Parity Benchmark &amp; Scorecard Suite comparing Mojang's live MC 26.4
 * CPU worldgen ({@link NoiseChunk}, {@link ChunkTerrainBuilder}, {@link Biome},
 * {@link CanyonWorldCarver}, {@link StructureSet}, {@link WorldgenRandom}) directly against
 * DH Parallelism's Vulkan GPU compute shaders across:
 * <ol>
 *   <li>Multi-biome Overworld terrain, surface materials, subsurface layers &amp; fluid lines</li>
 *   <li>Nether &amp; End full 3D voxel/cavity, biome, lava-sea, and surface material parity</li>
 *   <li>Extreme coordinate (0 → 10M blocks) &amp; multi-seed precision drift</li>
 *   <li>Snow, ice freeze &amp; Frozen Ocean {@code SurfaceExtensions} iceberg parity</li>
 *   <li>Deterministic features: trees, seabed/river disks, surface lava lakes &amp; End chorus (D0–D2)</li>
 *   <li>All-dimension landmarks &amp; structures (Overworld, Nether, End) placement &amp; rasterization</li>
 *   <li>Ravine carver IoU vs. {@link CanyonWorldCarver} &amp; cross-detail LOD consistency (D0 → D12)</li>
 * </ol>
 */
@TestMethodOrder(MethodOrderer.OrderAnnotation.class)
public class VanillaParityScorecardTest {
    private static final long TEST_SEED = 123456789012345L;

    private record ScorecardRow(String category, String metric, String result, String details) {}

    private static HolderLookup.Provider lookup;
    private static PalettedContainerFactory containerFactory;
    private static VulkanComputeContext vulkan;
    private static final List<ScorecardRow> SCORECARD = new ArrayList<>();

    @BeforeAll
    static void setup() {
        SharedConstants.tryDetectVersion();
        Bootstrap.bootStrap();
        lookup = VanillaRegistries.createWorldLookup();
        containerFactory = buildContainerFactory(lookup);
        vulkan = VulkanComputeContext.create(-1);
        SCORECARD.clear();
        System.out.println("[VanillaParityScorecard] Vulkan GPU: " + vulkan.getDeviceName());
    }

    @AfterAll
    static void teardown() {
        if (vulkan != null) {
            vulkan.close();
        }
    }

    // =========================================================================
    // 1. Multi-Biome Overworld Terrain, Surface Block & Fluid Parity
    // =========================================================================

    @Test
    @Order(1)
    void test01_overworldMultiBiomeTerrainAndMaterialParity() {
        NoiseGeneratorSettings settings = lookup.lookupOrThrow(Registries.NOISE_SETTINGS)
                .getOrThrow(NoiseGeneratorSettings.OVERWORLD).value();
        RandomState rs = RandomState.createForTesting(lookup.lookupOrThrow(Registries.NOISE), TEST_SEED, settings);
        BiomeSource bs = MultiNoiseBiomeSource.createFromPreset(
                lookup.lookupOrThrow(Registries.MULTI_NOISE_BIOME_SOURCE_PARAMETER_LIST)
                        .getOrThrow(MultiNoiseBiomeSourceParameterLists.OVERWORLD));

        // Raw terrain + exact MaterialRule + Frozen Ocean icebergs (no random trees/structures so
        // comparison against ChunkTerrainBuilder is 100% apples-to-apples)
        WorldShaderAssembler.CompiledDimensionShader compiled = WorldShaderAssembler.assemble(
                settings, rs, bs, true, false,
                1, DhParallelismConfig.MAX_RUNS_PER_COLUMN, WorldShaderAssembler.MAX_BATCH_TILES,
                true, true, false, false, false, false, false, false, null, null, true, true);

        ByteBuffer spirv = GlslToSpirvCompiler.compileComputeShader(compiled.glslSource(), "scorecard_ow_terrain.comp");
        try (VulkanComputePipeline pipeline = createPipeline(compiled, spirv, 64)) {
            NoiseBiomeResolver resolver = bs.createUncachedResolver(rs);
            List<ResourceKey<Biome>> targets = List.of(
                    Biomes.PLAINS,
                    Biomes.DESERT,
                    Biomes.BADLANDS,
                    Biomes.STONY_PEAKS,
                    Biomes.FROZEN_OCEAN,
                    Biomes.SNOWY_TAIGA,
                    Biomes.SWAMP,
                    Biomes.MUSHROOM_FIELDS,
                    Biomes.FOREST,
                    Biomes.DEEP_OCEAN
            );

            Map<ResourceKey<Biome>, ChunkPos> foundChunks = findBiomeChunks(resolver, targets, 15, 220, 4);
            assertTrue(foundChunks.size() >= 8, "Should locate at least 8 distinct Overworld biomes, found " + foundChunks.size());

            int totalCols = 0;
            int totalBiomeSamples = 0;
            int exactBiomeMatches = 0;
            int exactHeightMatches = 0;
            int within1Height = 0;
            int within2Height = 0;
            int within4Height = 0;
            int exactTopBlockMatches = 0;
            int semanticTopMatches = 0;
            int top4LayerChecks = 0;
            int top4LayerMatches = 0;
            int waterPresenceMatches = 0;
            List<Integer> allHeightErrs = new ArrayList<>();

            System.out.println("\n=== [1] Overworld Multi-Biome Terrain & Material Parity (CPU ChunkTerrainBuilder vs GPU) ===");
            System.out.printf(Locale.ROOT,
                    "%-18s | %6s | %7s | %8s | %7s | %8s | %8s | %8s%n",
                    "Biome", "Biome%", "MeanErr", "P95/Max", "<=1 blk", "TopExact", "TopMat%", "Water%");
            System.out.println("-------------------+--------+---------+----------+---------+----------+----------+---------");

            int minY = compiled.minY();
            int height = compiled.height();
            int seaLevel = settings.seaLevel();
            List<BlockState> palette = compiled.materials().blockPalette();
            List<Holder<Biome>> biomePalette = compiled.biomes().biomePalette();
            int intsPerCol = pipeline.getIntsPerColumn();

            for (ResourceKey<Biome> key : targets) {
                ChunkPos cp = foundChunks.get(key);
                if (cp == null) continue;

                ProtoChunk cpuChunk = generateVanillaChunk(cp, settings, rs, bs, null);
                int ox = cp.getMinBlockX();
                int oz = cp.getMinBlockZ();
                int[] gpu = dispatchSingleTile(pipeline, compiled, ox, oz, 1, 16, 0);

                int bCols = 0, bBiomeHit = 0, bBiomeTot = 0;
                int bTopExact = 0, bTopSem = 0, bWaterHit = 0, bW1 = 0;
                List<Integer> bErrs = new ArrayList<>();
                BlockPos.MutableBlockPos mpos = new BlockPos.MutableBlockPos();

                for (int lz = 0; lz < 16; lz++) {
                    for (int lx = 0; lx < 16; lx++) {
                        int wx = ox + lx;
                        int wz = oz + lz;
                        int cpuTopRel = findCpuTopSolidRel(cpuChunk, lx, lz, minY, height, mpos);
                        boolean cpuHasWater = hasCpuSurfaceFluid(cpuChunk, lx, lz, minY, seaLevel, mpos);
                        BlockState cpuTopBlk = cpuTopRel > 0
                                ? cpuChunk.getBlockState(mpos.set(lx, minY + cpuTopRel - 1, lz))
                                : Blocks.AIR.defaultBlockState();

                        int colBase = (lz * 16 + lx) * intsPerCol;
                        GpuColSummary gs = summarizeGpuColumn(gpu, colBase, palette);
                        int err = Math.abs(cpuTopRel - gs.topSolidRel);
                        bErrs.add(err);
                        allHeightErrs.add(err);
                        bCols++;
                        totalCols++;

                        if (err == 0) exactHeightMatches++;
                        if (err <= 1) { within1Height++; bW1++; }
                        if (err <= 2) within2Height++;
                        if (err <= 4) within4Height++;
                        if (cpuHasWater == gs.hasWater) { waterPresenceMatches++; bWaterHit++; }

                        if (cpuTopBlk.getBlock() == gs.topSolidBlock.getBlock()) {
                            exactTopBlockMatches++;
                            bTopExact++;
                        }
                        if (sameSemanticMaterial(cpuTopBlk.getBlock(), gs.topSolidBlock.getBlock())) {
                            semanticTopMatches++;
                            bTopSem++;
                        }

                        // Top-4 subsurface material check on matched-height columns
                        if (err <= 1 && cpuTopRel >= 4) {
                            int topY = Math.min(cpuTopRel, gs.topSolidRel);
                            for (int dy = 0; dy < 4; dy++) {
                                int relY = topY - 1 - dy;
                                BlockState cb = cpuChunk.getBlockState(mpos.set(lx, minY + relY, lz));
                                BlockState gb = lookupGpuBlockAt(gpu, colBase, relY, palette);
                                top4LayerChecks++;
                                if (sameSemanticMaterial(cb.getBlock(), gb.getBlock())) {
                                    top4LayerMatches++;
                                }
                            }
                        }

                        // Quart-snapped 3D biome check at surface Y
                        int qy = QuartPos.fromBlock(Math.max(minY, Math.min(minY + height - 4, minY + Math.max(0, gs.topSolidRel - 1))));
                        Holder<Biome> cpuBio = resolver.getNoiseBiome(QuartPos.fromBlock(wx), qy, QuartPos.fromBlock(wz));
                        Holder<Biome> gpuBio = biomePalette.get(gs.topBiomeId);
                        bBiomeTot++;
                        totalBiomeSamples++;
                        if (sameBiome(cpuBio, gpuBio)) {
                            bBiomeHit++;
                            exactBiomeMatches++;
                        }
                    }
                }

                Collections.sort(bErrs);
                double meanErr = bErrs.stream().mapToInt(Integer::intValue).average().orElse(0.0);
                int p95 = percentile(bErrs, 95);
                int maxE = bErrs.get(bErrs.size() - 1);
                System.out.printf(Locale.ROOT,
                        "%-18s | %5.1f%% | %7.2f | %3d /%3d | %6.1f%% | %7.1f%% | %7.1f%% | %6.1f%%%n",
                        key.identifier().getPath(),
                        100.0 * bBiomeHit / bBiomeTot,
                        meanErr, p95, maxE,
                        100.0 * bW1 / bCols,
                        100.0 * bTopExact / bCols,
                        100.0 * bTopSem / bCols,
                        100.0 * bWaterHit / bCols);
            }

            Collections.sort(allHeightErrs);
            double overallMeanErr = allHeightErrs.stream().mapToInt(Integer::intValue).average().orElse(0.0);
            int overallP95 = percentile(allHeightErrs, 95);
            int overallMax = allHeightErrs.get(allHeightErrs.size() - 1);
            double biomePct = 100.0 * exactBiomeMatches / Math.max(1, totalBiomeSamples);
            double exactHPct = 100.0 * exactHeightMatches / totalCols;
            double w1Pct = 100.0 * within1Height / totalCols;
            double w4Pct = 100.0 * within4Height / totalCols;
            double topExactPct = 100.0 * exactTopBlockMatches / totalCols;
            double topSemPct = 100.0 * semanticTopMatches / totalCols;
            double sub4Pct = 100.0 * top4LayerMatches / Math.max(1, top4LayerChecks);
            double waterPct = 100.0 * waterPresenceMatches / totalCols;

            SCORECARD.add(new ScorecardRow("Overworld Biomes", "3D Quart Biome Match",
                    String.format(Locale.ROOT, "%.2f%%", biomePct),
                    exactBiomeMatches + "/" + totalBiomeSamples + " cols across " + foundChunks.size() + " biomes"));
            SCORECARD.add(new ScorecardRow("Overworld Terrain", "Surface Height Error",
                    String.format(Locale.ROOT, "%.2f blk mean (%.1f%% <=1)", overallMeanErr, w1Pct),
                    String.format(Locale.ROOT, "exact=%.1f%%, <=4=%.1f%%, P95=%d, max=%d (N=%d)",
                            exactHPct, w4Pct, overallP95, overallMax, totalCols)));
            SCORECARD.add(new ScorecardRow("Overworld Surface", "Top Block / Material",
                    String.format(Locale.ROOT, "%.1f%% exact / %.1f%% mat", topExactPct, topSemPct),
                    String.format(Locale.ROOT, "top-4 subsurface=%.1f%%, water mask=%.1f%%", sub4Pct, waterPct)));

            assertTrue(biomePct >= 99.0, "Overworld 3D biome parity should be >=99%, got " + biomePct);
            assertTrue(overallMeanErr <= 1.25, "Overworld multi-biome mean height err should be <=1.25, got " + overallMeanErr);
            assertTrue(topSemPct >= 88.0, "Overworld semantic surface material parity should be >=88%, got " + topSemPct);
            assertTrue(waterPct >= 95.0, "Overworld water presence parity should be >=95%, got " + waterPct);
        } finally {
            MemoryUtil.memFree(spirv);
        }
    }

    // =========================================================================
    // 2. Nether & End Full 3D Voxel, Cavity, Lava-Sea & Surface Parity
    // =========================================================================

    @Test
    @Order(2)
    void test02_netherAndEndFull3DParity() {
        // ---- THE NETHER (all 5 biomes) ----
        NoiseGeneratorSettings netherSettings = lookup.lookupOrThrow(Registries.NOISE_SETTINGS)
                .getOrThrow(NoiseGeneratorSettings.NETHER).value();
        RandomState netherRs = RandomState.createForTesting(lookup.lookupOrThrow(Registries.NOISE), TEST_SEED, netherSettings);
        BiomeSource netherBs = MultiNoiseBiomeSource.createFromPreset(
                lookup.lookupOrThrow(Registries.MULTI_NOISE_BIOME_SOURCE_PARAMETER_LIST)
                        .getOrThrow(MultiNoiseBiomeSourceParameterLists.NETHER));

        WorldShaderAssembler.CompiledDimensionShader netherCompiled = WorldShaderAssembler.assemble(
                netherSettings, netherRs, netherBs, false, true,
                1, DhParallelismConfig.MAX_RUNS_PER_COLUMN, WorldShaderAssembler.MAX_BATCH_TILES,
                true, true, false, false, false, false, false, false, null, null, true, true);
        ByteBuffer netherSpirv = GlslToSpirvCompiler.compileComputeShader(netherCompiled.glslSource(), "scorecard_nether.comp");
        try (VulkanComputePipeline pipeline = createPipeline(netherCompiled, netherSpirv, 64)) {
            NoiseBiomeResolver resolver = netherBs.createUncachedResolver(netherRs);
            List<ResourceKey<Biome>> netherBiomes = List.of(
                    Biomes.NETHER_WASTES, Biomes.CRIMSON_FOREST, Biomes.WARPED_FOREST,
                    Biomes.SOUL_SAND_VALLEY, Biomes.BASALT_DELTAS);
            Map<ResourceKey<Biome>, ChunkPos> chunks = findBiomeChunks(resolver, netherBiomes, 16, 120, 3);
            assertEquals(5, chunks.size(), "Must find all 5 Nether biomes");

            int minY = netherCompiled.minY();
            int height = netherCompiled.height();
            List<BlockState> palette = netherCompiled.materials().blockPalette();
            List<Holder<Biome>> biomePalette = netherCompiled.biomes().biomePalette();
            int intsPerCol = pipeline.getIntsPerColumn();

            long totalVoxels = 0, solidAirAgree = 0;
            long cavityInter = 0, cavityUnion = 0;
            int lavaColsTot = 0, lavaColsMatch = 0;
            int floorMatTot = 0, floorMatMatch = 0;
            int bioTot = 0, bioMatch = 0;

            System.out.println("\n=== [2a] Nether Full 3D Voxel, Cavity & Surface Parity (All 5 Biomes) ===");
            for (ResourceKey<Biome> key : netherBiomes) {
                ChunkPos cp = chunks.get(key);
                ProtoChunk cpu = generateVanillaChunk(cp, netherSettings, netherRs, netherBs, null);
                int ox = cp.getMinBlockX(), oz = cp.getMinBlockZ();
                int[] gpu = dispatchSingleTile(pipeline, netherCompiled, ox, oz, 1, 16, 0);
                BlockPos.MutableBlockPos mpos = new BlockPos.MutableBlockPos();

                long bAgree = 0, bVox = 0;
                int bFloorTot = 0, bFloorHit = 0;

                for (int lz = 0; lz < 16; lz++) {
                    for (int lx = 0; lx < 16; lx++) {
                        int colBase = (lz * 16 + lx) * intsPerCol;
                        BlockState[] gpuCol = unpackGpuColumnBlocks(gpu, colBase, height, palette);
                        boolean cpuLavaAtSea = cpu.getBlockState(mpos.set(lx, 31, lz)).is(Blocks.LAVA);
                        boolean gpuLavaAtSea = gpuCol[31 - minY].is(Blocks.LAVA);
                        lavaColsTot++;
                        if (cpuLavaAtSea == gpuLavaAtSea) lavaColsMatch++;

                        // 3D voxel solid/non-solid agreement across Y=0..127
                        for (int y = 0; y < height; y++) {
                            BlockState cb = cpu.getBlockState(mpos.set(lx, minY + y, lz));
                            BlockState gb = gpuCol[y];
                            boolean cSolid = !cb.isAir() && !cb.is(Blocks.LAVA);
                            boolean gSolid = !gb.isAir() && !gb.is(Blocks.LAVA);
                            totalVoxels++;
                            bVox++;
                            if (cSolid == gSolid) {
                                solidAirAgree++;
                                bAgree++;
                            }
                            if (!cSolid && !gSolid) cavityInter++;
                            if (!cSolid || !gSolid) cavityUnion++;
                        }

                        // Find exposed cavern floor (air above solid in Y=32..118) for material parity
                        for (int y = 115; y >= 33; y--) {
                            BlockState above = cpu.getBlockState(mpos.set(lx, minY + y, lz));
                            BlockState below = cpu.getBlockState(mpos.set(lx, minY + y - 1, lz));
                            if (above.isAir() && !below.isAir() && !below.is(Blocks.LAVA)) {
                                BlockState gBelow = gpuCol[y - 1];
                                if (!gBelow.isAir() && !gBelow.is(Blocks.LAVA)) {
                                    floorMatTot++;
                                    bFloorTot++;
                                    if (sameSemanticMaterial(below.getBlock(), gBelow.getBlock())) {
                                        floorMatMatch++;
                                        bFloorHit++;
                                    }
                                }
                                break;
                            }
                        }

                        // 3D Biome check at Y=64
                        int qx = QuartPos.fromBlock(ox + lx), qz = QuartPos.fromBlock(oz + lz);
                        Holder<Biome> cBio = resolver.getNoiseBiome(qx, QuartPos.fromBlock(64), qz);
                        int gBioId = lookupGpuBiomeAt(gpu, colBase, 64 - minY);
                        bioTot++;
                        if (sameBiome(cBio, biomePalette.get(gBioId))) bioMatch++;
                    }
                }
                System.out.printf(Locale.ROOT, "  %-18s: 3D voxel agree=%.2f%%, exposed floor mat=%.1f%% (%d cols)%n",
                        key.identifier().getPath(),
                        100.0 * bAgree / bVox,
                        100.0 * bFloorHit / Math.max(1, bFloorTot),
                        bFloorTot);
            }

            double nVoxPct = 100.0 * solidAirAgree / totalVoxels;
            double nCavIoU = 100.0 * cavityInter / Math.max(1, cavityUnion);
            double nLavaPct = 100.0 * lavaColsMatch / lavaColsTot;
            double nFloorPct = 100.0 * floorMatMatch / Math.max(1, floorMatTot);
            double nBioPct = 100.0 * bioMatch / bioTot;

            SCORECARD.add(new ScorecardRow("Nether 3D", "Voxel / Cavity / Lava",
                    String.format(Locale.ROOT, "%.2f%% voxel / %.1f%% IoU", nVoxPct, nCavIoU),
                    String.format(Locale.ROOT, "biome=%.1f%%, lavaSea=%.1f%%, floorMat=%.1f%% (5 biomes, %d vox)",
                            nBioPct, nLavaPct, nFloorPct, totalVoxels)));

            assertTrue(nVoxPct >= 97.0, "Nether 3D voxel parity should be >=97%, got " + nVoxPct);
            assertTrue(nLavaPct >= 95.0, "Nether lava sea parity should be >=95%, got " + nLavaPct);
            assertTrue(nBioPct >= 95.0, "Nether biome parity should be >=95%, got " + nBioPct);
        } finally {
            MemoryUtil.memFree(netherSpirv);
        }

        // ---- THE END (all 5 biomes) ----
        NoiseGeneratorSettings endSettings = lookup.lookupOrThrow(Registries.NOISE_SETTINGS)
                .getOrThrow(NoiseGeneratorSettings.END).value();
        RandomState endRs = RandomState.createForTesting(lookup.lookupOrThrow(Registries.NOISE), TEST_SEED, endSettings);
        BiomeSource endBs = TheEndBiomeSource.create(lookup.lookupOrThrow(Registries.BIOME));

        WorldShaderAssembler.CompiledDimensionShader endCompiled = WorldShaderAssembler.assemble(
                endSettings, endRs, endBs, false, false,
                1, DhParallelismConfig.MAX_RUNS_PER_COLUMN, WorldShaderAssembler.MAX_BATCH_TILES,
                true, true, false, false, false, false, false, false, null, null, true, true);
        ByteBuffer endSpirv = GlslToSpirvCompiler.compileComputeShader(endCompiled.glslSource(), "scorecard_end.comp");
        try (VulkanComputePipeline pipeline = createPipeline(endCompiled, endSpirv, 64)) {
            NoiseBiomeResolver resolver = endBs.createUncachedResolver(endRs);
            List<ResourceKey<Biome>> endBiomes = List.of(
                    Biomes.THE_END, Biomes.END_HIGHLANDS, Biomes.END_MIDLANDS,
                    Biomes.SMALL_END_ISLANDS, Biomes.END_BARRENS);
            Map<ResourceKey<Biome>, ChunkPos> chunks = new LinkedHashMap<>();
            chunks.put(Biomes.THE_END, new ChunkPos(0, 0));
            for (int cz = 68; cz <= 120 && chunks.size() < 5; cz += 2) {
                for (int cx = 68; cx <= 120 && chunks.size() < 5; cx += 2) {
                    Holder<Biome> b = resolver.getNoiseBiome(QuartPos.fromBlock(cx * 16 + 8), 15, QuartPos.fromBlock(cz * 16 + 8));
                    for (ResourceKey<Biome> k : endBiomes) {
                        if (!chunks.containsKey(k) && b.is(k)) {
                            chunks.put(k, new ChunkPos(cx, cz));
                        }
                    }
                }
            }

            int noiseH = endSettings.noiseSettings().height();
            List<BlockState> palette = endCompiled.materials().blockPalette();
            List<Holder<Biome>> biomePalette = endCompiled.biomes().biomePalette();
            int intsPerCol = pipeline.getIntsPerColumn();

            long endVoxTot = 0, endVoxAgree = 0;
            int endLandInter = 0, endLandUnion = 0;
            int endBioTot = 0, endBioHit = 0;
            List<Integer> endHeightErrs = new ArrayList<>();

            for (var e : chunks.entrySet()) {
                ChunkPos cp = e.getValue();
                ProtoChunk cpu = generateVanillaChunk(cp, endSettings, endRs, endBs, null);
                int ox = cp.getMinBlockX(), oz = cp.getMinBlockZ();
                int[] gpu = dispatchSingleTile(pipeline, endCompiled, ox, oz, 1, 16, 0);
                BlockPos.MutableBlockPos mpos = new BlockPos.MutableBlockPos();

                for (int lz = 0; lz < 16; lz++) {
                    for (int lx = 0; lx < 16; lx++) {
                        int colBase = (lz * 16 + lx) * intsPerCol;
                        BlockState[] gpuCol = unpackGpuColumnBlocks(gpu, colBase, noiseH, palette);
                        int cpuTop = findCpuTopSolidRel(cpu, lx, lz, 0, noiseH, mpos);
                        int gpuTop = 0;
                        for (int y = noiseH - 1; y >= 0; y--) {
                            if (!gpuCol[y].isAir()) { gpuTop = y + 1; break; }
                        }
                        boolean cLand = cpuTop > 0, gLand = gpuTop > 0;
                        if (cLand && gLand) {
                            endLandInter++;
                            endHeightErrs.add(Math.abs(cpuTop - gpuTop));
                        }
                        if (cLand || gLand) endLandUnion++;

                        for (int y = 0; y < noiseH; y++) {
                            boolean cSol = !cpu.getBlockState(mpos.set(lx, y, lz)).isAir();
                            boolean gSol = !gpuCol[y].isAir();
                            endVoxTot++;
                            if (cSol == gSol) endVoxAgree++;
                        }
                        Holder<Biome> cBio = resolver.getNoiseBiome(QuartPos.fromBlock(ox + lx), 15, QuartPos.fromBlock(oz + lz));
                        Holder<Biome> gBio = biomePalette.get(lookupGpuBiomeAt(gpu, colBase, Math.max(0, gpuTop - 1)));
                        endBioTot++;
                        if (sameBiome(cBio, gBio)) endBioHit++;
                    }
                }
            }

            double eVoxPct = 100.0 * endVoxAgree / endVoxTot;
            double eLandIoU = 100.0 * endLandInter / Math.max(1, endLandUnion);
            double eMeanErr = endHeightErrs.stream().mapToInt(Integer::intValue).average().orElse(0.0);
            double eBioPct = 100.0 * endBioHit / endBioTot;

            System.out.printf(Locale.ROOT,
                    "=== [2b] End Full 3D Parity (%d biomes): biome=%.2f%%, 3D voxel=%.2f%%, islandIoU=%.2f%%, meanErr=%.2f blk ===%n",
                    chunks.size(), eBioPct, eVoxPct, eLandIoU, eMeanErr);

            SCORECARD.add(new ScorecardRow("The End 3D", "3D Voxel / Island IoU",
                    String.format(Locale.ROOT, "%.2f%% voxel / %.2f%% IoU", eVoxPct, eLandIoU),
                    String.format(Locale.ROOT, "biome=%.2f%%, meanHeightErr=%.2f blk (%d biomes)", eBioPct, eMeanErr, chunks.size())));

            assertTrue(eBioPct >= 99.9, "End biome parity must be ~100%, got " + eBioPct);
            assertTrue(eVoxPct >= 99.0, "End 3D voxel parity should be >=99%, got " + eVoxPct);
            assertTrue(eMeanErr <= 0.25, "End mean height error should be <=0.25, got " + eMeanErr);
        } finally {
            MemoryUtil.memFree(endSpirv);
        }
    }

    // =========================================================================
    // 3. Extreme Coordinate (0 -> 10,000,000 blocks) & Multi-Seed Drift Parity
    // =========================================================================

    @Test
    @Order(3)
    void test03_extremeCoordinateAndMultiSeedDriftParity() {
        NoiseGeneratorSettings settings = lookup.lookupOrThrow(Registries.NOISE_SETTINGS)
                .getOrThrow(NoiseGeneratorSettings.OVERWORLD).value();
        BiomeSource bs = MultiNoiseBiomeSource.createFromPreset(
                lookup.lookupOrThrow(Registries.MULTI_NOISE_BIOME_SOURCE_PARAMETER_LIST)
                        .getOrThrow(MultiNoiseBiomeSourceParameterLists.OVERWORLD));

        int[][] coords = {
                {0, 0},
                {10_000, -10_000},
                {100_000, -250_000},
                {1_000_000, -1_000_000},
                {10_000_000, -10_000_000}
        };
        long[] seeds = {123456789012345L, -9876543210987L, 0L, 7777777L};

        System.out.println("\n=== [3] Extreme Coordinate & Multi-Seed Precision Drift ===");
        double minW1Pct = 100.0;
        double errAt10M = 0.0;
        double minBiomePct = 100.0;
        StringBuilder coordSummary = new StringBuilder();

        // 3a. Coordinate scale sweep on TEST_SEED
        {
            RandomState rs = RandomState.createForTesting(lookup.lookupOrThrow(Registries.NOISE), TEST_SEED, settings);
            WorldShaderAssembler.CompiledDimensionShader compiled = WorldShaderAssembler.assemble(
                    settings, rs, bs, true, false,
                    1, DhParallelismConfig.MAX_RUNS_PER_COLUMN, WorldShaderAssembler.MAX_BATCH_TILES,
                    true, true, false, false, false, false, false, false, null, null, true, true);
            ByteBuffer spirv = GlslToSpirvCompiler.compileComputeShader(compiled.glslSource(), "scorecard_coords.comp");
            try (VulkanComputePipeline pipeline = createPipeline(compiled, spirv, 64)) {
                NoiseBiomeResolver resolver = bs.createUncachedResolver(rs);
                for (int[] c : coords) {
                    int baseCx = Math.floorDiv(c[0], 16);
                    int baseCz = Math.floorDiv(c[1], 16);
                    double sumErr = 0.0, sumBio = 0.0, sumW1 = 0.0;
                    for (int dz = 0; dz < 2; dz++) {
                        for (int dx = 0; dx < 2; dx++) {
                            double[] r = measureChunkHeightAndBiome(
                                    pipeline, compiled, settings, rs, bs, resolver, new ChunkPos(baseCx + dx, baseCz + dz));
                            sumErr += r[0];
                            sumBio += r[1];
                            sumW1 += r[2];
                        }
                    }
                    double meanErr = sumErr / 4.0;
                    double bioPct = sumBio / 4.0;
                    double w1Pct = sumW1 / 4.0;
                    minW1Pct = Math.min(minW1Pct, w1Pct);
                    minBiomePct = Math.min(minBiomePct, bioPct);
                    if (Math.abs(c[0]) >= 10_000_000) {
                        errAt10M = meanErr;
                    }
                    System.out.printf(Locale.ROOT, "  Coord (%10d, %11d) [2x2 ch]: meanErr=%.2f blk, <=1=%.1f%%, biome=%.2f%%%n",
                            baseCx * 16, baseCz * 16, meanErr, w1Pct, bioPct);
                    if (coordSummary.length() > 0) coordSummary.append(", ");
                    coordSummary.append(String.format(Locale.ROOT, "%s=%.2f", formatDist(Math.abs(c[0])), meanErr));
                }
            } finally {
                MemoryUtil.memFree(spirv);
            }
        }

        // 3b. Multi-seed sweep at (100k, -100k)
        double worstSeedErr = 0.0;
        for (long seed : seeds) {
            RandomState rs = RandomState.createForTesting(lookup.lookupOrThrow(Registries.NOISE), seed, settings);
            WorldShaderAssembler.CompiledDimensionShader compiled = WorldShaderAssembler.assemble(
                    settings, rs, bs, true, false,
                    1, DhParallelismConfig.MAX_RUNS_PER_COLUMN, WorldShaderAssembler.MAX_BATCH_TILES,
                    true, true, false, false, false, false, false, false, null, null, true, true);
            ByteBuffer spirv = GlslToSpirvCompiler.compileComputeShader(compiled.glslSource(), "scorecard_seed_" + seed + ".comp");
            try (VulkanComputePipeline pipeline = createPipeline(compiled, spirv, 64)) {
                NoiseBiomeResolver resolver = bs.createUncachedResolver(rs);
                double[] res = measureChunkHeightAndBiome(pipeline, compiled, settings, rs, bs, resolver, new ChunkPos(6250, -6250));
                worstSeedErr = Math.max(worstSeedErr, res[0]);
                minW1Pct = Math.min(minW1Pct, res[2]);
                minBiomePct = Math.min(minBiomePct, res[1]);
                System.out.printf(Locale.ROOT, "  Seed %16d @ (100k,-100k): meanErr=%.2f blk, <=1=%.1f%%, biome=%.2f%%%n",
                        seed, res[0], res[2], res[1]);
            } finally {
                MemoryUtil.memFree(spirv);
            }
        }

        SCORECARD.add(new ScorecardRow("Coord & Seed Drift", "0 -> 10M Blocks & 4 Seeds",
                String.format(Locale.ROOT, "10M=%.2f blk, %.1f%% bio", errAt10M, minBiomePct),
                String.format(Locale.ROOT, "min <=1blk=%.1f%%, seeds<=%.2f | %s", minW1Pct, worstSeedErr, coordSummary)));

        assertTrue(errAt10M <= 1.0, "Mean height err at 10M blocks should be <=1.0, got " + errAt10M);
        assertTrue(minW1Pct >= 88.0, "At least 88% of columns across 0..10M & 4 seeds must be within <=1 blk, got " + minW1Pct);
        assertTrue(worstSeedErr <= 1.5, "Multi-seed mean height err should be <=1.5, got " + worstSeedErr);
        assertTrue(minBiomePct >= 98.0, "Biome parity across 0..10M & 4 seeds should be >=98%, got " + minBiomePct);
    }

    // =========================================================================
    // 4. Snow, Ice Freeze & Frozen Ocean Iceberg Parity
    // =========================================================================

    @Test
    @Order(4)
    void test04_snowIceAndFrozenOceanIcebergParity() {
        NoiseGeneratorSettings settings = lookup.lookupOrThrow(Registries.NOISE_SETTINGS)
                .getOrThrow(NoiseGeneratorSettings.OVERWORLD).value();
        RandomState rs = RandomState.createForTesting(lookup.lookupOrThrow(Registries.NOISE), TEST_SEED, settings);
        BiomeSource bs = MultiNoiseBiomeSource.createFromPreset(
                lookup.lookupOrThrow(Registries.MULTI_NOISE_BIOME_SOURCE_PARAMETER_LIST)
                        .getOrThrow(MultiNoiseBiomeSourceParameterLists.OVERWORLD));

        // Enable snow & ice + SurfaceExtensions icebergs (trees OFF via featureFlags so snow/ice/icebergs are pure)
        WorldShaderAssembler.CompiledDimensionShader compiled = WorldShaderAssembler.assemble(
                settings, rs, bs, true, false,
                1, DhParallelismConfig.MAX_RUNS_PER_COLUMN, WorldShaderAssembler.MAX_BATCH_TILES,
                true, true, true, true, false, false, false, false, null, null, true, true);
        ByteBuffer spirv = GlslToSpirvCompiler.compileComputeShader(compiled.glslSource(), "scorecard_snow_ice.comp");
        try (VulkanComputePipeline pipeline = createPipeline(compiled, spirv, 64)) {
            NoiseBiomeResolver resolver = bs.createUncachedResolver(rs);
            List<ResourceKey<Biome>> snowBiomes = List.of(
                    Biomes.SNOWY_PLAINS, Biomes.SNOWY_TAIGA, Biomes.GROVE,
                    Biomes.FROZEN_OCEAN, Biomes.TAIGA, Biomes.PLAINS, Biomes.DESERT);
            Map<ResourceKey<Biome>, ChunkPos> chunks = findBiomeChunks(resolver, snowBiomes, 15, 220, 4);

            int minY = compiled.minY();
            int seaLevel = settings.seaLevel();
            List<BlockState> palette = compiled.materials().blockPalette();
            int intsPerCol = pipeline.getIntsPerColumn();

            int snowTP = 0, snowFP = 0, snowFN = 0, snowTN = 0;
            int iceTP = 0, iceFP = 0, iceFN = 0, iceTN = 0;

            for (var e : chunks.entrySet()) {
                ChunkPos cp = e.getValue();
                int ox = cp.getMinBlockX(), oz = cp.getMinBlockZ();
                int[] gpu = dispatchSingleTile(pipeline, compiled, ox, oz, 1, 16, 1 | 4);
                BlockPos.MutableBlockPos mpos = new BlockPos.MutableBlockPos();

                for (int lz = 0; lz < 16; lz++) {
                    for (int lx = 0; lx < 16; lx++) {
                        int wx = ox + lx, wz = oz + lz;
                        GpuColSummary gs = summarizeGpuColumn(gpu, (lz * 16 + lx) * intsPerCol, palette);
                        if (gs.topSolidRel <= 0) continue;
                        int topWy = minY + gs.topSolidRel;
                        Holder<Biome> bio = resolver.getNoiseBiome(
                                QuartPos.fromBlock(wx), QuartPos.fromBlock(Math.max(minY, topWy - 1)), QuartPos.fromBlock(wz));
                        Biome bVal = bio.value();

                        if (gs.hasWater || gs.topSolidBlock.is(Blocks.ICE)) {
                            // Water column: compare sea-level freeze against vanilla Biome.coldEnoughToSnow at seaLevel
                            boolean vanillaFreeze = bVal.hasPrecipitation()
                                    && bVal.coldEnoughToSnow(mpos.set(wx, seaLevel - 1, wz), seaLevel);
                            boolean gpuFrozen = gs.topSolidBlock.is(Blocks.ICE)
                                    || gs.topSolidBlock.is(Blocks.PACKED_ICE)
                                    || gs.topSolidBlock.is(Blocks.BLUE_ICE);
                            if (vanillaFreeze && gpuFrozen) iceTP++;
                            else if (!vanillaFreeze && gpuFrozen) iceFP++;
                            else if (vanillaFreeze) iceFN++;
                            else iceTN++;
                        } else if (topWy > seaLevel) {
                            boolean vanillaSnow = bVal.hasPrecipitation()
                                    && bVal.coldEnoughToSnow(mpos.set(wx, topWy, wz), seaLevel);
                            boolean gpuSnow = gs.topSolidBlock.is(Blocks.SNOW)
                                    || gs.topSolidBlock.is(Blocks.SNOW_BLOCK)
                                    || gs.topSolidBlock.is(Blocks.POWDER_SNOW);
                            if (vanillaSnow && gpuSnow) snowTP++;
                            else if (!vanillaSnow && gpuSnow) snowFP++;
                            else if (vanillaSnow) snowFN++;
                            else snowTN++;
                        }
                    }
                }
            }

            // Frozen Ocean SurfaceExtensions iceberg parity vs CPU ChunkTerrainBuilder (featureFlags = 1|4|8 = snow + icebergs)
            int bergColsCpu = 0, bergColsGpu = 0, bergInter = 0;
            List<Integer> bergHeightErrs = new ArrayList<>();
            ChunkPos frozenCp = chunks.get(Biomes.FROZEN_OCEAN);
            if (frozenCp != null) {
                // Scan a 4x4 chunk area around frozenCp to catch broad SurfaceExtensions icebergs
                for (int dcz = -1; dcz <= 2; dcz++) {
                    for (int dcx = -1; dcx <= 2; dcx++) {
                        ChunkPos cp = new ChunkPos(frozenCp.x() + dcx, frozenCp.z() + dcz);
                        ProtoChunk cpu = generateVanillaChunk(cp, settings, rs, bs, null);
                        int[] gpu = dispatchSingleTile(pipeline, compiled, cp.getMinBlockX(), cp.getMinBlockZ(), 1, 16, 1 | 4 | 8);
                        BlockPos.MutableBlockPos mpos = new BlockPos.MutableBlockPos();
                        for (int lz = 0; lz < 16; lz++) {
                            for (int lx = 0; lx < 16; lx++) {
                                int cpuTop = findCpuTopSolidRel(cpu, lx, lz, minY, compiled.height(), mpos);
                                BlockState cb = cpuTop > 0 ? cpu.getBlockState(mpos.set(lx, minY + cpuTop - 1, lz)) : Blocks.AIR.defaultBlockState();
                                boolean cBerg = (minY + cpuTop > seaLevel) && isIcebergBlock(cb.getBlock());
                                GpuColSummary gs = summarizeGpuColumn(gpu, (lz * 16 + lx) * intsPerCol, palette);
                                boolean gBerg = (minY + gs.topSolidRel > seaLevel) && isIcebergBlock(gs.topSolidBlock.getBlock());
                                if (cBerg) bergColsCpu++;
                                if (gBerg) bergColsGpu++;
                                if (cBerg && gBerg) {
                                    bergInter++;
                                    bergHeightErrs.add(Math.abs(cpuTop - gs.topSolidRel));
                                }
                            }
                        }
                    }
                }
            }

            double snowF1 = f1Score(snowTP, snowFP, snowFN);
            double snowAcc = 100.0 * (snowTP + snowTN) / Math.max(1, snowTP + snowTN + snowFP + snowFN);
            double iceAcc = 100.0 * (iceTP + iceTN) / Math.max(1, iceTP + iceTN + iceFP + iceFN);
            double bergRecall = 100.0 * bergInter / Math.max(1, bergColsCpu);
            double bergIoU = 100.0 * bergInter / Math.max(1, bergColsCpu + bergColsGpu - bergInter);
            double bergMeanErr = bergHeightErrs.stream().mapToInt(Integer::intValue).average().orElse(0.0);

            System.out.printf(Locale.ROOT,
                    "%n=== [4] Snow, Ice & Frozen Ocean Iceberg Parity ===%n"
                            + "  Snow: acc=%.2f%%, F1=%.2f%% (TP=%d, FP=%d, FN=%d, TN=%d)%n"
                            + "  Sea Ice: acc=%.2f%% (TP=%d, FP=%d, FN=%d, TN=%d)%n"
                            + "  Frozen Ocean SurfaceExtensions Icebergs: recall=%.2f%% (%d/%d), meanHeightErr=%.2f blk (+%d IcebergFeature pillar cols, IoU=%.1f%%)%n",
                    snowAcc, snowF1, snowTP, snowFP, snowFN, snowTN,
                    iceAcc, iceTP, iceFP, iceFN, iceTN,
                    bergRecall, bergInter, bergColsCpu, bergMeanErr, Math.max(0, bergColsGpu - bergInter), bergIoU);

            SCORECARD.add(new ScorecardRow("Snow & Sea Ice", "Vanilla Temp Rule Match",
                    String.format(Locale.ROOT, "%.1f%% snow / %.1f%% ice", snowAcc, iceAcc),
                    String.format(Locale.ROOT, "snow F1=%.1f%% (FP=%d), SurfaceExt icebergs=%.1f%% recall (%.2f blk err)",
                            snowF1, snowFP, bergRecall, bergMeanErr)));

            assertTrue(snowAcc >= 92.0, "Snow rule accuracy should be >=92%, got " + snowAcc);
            assertEquals(0, snowFP, "Must have 0 false-positive snow leaks in warm/dry biomes");
            if (bergColsCpu > 0) {
                assertTrue(bergRecall >= 95.0, "Frozen Ocean SurfaceExtensions iceberg recall should be >=95%, got " + bergRecall);
                assertTrue(bergMeanErr <= 0.5, "Frozen Ocean SurfaceExtensions iceberg height error should be <=0.5, got " + bergMeanErr);
            }
        } finally {
            MemoryUtil.memFree(spirv);
        }
    }

    // =========================================================================
    // 5. Deterministic Features Parity (Trees, Disks, Surface Lakes, Chorus D0–D2)
    // =========================================================================

    @Test
    @Order(5)
    void test05_deterministicFeaturesParity() {
        NoiseGeneratorSettings owSettings = lookup.lookupOrThrow(Registries.NOISE_SETTINGS)
                .getOrThrow(NoiseGeneratorSettings.OVERWORLD).value();
        RandomState owRs = RandomState.createForTesting(lookup.lookupOrThrow(Registries.NOISE), TEST_SEED, owSettings);
        BiomeSource owBs = MultiNoiseBiomeSource.createFromPreset(
                lookup.lookupOrThrow(Registries.MULTI_NOISE_BIOME_SOURCE_PARAMETER_LIST)
                        .getOrThrow(MultiNoiseBiomeSourceParameterLists.OVERWORLD));

        DhParallelismConfig cfg = new DhParallelismConfig();
        cfg.enableOverworldStructures = false;
        cfg.enableVillageStructures = false;
        cfg.enableSurfaceRavines = false;

        WorldShaderAssembler.CompiledDimensionShader owCompiled = WorldShaderAssembler.assemble(
                owSettings, owRs, owBs, true, false, cfg);
        ByteBuffer owSpirv = GlslToSpirvCompiler.compileComputeShader(owCompiled.glslSource(), "scorecard_features.comp");

        int totalTreeRootsExpected = 0, totalTreeRootsFound = 0;
        int flatLakesExpected = 0, flatLakesFound = 0;
        int hillsideLakesTested = 0, hillsideLakesRejected = 0;

        try (VulkanComputePipeline pipeline = createPipeline(owCompiled, owSpirv, 64)) {
            NoiseBiomeResolver resolver = owBs.createUncachedResolver(owRs);
            List<BlockState> palette = owCompiled.materials().blockPalette();
            int intsPerCol = pipeline.getIntsPerColumn();
            int minY = owCompiled.minY();
            var det = owCompiled.materials().deterministicFeatures();

            // 5a. Wooded biomes tree coverage & species parity
            List<ResourceKey<Biome>> forestBiomes = List.of(
                    Biomes.FOREST, Biomes.BIRCH_FOREST, Biomes.TAIGA,
                    Biomes.DARK_FOREST, Biomes.JUNGLE, Biomes.CHERRY_GROVE);
            Map<ResourceKey<Biome>, ChunkPos> fChunks = findBiomeChunks(resolver, forestBiomes, 15, 220, 4);

            System.out.println("\n=== [5] Deterministic Features Parity (Trees, Lakes & Chorus) ===");
            for (var e : fChunks.entrySet()) {
                ChunkPos cp = e.getValue();
                int ox = cp.getMinBlockX() - 16, oz = cp.getMinBlockZ() - 16;
                int[] gpu = dispatchSingleTile(pipeline, owCompiled, ox, oz, 1, 64, 1 | 2 | 4 | 8 | 16 | 64);

                int logCols = 0, leafCols = 0, landCols = 0;
                for (int lz = 16; lz < 32; lz++) {
                    for (int lx = 16; lx < 32; lx++) {
                        GpuColSummary gs = summarizeGpuColumn(gpu, (lz * 64 + lx) * intsPerCol, palette);
                        if (!gs.hasWater && gs.topSolidRel > 0) landCols++;
                        if (gs.hasLog) logCols++;
                        if (gs.hasLeaves) leafCols++;
                    }
                }
                if (landCols >= 64) {
                    totalTreeRootsExpected++;
                    if (logCols > 0 && leafCols > logCols) {
                        totalTreeRootsFound++;
                    }
                }
                System.out.printf(Locale.ROOT, "  Tree biome %-14s: logCols=%3d, leafCols=%3d (canopy=%.1f%% of %d land cols)%n",
                        e.getKey().identifier().getPath(), logCols, leafCols,
                        100.0 * leafCols / Math.max(1, landCols), landCols);
            }

            // 5b. Surface Lava Lake parity (flat terrain placement vs hillside rejection)
            if (det.hasLakes()) {
                var lakeSpec = det.lakes().get(0);
                NoiseSettings ns = owSettings.noiseSettings();
                LevelHeightAccessor ha = LevelHeightAccessor.create(ns.minY(), ns.height());
                NoiseBasedChunkGenerator hGen = new NoiseBasedChunkGenerator(owBs, Holder.direct(owSettings));
                WorldgenRandom wgr = new WorldgenRandom(new XoroshiroRandomSource(TEST_SEED));

                for (int cz = -50; cz <= 50 && (flatLakesExpected < 6 || hillsideLakesTested < 6); cz++) {
                    for (int cx = -50; cx <= 50 && (flatLakesExpected < 6 || hillsideLakesTested < 6); cx++) {
                        long decSeed = wgr.setDecorationSeed(TEST_SEED, cx * 16, cz * 16);
                        wgr.setFeatureSeed(decSeed, lakeSpec.featureIdx(), lakeSpec.stepIdx());
                        if (wgr.nextFloat() >= (1.0f / lakeSpec.rarityChance())) continue;
                        int lx = cx * 16 + wgr.nextInt(16);
                        int lz = cz * 16 + wgr.nextInt(16);
                        int sy = hGen.getFirstOccupiedHeight(lx, lz, Heightmap.Types.WORLD_SURFACE_WG, ha, owRs);
                        if (sy <= owSettings.seaLevel() + 2) continue;

                        // Check terrain flatness in 12x12 ring around lake origin
                        int minH = sy, maxH = sy;
                        for (int dz = -6; dz <= 6; dz += 3) {
                            for (int dx = -6; dx <= 6; dx += 3) {
                                int nh = hGen.getFirstOccupiedHeight(lx + dx, lz + dz, Heightmap.Types.WORLD_SURFACE_WG, ha, owRs);
                                minH = Math.min(minH, nh);
                                maxH = Math.max(maxH, nh);
                            }
                        }
                        boolean isFlat = (maxH - minH) <= 2;
                        boolean isSteep = (sy - minH) >= 5;
                        if (!isFlat && !isSteep) continue;
                        if (isFlat && flatLakesExpected >= 6) continue;
                        if (isSteep && hillsideLakesTested >= 6) continue;

                        int tileOx = lx - 32, tileOz = lz - 32;
                        int[] gpu = dispatchSingleTile(pipeline, owCompiled, tileOx, tileOz, 1, 64, 1 | 64);
                        int lavaCols = 0;
                        for (int dz = -8; dz <= 8; dz++) {
                            for (int dx = -8; dx <= 8; dx++) {
                                int colBase = ((32 + dz) * 64 + (32 + dx)) * intsPerCol;
                                if (columnContainsBlock(gpu, colBase, Blocks.LAVA, minY + owSettings.seaLevel() - minY, palette)) {
                                    lavaCols++;
                                }
                            }
                        }
                        if (isFlat) {
                            flatLakesExpected++;
                            if (lavaCols >= 4) flatLakesFound++;
                        } else {
                            hillsideLakesTested++;
                            if (lavaCols == 0) hillsideLakesRejected++;
                        }
                    }
                }
                System.out.printf(Locale.ROOT,
                        "  Surface Lava Lakes: flat-ground placed=%d/%d, hillside false-positives rejected=%d/%d%n",
                        flatLakesFound, flatLakesExpected, hillsideLakesRejected, hillsideLakesTested);
            }
        } finally {
            MemoryUtil.memFree(owSpirv);
        }

        // 5c. End Chorus Fruit parity across D0 (exact), D1 (2x2), and D2 (4x4)
        NoiseGeneratorSettings endSettings = lookup.lookupOrThrow(Registries.NOISE_SETTINGS)
                .getOrThrow(NoiseGeneratorSettings.END).value();
        RandomState endRs = RandomState.createForTesting(lookup.lookupOrThrow(Registries.NOISE), TEST_SEED, endSettings);
        BiomeSource endBs = TheEndBiomeSource.create(lookup.lookupOrThrow(Registries.BIOME));
        WorldShaderAssembler.CompiledDimensionShader endCompiled = WorldShaderAssembler.assemble(
                endSettings, endRs, endBs, false, false,
                1, DhParallelismConfig.MAX_RUNS_PER_COLUMN, WorldShaderAssembler.MAX_BATCH_TILES,
                true, true, true, true, true, true, true, true, null, null, true, true);
        ByteBuffer endSpirv = GlslToSpirvCompiler.compileComputeShader(endCompiled.glslSource(), "scorecard_chorus.comp");
        int d1PlantCols = 0, d2PlantCols = 0;
        double d1Ms = 0, d2Ms = 0;
        try (VulkanComputePipeline pipeline = createPipeline(endCompiled, endSpirv, 64)) {
            NoiseBiomeResolver resolver = endBs.createUncachedResolver(endRs);
            ChunkPos hiCp = new ChunkPos(75, 75);
            outer:
            for (int cz = 70; cz < 110; cz++) {
                for (int cx = 70; cx < 110; cx++) {
                    if (resolver.getNoiseBiome(QuartPos.fromBlock(cx * 16 + 8), 15, QuartPos.fromBlock(cz * 16 + 8))
                            .is(Biomes.END_HIGHLANDS)) {
                        hiCp = new ChunkPos(cx, cz);
                        break outer;
                    }
                }
            }
            int ox = hiCp.getMinBlockX() - 16, oz = hiCp.getMinBlockZ() - 16;
            List<BlockState> palette = endCompiled.materials().blockPalette();
            int intsPerCol = pipeline.getIntsPerColumn();

            long t1 = System.nanoTime();
            int[] d1 = dispatchSingleTile(pipeline, endCompiled, ox, oz, 2, 64, 1 | 2 | 32);
            d1Ms = (System.nanoTime() - t1) / 1_000_000.0;
            d1PlantCols = countColumnsWithBlock(d1, 64 * 64, intsPerCol, Blocks.CHORUS_PLANT, palette);

            long t2 = System.nanoTime();
            int[] d2 = dispatchSingleTile(pipeline, endCompiled, ox, oz, 4, 64, 1 | 2 | 32);
            d2Ms = (System.nanoTime() - t2) / 1_000_000.0;
            d2PlantCols = countColumnsWithBlock(d2, 64 * 64, intsPerCol, Blocks.CHORUS_PLANT, palette);

            System.out.printf(Locale.ROOT,
                    "  End Chorus Coarse LODs: D1=%d plant cols (%.2f ms), D2=%d plant cols (%.2f ms)%n",
                    d1PlantCols, d1Ms, d2PlantCols, d2Ms);
        } finally {
            MemoryUtil.memFree(endSpirv);
        }

        SCORECARD.add(new ScorecardRow("Deterministic Features", "Trees / Lakes / Chorus",
                String.format(Locale.ROOT, "trees=%d/%d, lakes=%d/%d", totalTreeRootsFound, totalTreeRootsExpected, flatLakesFound, flatLakesExpected),
                String.format(Locale.ROOT, "hillsideReject=%d/%d, chorus D1=%d cols (%.1fms) D2=%d cols (%.1fms)",
                        hillsideLakesRejected, hillsideLakesTested, d1PlantCols, d1Ms, d2PlantCols, d2Ms)));

        assertEquals(totalTreeRootsExpected, totalTreeRootsFound, "Every wooded biome must emit trees with trunks & canopies");
        assertTrue(d1PlantCols > 0 && d2PlantCols > 0, "Chorus plants must render visibly at D1 and D2 without zooming");
    }

    // =========================================================================
    // 6. All-Dimension Landmarks & Structures Placement + Rasterization Parity
    // =========================================================================

    @Test
    @Order(6)
    void test06_allDimensionLandmarksAndStructuresParity() {
        var structSetLookup = lookup.lookupOrThrow(Registries.STRUCTURE_SET);

        // Overworld structures
        NoiseGeneratorSettings owSettings = lookup.lookupOrThrow(Registries.NOISE_SETTINGS)
                .getOrThrow(NoiseGeneratorSettings.OVERWORLD).value();
        RandomState owRs = RandomState.createForTesting(lookup.lookupOrThrow(Registries.NOISE), TEST_SEED, owSettings);
        BiomeSource owBs = MultiNoiseBiomeSource.createFromPreset(
                lookup.lookupOrThrow(Registries.MULTI_NOISE_BIOME_SOURCE_PARAMETER_LIST)
                        .getOrThrow(MultiNoiseBiomeSourceParameterLists.OVERWORLD));
        DhParallelismConfig cfg = new DhParallelismConfig();
        WorldShaderAssembler.CompiledDimensionShader owCompiled = WorldShaderAssembler.assemble(
                owSettings, owRs, owBs, true, false, cfg);
        CompiledLandmarks owLandmarks = owCompiled.landmarks();
        assertNotNull(owLandmarks);

        // Nether structures
        NoiseGeneratorSettings netherSettings = lookup.lookupOrThrow(Registries.NOISE_SETTINGS)
                .getOrThrow(NoiseGeneratorSettings.NETHER).value();
        RandomState netherRs = RandomState.createForTesting(lookup.lookupOrThrow(Registries.NOISE), TEST_SEED, netherSettings);
        BiomeSource netherBs = MultiNoiseBiomeSource.createFromPreset(
                lookup.lookupOrThrow(Registries.MULTI_NOISE_BIOME_SOURCE_PARAMETER_LIST)
                        .getOrThrow(MultiNoiseBiomeSourceParameterLists.NETHER));
        WorldShaderAssembler.CompiledDimensionShader netherCompiled = WorldShaderAssembler.assemble(
                netherSettings, netherRs, netherBs, false, true, cfg);
        CompiledLandmarks netherLandmarks = netherCompiled.landmarks();
        assertNotNull(netherLandmarks);

        // End structures
        NoiseGeneratorSettings endSettings = lookup.lookupOrThrow(Registries.NOISE_SETTINGS)
                .getOrThrow(NoiseGeneratorSettings.END).value();
        RandomState endRs = RandomState.createForTesting(lookup.lookupOrThrow(Registries.NOISE), TEST_SEED, endSettings);
        BiomeSource endBs = TheEndBiomeSource.create(lookup.lookupOrThrow(Registries.BIOME));
        WorldShaderAssembler.CompiledDimensionShader endCompiled = WorldShaderAssembler.assemble(
                endSettings, endRs, endBs, false, false, cfg);
        CompiledLandmarks endLandmarks = endCompiled.landmarks();
        assertNotNull(endLandmarks);

        // Verify 100% region chunk-coordinate placement parity vs Mojang's live RandomSpreadStructurePlacement!
        record FamilyCheck(String name, CompiledLandmarks landmarks, StructureFamily family, ResourceKey<StructureSet> setKey) {}
        List<FamilyCheck> checks = List.of(
                new FamilyCheck("VILLAGE", owLandmarks, StructureFamily.VILLAGE, BuiltinStructureSets.VILLAGES),
                new FamilyCheck("OCEAN_MONUMENT", owLandmarks, StructureFamily.OCEAN_MONUMENT, BuiltinStructureSets.OCEAN_MONUMENTS),
                new FamilyCheck("WOODLAND_MANSION", owLandmarks, StructureFamily.WOODLAND_MANSION, BuiltinStructureSets.WOODLAND_MANSIONS),
                new FamilyCheck("DESERT_PYRAMID", owLandmarks, StructureFamily.DESERT_PYRAMID, BuiltinStructureSets.DESERT_PYRAMIDS),
                new FamilyCheck("JUNGLE_TEMPLE", owLandmarks, StructureFamily.JUNGLE_TEMPLE, BuiltinStructureSets.JUNGLE_TEMPLES),
                new FamilyCheck("PILLAGER_OUTPOST", owLandmarks, StructureFamily.PILLAGER_OUTPOST, BuiltinStructureSets.PILLAGER_OUTPOSTS),
                new FamilyCheck("NETHER_FORTRESS", netherLandmarks, StructureFamily.NETHER_FORTRESS, BuiltinStructureSets.NETHER_COMPLEXES),
                new FamilyCheck("BASTION_REMNANT", netherLandmarks, StructureFamily.BASTION_REMNANT, BuiltinStructureSets.NETHER_COMPLEXES),
                new FamilyCheck("END_CITY", endLandmarks, StructureFamily.END_CITY, BuiltinStructureSets.END_CITIES)
        );

        System.out.println("\n=== [6] All-Dimension Structure Placement Parity (9 Families vs Vanilla StructureSet) ===");
        int totalRegionsChecked = 0;
        int totalRegionCoordsMatched = 0;
        int familiesWithStructures = 0;

        for (FamilyCheck fc : checks) {
            StructureSet set = structSetLookup.getOrThrow(fc.setKey).value();
            RandomSpreadStructurePlacement placement = (RandomSpreadStructurePlacement) set.placement();
            int matched = 0, total = 0, activeRegions = 0, totalPieces = 0;

            for (int rz = -3; rz <= 3; rz++) {
                for (int rx = -3; rx <= 3; rx++) {
                    ChunkPos expectedCp = placement.getPotentialStructureChunk(
                            TEST_SEED, rx * placement.spacing(), rz * placement.spacing());
                    ChunkPos actualCp = fc.landmarks.getPotentialChunkForRegion(fc.family, rx, rz);
                    total++;
                    totalRegionsChecked++;
                    if (expectedCp.equals(actualCp)) {
                        matched++;
                        totalRegionCoordsMatched++;
                    }
                    if (Math.abs(rx) <= 2 && Math.abs(rz) <= 2) {
                        List<PlacedLandmarkPiece> pieces = fc.landmarks.getPiecesForRegion(fc.family, rx, rz);
                        if (!pieces.isEmpty()) {
                            activeRegions++;
                            totalPieces += pieces.size();
                        }
                    }
                }
            }
            if (activeRegions > 0) familiesWithStructures++;
            System.out.printf(Locale.ROOT,
                    "  %-18s: regionChunkParity=%2d/%2d (%.1f%%), spawnedIn5x5=%2d regions (%4d pieces)%n",
                    fc.name, matched, total, 100.0 * matched / total, activeRegions, totalPieces);
            assertEquals(total, matched, fc.name + " region chunk placement must match vanilla RandomSpreadStructurePlacement 100%");
        }

        // Exact Nether Fortress piece-for-piece layout parity check (16 fortresses)
        int fortExact = 0, fortPieces = 0;
        for (int i = 0; i < 16; i++) {
            long seed = TEST_SEED + i * 7919L;
            ChunkPos cp = new ChunkPos(8 + i * 4, -10 - i * 3);
            WorldgenRandom r1 = new WorldgenRandom(new LegacyRandomSource(0L));
            r1.setLargeFeatureSeed(seed, cp.x(), cp.z());
            StructurePiecesBuilder builder = new StructurePiecesBuilder();
            NetherFortressPieces.StartPiece start = new NetherFortressPieces.StartPiece(r1, cp.getBlockX(2), cp.getBlockZ(2));
            builder.addPiece(start);
            start.addChildren(start, builder, r1);
            List<StructurePiece> pending = start.pendingChildren;
            while (!pending.isEmpty()) {
                StructurePiece next = pending.remove(r1.nextInt(pending.size()));
                next.addChildren(start, builder, r1);
            }
            builder.moveInsideHeights(r1, 48, 70);
            List<StructurePiece> vPieces = builder.build().pieces();

            WorldgenRandom r2 = new WorldgenRandom(new LegacyRandomSource(0L));
            r2.setLargeFeatureSeed(seed, cp.x(), cp.z());
            var oPieces = NetherFortressLayoutSolver.generateThreadSafe(cp, r2);
            boolean allEq = vPieces.size() == oPieces.size();
            for (int p = 0; allEq && p < vPieces.size(); p++) {
                if (!vPieces.get(p).getBoundingBox().equals(oPieces.get(p).boundingBox())) allEq = false;
            }
            if (allEq) fortExact++;
            fortPieces += vPieces.size();
        }

        double coordPct = 100.0 * totalRegionCoordsMatched / totalRegionsChecked;
        SCORECARD.add(new ScorecardRow("Landmarks (All 3 Dims)", "9 Families Placement",
                String.format(Locale.ROOT, "%.2f%% chunk / %d/16 fort", coordPct, fortExact),
                String.format(Locale.ROOT, "%d/%d region coords, %d/9 families active in 5x5, %d fortress pcs",
                        totalRegionCoordsMatched, totalRegionsChecked, familiesWithStructures, fortPieces)));

        assertEquals(16, fortExact, "Nether Fortress layout solver must match vanilla 100%");
    }

    // =========================================================================
    // 7. Ravine Carver Parity vs CanyonWorldCarver & Cross-Detail LOD Consistency
    // =========================================================================

    @Test
    @Order(7)
    void test07_ravineCarverAndCrossDetailLodParity() {
        NoiseGeneratorSettings settings = lookup.lookupOrThrow(Registries.NOISE_SETTINGS)
                .getOrThrow(NoiseGeneratorSettings.OVERWORLD).value();
        RandomState rs = RandomState.createForTesting(lookup.lookupOrThrow(Registries.NOISE), TEST_SEED, settings);
        BiomeSource bs = MultiNoiseBiomeSource.createFromPreset(
                lookup.lookupOrThrow(Registries.MULTI_NOISE_BIOME_SOURCE_PARAMETER_LIST)
                        .getOrThrow(MultiNoiseBiomeSourceParameterLists.OVERWORLD));

        DhParallelismConfig cfg = new DhParallelismConfig();
        cfg.enableOverworldStructures = false;
        cfg.enableVillageStructures = false;
        cfg.enableProceduralTrees = false;
        cfg.enableSurfaceLakes = false;
        cfg.enableSurfaceRavines = true;

        WorldShaderAssembler.CompiledDimensionShader compiled = WorldShaderAssembler.assemble(
                settings, rs, bs, true, false, cfg);
        RavineCarverPlanner.CompiledRavines ravines = compiled.ravines();
        assertNotNull(ravines);

        // 7a. Compare GPU carved footprint against Mojang's live CanyonWorldCarver on real ravine chunks!
        CanyonWorldCarver vanillaCanyon = null;
        int canyonCarverIdx = 0;
        for (Holder<Biome> b : compiled.biomes().biomePalette()) {
            int idx = 0;
            for (Holder<WorldCarver> c : b.value().getGenerationSettings().getCarvers()) {
                if (c.value() instanceof CanyonWorldCarver cw) {
                    vanillaCanyon = cw;
                    canyonCarverIdx = idx;
                    break;
                }
                idx++;
            }
            if (vanillaCanyon != null) break;
        }
        assertNotNull(vanillaCanyon, "Must extract vanilla CanyonWorldCarver");

        // Find a surface-breaking ravine
        RavineCarverPlanner.PlannedRavine targetRavine = null;
        for (int r = 0; r <= 40 && targetRavine == null; r += 8) {
            var list = ravines.getRavinesInBlockBounds(-r * 16, -r * 16, r * 16 + 512, r * 16 + 512);
            if (!list.isEmpty()) {
                targetRavine = list.get(0);
            }
        }
        assertNotNull(targetRavine, "Must locate a surface-breaking ravine");

        ByteBuffer spirv = GlslToSpirvCompiler.compileComputeShader(compiled.glslSource(), "scorecard_ravine_lod.comp");
        try (VulkanComputePipeline pipeline = createPipeline(compiled, spirv, 64)) {
            int intsPerCol = pipeline.getIntsPerColumn();
            int minY = compiled.minY();
            int height = compiled.height();
            List<BlockState> palette = compiled.materials().blockPalette();

            int tileOx = Math.floorDiv(targetRavine.minBlockX(), 16) * 16 - 16;
            int tileOz = Math.floorDiv(targetRavine.minBlockZ(), 16) * 16 - 16;
            int[] gpuOn = dispatchSingleTile(pipeline, compiled, tileOx, tileOz, 1, 64, 1 | 128);
            int[] gpuOff = dispatchSingleTile(pipeline, compiled, tileOx, tileOz, 1, 64, 1);

            // Run vanilla CanyonWorldCarver into CarvingMask for the 4x4 chunks of this tile
            int cpuCarvedCols = 0, gpuCarvedCols = 0, bothCarved = 0;
            int startCx = Math.floorDiv(tileOx, 16);
            int startCz = Math.floorDiv(tileOz, 16);
            for (int dcz = 0; dcz < 4; dcz++) {
                for (int dcx = 0; dcx < 4; dcx++) {
                    ChunkPos targetCp = new ChunkPos(startCx + dcx, startCz + dcz);
                    CarvingMask mask = new CarvingMask(minY, minY + height - 1);
                    WorldgenRandom crng = new WorldgenRandom(new LegacyRandomSource(0L));
                    for (int scz = targetCp.z() - 8; scz <= targetCp.z() + 8; scz++) {
                        for (int scx = targetCp.x() - 8; scx <= targetCp.x() + 8; scx++) {
                            crng.setLargeFeatureSeed(TEST_SEED + canyonCarverIdx, scx, scz);
                            if (vanillaCanyon.isStartChunk(crng)) {
                                // MC 26.4 CanyonWorldCarver.carve(anchors, rng, targetChunk, startChunk, mask)
                                vanillaCanyon.carve(rs.verticalAnchors(), crng, targetCp, new ChunkPos(scx, scz), mask);
                            }
                        }
                    }
                    for (int lz = 0; lz < 16; lz++) {
                        for (int lx = 0; lx < 16; lx++) {
                            int gx = dcx * 16 + lx;
                            int gz = dcz * 16 + lz;
                            int base = (gz * 64 + gx) * intsPerCol;
                            GpuColSummary offCol = summarizeGpuColumn(gpuOff, base, palette);
                            GpuColSummary onCol = summarizeGpuColumn(gpuOn, base, palette);
                            // Check if vanilla canyon carved near/through the surface top 6 blocks
                            boolean cpuCutSurface = false;
                            if (!offCol.hasWater && offCol.topSolidRel > 10) {
                                var colMask = mask.getColumn(lx, lz);
                                int topY = minY + offCol.topSolidRel - 1;
                                for (int y = topY; y >= Math.max(minY, topY - 4); y--) {
                                    if (colMask.isCarved(y)) {
                                        cpuCutSurface = true;
                                        break;
                                    }
                                }
                            }
                            boolean gpuCutSurface = (offCol.topSolidRel - onCol.topSolidRel) >= 3;
                            if (cpuCutSurface) cpuCarvedCols++;
                            if (gpuCutSurface) gpuCarvedCols++;
                            if (cpuCutSurface && gpuCutSurface) bothCarved++;
                        }
                    }
                }
            }
            double ravineIoU = 100.0 * bothCarved / Math.max(1, cpuCarvedCols + gpuCarvedCols - bothCarved);
            double ravineRecall = 100.0 * bothCarved / Math.max(1, cpuCarvedCols);
            double ravinePrec = 100.0 * bothCarved / Math.max(1, gpuCarvedCols);

            System.out.printf(Locale.ROOT,
                    "%n=== [7a] Surface Ravine Carver Parity (vs Vanilla CanyonWorldCarver) ===%n"
                            + "  Carved surface cols: cpu=%d, gpu=%d, overlap=%d -> IoU=%.1f%%, Prec=%.1f%%, Recall=%.1f%%%n",
                    cpuCarvedCols, gpuCarvedCols, bothCarved, ravineIoU, ravinePrec, ravineRecall);

            SCORECARD.add(new ScorecardRow("Ravine Carver", "Surface Cut IoU vs Vanilla",
                    String.format(Locale.ROOT, "%.1f%% IoU (P=%.0f%% / R=%.0f%%)", ravineIoU, ravinePrec, ravineRecall),
                    String.format(Locale.ROOT, "cpu=%d, gpu=%d, overlap=%d cols", cpuCarvedCols, gpuCarvedCols, bothCarved)));
            assertTrue(ravineIoU >= 80.0, "Surface ravine IoU vs vanilla CanyonWorldCarver should be >=80%, got " + ravineIoU);

            // 7b. Cross-Detail LOD Consistency (D0 -> D1 -> D2 -> D3 -> D4)
            // Build 4x4 Detail-0 ground truth covering 256x256 blocks [0..255, 0..255]
            int[][] d0Height = new int[256][256];
            int[][] d0Biome = new int[256][256];
            boolean[][] d0Water = new boolean[256][256];
            for (int tz = 0; tz < 4; tz++) {
                for (int tx = 0; tx < 4; tx++) {
                    int[] tile = dispatchSingleTile(pipeline, compiled, tx * 64, tz * 64, 1, 64, 1);
                    for (int lz = 0; lz < 64; lz++) {
                        for (int lx = 0; lx < 64; lx++) {
                            GpuColSummary gs = summarizeGpuColumn(tile, (lz * 64 + lx) * intsPerCol, palette);
                            d0Height[tz * 64 + lz][tx * 64 + lx] = gs.topSolidRel;
                            d0Biome[tz * 64 + lz][tx * 64 + lx] = gs.topBiomeId;
                            d0Water[tz * 64 + lz][tx * 64 + lx] = gs.hasWater;
                        }
                    }
                }
            }

            System.out.println("\n=== [7b] Cross-Detail LOD Consistency (Coarse GPU vs Downsampled Detail-0) ===");
            System.out.printf(Locale.ROOT, "%-10s | %9s | %8s | %8s | %8s%n",
                    "Detail", "MeanHErr", "Biome%", "Water%", "GPU ms");
            System.out.println("-----------+-----------+----------+----------+---------");

            StringBuilder lodSummary = new StringBuilder();
            for (int detail : new int[]{1, 2, 3, 4}) {
                int step = 1 << detail;
                int cols = Math.min(64, 256 / step); // fits inside 64x64 tile & 256x256 D0 reference
                long t0 = System.nanoTime();
                int[] coarse = dispatchSingleTile(pipeline, compiled, 0, 0, step, 64, 1);
                double ms = (System.nanoTime() - t0) / 1_000_000.0;

                double sumErr = 0.0;
                int bioHit = 0, watHit = 0, n = 0;
                for (int cz = 0; cz < cols; cz++) {
                    for (int cx = 0; cx < cols; cx++) {
                        GpuColSummary gs = summarizeGpuColumn(coarse, (cz * 64 + cx) * intsPerCol, palette);
                        // Compare against exact point sample at (cx*step, cz*step) in D0
                        int bx = cx * step, bz = cz * step;
                        sumErr += Math.abs(gs.topSolidRel - d0Height[bz][bx]);
                        if (gs.topBiomeId == d0Biome[bz][bx]) bioHit++;
                        if (gs.hasWater == d0Water[bz][bx]) watHit++;
                        n++;
                    }
                }
                double meanErr = sumErr / n;
                double bioPct = 100.0 * bioHit / n;
                double watPct = 100.0 * watHit / n;
                System.out.printf(Locale.ROOT, "Detail %-3d | %6.2f bk | %7.1f%% | %7.1f%% | %6.2fms%n",
                        detail, meanErr, bioPct, watPct, ms);
                if (lodSummary.length() > 0) lodSummary.append(", ");
                lodSummary.append(String.format(Locale.ROOT, "D%d=%.2fbk", detail, meanErr));
                assertTrue(meanErr <= 2.5, "Detail " + detail + " point-sampled height error vs D0 should be <=2.5, got " + meanErr);
            }

            SCORECARD.add(new ScorecardRow("Cross-Detail LODs", "D1–D4 vs Detail-0",
                    lodSummary.toString(), "Point-sampled height, biome & water consistency across 256x256"));
        } finally {
            MemoryUtil.memFree(spirv);
        }
    }

    // =========================================================================
    // 8. Consolidated Markdown Vanilla Parity Scorecard
    // =========================================================================

    @Test
    @Order(8)
    void test08_printConsolidatedScorecard() {
        System.out.println("\n==========================================================================================================");
        System.out.println("                         DH PARALLELISM — VANILLA PARITY SCORECARD (" + vulkan.getDeviceName() + ")");
        System.out.println("==========================================================================================================");
        System.out.printf(Locale.ROOT, "| %-22s | %-25s | %-28s | %s%n", "Category", "Metric", "Measured Parity", "Details");
        System.out.println("|------------------------|---------------------------|------------------------------|-----------------------------------------------");
        for (ScorecardRow row : SCORECARD) {
            System.out.printf(Locale.ROOT, "| %-22s | %-25s | %-28s | %s%n",
                    row.category, row.metric, row.result, row.details);
        }
        System.out.println("==========================================================================================================\n");
        assertTrue(SCORECARD.size() >= 8, "Scorecard must record all parity categories");
    }

    // =========================================================================
    // Helpers: Live Vanilla MC 26.4 Chunk Generator & GPU Unpackers
    // =========================================================================

    private static PalettedContainerFactory buildContainerFactory(HolderLookup.Provider provider) {
        HolderLookup.RegistryLookup<Biome> biomeLookup = provider.lookupOrThrow(Registries.BIOME);
        List<Holder<Biome>> allBiomes = biomeLookup.listElements().map(h -> (Holder<Biome>) h).toList();
        Map<Holder<Biome>, Integer> idByHolder = new HashMap<>(allBiomes.size() * 2);
        for (int i = 0; i < allBiomes.size(); i++) {
            idByHolder.put(allBiomes.get(i), i);
        }
        IdMap<Holder<Biome>> biomeIdMap = new IdMap<>() {
            @Override
            public int getId(Holder<Biome> value) {
                return idByHolder.getOrDefault(value, -1);
            }

            @Override
            public Holder<Biome> byId(int id) {
                return (id >= 0 && id < allBiomes.size()) ? allBiomes.get(id) : null;
            }

            @Override
            public int size() {
                return allBiomes.size();
            }

            @Override
            public Iterator<Holder<Biome>> iterator() {
                return allBiomes.iterator();
            }
        };
        Strategy<BlockState> blockStrat = Strategy.createForBlockStates(Block.BLOCK_STATE_REGISTRY);
        Strategy<Holder<Biome>> noiseBiomeStrat = Strategy.createForNoiseBiomes(biomeIdMap);
        Strategy<Holder<Biome>> biomeStrat = Strategy.createForBiomes(biomeIdMap);
        Holder<Biome> plains = biomeLookup.getOrThrow(Biomes.PLAINS);
        return new PalettedContainerFactory(
                blockStrat, Blocks.AIR.defaultBlockState(), null,
                plains, noiseBiomeStrat, null, biomeStrat, null);
    }

    private static ProtoChunk generateVanillaChunk(
            ChunkPos cp,
            NoiseGeneratorSettings settings,
            RandomState rs,
            BiomeSource biomeSource,
            CarvingMask carvingMask
    ) {
        NoiseSettings ns = settings.noiseSettings();
        LevelHeightAccessor heightAccessor = LevelHeightAccessor.create(ns.minY(), ns.height());
        ProtoChunk proto = new ProtoChunk(cp, UpgradeData.EMPTY, heightAccessor, containerFactory, null);

        DensityVolume volume = new DensityVolume(
                16, ns.height(), 16, cp.getMinBlockX(), ns.minY(), cp.getMinBlockZ());
        ContextMap ctxMap = ContextMap.builder()
                .set(Beardifier.CONTEXT_KEY, Beardifier.EMPTY)
                .build();

        Aquifer.FluidStatus seaFluid = new Aquifer.FluidStatus(settings.seaLevel(), settings.defaultFluid());
        Aquifer.FluidStatus lavaFluid = new Aquifer.FluidStatus(-54, Blocks.LAVA.defaultBlockState());
        Aquifer.FluidPicker fluidPicker = (x, y, z) -> y < Math.min(-54, settings.seaLevel()) ? lavaFluid : seaFluid;

        try (NoiseChunk nc = new NoiseChunk(
                rs, volume, ctxMap, settings.noiseRouter().finalDensity(),
                settings.aquifers().orElse(null), fluidPicker)) {
            Climate.Sampler climate = settings.noiseRouter().createClimateSampler(nc.cachingSamplers());
            NoiseBiomeResolver noiseResolver = biomeSource.createResolver(climate);
            BiomeResolver blockResolver = (bx, by, bz) ->
                    noiseResolver.getNoiseBiome(QuartPos.fromBlock(bx), QuartPos.fromBlock(by), QuartPos.fromBlock(bz));
            proto.fillBiomes(blockResolver);
            proto.setPersistedStatus(net.minecraft.world.level.chunk.status.ChunkStatus.BIOMES);

            ChunkTerrainBuilder builder = new ChunkTerrainBuilder(
                    rs, nc.cachingSamplers(), nc.volumeWithBlocks(),
                    settings.materialRule().value(), proto, biomeSource.possibleBiomes());
            CarvingMask mask = carvingMask != null ? carvingMask : new CarvingMask(ns.minY(), ns.minY() + ns.height() - 1);
            builder.fillChunk(proto, nc, mask);
        }
        return proto;
    }

    private static double[] measureChunkHeightAndBiome(
            VulkanComputePipeline pipeline,
            WorldShaderAssembler.CompiledDimensionShader compiled,
            NoiseGeneratorSettings settings,
            RandomState rs,
            BiomeSource bs,
            NoiseBiomeResolver resolver,
            ChunkPos cp
    ) {
        ProtoChunk cpu = generateVanillaChunk(cp, settings, rs, bs, null);
        int ox = cp.getMinBlockX(), oz = cp.getMinBlockZ();
        int[] gpu = dispatchSingleTile(pipeline, compiled, ox, oz, 1, 16, 0);
        int minY = compiled.minY(), height = compiled.height();
        int intsPerCol = pipeline.getIntsPerColumn();
        List<BlockState> palette = compiled.materials().blockPalette();
        List<Holder<Biome>> biomePalette = compiled.biomes().biomePalette();
        BlockPos.MutableBlockPos mpos = new BlockPos.MutableBlockPos();

        double sumErr = 0.0;
        int w1 = 0, bioHit = 0;
        for (int lz = 0; lz < 16; lz++) {
            for (int lx = 0; lx < 16; lx++) {
                int cpuTop = findCpuTopSolidRel(cpu, lx, lz, minY, height, mpos);
                GpuColSummary gs = summarizeGpuColumn(gpu, (lz * 16 + lx) * intsPerCol, palette);
                int err = Math.abs(cpuTop - gs.topSolidRel);
                sumErr += err;
                if (err <= 1) w1++;
                int qy = QuartPos.fromBlock(Math.max(minY, Math.min(minY + height - 4, minY + Math.max(0, gs.topSolidRel - 1))));
                Holder<Biome> cBio = resolver.getNoiseBiome(QuartPos.fromBlock(ox + lx), qy, QuartPos.fromBlock(oz + lz));
                if (sameBiome(cBio, biomePalette.get(gs.topBiomeId))) bioHit++;
            }
        }
        return new double[]{sumErr / 256.0, 100.0 * bioHit / 256.0, 100.0 * w1 / 256.0};
    }

    private static VulkanComputePipeline createPipeline(
            WorldShaderAssembler.CompiledDimensionShader compiled,
            ByteBuffer spirv,
            int maxWidth
    ) {
        return new VulkanComputePipeline(
                vulkan, spirv,
                compiled.noiseTable().buildPermTableArray(),
                compiled.biomes().rTreeBufferData(),
                compiled.materials().clayBandBlockIds(),
                compiled.structureAtlasData(),
                compiled.maxStructurePieceInts(),
                1, maxWidth, 1, compiled.maxRunsPerColumn(), compiled.paramsBufferInts()
        );
    }

    private static int[] dispatchSingleTile(
            VulkanComputePipeline pipeline,
            WorldShaderAssembler.CompiledDimensionShader compiled,
            int originX, int originZ, int step, int width, int featureFlags
    ) {
        int intsPerCol = pipeline.getIntsPerColumn();
        int[] out = new int[width * width * intsPerCol];
        int octCount = Math.max(1, compiled.noiseTable().getOctaveCount());
        pipeline.dispatchAndRead(
                width, 1,
                (p, piecesBuf) -> {
                    p.put(0, width);
                    p.put(1, 1);
                    p.put(2, octCount);
                    p.put(3, featureFlags);
                    int packedPieceSpan = 0;
                    if (piecesBuf != null && compiled.landmarks() != null && (featureFlags & 32) != 0) {
                        int[] tileSpans = new int[1];
                        compiled.landmarks().writeBatchPieces(
                                piecesBuf, new int[]{originX}, new int[]{originZ},
                                new int[]{step}, width, 1, LandmarkStructureCompiler.MASK_ALL, tileSpans);
                        packedPieceSpan = tileSpans[0];
                    }
                    if (piecesBuf != null && compiled.ravines() != null) {
                        compiled.ravines().writeBatchRavines(
                                piecesBuf, compiled.ravineDataBaseInts(),
                                new int[]{originX}, new int[]{originZ}, new int[]{step},
                                width, 1, compiled.maxBatchTiles(), (featureFlags & 128) != 0);
                    }
                    p.put(4, originX);
                    p.put(5, originZ);
                    p.put(6, step);
                    p.put(7, packedPieceSpan);
                    compiled.noiseTable().writeOctavePhases(p, WorldShaderAssembler.PARAMS_HEADER_INTS, originX, originZ);
                },
                buf -> buf.get(0, out, 0, out.length)
        );
        return out;
    }

    private static Map<ResourceKey<Biome>, ChunkPos> findBiomeChunks(
            NoiseBiomeResolver resolver,
            List<ResourceKey<Biome>> targets,
            int quartY,
            int maxChunkRadius,
            int chunkStep
    ) {
        Map<ResourceKey<Biome>, ChunkPos> found = new LinkedHashMap<>();
        for (int r = 0; r <= maxChunkRadius && found.size() < targets.size(); r += chunkStep) {
            for (int cz = -r; cz <= r && found.size() < targets.size(); cz += chunkStep) {
                for (int cx = -r; cx <= r && found.size() < targets.size(); cx += chunkStep) {
                    if (Math.abs(cx) != r && Math.abs(cz) != r) continue;
                    Holder<Biome> b = resolver.getNoiseBiome(
                            QuartPos.fromBlock(cx * 16 + 8), quartY, QuartPos.fromBlock(cz * 16 + 8));
                    for (ResourceKey<Biome> key : targets) {
                        if (!found.containsKey(key) && b.is(key)) {
                            found.put(key, new ChunkPos(cx, cz));
                        }
                    }
                }
            }
        }
        return found;
    }

    private static int findCpuTopSolidRel(
            ProtoChunk chunk, int lx, int lz, int minY, int height, BlockPos.MutableBlockPos mpos
    ) {
        for (int relY = height - 1; relY >= 0; relY--) {
            BlockState bs = chunk.getBlockState(mpos.set(lx, minY + relY, lz));
            if (!bs.isAir() && !bs.is(Blocks.WATER) && !bs.is(Blocks.LAVA)) {
                return relY + 1;
            }
        }
        return 0;
    }

    private static boolean hasCpuSurfaceFluid(
            ProtoChunk chunk, int lx, int lz, int minY, int seaLevel, BlockPos.MutableBlockPos mpos
    ) {
        for (int y = seaLevel - 1; y >= Math.max(minY, seaLevel - 4); y--) {
            BlockState bs = chunk.getBlockState(mpos.set(lx, y, lz));
            if (bs.is(Blocks.WATER)) return true;
            if (!bs.isAir()) return false;
        }
        return false;
    }

    private static final class GpuColSummary {
        int topSolidRel = 0;
        BlockState topSolidBlock = Blocks.AIR.defaultBlockState();
        int topBiomeId = 0;
        boolean hasWater = false;
        boolean hasLog = false;
        boolean hasLeaves = false;
    }

    private static GpuColSummary summarizeGpuColumn(int[] gpu, int colBase, List<BlockState> palette) {
        GpuColSummary s = new GpuColSummary();
        int rc = gpu[colBase];
        for (int r = 0; r < rc; r++) {
            int w0 = gpu[colBase + 1 + r * 2];
            int w1 = gpu[colBase + 2 + r * 2];
            int top = (w0 >>> 12) & 0xFFF;
            BlockState bs = palette.get(w1 & 0xFFFF);
            int bio = (w1 >>> 16) & 0xFFFF;
            if (bs.is(Blocks.WATER)) {
                s.hasWater = true;
            }
            String name = bs.getBlock().getDescriptionId();
            if (name.contains("_log") || name.contains("_stem") || name.contains("bamboo")) s.hasLog = true;
            if (name.contains("_leaves") || name.contains("wart_block") || name.contains("mushroom_block")) s.hasLeaves = true;
            if (s.topSolidRel == 0 && !bs.isAir() && !bs.is(Blocks.WATER) && !bs.is(Blocks.LAVA)) {
                s.topSolidRel = top;
                s.topSolidBlock = bs;
                s.topBiomeId = bio;
            }
        }
        if (s.topSolidRel == 0 && rc > 0) {
            s.topBiomeId = (gpu[colBase + 2] >>> 16) & 0xFFFF;
        }
        return s;
    }

    private static BlockState[] unpackGpuColumnBlocks(int[] gpu, int colBase, int height, List<BlockState> palette) {
        BlockState[] col = new BlockState[height];
        Arrays.fill(col, Blocks.AIR.defaultBlockState());
        int rc = gpu[colBase];
        for (int r = 0; r < rc; r++) {
            int w0 = gpu[colBase + 1 + r * 2];
            int w1 = gpu[colBase + 2 + r * 2];
            int bot = w0 & 0xFFF;
            int top = Math.min(height, (w0 >>> 12) & 0xFFF);
            BlockState bs = palette.get(w1 & 0xFFFF);
            for (int y = bot; y < top; y++) {
                col[y] = bs;
            }
        }
        return col;
    }

    private static BlockState lookupGpuBlockAt(int[] gpu, int colBase, int relY, List<BlockState> palette) {
        int rc = gpu[colBase];
        for (int r = 0; r < rc; r++) {
            int w0 = gpu[colBase + 1 + r * 2];
            int bot = w0 & 0xFFF;
            int top = (w0 >>> 12) & 0xFFF;
            if (relY >= bot && relY < top) {
                return palette.get(gpu[colBase + 2 + r * 2] & 0xFFFF);
            }
        }
        return Blocks.AIR.defaultBlockState();
    }

    private static int lookupGpuBiomeAt(int[] gpu, int colBase, int relY) {
        int rc = gpu[colBase];
        for (int r = 0; r < rc; r++) {
            int w0 = gpu[colBase + 1 + r * 2];
            int bot = w0 & 0xFFF;
            int top = (w0 >>> 12) & 0xFFF;
            if (relY >= bot && relY < top) {
                return (gpu[colBase + 2 + r * 2] >>> 16) & 0xFFFF;
            }
        }
        return 0;
    }

    private static boolean columnContainsBlock(
            int[] gpu, int colBase, Block target, int minRelY, List<BlockState> palette
    ) {
        int rc = gpu[colBase];
        for (int r = 0; r < rc; r++) {
            int w0 = gpu[colBase + 1 + r * 2];
            int top = (w0 >>> 12) & 0xFFF;
            if (top > minRelY && palette.get(gpu[colBase + 2 + r * 2] & 0xFFFF).is(target)) {
                return true;
            }
        }
        return false;
    }

    private static int countColumnsWithBlock(
            int[] gpu, int colCount, int intsPerCol, Block target, List<BlockState> palette
    ) {
        int count = 0;
        for (int i = 0; i < colCount; i++) {
            int base = i * intsPerCol;
            int rc = gpu[base];
            for (int r = 0; r < rc; r++) {
                if (palette.get(gpu[base + 2 + r * 2] & 0xFFFF).is(target)) {
                    count++;
                    break;
                }
            }
        }
        return count;
    }

    private static boolean sameBiome(Holder<Biome> a, Holder<Biome> b) {
        if (a == b) return true;
        if (a == null || b == null) return false;
        return a.unwrapKey().equals(b.unwrapKey());
    }

    private static boolean isIcebergBlock(Block b) {
        return b == Blocks.PACKED_ICE || b == Blocks.BLUE_ICE || b == Blocks.SNOW_BLOCK || b == Blocks.ICE;
    }

    private static boolean sameSemanticMaterial(Block a, Block b) {
        if (a == b) return true;
        String na = a.getDescriptionId();
        String nb = b.getDescriptionId();
        if (na.contains("terracotta") && nb.contains("terracotta")) return true;
        if ((a == Blocks.GRASS_BLOCK || a == Blocks.DIRT || a == Blocks.COARSE_DIRT || a == Blocks.PODZOL)
                && (b == Blocks.GRASS_BLOCK || b == Blocks.DIRT || b == Blocks.COARSE_DIRT || b == Blocks.PODZOL)) return true;
        if ((a == Blocks.SAND || a == Blocks.SANDSTONE) && (b == Blocks.SAND || b == Blocks.SANDSTONE)) return true;
        if ((a == Blocks.RED_SAND || a == Blocks.RED_SANDSTONE) && (b == Blocks.RED_SAND || b == Blocks.RED_SANDSTONE)) return true;
        if ((a == Blocks.SNOW_BLOCK || a == Blocks.POWDER_SNOW || a == Blocks.SNOW)
                && (b == Blocks.SNOW_BLOCK || b == Blocks.POWDER_SNOW || b == Blocks.SNOW)) return true;
        if ((a == Blocks.PACKED_ICE || a == Blocks.BLUE_ICE) && (b == Blocks.PACKED_ICE || b == Blocks.BLUE_ICE)) return true;
        if ((a == Blocks.STONE || a == Blocks.CALCITE || a == Blocks.DEEPSLATE)
                && (b == Blocks.STONE || b == Blocks.CALCITE || b == Blocks.DEEPSLATE)) return true;
        if ((a == Blocks.SOUL_SAND || a == Blocks.SOUL_SOIL) && (b == Blocks.SOUL_SAND || b == Blocks.SOUL_SOIL)) return true;
        if ((a == Blocks.BASALT || a == Blocks.BLACKSTONE) && (b == Blocks.BASALT || b == Blocks.BLACKSTONE)) return true;
        return false;
    }

    private static int percentile(List<Integer> sorted, int p) {
        if (sorted.isEmpty()) return 0;
        int idx = Math.min(sorted.size() - 1, (sorted.size() * p) / 100);
        return sorted.get(idx);
    }

    private static double f1Score(int tp, int fp, int fn) {
        int denom = 2 * tp + fp + fn;
        return denom == 0 ? 100.0 : (200.0 * tp) / denom;
    }

    private static String formatDist(int d) {
        if (d >= 1_000_000) return (d / 1_000_000) + "M";
        if (d >= 1_000) return (d / 1_000) + "k";
        return String.valueOf(d);
    }
}
