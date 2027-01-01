package com.dhparallelism;

import com.dhparallelism.compiler.LandmarkStructureCompiler;
import com.dhparallelism.compiler.LandmarkStructureCompiler.CompiledLandmarks;
import com.dhparallelism.compiler.LandmarkStructureCompiler.PlacedLandmarkPiece;
import com.dhparallelism.compiler.LandmarkStructureCompiler.StructureFamily;
import com.dhparallelism.compiler.NetherFortressLayoutSolver;
import com.dhparallelism.compiler.ProceduralStructureBaker;
import com.dhparallelism.compiler.ProceduralStructureBaker.BakedVoxelTemplate;
import com.dhparallelism.compiler.ProceduralStructureBaker.FortressPieceKind;
import com.dhparallelism.compiler.WorldShaderAssembler;
import com.dhparallelism.config.DhParallelismConfig;
import com.dhparallelism.vulkan.GlslToSpirvCompiler;
import com.dhparallelism.vulkan.VulkanComputeContext;
import com.dhparallelism.vulkan.VulkanComputePipeline;
import net.minecraft.SharedConstants;
import net.minecraft.core.HolderLookup;
import net.minecraft.core.registries.Registries;
import net.minecraft.data.registries.VanillaRegistries;
import net.minecraft.server.Bootstrap;
import net.minecraft.world.item.DyeColor;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.biome.BiomeSource;
import net.minecraft.world.level.biome.MultiNoiseBiomeSource;
import net.minecraft.world.level.biome.MultiNoiseBiomeSourceParameterLists;
import net.minecraft.world.level.biome.TheEndBiomeSource;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.levelgen.LegacyRandomSource;
import net.minecraft.world.level.levelgen.NoiseGeneratorSettings;
import net.minecraft.world.level.levelgen.RandomState;
import net.minecraft.world.level.levelgen.WorldgenRandom;
import net.minecraft.world.level.levelgen.structure.BoundingBox;
import net.minecraft.world.level.levelgen.structure.StructurePiece;
import net.minecraft.world.level.levelgen.structure.pieces.StructurePiecesBuilder;
import net.minecraft.world.level.levelgen.structure.structures.NetherFortressPieces;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.lwjgl.system.MemoryUtil;

import java.nio.ByteBuffer;
import java.nio.IntBuffer;
import java.util.*;
import java.util.concurrent.*;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Hardware + parity + concurrency + throughput test suite for the unified Overworld, Nether,
 * and End Landmark Structure Atlas ({@link LandmarkStructureCompiler}).
 */
public class LandmarkStructureTest {
    private static final long TEST_SEED = 123456789012345L;
    private static HolderLookup.Provider lookup;
    private static VulkanComputeContext vulkan;

    @BeforeAll
    static void setup() {
        SharedConstants.tryDetectVersion();
        Bootstrap.bootStrap();
        lookup = VanillaRegistries.createWorldLookup();
        vulkan = VulkanComputeContext.create(-1);
        System.out.println("[LandmarkStructureTest] Vulkan GPU: " + vulkan.getDeviceName());
    }

    @AfterAll
    static void teardown() {
        if (vulkan != null) {
            vulkan.close();
        }
    }

    @Test
    void testProceduralBakedTemplatesContainIconicBlocks() {
        BakedVoxelTemplate monument = ProceduralStructureBaker.bakeOceanMonument();
        assertEquals(58, monument.sizeX());
        assertEquals(23, monument.sizeY());
        assertEquals(58, monument.sizeZ());
        Map<Block, Integer> monCounts = countBlocks(monument);
        assertTrue(monCounts.getOrDefault(Blocks.PRISMARINE, 0) > 1000, "Monument must contain PRISMARINE");
        assertTrue(monCounts.getOrDefault(Blocks.PRISMARINE_BRICKS, 0) > 1000, "Monument must contain PRISMARINE_BRICKS");
        assertTrue(monCounts.getOrDefault(Blocks.DARK_PRISMARINE, 0) > 100, "Monument must contain DARK_PRISMARINE");
        assertTrue(monCounts.getOrDefault(Blocks.SEA_LANTERN, 0) > 20, "Monument must contain SEA_LANTERN dome & trim");

        BakedVoxelTemplate pyramid = ProceduralStructureBaker.bakeDesertPyramid();
        assertEquals(21, pyramid.sizeX());
        assertEquals(15, pyramid.sizeY());
        assertEquals(21, pyramid.sizeZ());
        Map<Block, Integer> pyrCounts = countBlocks(pyramid);
        assertTrue(pyrCounts.getOrDefault(Blocks.SANDSTONE, 0) > 500, "Desert Pyramid must contain SANDSTONE");
        Block orangeTerracotta = Blocks.DYED_TERRACOTTA.orange();
        assertTrue(pyrCounts.getOrDefault(orangeTerracotta, 0) > 10, "Desert Pyramid must contain ORANGE_TERRACOTTA");

        BakedVoxelTemplate temple = ProceduralStructureBaker.bakeJungleTemple();
        assertEquals(12, temple.sizeX());
        assertEquals(10, temple.sizeY());
        assertEquals(15, temple.sizeZ());
        Map<Block, Integer> tmpCounts = countBlocks(temple);
        assertTrue(tmpCounts.getOrDefault(Blocks.COBBLESTONE, 0) > 100, "Jungle Temple must contain COBBLESTONE");
        assertTrue(tmpCounts.getOrDefault(Blocks.MOSSY_COBBLESTONE, 0) > 50, "Jungle Temple must contain MOSSY_COBBLESTONE");

        Map<FortressPieceKind, BakedVoxelTemplate> fortPieces = ProceduralStructureBaker.bakeAllNetherFortressPieces();
        assertEquals(FortressPieceKind.values().length, fortPieces.size());
        Map<Block, Integer> bridgeCounts = countBlocks(fortPieces.get(FortressPieceKind.BRIDGE_STRAIGHT));
        assertTrue(bridgeCounts.getOrDefault(Blocks.NETHER_BRICKS, 0) > 100, "Fortress BridgeStraight must contain NETHER_BRICKS");
        assertTrue(bridgeCounts.getOrDefault(Blocks.NETHER_BRICK_FENCE, 0) > 10, "Fortress BridgeStraight must contain NETHER_BRICK_FENCE");
    }

    @Test
    void testNetherFortressLayoutMatchesVanillaExact() {
        int totalFortresses = 24;
        int totalPieces = 0;
        for (int i = 0; i < totalFortresses; i++) {
            long seed = TEST_SEED + i * 104729L;
            ChunkPos cp = new ChunkPos(10 + i * 3, -15 - i * 2);

            // Vanilla NetherFortressStructure.generatePieces (single-threaded reference)
            WorldgenRandom rngVanilla = new WorldgenRandom(new LegacyRandomSource(0L));
            rngVanilla.setLargeFeatureSeed(seed, cp.x(), cp.z());
            StructurePiecesBuilder builder = new StructurePiecesBuilder();
            NetherFortressPieces.StartPiece start = new NetherFortressPieces.StartPiece(rngVanilla, cp.getBlockX(2), cp.getBlockZ(2));
            builder.addPiece(start);
            start.addChildren(start, builder, rngVanilla);
            List<StructurePiece> pending = start.pendingChildren;
            while (!pending.isEmpty()) {
                int idx = rngVanilla.nextInt(pending.size());
                StructurePiece next = pending.remove(idx);
                next.addChildren(start, builder, rngVanilla);
            }
            builder.moveInsideHeights(rngVanilla, 48, 70);
            List<StructurePiece> vanillaPieces = builder.build().pieces();

            // Our 100% thread-safe NetherFortressLayoutSolver
            WorldgenRandom rngOurs = new WorldgenRandom(new LegacyRandomSource(0L));
            rngOurs.setLargeFeatureSeed(seed, cp.x(), cp.z());
            List<NetherFortressLayoutSolver.FortressPiece> ourPieces =
                    NetherFortressLayoutSolver.generateThreadSafe(cp, rngOurs);

            assertEquals(vanillaPieces.size(), ourPieces.size(),
                    "Fortress piece count mismatch on seed index " + i);
            for (int p = 0; p < vanillaPieces.size(); p++) {
                StructurePiece vp = vanillaPieces.get(p);
                var op = ourPieces.get(p);
                assertEquals(vp.getBoundingBox(), op.boundingBox(),
                        "Fortress piece #" + p + " bbox mismatch on seed index " + i);
                assertEquals(vp.getOrientation(), op.orientation(),
                        "Fortress piece #" + p + " orientation mismatch on seed index " + i);
                totalPieces++;
            }
        }
        System.out.printf(Locale.ROOT,
                "Nether Fortress thread-safe layout parity: 100.00%% exact across %d fortresses (%d pieces)%n",
                totalFortresses, totalPieces);
    }

    @Test
    void testAtlasVramBudgetAndFastShaderCompileTime() {
        var noiseSettingsLookup = lookup.lookupOrThrow(Registries.NOISE_SETTINGS);
        var noiseLookup = lookup.lookupOrThrow(Registries.NOISE);
        var biomePresetLookup = lookup.lookupOrThrow(Registries.MULTI_NOISE_BIOME_SOURCE_PARAMETER_LIST);
        var biomeLookup = lookup.lookupOrThrow(Registries.BIOME);

        DhParallelismConfig cfg = new DhParallelismConfig();

        // Warmup once to populate classpath caches, then time all 3 dimensions
        NoiseGeneratorSettings owSettings = noiseSettingsLookup.getOrThrow(NoiseGeneratorSettings.OVERWORLD).value();
        RandomState owRs = RandomState.createForTesting(noiseLookup, TEST_SEED, owSettings);
        BiomeSource owBs = MultiNoiseBiomeSource.createFromPreset(
                biomePresetLookup.getOrThrow(MultiNoiseBiomeSourceParameterLists.OVERWORLD));
        WorldShaderAssembler.assemble(owSettings, owRs, owBs, true, false, cfg);

        // 1. Overworld (assemble + cold/warm SPIR-V)
        long t0 = System.nanoTime();
        var owCompiled = WorldShaderAssembler.assemble(owSettings, owRs, owBs, true, false, cfg);
        double owAssembleMs = (System.nanoTime() - t0) / 1_000_000.0;
        long t0s = System.nanoTime();
        ByteBuffer owSpirv = GlslToSpirvCompiler.compileComputeShader(owCompiled.glslSource(), "landmark_overworld.comp");
        double owSpirvMs = (System.nanoTime() - t0s) / 1_000_000.0;
        double owMs = owAssembleMs + owSpirvMs;
        MemoryUtil.memFree(owSpirv);

        CompiledLandmarks owLm = owCompiled.landmarks();
        assertNotNull(owLm, "Overworld landmarks must compile");
        assertTrue(owLm.atlasSizeBytes() < 8 * 1024 * 1024,
                "Overworld atlas must be < 8 MB, got " + owLm.atlasSizeBytes());
        assertTrue(owLm.activeFamilies().containsAll(List.of(
                StructureFamily.OCEAN_MONUMENT, StructureFamily.WOODLAND_MANSION,
                StructureFamily.DESERT_PYRAMID, StructureFamily.JUNGLE_TEMPLE,
                StructureFamily.PILLAGER_OUTPOST, StructureFamily.VILLAGE)),
                "Overworld must activate all 6 Overworld landmark families");

        // 2. Nether
        NoiseGeneratorSettings nSettings = noiseSettingsLookup.getOrThrow(NoiseGeneratorSettings.NETHER).value();
        RandomState nRs = RandomState.createForTesting(noiseLookup, TEST_SEED, nSettings);
        BiomeSource nBs = MultiNoiseBiomeSource.createFromPreset(
                biomePresetLookup.getOrThrow(MultiNoiseBiomeSourceParameterLists.NETHER));
        WorldShaderAssembler.assemble(nSettings, nRs, nBs, false, true, cfg); // warm cache
        long t1 = System.nanoTime();
        var nCompiled = WorldShaderAssembler.assemble(nSettings, nRs, nBs, false, true, cfg);
        ByteBuffer nSpirv = GlslToSpirvCompiler.compileComputeShader(nCompiled.glslSource(), "landmark_nether.comp");
        double nMs = (System.nanoTime() - t1) / 1_000_000.0;
        MemoryUtil.memFree(nSpirv);

        CompiledLandmarks nLm = nCompiled.landmarks();
        assertNotNull(nLm, "Nether landmarks must compile");
        assertTrue(nLm.atlasSizeBytes() < 8 * 1024 * 1024,
                "Nether atlas must be < 8 MB, got " + nLm.atlasSizeBytes());
        assertTrue(nLm.activeFamilies().containsAll(List.of(
                StructureFamily.NETHER_FORTRESS, StructureFamily.BASTION_REMNANT)),
                "Nether must activate Fortress and Bastion families");

        // 3. End
        NoiseGeneratorSettings eSettings = noiseSettingsLookup.getOrThrow(NoiseGeneratorSettings.END).value();
        RandomState eRs = RandomState.createForTesting(noiseLookup, TEST_SEED, eSettings);
        BiomeSource eBs = TheEndBiomeSource.create(biomeLookup);
        long t2 = System.nanoTime();
        var eCompiled = WorldShaderAssembler.assemble(eSettings, eRs, eBs, false, false, cfg);
        ByteBuffer eSpirv = GlslToSpirvCompiler.compileComputeShader(eCompiled.glslSource(), "landmark_end.comp");
        double eMs = (System.nanoTime() - t2) / 1_000_000.0;
        MemoryUtil.memFree(eSpirv);

        CompiledLandmarks eLm = eCompiled.landmarks();
        assertNotNull(eLm, "End landmarks must compile");
        assertTrue(eLm.atlasSizeBytes() < 1024 * 1024, "End atlas must be < 1 MB");

        System.out.printf(Locale.ROOT,
                "Landmark Atlas Summary:%n"
                        + "  Overworld: %d templates, %.1f KB VRAM, %.1f ms total (assemble=%.1f ms, spirv=%.1f ms)%n"
                        + "  Nether:    %d templates, %.1f KB VRAM, %.1f ms total%n"
                        + "  End:       %d templates, %.1f KB VRAM, %.1f ms total%n",
                owLm.templateCount(), owLm.atlasSizeBytes() / 1024.0, owMs, owAssembleMs, owSpirvMs,
                nLm.templateCount(), nLm.atlasSizeBytes() / 1024.0, nMs,
                eLm.templateCount(), eLm.atlasSizeBytes() / 1024.0, eMs);

        assertTrue(owAssembleMs < 150.0, "Overworld assemble + landmark atlas compile should be < 150 ms, got " + owAssembleMs);
        assertTrue(owSpirvMs < 10_000.0, "Overworld cold -Os SPIR-V compile should finish within 10s, got " + owSpirvMs);
    }

    @Test
    void testOverworldLandmarksRasterizeOnGpuAtDetail0AndDetail2() {
        var noiseSettingsLookup = lookup.lookupOrThrow(Registries.NOISE_SETTINGS);
        var noiseLookup = lookup.lookupOrThrow(Registries.NOISE);
        var biomePresetLookup = lookup.lookupOrThrow(Registries.MULTI_NOISE_BIOME_SOURCE_PARAMETER_LIST);

        NoiseGeneratorSettings settings = noiseSettingsLookup.getOrThrow(NoiseGeneratorSettings.OVERWORLD).value();
        RandomState rs = RandomState.createForTesting(noiseLookup, TEST_SEED, settings);
        BiomeSource bs = MultiNoiseBiomeSource.createFromPreset(
                biomePresetLookup.getOrThrow(MultiNoiseBiomeSourceParameterLists.OVERWORLD));

        DhParallelismConfig cfg = new DhParallelismConfig();

        var compiled = WorldShaderAssembler.assemble(settings, rs, bs, true, false, cfg);
        CompiledLandmarks lm = compiled.landmarks();
        assertNotNull(lm);

        // Locate one real instance of each Overworld landmark family for TEST_SEED
        List<PlacedLandmarkPiece> monument = findFirstStructure(lm, StructureFamily.OCEAN_MONUMENT, 20);
        List<PlacedLandmarkPiece> mansion = findFirstStructure(lm, StructureFamily.WOODLAND_MANSION, 20);
        List<PlacedLandmarkPiece> pyramid = findFirstStructure(lm, StructureFamily.DESERT_PYRAMID, 25);
        List<PlacedLandmarkPiece> temple = findFirstStructure(lm, StructureFamily.JUNGLE_TEMPLE, 25);
        List<PlacedLandmarkPiece> outpost = findFirstStructure(lm, StructureFamily.PILLAGER_OUTPOST, 25);
        List<PlacedLandmarkPiece> village = findFirstStructure(lm, StructureFamily.VILLAGE, 15);

        assertFalse(monument.isEmpty(), "Must find an Ocean Monument for TEST_SEED");
        assertFalse(mansion.isEmpty(), "Must find a Woodland Mansion for TEST_SEED");
        assertFalse(pyramid.isEmpty(), "Must find a Desert Pyramid for TEST_SEED");
        assertFalse(temple.isEmpty(), "Must find a Jungle Temple for TEST_SEED");
        assertFalse(outpost.isEmpty(), "Must find a Pillager Outpost for TEST_SEED");
        assertFalse(village.isEmpty(), "Must find a Village for TEST_SEED");

        ByteBuffer spirv = GlslToSpirvCompiler.compileComputeShader(compiled.glslSource(), "test_ow_landmarks.comp");
        try (VulkanComputePipeline pipeline = new VulkanComputePipeline(
                vulkan, spirv,
                compiled.noiseTable().buildPermTableArray(),
                compiled.biomes().rTreeBufferData(),
                compiled.materials().clayBandBlockIds(),
                compiled.structureAtlasData(),
                compiled.maxStructurePieceInts(),
                1, 64, 1, compiled.maxRunsPerColumn(), compiled.paramsBufferInts()
        )) {
            // 1. Ocean Monument (Detail 0 & Detail 2 + verify intact ocean water above monument!)
            Map<Block, Long> monD0 = dispatchAndCountBlocks(pipeline, compiled, centerOf(monument), 1, LandmarkStructureCompiler.MASK_ALL);
            Map<Block, Long> monD2 = dispatchAndCountBlocks(pipeline, compiled, centerOf(monument), 4, LandmarkStructureCompiler.MASK_ALL);
            System.out.printf(Locale.ROOT, "Ocean Monument @ %s: D0 prismarine=%d, bricks=%d, dark=%d, lanterns=%d, water=%d | D2 prismarine=%d%n",
                    Arrays.toString(centerOf(monument)),
                    monD0.getOrDefault(Blocks.PRISMARINE, 0L),
                    monD0.getOrDefault(Blocks.PRISMARINE_BRICKS, 0L),
                    monD0.getOrDefault(Blocks.DARK_PRISMARINE, 0L),
                    monD0.getOrDefault(Blocks.SEA_LANTERN, 0L),
                    monD0.getOrDefault(Blocks.WATER, 0L),
                    monD2.getOrDefault(Blocks.PRISMARINE, 0L) + monD2.getOrDefault(Blocks.PRISMARINE_BRICKS, 0L));
            assertTrue(monD0.getOrDefault(Blocks.PRISMARINE, 0L) > 500, "Monument D0 must rasterize PRISMARINE");
            assertTrue(monD0.getOrDefault(Blocks.PRISMARINE_BRICKS, 0L) > 500, "Monument D0 must rasterize PRISMARINE_BRICKS");
            assertTrue(monD0.getOrDefault(Blocks.SEA_LANTERN, 0L) > 10, "Monument D0 must rasterize SEA_LANTERN");
            assertTrue(monD0.getOrDefault(Blocks.WATER, 0L) > 10000, "Monument tile must preserve surrounding/overhead ocean WATER");
            assertTrue(monD2.getOrDefault(Blocks.PRISMARINE, 0L) + monD2.getOrDefault(Blocks.PRISMARINE_BRICKS, 0L) > 30,
                    "Monument must remain clearly visible at Detail 2 (blockStep=4)");

            // 2. Woodland Mansion (Detail 0 & Detail 2)
            Map<Block, Long> manD0 = dispatchAndCountBlocks(pipeline, compiled, centerOf(mansion), 1, LandmarkStructureCompiler.MASK_ALL);
            Map<Block, Long> manD2 = dispatchAndCountBlocks(pipeline, compiled, centerOf(mansion), 4, LandmarkStructureCompiler.MASK_ALL);
            System.out.printf(Locale.ROOT, "Woodland Mansion @ %s (%d pieces): D0 dark_oak_planks=%d, cobble=%d | D2 dark_oak_planks=%d%n",
                    Arrays.toString(centerOf(mansion)), mansion.size(),
                    manD0.getOrDefault(Blocks.DARK_OAK_PLANKS, 0L),
                    manD0.getOrDefault(Blocks.COBBLESTONE, 0L),
                    manD2.getOrDefault(Blocks.DARK_OAK_PLANKS, 0L));
            assertTrue(manD0.getOrDefault(Blocks.DARK_OAK_PLANKS, 0L) > 500, "Mansion D0 must rasterize DARK_OAK_PLANKS");
            assertTrue(manD0.getOrDefault(Blocks.COBBLESTONE, 0L) > 200, "Mansion D0 must rasterize COBBLESTONE walls/foundation");
            assertTrue(manD2.getOrDefault(Blocks.DARK_OAK_PLANKS, 0L) > 20, "Mansion must remain visible at Detail 2");

            // 3. Desert Pyramid (Detail 0 & Detail 2)
            Map<Block, Long> pyrD0 = dispatchAndCountBlocks(pipeline, compiled, centerOf(pyramid), 1, LandmarkStructureCompiler.MASK_ALL);
            Map<Block, Long> pyrD2 = dispatchAndCountBlocks(pipeline, compiled, centerOf(pyramid), 4, LandmarkStructureCompiler.MASK_ALL);
            Block orangeTerracotta = Blocks.DYED_TERRACOTTA.orange();
            System.out.printf(Locale.ROOT, "Desert Pyramid @ %s: D0 sandstone=%d, orange_terracotta=%d | D2 orange_terracotta=%d%n",
                    Arrays.toString(centerOf(pyramid)),
                    pyrD0.getOrDefault(Blocks.SANDSTONE, 0L),
                    pyrD0.getOrDefault(orangeTerracotta, 0L),
                    pyrD2.getOrDefault(orangeTerracotta, 0L));
            assertTrue(pyrD0.getOrDefault(orangeTerracotta, 0L) >= 10, "Desert Pyramid D0 must rasterize ORANGE_TERRACOTTA trim");
            assertTrue(pyrD2.getOrDefault(Blocks.SANDSTONE, 0L) > 200, "Desert Pyramid D2 must rasterize SANDSTONE");

            // 4. Jungle Temple (Detail 0 & Detail 2)
            Map<Block, Long> tmpD0 = dispatchAndCountBlocks(pipeline, compiled, centerOf(temple), 1, LandmarkStructureCompiler.MASK_ALL);
            Map<Block, Long> tmpD2 = dispatchAndCountBlocks(pipeline, compiled, centerOf(temple), 4, LandmarkStructureCompiler.MASK_ALL);
            System.out.printf(Locale.ROOT, "Jungle Temple @ %s: D0 cobble=%d, mossy_cobble=%d | D2 cobble+mossy=%d%n",
                    Arrays.toString(centerOf(temple)),
                    tmpD0.getOrDefault(Blocks.COBBLESTONE, 0L),
                    tmpD0.getOrDefault(Blocks.MOSSY_COBBLESTONE, 0L),
                    tmpD2.getOrDefault(Blocks.COBBLESTONE, 0L) + tmpD2.getOrDefault(Blocks.MOSSY_COBBLESTONE, 0L));
            assertTrue(tmpD0.getOrDefault(Blocks.COBBLESTONE, 0L) + tmpD0.getOrDefault(Blocks.MOSSY_COBBLESTONE, 0L) > 150,
                    "Jungle Temple D0 must rasterize COBBLESTONE / MOSSY_COBBLESTONE");
            assertTrue(tmpD2.getOrDefault(Blocks.COBBLESTONE, 0L) + tmpD2.getOrDefault(Blocks.MOSSY_COBBLESTONE, 0L) > 5,
                    "Jungle Temple must remain visible at Detail 2");

            // 5. Pillager Outpost (Detail 0 & Detail 2)
            Map<Block, Long> outD0 = dispatchAndCountBlocks(pipeline, compiled, centerOf(outpost), 1, LandmarkStructureCompiler.MASK_ALL);
            Map<Block, Long> outD2 = dispatchAndCountBlocks(pipeline, compiled, centerOf(outpost), 4, LandmarkStructureCompiler.MASK_ALL);
            System.out.printf(Locale.ROOT, "Pillager Outpost @ %s (%d pieces): D0 dark_oak_planks=%d, cobble=%d | D2 dark_oak=%d%n",
                    Arrays.toString(centerOf(outpost)), outpost.size(),
                    outD0.getOrDefault(Blocks.DARK_OAK_PLANKS, 0L),
                    outD0.getOrDefault(Blocks.COBBLESTONE, 0L),
                    outD2.getOrDefault(Blocks.DARK_OAK_PLANKS, 0L) + outD2.getOrDefault(Blocks.DARK_OAK_LOG, 0L));
            assertTrue(outD0.getOrDefault(Blocks.DARK_OAK_PLANKS, 0L) + outD0.getOrDefault(Blocks.DARK_OAK_LOG, 0L) > 100,
                    "Pillager Outpost D0 must rasterize DARK_OAK_PLANKS / DARK_OAK_LOG");
            assertTrue(outD2.getOrDefault(Blocks.DARK_OAK_PLANKS, 0L) + outD2.getOrDefault(Blocks.DARK_OAK_LOG, 0L) > 5,
                    "Pillager Outpost must remain visible at Detail 2");

            // 6. Village (Detail 0, Detail 2, AND verify independent MASK_VILLAGES toggle!)
            int[] vCenter = centerOf(village);
            Map<Block, Long> vilOn = dispatchAndCountBlocks(pipeline, compiled, vCenter, 1, LandmarkStructureCompiler.MASK_ALL);
            Map<Block, Long> vilOff = dispatchAndCountBlocks(pipeline, compiled, vCenter, 1, LandmarkStructureCompiler.MASK_OVERWORLD_LANDMARKS);
            long manmadeOn = countVillageManmadeBlocks(vilOn);
            long manmadeOff = countVillageManmadeBlocks(vilOff);
            System.out.printf(Locale.ROOT, "Village @ %s (%d pieces): D0 building blocks ON=%d vs OFF=%d%n",
                    Arrays.toString(vCenter), village.size(), manmadeOn, manmadeOff);
            assertTrue(manmadeOn > manmadeOff + 100,
                    "Village D0 must rasterize building blocks when enabled (ON=" + manmadeOn + ", OFF=" + manmadeOff + ")");
        } finally {
            MemoryUtil.memFree(spirv);
        }
    }

    @Test
    void testNetherLandmarksRasterizeOnGpuAtDetail0AndDetail2() {
        var noiseSettingsLookup = lookup.lookupOrThrow(Registries.NOISE_SETTINGS);
        var noiseLookup = lookup.lookupOrThrow(Registries.NOISE);
        var biomePresetLookup = lookup.lookupOrThrow(Registries.MULTI_NOISE_BIOME_SOURCE_PARAMETER_LIST);

        NoiseGeneratorSettings settings = noiseSettingsLookup.getOrThrow(NoiseGeneratorSettings.NETHER).value();
        RandomState rs = RandomState.createForTesting(noiseLookup, TEST_SEED, settings);
        BiomeSource bs = MultiNoiseBiomeSource.createFromPreset(
                biomePresetLookup.getOrThrow(MultiNoiseBiomeSourceParameterLists.NETHER));

        DhParallelismConfig cfg = new DhParallelismConfig();

        var compiled = WorldShaderAssembler.assemble(settings, rs, bs, false, true, cfg);
        CompiledLandmarks lm = compiled.landmarks();
        assertNotNull(lm);

        List<PlacedLandmarkPiece> fortress = findFirstStructure(lm, StructureFamily.NETHER_FORTRESS, 12);
        List<PlacedLandmarkPiece> bastion = findFirstStructure(lm, StructureFamily.BASTION_REMNANT, 12);
        assertFalse(fortress.isEmpty(), "Must find a Nether Fortress for TEST_SEED");
        assertFalse(bastion.isEmpty(), "Must find a Bastion Remnant for TEST_SEED");

        ByteBuffer spirv = GlslToSpirvCompiler.compileComputeShader(compiled.glslSource(), "test_nether_landmarks.comp");
        try (VulkanComputePipeline pipeline = new VulkanComputePipeline(
                vulkan, spirv,
                compiled.noiseTable().buildPermTableArray(),
                compiled.biomes().rTreeBufferData(),
                compiled.materials().clayBandBlockIds(),
                compiled.structureAtlasData(),
                compiled.maxStructurePieceInts(),
                1, 64, 1, compiled.maxRunsPerColumn(), compiled.paramsBufferInts()
        )) {
            // 1. Nether Fortress
            int[] fCenter = centerOf(fortress);
            Map<Block, Long> fD0 = dispatchAndCountBlocks(pipeline, compiled, fCenter, 1, LandmarkStructureCompiler.MASK_ALL);
            Map<Block, Long> fD2 = dispatchAndCountBlocks(pipeline, compiled, fCenter, 4, LandmarkStructureCompiler.MASK_ALL);
            System.out.printf(Locale.ROOT, "Nether Fortress @ %s (%d pieces): D0 nether_bricks=%d, fences=%d | D2 nether_bricks=%d%n",
                    Arrays.toString(fCenter), fortress.size(),
                    fD0.getOrDefault(Blocks.NETHER_BRICKS, 0L),
                    fD0.getOrDefault(Blocks.NETHER_BRICK_FENCE, 0L),
                    fD2.getOrDefault(Blocks.NETHER_BRICKS, 0L));
            assertTrue(fD0.getOrDefault(Blocks.NETHER_BRICKS, 0L) > 500, "Fortress D0 must rasterize NETHER_BRICKS");
            assertTrue(fD2.getOrDefault(Blocks.NETHER_BRICKS, 0L) > 30, "Fortress must remain visible at Detail 2");

            // 2. Bastion Remnant
            int[] bCenter = centerOf(bastion);
            Map<Block, Long> bD0 = dispatchAndCountBlocks(pipeline, compiled, bCenter, 1, LandmarkStructureCompiler.MASK_ALL);
            Map<Block, Long> bD2 = dispatchAndCountBlocks(pipeline, compiled, bCenter, 4, LandmarkStructureCompiler.MASK_ALL);
            long bBlocksD0 = bD0.getOrDefault(Blocks.POLISHED_BLACKSTONE_BRICKS, 0L)
                    + bD0.getOrDefault(Blocks.BLACKSTONE, 0L)
                    + bD0.getOrDefault(Blocks.CRACKED_POLISHED_BLACKSTONE_BRICKS, 0L)
                    + bD0.getOrDefault(Blocks.POLISHED_BLACKSTONE, 0L);
            long bBlocksD2 = bD2.getOrDefault(Blocks.POLISHED_BLACKSTONE_BRICKS, 0L)
                    + bD2.getOrDefault(Blocks.BLACKSTONE, 0L)
                    + bD2.getOrDefault(Blocks.CRACKED_POLISHED_BLACKSTONE_BRICKS, 0L)
                    + bD2.getOrDefault(Blocks.POLISHED_BLACKSTONE, 0L);
            System.out.printf(Locale.ROOT, "Bastion Remnant @ %s (%d pieces): D0 blackstone=%d | D2 blackstone=%d%n",
                    Arrays.toString(bCenter), bastion.size(), bBlocksD0, bBlocksD2);
            assertTrue(bBlocksD0 > 500, "Bastion D0 must rasterize BLACKSTONE / POLISHED_BLACKSTONE_BRICKS");
            assertTrue(bBlocksD2 > 30, "Bastion must remain visible at Detail 2");
        } finally {
            MemoryUtil.memFree(spirv);
        }
    }

    @Test
    void testConcurrentMultiThreadedRegionQueriesAndBufferPacking() throws Exception {
        var noiseSettingsLookup = lookup.lookupOrThrow(Registries.NOISE_SETTINGS);
        var noiseLookup = lookup.lookupOrThrow(Registries.NOISE);
        var biomePresetLookup = lookup.lookupOrThrow(Registries.MULTI_NOISE_BIOME_SOURCE_PARAMETER_LIST);

        DhParallelismConfig cfg = new DhParallelismConfig();
        NoiseGeneratorSettings owSettings = noiseSettingsLookup.getOrThrow(NoiseGeneratorSettings.OVERWORLD).value();
        RandomState owRs = RandomState.createForTesting(noiseLookup, TEST_SEED, owSettings);
        BiomeSource owBs = MultiNoiseBiomeSource.createFromPreset(
                biomePresetLookup.getOrThrow(MultiNoiseBiomeSourceParameterLists.OVERWORLD));
        CompiledLandmarks owLm = WorldShaderAssembler.assemble(owSettings, owRs, owBs, true, false, cfg).landmarks();

        NoiseGeneratorSettings nSettings = noiseSettingsLookup.getOrThrow(NoiseGeneratorSettings.NETHER).value();
        RandomState nRs = RandomState.createForTesting(noiseLookup, TEST_SEED, nSettings);
        BiomeSource nBs = MultiNoiseBiomeSource.createFromPreset(
                biomePresetLookup.getOrThrow(MultiNoiseBiomeSourceParameterLists.NETHER));
        CompiledLandmarks nLm = WorldShaderAssembler.assemble(nSettings, nRs, nBs, false, true, cfg).landmarks();

        assertNotNull(owLm);
        assertNotNull(nLm);

        int threads = 8;
        ExecutorService pool = Executors.newFixedThreadPool(threads);
        CyclicBarrier barrier = new CyclicBarrier(threads);
        AtomicInteger failures = new AtomicInteger();
        List<Future<Long>> futures = new ArrayList<>();

        for (int t = 0; t < threads; t++) {
            final int tid = t;
            futures.add(pool.submit(() -> {
                long checksum = 0L;
                IntBuffer pieceBuf = IntBuffer.allocate(LandmarkStructureCompiler.MAX_DISPATCH_PIECE_INTS);
                int[] ox = new int[16];
                int[] oz = new int[16];
                int[] step = new int[16];
                int[] metaW = new int[16];
                try {
                    barrier.await(10, TimeUnit.SECONDS);
                    for (int iter = 0; iter < 16; iter++) {
                        // Intentionally overlap coordinates across threads to stress region caches & solvers!
                        int baseX = ((iter + (tid & 1)) * 256) - 1024;
                        int baseZ = ((iter * 3 - (tid & 2)) * 256) - 1024;
                        for (int k = 0; k < 16; k++) {
                            ox[k] = baseX + (k % 4) * 64;
                            oz[k] = baseZ + (k / 4) * 64;
                            step[k] = 1;
                        }
                        int owCount = owLm.writeBatchPieces(pieceBuf, ox, oz, step, 64, 16, LandmarkStructureCompiler.MASK_ALL, metaW);
                        assertTrue(owCount >= 0 && owCount <= LandmarkStructureCompiler.MAX_DISPATCH_PIECES);
                        int nCount = nLm.writeBatchPieces(pieceBuf, ox, oz, step, 64, 16, LandmarkStructureCompiler.MASK_ALL, metaW);
                        assertTrue(nCount >= 0 && nCount <= LandmarkStructureCompiler.MAX_DISPATCH_PIECES);
                        checksum += owCount * 31L + nCount;
                    }
                } catch (Throwable err) {
                    failures.incrementAndGet();
                    err.printStackTrace();
                }
                return checksum;
            }));
        }

        long[] results = new long[threads];
        for (int t = 0; t < threads; t++) {
            results[t] = futures.get(t).get(60, TimeUnit.SECONDS);
        }
        pool.shutdownNow();

        assertEquals(0, failures.get(), "Zero exceptions/races permitted under 8-thread stress test");
        // Threads with identical (tid & 3) coordinate sequences must produce bit-identical checksums!
        for (int t = 4; t < threads; t++) {
            assertEquals(results[t - 4], results[t],
                    "Concurrent threads querying identical regions must produce deterministic identical results");
        }
    }

    @Test
    void testEmptyTerrainThroughputRegressionWithinTolerance() {
        var noiseSettingsLookup = lookup.lookupOrThrow(Registries.NOISE_SETTINGS);
        var noiseLookup = lookup.lookupOrThrow(Registries.NOISE);
        var biomePresetLookup = lookup.lookupOrThrow(Registries.MULTI_NOISE_BIOME_SOURCE_PARAMETER_LIST);

        NoiseGeneratorSettings settings = noiseSettingsLookup.getOrThrow(NoiseGeneratorSettings.OVERWORLD).value();
        RandomState rs = RandomState.createForTesting(noiseLookup, TEST_SEED, settings);
        BiomeSource bs = MultiNoiseBiomeSource.createFromPreset(
                biomePresetLookup.getOrThrow(MultiNoiseBiomeSourceParameterLists.OVERWORLD));

        // Baseline: no landmarks compiled
        DhParallelismConfig baseCfg = new DhParallelismConfig();
        baseCfg.enableOverworldStructures = false;
        baseCfg.enableVillageStructures = false;
        baseCfg.enableNetherStructures = false;
        baseCfg.enableEndStructures = false;
        var baseCompiled = WorldShaderAssembler.assemble(settings, rs, bs, true, false, baseCfg);
        assertFalse(baseCompiled.hasLandmarks());

        // With landmarks compiled, dispatching empty-terrain batches (pieceCount == 0)
        DhParallelismConfig lmCfg = new DhParallelismConfig();
        var lmCompiled = WorldShaderAssembler.assemble(settings, rs, bs, true, false, lmCfg);
        assertTrue(lmCompiled.hasLandmarks());

        double[] pairMs = measureInterleavedEmptyBatchGpuMs(baseCompiled, lmCompiled, 12);
        double baseGpuMs = pairMs[0];
        double lmGpuMs = pairMs[1];
        double ratio = lmGpuMs / Math.max(0.001, baseGpuMs);
        System.out.printf(Locale.ROOT,
                "Empty-terrain Detail-0 GPU latency (16 tiles/dispatch, 12 batches): baseline=%.2f ms, withLandmarks(pieceCount=0)=%.2f ms (ratio=%.3fx)%n",
                baseGpuMs, lmGpuMs, ratio);
        // Allow small GPU clock jitter (<= 15% hardware tolerance; typically ~1.00-1.03x)
        assertTrue(ratio <= 1.15,
                "Empty-terrain GPU latency with landmarks (pieceCount=0) should stay near baseline, got " + ratio + "x");
    }

    @Test
    void testConfigV10MigrationAndFamilyMask() {
        DhParallelismConfig cfg = new DhParallelismConfig();
        cfg.configVersion = 9;
        cfg.enableOverworldStructures = false;
        cfg.enableVillageStructures = false;
        cfg.enableNetherStructures = false;
        assertTrue(cfg.migrate());
        assertEquals(DhParallelismConfig.CURRENT_CONFIG_VERSION, cfg.configVersion);
        assertTrue(cfg.enableOverworldStructures);
        assertTrue(cfg.enableVillageStructures);
        assertTrue(cfg.enableNetherStructures);
        assertTrue(cfg.enableEndStructures);
        assertEquals(LandmarkStructureCompiler.MASK_ALL, cfg.getLandmarkFamilyMask());

        cfg.enableVillageStructures = false;
        assertEquals(LandmarkStructureCompiler.MASK_ALL & ~LandmarkStructureCompiler.MASK_VILLAGES,
                cfg.getLandmarkFamilyMask());
    }

    // ---------------------------------------------------------------------------------------------
    // Helpers
    // ---------------------------------------------------------------------------------------------

    private static double[] measureInterleavedEmptyBatchGpuMs(
            WorldShaderAssembler.CompiledDimensionShader baseCompiled,
            WorldShaderAssembler.CompiledDimensionShader lmCompiled,
            int batches
    ) {
        ByteBuffer baseSpirv = GlslToSpirvCompiler.compileComputeShader(baseCompiled.glslSource(), "bench_empty_base.comp");
        ByteBuffer lmSpirv = GlslToSpirvCompiler.compileComputeShader(lmCompiled.glslSource(), "bench_empty_lm.comp");
        try (VulkanComputePipeline basePipe = new VulkanComputePipeline(
                vulkan, baseSpirv,
                baseCompiled.noiseTable().buildPermTableArray(),
                baseCompiled.biomes().rTreeBufferData(),
                baseCompiled.materials().clayBandBlockIds(),
                baseCompiled.structureAtlasData(),
                baseCompiled.maxStructurePieceInts(),
                2, 64, 16, baseCompiled.maxRunsPerColumn(), baseCompiled.paramsBufferInts()
        ); VulkanComputePipeline lmPipe = new VulkanComputePipeline(
                vulkan, lmSpirv,
                lmCompiled.noiseTable().buildPermTableArray(),
                lmCompiled.biomes().rTreeBufferData(),
                lmCompiled.materials().clayBandBlockIds(),
                lmCompiled.structureAtlasData(),
                lmCompiled.maxStructurePieceInts(),
                2, 64, 16, lmCompiled.maxRunsPerColumn(), lmCompiled.paramsBufferInts()
        )) {
            // Warmup both pipelines interleaved so GPU boost clocks stabilize before timing
            for (int w = 0; w < 4; w++) {
                dispatchEmptyBatch(basePipe, baseCompiled, w * 4096);
                dispatchEmptyBatch(lmPipe, lmCompiled, w * 4096);
            }
            long baseNanos = 0;
            long lmNanos = 0;
            // Interleave A/B/B/A so both pipelines execute under identical GPU boost clocks
            for (int b = 0; b < batches; b++) {
                int ox = (b + 10) * 4096;
                if ((b & 1) == 0) {
                    baseNanos += dispatchEmptyBatch(basePipe, baseCompiled, ox);
                    lmNanos += dispatchEmptyBatch(lmPipe, lmCompiled, ox);
                } else {
                    lmNanos += dispatchEmptyBatch(lmPipe, lmCompiled, ox);
                    baseNanos += dispatchEmptyBatch(basePipe, baseCompiled, ox);
                }
            }
            return new double[]{baseNanos / 1_000_000.0, lmNanos / 1_000_000.0};
        } finally {
            MemoryUtil.memFree(baseSpirv);
            MemoryUtil.memFree(lmSpirv);
        }
    }

    private static long dispatchEmptyBatch(
            VulkanComputePipeline pipe,
            WorldShaderAssembler.CompiledDimensionShader compiled,
            int originX
    ) {
        int octCount = Math.max(1, compiled.noiseTable().getOctaveCount());
        return pipe.dispatchAndRead(64, 16, (p, pieces) -> {
            p.put(0, 64);
            p.put(1, 16);
            p.put(2, octCount);
            p.put(3, 1 | 2 | 4 | 8 | 16 | 32);
            for (int t = 0; t < 16; t++) {
                int ox = originX + (t % 4) * 64;
                int oz = (t / 4) * 64;
                int mb = 4 + t * 4;
                p.put(mb, ox);
                p.put(mb + 1, oz);
                p.put(mb + 2, 1);
                p.put(mb + 3, 0); // pieceCount == 0
                compiled.noiseTable().writeOctavePhases(p, WorldShaderAssembler.PARAMS_HEADER_INTS + t * octCount * 4, ox, oz);
            }
        }, out -> {});
    }

    private static List<PlacedLandmarkPiece> findFirstStructure(
            CompiledLandmarks lm,
            StructureFamily family,
            int maxRadius
    ) {
        for (int r = 0; r <= maxRadius; r++) {
            for (int rz = -r; rz <= r; rz++) {
                for (int rx = -r; rx <= r; rx++) {
                    if (Math.max(Math.abs(rx), Math.abs(rz)) != r) continue;
                    List<PlacedLandmarkPiece> pieces = lm.getPiecesForRegion(family, rx, rz);
                    if (!pieces.isEmpty()) {
                        return pieces;
                    }
                }
            }
        }
        return List.of();
    }

    private static int[] centerOf(List<PlacedLandmarkPiece> pieces) {
        int minX = Integer.MAX_VALUE, minZ = Integer.MAX_VALUE;
        int maxX = Integer.MIN_VALUE, maxZ = Integer.MIN_VALUE;
        for (PlacedLandmarkPiece p : pieces) {
            BoundingBox bb = p.boundingBox();
            minX = Math.min(minX, bb.minX());
            minZ = Math.min(minZ, bb.minZ());
            maxX = Math.max(maxX, bb.maxX());
            maxZ = Math.max(maxZ, bb.maxZ());
        }
        return new int[]{(minX + maxX) >> 1, (minZ + maxZ) >> 1};
    }

    private static Map<Block, Long> dispatchAndCountBlocks(
            VulkanComputePipeline pipeline,
            WorldShaderAssembler.CompiledDimensionShader compiled,
            int[] centerXZ,
            int blockStep,
            int familyMask
    ) {
        int ox = centerXZ[0] - 32 * blockStep;
        int oz = centerXZ[1] - 32 * blockStep;
        int intsPerCol = pipeline.getIntsPerColumn();
        int octCount = Math.max(1, compiled.noiseTable().getOctaveCount());
        int[] snap = new int[64 * 64 * intsPerCol];

        pipeline.dispatchAndRead(64, 1, (params, piecesBuf) -> {
            params.put(0, 64);
            params.put(1, 1);
            params.put(2, octCount);
            params.put(3, 1 | 2 | 4 | 8 | 16 | (familyMask != 0 ? 32 : 0));
            int[] metaW = new int[1];
            if (compiled.landmarks() != null && piecesBuf != null) {
                compiled.landmarks().writeBatchPieces(
                        piecesBuf, new int[]{ox}, new int[]{oz}, new int[]{blockStep}, 64, 1, familyMask, metaW);
            }
            params.put(4, ox);
            params.put(5, oz);
            params.put(6, blockStep);
            params.put(7, metaW[0]);
            compiled.noiseTable().writeOctavePhases(params, WorldShaderAssembler.PARAMS_HEADER_INTS, ox, oz);
        }, out -> out.get(0, snap, 0, snap.length));

        List<BlockState> palette = compiled.materials().blockPalette();
        int worldHeight = compiled.height();
        Map<Block, Long> counts = new HashMap<>();

        for (int c = 0; c < 64 * 64; c++) {
            int base = c * intsPerCol;
            int runCount = snap[base];
            assertTrue(runCount >= 1 && runCount <= compiled.maxRunsPerColumn(),
                    "Invalid runCount=" + runCount + " (max=" + compiled.maxRunsPerColumn() + ")");
            int expectedTop = worldHeight;
            for (int r = 0; r < runCount; r++) {
                int w0 = snap[base + 1 + r * 2];
                int w1 = snap[base + 2 + r * 2];
                int botRel = w0 & 0xFFF;
                int topRel = (w0 >>> 12) & 0xFFF;
                assertEquals(expectedTop, topRel, "RLE gap/overlap in column " + c);
                assertTrue(topRel > botRel, "Zero/negative run height in column " + c);
                expectedTop = botRel;
                int blockId = w1 & 0xFFFF;
                assertTrue(blockId < palette.size(), "Out-of-bounds blockId=" + blockId);
                Block b = palette.get(blockId).getBlock();
                counts.merge(b, (long) (topRel - botRel), Long::sum);
            }
            assertEquals(0, expectedTop, "RLE must reach bottom relY=0 in column " + c);
        }
        return counts;
    }

    private static Map<Block, Integer> countBlocks(BakedVoxelTemplate tpl) {
        Map<Block, Integer> out = new HashMap<>();
        for (BlockState st : tpl.voxels()) {
            if (st != null) {
                out.merge(st.getBlock(), 1, Integer::sum);
            }
        }
        return out;
    }

    private static long countVillageManmadeBlocks(Map<Block, Long> counts) {
        Block[] manmade = {
                Blocks.COBBLESTONE, Blocks.OAK_PLANKS, Blocks.SPRUCE_PLANKS, Blocks.ACACIA_PLANKS,
                Blocks.SANDSTONE, Blocks.CUT_SANDSTONE, Blocks.SMOOTH_SANDSTONE,
                Blocks.TERRACOTTA, Blocks.DYED_TERRACOTTA.yellow(), Blocks.DYED_TERRACOTTA.white(),
                Blocks.OAK_STAIRS, Blocks.SPRUCE_STAIRS, Blocks.ACACIA_STAIRS, Blocks.COBBLESTONE_STAIRS,
                Blocks.HAY_BLOCK, Blocks.FARMLAND, Blocks.STRIPPED_SPRUCE_WOOD, Blocks.OAK_FENCE
        };
        long sum = 0;
        for (Block b : manmade) {
            sum += counts.getOrDefault(b, 0L);
        }
        return sum;
    }
}
