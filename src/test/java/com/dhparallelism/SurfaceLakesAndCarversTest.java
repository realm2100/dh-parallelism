package com.dhparallelism;

import com.dhparallelism.compiler.DeterministicFeatureCompiler;
import com.dhparallelism.compiler.DeterministicFeatureCompiler.DeltaSpec;
import com.dhparallelism.compiler.DeterministicFeatureCompiler.LakeSpec;
import com.dhparallelism.compiler.RavineCarverPlanner;
import com.dhparallelism.compiler.RavineCarverPlanner.CompiledRavines;
import com.dhparallelism.compiler.RavineCarverPlanner.PlannedRavine;
import com.dhparallelism.compiler.RavineCarverPlanner.RavineSegment;
import com.dhparallelism.compiler.WorldShaderAssembler;
import com.dhparallelism.config.DhParallelismConfig;
import com.dhparallelism.vulkan.GlslToSpirvCompiler;
import com.dhparallelism.vulkan.VulkanComputeContext;
import com.dhparallelism.vulkan.VulkanComputePipeline;
import net.minecraft.SharedConstants;
import net.minecraft.core.Holder;
import net.minecraft.core.HolderLookup;
import net.minecraft.core.QuartPos;
import net.minecraft.core.registries.Registries;
import net.minecraft.data.registries.VanillaRegistries;
import net.minecraft.server.Bootstrap;
import net.minecraft.world.level.LevelHeightAccessor;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.biome.BiomeSource;
import net.minecraft.world.level.biome.MultiNoiseBiomeSource;
import net.minecraft.world.level.biome.MultiNoiseBiomeSourceParameterLists;
import net.minecraft.world.level.biome.NoiseBiomeResolver;
import net.minecraft.world.level.biome.TheEndBiomeSource;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.levelgen.Heightmap;
import net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator;
import net.minecraft.world.level.levelgen.NoiseGeneratorSettings;
import net.minecraft.world.level.levelgen.NoiseSettings;
import net.minecraft.world.level.levelgen.RandomState;
import net.minecraft.world.level.levelgen.WorldgenRandom;
import net.minecraft.world.level.levelgen.XoroshiroRandomSource;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.lwjgl.system.MemoryUtil;

import java.nio.ByteBuffer;
import java.nio.IntBuffer;
import java.util.*;
import java.util.concurrent.*;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Automated Vulkan hardware, parity, thread-safety, water-integrity, RLE-invariant, and
 * throughput test suite for Task 04 (GPU Surface Lava Lakes, Basalt Deltas &amp; Surface-Breaking Ravines).
 */
public class SurfaceLakesAndCarversTest {
    private static final long TEST_SEED = 123456789012345L;
    private static HolderLookup.Provider lookup;
    private static VulkanComputeContext vulkan;

    @BeforeAll
    static void setup() {
        SharedConstants.tryDetectVersion();
        Bootstrap.bootStrap();
        lookup = VanillaRegistries.createWorldLookup();
        vulkan = VulkanComputeContext.create(-1);
        System.out.println("[SurfaceLakesAndCarversTest] Vulkan GPU: " + vulkan.getDeviceName());
    }

    @AfterAll
    static void teardown() {
        if (vulkan != null) {
            vulkan.close();
        }
    }

    @Test
    void testSurfaceLavaLakeExactParityLightingAndLiveToggle() {
        NoiseGeneratorSettings settings = lookup.lookupOrThrow(Registries.NOISE_SETTINGS)
                .getOrThrow(NoiseGeneratorSettings.OVERWORLD).value();
        RandomState rs = RandomState.createForTesting(lookup.lookupOrThrow(Registries.NOISE), TEST_SEED, settings);
        BiomeSource bs = MultiNoiseBiomeSource.createFromPreset(
                lookup.lookupOrThrow(Registries.MULTI_NOISE_BIOME_SOURCE_PARAMETER_LIST)
                        .getOrThrow(MultiNoiseBiomeSourceParameterLists.OVERWORLD));

        DhParallelismConfig cfg = new DhParallelismConfig();
        cfg.enableSurfaceLakes = true;
        cfg.enableSurfaceRavines = false;
        cfg.enableOverworldStructures = false;
        cfg.enableVillageStructures = false;

        var compiled = WorldShaderAssembler.assemble(settings, rs, bs, true, false, cfg);
        DeterministicFeatureCompiler.CompiledFeatures det = compiled.materials().deterministicFeatures();

        // Must extract surface lava lake and skip underground-only lake_lava_underground
        assertEquals(1, det.lakes().size(), "Overworld should extract exactly 1 surface LakeSpec (lake_lava_surface)");
        LakeSpec lakeSpec = det.lakes().get(0);
        assertEquals(200, lakeSpec.rarityChance(), "lake_lava_surface must have RarityFilter chance=200");
        assertTrue(lakeSpec.isLava(), "lake_lava_surface fluid must be LAVA");
        assertTrue(lakeSpec.isSurfaceOnly(), "lake_lava_surface must be surface-only");
        assertTrue(compiled.materials().blockPalette().get(lakeSpec.fluidBlockId()).is(Blocks.LAVA));
        assertTrue(compiled.materials().blockPalette().get(lakeSpec.barrierBlockId()).is(Blocks.STONE));

        // Locate a dry-land Overworld chunk where vanilla lake_lava_surface triggers on TEST_SEED
        NoiseSettings ns = settings.noiseSettings();
        LevelHeightAccessor heightAccessor = LevelHeightAccessor.create(ns.minY(), ns.height());
        NoiseBasedChunkGenerator heightGen = new NoiseBasedChunkGenerator(bs, Holder.direct(settings));
        NoiseBiomeResolver biomeResolver = bs.createUncachedResolver(rs);
        Map<Holder<Biome>, Integer> biomeToId = new HashMap<>();
        for (int i = 0; i < compiled.biomes().biomePalette().size(); i++) {
            biomeToId.put(compiled.biomes().biomePalette().get(i), i);
        }

        WorldgenRandom wgr = new WorldgenRandom(new XoroshiroRandomSource(TEST_SEED));
        int foundOx = 0, foundOz = 0, foundOy = 0;
        boolean foundLake = false;

        outer:
        for (int cz = -40; cz <= 40; cz++) {
            for (int cx = -40; cx <= 40; cx++) {
                long decSeed = wgr.setDecorationSeed(TEST_SEED, cx * 16, cz * 16);
                wgr.setFeatureSeed(decSeed, lakeSpec.featureIdx(), lakeSpec.stepIdx());
                if (wgr.nextFloat() >= (1.0f / lakeSpec.rarityChance())) {
                    continue;
                }
                int ox = cx * 16 + wgr.nextInt(16);
                int oz = cz * 16 + wgr.nextInt(16);
                int surfY = heightGen.getFirstOccupiedHeight(ox, oz, Heightmap.Types.WORLD_SURFACE_WG, heightAccessor, rs);
                if (surfY <= settings.seaLevel() + 2) {
                    continue;
                }
                Holder<Biome> bHolder = biomeResolver.getNoiseBiome(
                        QuartPos.fromBlock(ox), QuartPos.fromBlock(surfY), QuartPos.fromBlock(oz));
                Integer bId = biomeToId.get(bHolder);
                if (bId == null || (det.biomeLakeMasks()[bId] & 1) == 0) {
                    continue;
                }
                // Check gently flat surroundings so the lake isn't perched on a sheer cliff
                int hN = heightGen.getFirstOccupiedHeight(ox, oz - 5, Heightmap.Types.WORLD_SURFACE_WG, heightAccessor, rs);
                int hS = heightGen.getFirstOccupiedHeight(ox, oz + 5, Heightmap.Types.WORLD_SURFACE_WG, heightAccessor, rs);
                int hW = heightGen.getFirstOccupiedHeight(ox - 5, oz, Heightmap.Types.WORLD_SURFACE_WG, heightAccessor, rs);
                int hE = heightGen.getFirstOccupiedHeight(ox + 5, oz, Heightmap.Types.WORLD_SURFACE_WG, heightAccessor, rs);
                int minH = Math.min(Math.min(hN, hS), Math.min(hW, hE));
                if (minH < surfY - 3) {
                    continue;
                }
                foundOx = ox;
                foundOz = oz;
                foundOy = surfY;
                foundLake = true;
                break outer;
            }
        }
        assertTrue(foundLake, "Must locate at least one vanilla lake_lava_surface chunk on TEST_SEED");
        System.out.printf("Located vanilla lake_lava_surface at (%d, y=%d, %d)%n", foundOx, foundOy, foundOz);

        // Center a 64x64 Detail-0 GPU tile around (foundOx, foundOz)
        int tileOx = foundOx - 32;
        int tileOz = foundOz - 32;

        int flagsLakesOn = 1 | 2 | 4 | 8 | 16 | 64;
        int flagsLakesOff = 1 | 2 | 4 | 8 | 16;

        try (VulkanComputePipeline pipe = createPipeline(compiled)) {
            int[] outOn = dispatchSingleTile(pipe, compiled, tileOx, tileOz, 1, flagsLakesOn, false);
            int[] outOff = dispatchSingleTile(pipe, compiled, tileOx, tileOz, 1, flagsLakesOff, false);

            verifyRleInvariants("lake_lava_surface_on", outOn, 64, compiled.height(), compiled.maxRunsPerColumn(),
                    compiled.materials().blockPalette(), true);
            verifyRleInvariants("lake_lava_surface_off", outOff, 64, compiled.height(), compiled.maxRunsPerColumn(),
                    compiled.materials().blockPalette(), true);

            List<BlockState> palette = compiled.materials().blockPalette();
            int intsPerCol = 1 + 2 * compiled.maxRunsPerColumn();
            int lavaBlocksInBox = 0;
            int lavaRunsWithLight15 = 0;
            int totalLavaRuns = 0;
            int stoneRimBlocksInBox = 0;
            int lavaBlocksWhenOff = 0;

            int boxBotRel = Math.max(0, foundOy - compiled.minY() - 5);
            int boxTopRel = Math.min(compiled.height(), foundOy - compiled.minY() + 4);
            for (int lz = 0; lz < 64; lz++) {
                int wz = tileOz + lz;
                for (int lx = 0; lx < 64; lx++) {
                    int wx = tileOx + lx;
                    boolean inLakeBox = (wx >= foundOx - 8 && wx <= foundOx + 7
                            && wz >= foundOz - 8 && wz <= foundOz + 7);
                    int base = (lz * 64 + lx) * intsPerCol;

                    // Inspect lakes ON output
                    int cntOn = outOn[base];
                    for (int r = 0; r < cntOn; r++) {
                        int w0 = outOn[base + 1 + r * 2];
                        int w1 = outOn[base + 2 + r * 2];
                        int botRel = w0 & 0xFFF;
                        int topRel = (w0 >>> 12) & 0xFFF;
                        int blkLight = (w0 >>> 28) & 0xF;
                        Block blk = palette.get(w1 & 0xFFFF).getBlock();
                        if (inLakeBox) {
                            if (blk == Blocks.LAVA) {
                                lavaBlocksInBox += (topRel - botRel);
                                totalLavaRuns++;
                                if (blkLight == 15) {
                                    lavaRunsWithLight15++;
                                }
                            } else if (blk == Blocks.STONE) {
                                int overlap = Math.min(topRel, boxTopRel) - Math.max(botRel, boxBotRel);
                                if (overlap > 0) {
                                    stoneRimBlocksInBox += overlap;
                                }
                            }
                        }
                    }

                    // Inspect lakes OFF output
                    int cntOff = outOff[base];
                    for (int r = 0; r < cntOff; r++) {
                        int w0 = outOff[base + 1 + r * 2];
                        int w1 = outOff[base + 2 + r * 2];
                        int botRel = w0 & 0xFFF;
                        int topRel = (w0 >>> 12) & 0xFFF;
                        Block blk = palette.get(w1 & 0xFFFF).getBlock();
                        if (inLakeBox && blk == Blocks.LAVA) {
                            lavaBlocksWhenOff += (topRel - botRel);
                        }
                    }
                }
            }

            System.out.printf("Surface Lava Lake GPU parity: lavaBlocks=%d (light15=%d/%d runs), stoneRimBlocks=%d, lavaWhenOff=%d%n",
                    lavaBlocksInBox, lavaRunsWithLight15, totalLavaRuns, stoneRimBlocksInBox, lavaBlocksWhenOff);

            assertTrue(lavaBlocksInBox >= 20, "Expected >= 20 LAVA blocks inside surface lava lake box, got " + lavaBlocksInBox);
            assertEquals(totalLavaRuns, lavaRunsWithLight15, "Every LAVA run must emit block light = 15");
            assertTrue(stoneRimBlocksInBox >= 10, "Expected STONE barrier rim around lava lake, got " + stoneRimBlocksInBox);
            assertEquals(0, lavaBlocksWhenOff, "Live-toggling enableSurfaceLakes=false must produce 0 surface LAVA blocks");
        }
    }

    @Test
    void testBasaltDeltasPuddlesAndLighting() {
        NoiseGeneratorSettings settings = lookup.lookupOrThrow(Registries.NOISE_SETTINGS)
                .getOrThrow(NoiseGeneratorSettings.NETHER).value();
        RandomState rs = RandomState.createForTesting(lookup.lookupOrThrow(Registries.NOISE), TEST_SEED, settings);
        BiomeSource bs = MultiNoiseBiomeSource.createFromPreset(
                lookup.lookupOrThrow(Registries.MULTI_NOISE_BIOME_SOURCE_PARAMETER_LIST)
                        .getOrThrow(MultiNoiseBiomeSourceParameterLists.NETHER));

        DhParallelismConfig cfg = new DhParallelismConfig();
        cfg.enableSurfaceLakes = true;
        cfg.enableNetherStructures = false;

        var compiled = WorldShaderAssembler.assemble(settings, rs, bs, false, true, cfg);
        assertFalse(compiled.hasRavines(), "Nether has no CanyonWorldCarver -> hasRavines must be false");

        List<DeltaSpec> deltas = compiled.materials().deterministicFeatures().deltas();
        assertFalse(deltas.isEmpty(), "Nether must compile Basalt Deltas DeltaFeature spec");

        // Locate a basalt_deltas tile on TEST_SEED
        NoiseBiomeResolver resolver = bs.createUncachedResolver(rs);
        int deltaX = 0, deltaZ = 0;
        boolean foundDelta = false;
        outer:
        for (int gz = -20; gz <= 20; gz++) {
            for (int gx = -20; gx <= 20; gx++) {
                int wx = gx * 64 + 32;
                int wz = gz * 64 + 32;
                Holder<Biome> b = resolver.getNoiseBiome(QuartPos.fromBlock(wx), QuartPos.fromBlock(48), QuartPos.fromBlock(wz));
                String path = b.unwrapKey().map(k -> k.identifier().getPath()).orElse("");
                if ("basalt_deltas".equals(path)) {
                    deltaX = gx * 64;
                    deltaZ = gz * 64;
                    foundDelta = true;
                    break outer;
                }
            }
        }
        assertTrue(foundDelta, "Must locate a basalt_deltas region in Nether on TEST_SEED");

        int flagsOn = 1 | 2 | 4 | 8 | 16 | 64;
        int flagsOff = 1 | 2 | 4 | 8 | 16;

        try (VulkanComputePipeline pipe = createPipeline(compiled)) {
            int[] outOn = dispatchSingleTile(pipe, compiled, deltaX, deltaZ, 1, flagsOn, false);
            int[] outOff = dispatchSingleTile(pipe, compiled, deltaX, deltaZ, 1, flagsOff, false);

            verifyRleInvariants("basalt_deltas_on", outOn, 64, compiled.height(), compiled.maxRunsPerColumn(),
                    compiled.materials().blockPalette(), false);
            verifyRleInvariants("basalt_deltas_off", outOff, 64, compiled.height(), compiled.maxRunsPerColumn(),
                    compiled.materials().blockPalette(), false);

            List<BlockState> palette = compiled.materials().blockPalette();
            int intsPerCol = 1 + 2 * compiled.maxRunsPerColumn();
            int seaLevelRel = settings.seaLevel() - compiled.minY();

            int lavaAboveSeaOn = 0, magmaAboveSeaOn = 0, lavaAboveSeaOff = 0;
            for (int i = 0; i < 64 * 64; i++) {
                int base = i * intsPerCol;
                int cntOn = outOn[base];
                for (int r = 0; r < cntOn; r++) {
                    int w0 = outOn[base + 1 + r * 2];
                    int w1 = outOn[base + 2 + r * 2];
                    int botRel = w0 & 0xFFF;
                    int topRel = (w0 >>> 12) & 0xFFF;
                    int blkLight = (w0 >>> 28) & 0xF;
                    Block blk = palette.get(w1 & 0xFFFF).getBlock();
                    if (botRel > seaLevelRel) {
                        if (blk == Blocks.LAVA) {
                            lavaAboveSeaOn += (topRel - botRel);
                            assertEquals(15, blkLight, "Basalt Delta LAVA puddle must emit block light 15");
                        } else if (blk == Blocks.MAGMA_BLOCK) {
                            magmaAboveSeaOn += (topRel - botRel);
                            assertTrue(blkLight >= 3, "Basalt Delta MAGMA_BLOCK rim must emit block light >= 3");
                        }
                    }
                }
                int cntOff = outOff[base];
                for (int r = 0; r < cntOff; r++) {
                    int w0 = outOff[base + 1 + r * 2];
                    int w1 = outOff[base + 2 + r * 2];
                    int botRel = w0 & 0xFFF;
                    int topRel = (w0 >>> 12) & 0xFFF;
                    Block blk = palette.get(w1 & 0xFFFF).getBlock();
                    if (botRel > seaLevelRel && blk == Blocks.LAVA) {
                        lavaAboveSeaOff += (topRel - botRel);
                    }
                }
            }

            System.out.printf("Basalt Deltas (%d,%d): aboveSea LAVA on=%d (off=%d), MAGMA on=%d%n",
                    deltaX, deltaZ, lavaAboveSeaOn, lavaAboveSeaOff, magmaAboveSeaOn);
            assertTrue(lavaAboveSeaOn > lavaAboveSeaOff + 20,
                    "Basalt Deltas must emit elevated LAVA delta puddles when enableSurfaceLakes=true");
            assertTrue(magmaAboveSeaOn > 10,
                    "Basalt Deltas must emit MAGMA_BLOCK delta rims when enableSurfaceLakes=true");
        }
    }

    @Test
    void testSurfaceBreakingRavinesCarvingThreadSafetyAndOceanIntegrity() throws Exception {
        NoiseGeneratorSettings settings = lookup.lookupOrThrow(Registries.NOISE_SETTINGS)
                .getOrThrow(NoiseGeneratorSettings.OVERWORLD).value();
        RandomState rs = RandomState.createForTesting(lookup.lookupOrThrow(Registries.NOISE), TEST_SEED, settings);
        BiomeSource bs = MultiNoiseBiomeSource.createFromPreset(
                lookup.lookupOrThrow(Registries.MULTI_NOISE_BIOME_SOURCE_PARAMETER_LIST)
                        .getOrThrow(MultiNoiseBiomeSourceParameterLists.OVERWORLD));

        // Verify End also has no ravines
        NoiseGeneratorSettings endSettings = lookup.lookupOrThrow(Registries.NOISE_SETTINGS)
                .getOrThrow(NoiseGeneratorSettings.END).value();
        RandomState endRs = RandomState.createForTesting(lookup.lookupOrThrow(Registries.NOISE), TEST_SEED, endSettings);
        BiomeSource endBs = TheEndBiomeSource.create(lookup.lookupOrThrow(Registries.BIOME));
        DhParallelismConfig cfg = new DhParallelismConfig();
        cfg.enableSurfaceLakes = false;
        cfg.enableSurfaceRavines = true;
        cfg.enableOverworldStructures = false;
        cfg.enableVillageStructures = false;
        cfg.enableEndStructures = false;
        var endCompiled = WorldShaderAssembler.assemble(endSettings, endRs, endBs, false, false, cfg);
        assertFalse(endCompiled.hasRavines(), "The End has no CanyonWorldCarver -> hasRavines must be false");

        var compiled = WorldShaderAssembler.assemble(settings, rs, bs, true, false, cfg);
        assertTrue(compiled.hasRavines(), "Overworld must compile RavineCarverPlanner");
        CompiledRavines ravines = compiled.ravines();
        assertNotNull(ravines);

        // 1. Locate a real surface-breaking CanyonWorldCarver ravine near origin on TEST_SEED
        List<PlannedRavine> nearby = ravines.getRavinesInBlockBounds(-1024, -1024, 1024, 1024);
        assertFalse(nearby.isEmpty(), "Expected surface-breaking ravines within [-1024..1024] on TEST_SEED");

        // Pick the deepest / highest-breaking ravine segment on dry land
        NoiseSettings ns = settings.noiseSettings();
        LevelHeightAccessor heightAccessor = LevelHeightAccessor.create(ns.minY(), ns.height());
        NoiseBasedChunkGenerator heightGen = new NoiseBasedChunkGenerator(bs, Holder.direct(settings));

        PlannedRavine bestRavine = null;
        RavineSegment bestSeg = null;
        int bestDepthDrop = 0;
        for (PlannedRavine r : nearby) {
            for (RavineSegment seg : r.segments()) {
                int mx = Math.round((seg.x0() + seg.x1()) * 0.5f);
                int mz = Math.round((seg.z0() + seg.z1()) * 0.5f);
                int surfY = heightGen.getFirstOccupiedHeight(mx, mz, Heightmap.Types.WORLD_SURFACE_WG, heightAccessor, rs);
                int segTop = Math.round(Math.max(seg.y0() + seg.rV0(), seg.y1() + seg.rV1()));
                int segBot = Math.round(Math.min(seg.y0() - seg.rV0(), seg.y1() - seg.rV1()));
                if (surfY >= settings.seaLevel() + 2 && segTop >= surfY && (surfY - segBot) > bestDepthDrop) {
                    bestDepthDrop = surfY - segBot;
                    bestRavine = r;
                    bestSeg = seg;
                }
            }
        }
        assertNotNull(bestRavine, "Must find a surface-breaking ravine segment breaching dry land on TEST_SEED");
        System.out.printf("Selected surface-breaking ravine startChunk=(%d,%d), segs=%d, estDepth=%d blocks%n",
                bestRavine.startChunkX(), bestRavine.startChunkZ(), bestRavine.segments().size(), bestDepthDrop);

        // 2. Multi-threaded stress test on RavineCarverPlanner (8 concurrent threads, overlapping regions)
        int expectedCount = ravines.getRavinesInBlockBounds(-512, -512, 512, 512).size();
        ExecutorService pool = Executors.newFixedThreadPool(8);
        try {
            List<Future<Integer>> futures = new ArrayList<>();
            for (int t = 0; t < 16; t++) {
                final int idx = t;
                futures.add(pool.submit(() -> {
                    int base = (idx % 4) * 256;
                    ravines.getRavinesInBlockBounds(-512 + base, -512 + base, 512 + base, 512 + base);
                    return ravines.getRavinesInBlockBounds(-512, -512, 512, 512).size();
                }));
            }
            for (Future<Integer> f : futures) {
                assertEquals(expectedCount, f.get(15, TimeUnit.SECONDS),
                        "Concurrent RavineCarverPlanner queries must return identical deterministic counts");
            }
        } finally {
            pool.shutdownNow();
        }

        // 3. Detail-3+ guardrail check: blockStep=8 must upload 0 ravine segments
        IntBuffer scratchPieces = IntBuffer.allocate(compiled.maxStructurePieceInts());
        int uploadedAtStep8 = ravines.writeBatchRavines(
                scratchPieces, compiled.ravineDataBaseInts(),
                new int[]{Math.round(bestSeg.x0()) - 32}, new int[]{Math.round(bestSeg.z0()) - 32},
                new int[]{8}, 64, 1, compiled.maxBatchTiles(), true);
        assertEquals(0, uploadedAtStep8, "Ravines must be disabled at Detail 3+ (blockStep >= 8)");

        // 4. GPU Detail-0 & Detail-2 carving verification (Ravines ON vs OFF)
        int tileOx = Math.round((bestSeg.x0() + bestSeg.x1()) * 0.5f) - 32;
        int tileOz = Math.round((bestSeg.z0() + bestSeg.z1()) * 0.5f) - 32;
        int flagsRavOn = 1 | 2 | 4 | 8 | 16 | 128;
        int flagsRavOff = 1 | 2 | 4 | 8 | 16;

        try (VulkanComputePipeline pipe = createPipeline(compiled)) {
            int[] outOn = dispatchSingleTile(pipe, compiled, tileOx, tileOz, 1, flagsRavOn, true);
            int[] outOff = dispatchSingleTile(pipe, compiled, tileOx, tileOz, 1, flagsRavOff, false);
            int[] outD2 = dispatchSingleTile(pipe, compiled, tileOx - 64, tileOz - 64, 4, flagsRavOn, true);

            verifyRleInvariants("ravine_d0_on", outOn, 64, compiled.height(), compiled.maxRunsPerColumn(),
                    compiled.materials().blockPalette(), true);
            verifyRleInvariants("ravine_d0_off", outOff, 64, compiled.height(), compiled.maxRunsPerColumn(),
                    compiled.materials().blockPalette(), true);
            verifyRleInvariants("ravine_d2_on", outD2, 64, compiled.height(), compiled.maxRunsPerColumn(),
                    compiled.materials().blockPalette(), true);

            List<BlockState> palette = compiled.materials().blockPalette();
            int intsPerCol = 1 + 2 * compiled.maxRunsPerColumn();
            int carvedCols = 0;
            int maxDrop = 0;
            int exposedStoneOrDeepslateCols = 0;

            Map<Block, Integer> carvedTopBlocks = new HashMap<>();
            for (int i = 0; i < 64 * 64; i++) {
                int base = i * intsPerCol;
                int topOff = topSolidRelY(outOff, base, palette);
                int topOn = topSolidRelY(outOn, base, palette);
                if (topOff - topOn >= 6) {
                    carvedCols++;
                    maxDrop = Math.max(maxDrop, topOff - topOn);
                    Block exposedBlk = topSolidBlock(outOn, base, palette);
                    carvedTopBlocks.merge(exposedBlk, 1, Integer::sum);
                    if (exposedBlk == Blocks.STONE || exposedBlk == Blocks.DEEPSLATE
                            || exposedBlk == Blocks.SANDSTONE || exposedBlk == Blocks.TERRACOTTA) {
                        exposedStoneOrDeepslateCols++;
                    }
                }
            }

            System.out.printf("Ravine GPU Detail-0 carving: carvedCols=%d, maxDrop=%d blocks, bareRockCols=%d, topBlocks=%s%n",
                    carvedCols, maxDrop, exposedStoneOrDeepslateCols, carvedTopBlocks);
            assertTrue(carvedCols >= 15, "Expected >= 15 columns carved >= 6 blocks deeper by ravine, got " + carvedCols);
            assertTrue(maxDrop >= 10, "Expected ravine depth drop >= 10 blocks, got " + maxDrop);
            assertTrue(exposedStoneOrDeepslateCols >= 10,
                    "Carved ravine floor/walls must expose bare rock (stone/deepslate), got " + exposedStoneOrDeepslateCols);

            // 5. Ocean / river water integrity check: locate an ocean tile near a ravine (or scan tiles with ocean water)
            int oceanColsChecked = 0;
            int oceanAirHoleViolations = 0;
            int seaLevelRel = settings.seaLevel() - compiled.minY();
            for (int scanZ = -512; scanZ <= 512 && oceanColsChecked < 1500; scanZ += 128) {
                for (int scanX = -512; scanX <= 512 && oceanColsChecked < 1500; scanX += 128) {
                    int[] wOff = dispatchSingleTile(pipe, compiled, scanX, scanZ, 1, flagsRavOff, false);
                    int[] wOn = dispatchSingleTile(pipe, compiled, scanX, scanZ, 1, flagsRavOn, true);
                    for (int i = 0; i < 64 * 64; i++) {
                        int base = i * intsPerCol;
                        if (!columnHasWaterAtSeaLevel(wOff, base, seaLevelRel, palette)) {
                            continue;
                        }
                        oceanColsChecked++;
                        // Ravine MUST NOT turn an ocean/river water column into dry air below sea level!
                        if (!columnHasWaterAtSeaLevel(wOn, base, seaLevelRel, palette)) {
                            oceanAirHoleViolations++;
                        }
                    }
                }
            }
            System.out.printf("Ocean/river water integrity: checked=%d water columns, airHoleViolations=%d%n",
                    oceanColsChecked, oceanAirHoleViolations);
            assertTrue(oceanColsChecked > 100, "Must test at least 100 ocean/river water columns");
            assertEquals(0, oceanAirHoleViolations, "Ravines must NEVER punch dry air holes into oceans or rivers!");
        }
    }

    @Test
    void testDetail0ThroughputOverheadAndConfigMigration() {
        // 1. Config v10 -> v11 migration check
        DhParallelismConfig oldCfg = new DhParallelismConfig();
        oldCfg.configVersion = 10;
        oldCfg.enableSurfaceLakes = false;
        oldCfg.enableSurfaceRavines = false;
        assertTrue(oldCfg.migrate(), "v10 config must migrate to v11");
        assertEquals(DhParallelismConfig.CURRENT_CONFIG_VERSION, oldCfg.configVersion);
        assertTrue(oldCfg.enableSurfaceLakes, "v11 migration must enable enableSurfaceLakes");
        assertTrue(oldCfg.enableSurfaceRavines, "v11 migration must enable enableSurfaceRavines");
        assertFalse(oldCfg.migrate(), "Second migrate() call on v11 must be a no-op");

        // 2. Detail-0 GPU throughput comparison: Lakes+Ravines OFF vs ON across 16 batches x 16 tiles (4,096 chunks)
        NoiseGeneratorSettings settings = lookup.lookupOrThrow(Registries.NOISE_SETTINGS)
                .getOrThrow(NoiseGeneratorSettings.OVERWORLD).value();
        RandomState rs = RandomState.createForTesting(lookup.lookupOrThrow(Registries.NOISE), TEST_SEED, settings);
        BiomeSource bs = MultiNoiseBiomeSource.createFromPreset(
                lookup.lookupOrThrow(Registries.MULTI_NOISE_BIOME_SOURCE_PARAMETER_LIST)
                        .getOrThrow(MultiNoiseBiomeSourceParameterLists.OVERWORLD));

        DhParallelismConfig cfg = new DhParallelismConfig();
        cfg.enableSurfaceLakes = true;
        cfg.enableSurfaceRavines = true;
        cfg.enableOverworldStructures = false;
        cfg.enableVillageStructures = false;
        var compiled = WorldShaderAssembler.assemble(settings, rs, bs, true, false, cfg);

        int flagsOff = 1 | 2 | 4 | 8 | 16;
        int flagsOn = 1 | 2 | 4 | 8 | 16 | 64 | 128;

        try (VulkanComputePipeline pipe = createPipeline(compiled)) {
            // Warmup both modes
            measureDetail0BatchGpuMs(pipe, compiled, 2, flagsOff, false);
            measureDetail0BatchGpuMs(pipe, compiled, 2, flagsOn, true);

            double offMs = measureDetail0BatchGpuMs(pipe, compiled, 12, flagsOff, false);
            double onMs = measureDetail0BatchGpuMs(pipe, compiled, 12, flagsOn, true);
            int totalChunks = 12 * 16 * 16; // 12 batches * 16 tiles * 16 chunks/tile = 3,072 chunks
            double offCps = totalChunks / (offMs / 1000.0);
            double onCps = totalChunks / (onMs / 1000.0);
            double overheadPct = ((onMs - offMs) / offMs) * 100.0;

            System.out.printf("Detail-0 Throughput (3,072 chunks): OFF=%.2f ms (%,.0f ch/s) | ON=%.2f ms (%,.0f ch/s) | delta=%+.2f%%%n",
                    offMs, offCps, onMs, onCps, overheadPct);
            assertTrue(overheadPct < 10.0,
                    "Detail-0 GPU overhead with Surface Lakes + Ravines should be minimal (<10%, target ~3-5%), got "
                            + String.format("%.2f%%", overheadPct));
        }
    }

    private static double measureDetail0BatchGpuMs(
            VulkanComputePipeline pipe,
            WorldShaderAssembler.CompiledDimensionShader compiled,
            int batches,
            int featureFlags,
            boolean uploadRavines
    ) {
        int tilesPerBatch = WorldShaderAssembler.MAX_BATCH_TILES;
        int octCount = Math.max(1, compiled.noiseTable().getOctaveCount());
        int[] oxArr = new int[tilesPerBatch];
        int[] ozArr = new int[tilesPerBatch];
        int[] stepArr = new int[tilesPerBatch];
        Arrays.fill(stepArr, 1);

        long totalGpuNanos = 0L;
        for (int b = 0; b < batches; b++) {
            for (int t = 0; t < tilesPerBatch; t++) {
                oxArr[t] = (b * 4 + (t % 4)) * 64;
                ozArr[t] = (t / 4) * 64;
            }
            totalGpuNanos += pipe.dispatchAndRead(
                    64,
                    tilesPerBatch,
                    (params, pieces) -> {
                        params.put(0, 64);
                        params.put(1, tilesPerBatch);
                        params.put(2, octCount);
                        params.put(3, featureFlags);
                        if (compiled.ravines() != null && pieces != null) {
                            compiled.ravines().writeBatchRavines(
                                    pieces, compiled.ravineDataBaseInts(),
                                    oxArr, ozArr, stepArr, 64, tilesPerBatch,
                                    compiled.maxBatchTiles(), uploadRavines);
                        }
                        for (int t = 0; t < tilesPerBatch; t++) {
                            int metaBase = 4 + t * 4;
                            params.put(metaBase, oxArr[t]);
                            params.put(metaBase + 1, ozArr[t]);
                            params.put(metaBase + 2, 1);
                            params.put(metaBase + 3, 0);
                            compiled.noiseTable().writeOctavePhases(
                                    params, WorldShaderAssembler.PARAMS_HEADER_INTS + t * octCount * 4,
                                    oxArr[t], ozArr[t]);
                        }
                    },
                    out -> {}
            );
        }
        return totalGpuNanos / 1_000_000.0;
    }

    private static VulkanComputePipeline createPipeline(WorldShaderAssembler.CompiledDimensionShader compiled) {
        ByteBuffer spirv = GlslToSpirvCompiler.compileComputeShader(compiled.glslSource(), "task04_test.comp");
        try {
            return new VulkanComputePipeline(
                    vulkan,
                    spirv,
                    compiled.noiseTable().buildPermTableArray(),
                    compiled.biomes().rTreeBufferData(),
                    compiled.materials().clayBandBlockIds(),
                    compiled.structureAtlasData(),
                    compiled.maxStructurePieceInts(),
                    2,
                    64,
                    WorldShaderAssembler.MAX_BATCH_TILES,
                    compiled.maxRunsPerColumn(),
                    compiled.paramsBufferInts()
            );
        } finally {
            MemoryUtil.memFree(spirv);
        }
    }

    private static int[] dispatchSingleTile(
            VulkanComputePipeline pipe,
            WorldShaderAssembler.CompiledDimensionShader compiled,
            int ox, int oz, int blockStep, int featureFlags, boolean uploadRavines
    ) {
        int octCount = Math.max(1, compiled.noiseTable().getOctaveCount());
        int intsPerCol = 1 + 2 * compiled.maxRunsPerColumn();
        int[] copy = new int[64 * 64 * intsPerCol];
        pipe.dispatchAndRead(
                64,
                1,
                (params, pieces) -> {
                    params.put(0, 64);
                    params.put(1, 1);
                    params.put(2, octCount);
                    params.put(3, featureFlags);
                    if (compiled.ravines() != null && pieces != null) {
                        compiled.ravines().writeBatchRavines(
                                pieces, compiled.ravineDataBaseInts(),
                                new int[]{ox}, new int[]{oz}, new int[]{blockStep},
                                64, 1, compiled.maxBatchTiles(), uploadRavines);
                    }
                    params.put(4, ox);
                    params.put(5, oz);
                    params.put(6, blockStep);
                    params.put(7, 0);
                    compiled.noiseTable().writeOctavePhases(params, WorldShaderAssembler.PARAMS_HEADER_INTS, ox, oz);
                },
                out -> {
                    out.position(0);
                    out.get(copy);
                }
        );
        return copy;
    }

    private static int topSolidRelY(int[] out, int base, List<BlockState> palette) {
        int cnt = out[base];
        for (int r = 0; r < cnt; r++) {
            int w0 = out[base + 1 + r * 2];
            int w1 = out[base + 2 + r * 2];
            int topRel = (w0 >>> 12) & 0xFFF;
            BlockState st = palette.get(w1 & 0xFFFF);
            if (!st.isAir() && !st.is(Blocks.WATER) && !st.is(Blocks.ICE)) {
                return topRel;
            }
        }
        return 0;
    }

    private static Block topSolidBlock(int[] out, int base, List<BlockState> palette) {
        int cnt = out[base];
        for (int r = 0; r < cnt; r++) {
            int w1 = out[base + 2 + r * 2];
            BlockState st = palette.get(w1 & 0xFFFF);
            if (!st.isAir() && !st.is(Blocks.WATER) && !st.is(Blocks.ICE) && !st.is(Blocks.SNOW)) {
                return st.getBlock();
            }
        }
        return Blocks.AIR;
    }

    private static boolean columnHasWaterAtSeaLevel(int[] out, int base, int seaLevelRel, List<BlockState> palette) {
        int cnt = out[base];
        for (int r = 0; r < cnt; r++) {
            int w0 = out[base + 1 + r * 2];
            int w1 = out[base + 2 + r * 2];
            int botRel = w0 & 0xFFF;
            int topRel = (w0 >>> 12) & 0xFFF;
            Block blk = palette.get(w1 & 0xFFFF).getBlock();
            if ((blk == Blocks.WATER || blk == Blocks.ICE) && topRel >= seaLevelRel && botRel < seaLevelRel) {
                return true;
            }
        }
        return false;
    }

    private static void verifyRleInvariants(
            String label, int[] data, int width, int worldHeight, int maxRuns,
            List<BlockState> palette, boolean hasSkyLight
    ) {
        int intsPerCol = 1 + 2 * maxRuns;
        int violations = 0;
        int unlitExposed = 0;
        for (int i = 0; i < width * width; i++) {
            int base = i * intsPerCol;
            int cnt = data[base];
            if (cnt <= 0 || cnt > maxRuns) {
                violations++;
                continue;
            }
            int expectedTop = worldHeight;
            boolean checkedFirstSolid = false;
            for (int r = 0; r < cnt; r++) {
                int w0 = data[base + 1 + r * 2];
                int w1 = data[base + 2 + r * 2];
                int bot = w0 & 0xFFF;
                int top = (w0 >>> 12) & 0xFFF;
                int skyL = (w0 >>> 24) & 0xF;
                int blkL = (w0 >>> 28) & 0xF;
                if (top != expectedTop || bot >= top || bot < 0) {
                    violations++;
                }
                expectedTop = bot;
                if (hasSkyLight && !checkedFirstSolid) {
                    BlockState st = palette.get(w1 & 0xFFFF);
                    if (!st.isAir()) {
                        checkedFirstSolid = true;
                        if (skyL == 0 && blkL == 0) {
                            unlitExposed++;
                        }
                    }
                }
            }
            if (expectedTop != 0) {
                violations++;
            }
        }
        assertEquals(0, violations, label + ": RLE invariant violations must be 0");
        assertEquals(0, unlitExposed, label + ": unlit exposed columns must be 0");
    }
}
