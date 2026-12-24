package com.dhparallelism;

import com.dhparallelism.compiler.DeterministicFeatureCompiler;
import com.dhparallelism.compiler.LandmarkStructureCompiler;
import com.dhparallelism.compiler.WorldShaderAssembler;
import com.dhparallelism.config.DhParallelismConfig;
import com.dhparallelism.generator.VirtualLodCache;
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
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.FenceBlock;
import net.minecraft.world.level.block.VineBlock;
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
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Hardware-backed visual parity and shutdown regression suite:
 * <ul>
 *     <li>Village paths ({@code dirt_path}), rotation-aware connected fences, and above-ground wall lighting</li>
 *     <li>Hillside false-positive rejection for deterministic surface lava lakes</li>
 *     <li>Jungle/Swamp hanging vines (with visible directional faces), swamp water trees, lily pads,
 *         restrained blue orchids, and zero tall leaf-pillar artifacts</li>
 *     <li>Instant Save &amp; Quit wake-up of pending {@link VirtualLodCache} futures</li>
 * </ul>
 */
public class VisualParityAndShutdownTest {
    private static final long TEST_SEED = 123456789012345L;

    private static HolderLookup.Provider lookup;
    private static VulkanComputeContext vulkan;

    @BeforeAll
    static void setup() {
        SharedConstants.tryDetectVersion();
        Bootstrap.bootStrap();
        lookup = VanillaRegistries.createWorldLookup();
        vulkan = VulkanComputeContext.create(-1);
    }

    @AfterAll
    static void teardown() {
        if (vulkan != null) {
            vulkan.close();
        }
    }

    @Test
    void testVillagePathsConnectedFencesAndLitWalls() {
        NoiseGeneratorSettings settings = lookup.lookupOrThrow(Registries.NOISE_SETTINGS)
                .getOrThrow(NoiseGeneratorSettings.OVERWORLD).value();
        RandomState rs = RandomState.createForTesting(lookup.lookupOrThrow(Registries.NOISE), TEST_SEED, settings);
        BiomeSource bs = MultiNoiseBiomeSource.createFromPreset(
                lookup.lookupOrThrow(Registries.MULTI_NOISE_BIOME_SOURCE_PARAMETER_LIST)
                        .getOrThrow(MultiNoiseBiomeSourceParameterLists.OVERWORLD));

        DhParallelismConfig cfg = new DhParallelismConfig();
        cfg.enableOverworldStructures = false;
        cfg.enableVillageStructures = true;
        cfg.enableSurfaceLakes = false;
        cfg.enableSurfaceRavines = false;

        var compiled = WorldShaderAssembler.assemble(settings, rs, bs, true, false, cfg);
        LandmarkStructureCompiler.CompiledLandmarks landmarks = compiled.landmarks();
        assertNotNull(landmarks, "Overworld landmarks should compile");
        assertTrue(landmarks.fenceBaseIds().length > 0, "Fence palette should register 16-state connected fence ranges");

        // Locate a Village with terrain-matching street pieces via region solver
        int villageX = 0, villageZ = 0;
        boolean foundVillage = false;
        outer:
        for (int r = 0; r <= 15; r++) {
            for (int rz = -r; rz <= r; rz++) {
                for (int rx = -r; rx <= r; rx++) {
                    if (Math.max(Math.abs(rx), Math.abs(rz)) != r) continue;
                    var pieces = landmarks.getPiecesForRegion(LandmarkStructureCompiler.StructureFamily.VILLAGE, rx, rz);
                    if (pieces.size() >= 12) {
                        boolean hasTerrainMatching = pieces.stream().anyMatch(LandmarkStructureCompiler.PlacedLandmarkPiece::terrainMatching);
                        if (hasTerrainMatching) {
                            var first = pieces.get(0).boundingBox();
                            villageX = (first.minX() + first.maxX()) / 2;
                            villageZ = (first.minZ() + first.maxZ()) / 2;
                            foundVillage = true;
                            break outer;
                        }
                    }
                }
            }
        }
        assertTrue(foundVillage, "Expected to find a vanilla Village with terrain-matching street pieces");

        List<BlockState> pal = compiled.materials().blockPalette();
        ByteBuffer spirv = GlslToSpirvCompiler.compileComputeShader(compiled.glslSource(), "village_parity.comp");
        try (VulkanComputePipeline pipe = new VulkanComputePipeline(
                vulkan, spirv,
                compiled.noiseTable().buildPermTableArray(),
                compiled.biomes().rTreeBufferData(),
                compiled.materials().clayBandBlockIds(),
                compiled.structureAtlasData(),
                compiled.maxStructurePieceInts(),
                2, 64, WorldShaderAssembler.MAX_BATCH_TILES,
                compiled.maxRunsPerColumn(), compiled.paramsBufferInts()
        )) {
            int intsPerCol = pipe.getIntsPerColumn();
            int[] snap = new int[64 * 64 * intsPerCol];
            int pathBlocks = 0;
            int totalFences = 0;
            int connectedFences = 0;
            int litWallBlocks = 0;
            int pitchBlackWallBlocks = 0;

            // Scan 2x2 Detail 0 tiles centered on the village
            int baseOx = ((villageX - 64) >> 4) << 4;
            int baseOz = ((villageZ - 64) >> 4) << 4;
            for (int tz = 0; tz < 2; tz++) {
                for (int tx = 0; tx < 2; tx++) {
                    int ox = baseOx + tx * 64;
                    int oz = baseOz + tz * 64;
                    pipe.dispatchAndRead(64, 1, (IntBuffer p, IntBuffer piecesBuf) -> {
                        int[] tileMetaW = new int[1];
                        landmarks.writeBatchPieces(piecesBuf, new int[]{ox}, new int[]{oz}, new int[]{1},
                                64, 1, LandmarkStructureCompiler.MASK_VILLAGES, tileMetaW);
                        int oct = Math.max(1, compiled.noiseTable().getOctaveCount());
                        p.put(0, 64);
                        p.put(1, 1);
                        p.put(2, oct);
                        p.put(3, 1 | 32);
                        p.put(4, ox);
                        p.put(5, oz);
                        p.put(6, 1);
                        p.put(7, tileMetaW[0]);
                        compiled.noiseTable().writeOctavePhases(p, WorldShaderAssembler.PARAMS_HEADER_INTS, ox, oz);
                    }, out -> out.get(0, snap, 0, snap.length));

                    for (int i = 0; i < 4096; i++) {
                        int base = i * intsPerCol;
                        int rc = snap[base];
                        for (int r = 0; r < rc; r++) {
                            int w0 = snap[base + 1 + r * 2];
                            int w1 = snap[base + 2 + r * 2];
                            int h = ((w0 >>> 12) & 0xFFF) - (w0 & 0xFFF);
                            int skyL = (w0 >>> 24) & 0xF;
                            BlockState st = pal.get(w1 & 0xFFFF);
                            if (st.is(Blocks.DIRT_PATH)) {
                                pathBlocks += h;
                            }
                            if (st.getBlock() instanceof FenceBlock) {
                                totalFences += h;
                                boolean conn = st.getValue(FenceBlock.NORTH) || st.getValue(FenceBlock.EAST)
                                        || st.getValue(FenceBlock.SOUTH) || st.getValue(FenceBlock.WEST);
                                if (conn) {
                                    connectedFences += h;
                                }
                            }
                            if (st.is(Blocks.OAK_PLANKS) || st.is(Blocks.COBBLESTONE) || st.is(Blocks.SPRUCE_PLANKS)
                                    || st.is(Blocks.ACACIA_PLANKS) || st.is(Blocks.SANDSTONE)) {
                                if (skyL >= 10) {
                                    litWallBlocks += h;
                                } else if (skyL == 0) {
                                    pitchBlackWallBlocks += h;
                                }
                            }
                        }
                    }
                }
            }

            System.out.println("Village @ (" + villageX + "," + villageZ + "): pathBlocks=" + pathBlocks
                    + " totalFences=" + totalFences + " connectedFences=" + connectedFences
                    + " litWalls=" + litWallBlocks + " darkWalls=" + pitchBlackWallBlocks);

            assertTrue(pathBlocks >= 20, "Village should render draped dirt_path street blocks (got " + pathBlocks + ")");
            if (totalFences > 0) {
                assertTrue(connectedFences > 0, "Village fences should connect to adjacent fences/walls (got 0/" + totalFences + ")");
            }
            assertTrue(litWallBlocks > 100, "Village walls should have sunlit/ambient skyLight >= 10 (got " + litWallBlocks + ")");
            assertTrue(litWallBlocks > pitchBlackWallBlocks * 4,
                    "Majority of village walls should NOT be pitch-black (lit=" + litWallBlocks + ", dark=" + pitchBlackWallBlocks + ")");
        } finally {
            MemoryUtil.memFree(spirv);
        }
    }

    @Test
    void testSurfaceLavaLakeRejectsHillsideFalsePositives() {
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
        DeterministicFeatureCompiler.LakeSpec lakeSpec = det.lakes().get(0);

        NoiseSettings ns = settings.noiseSettings();
        LevelHeightAccessor heightAccessor = LevelHeightAccessor.create(ns.minY(), ns.height());
        NoiseBasedChunkGenerator heightGen = new NoiseBasedChunkGenerator(bs, Holder.direct(settings));
        var biomeResolver = bs.createUncachedResolver(rs);
        Map<Holder<Biome>, Integer> biomeToId = new HashMap<>();
        for (int i = 0; i < compiled.biomes().biomePalette().size(); i++) {
            biomeToId.put(compiled.biomes().biomePalette().get(i), i);
        }

        // Find a steep hillside surface lava lake roll (where a compass rim point drops >= 4 blocks below center)
        WorldgenRandom wgr = new WorldgenRandom(new XoroshiroRandomSource(TEST_SEED));
        int hillOx = 0, hillOz = 0, hillOy = 0;
        boolean foundHillside = false;
        outer:
        for (int cz = -80; cz <= 80; cz++) {
            for (int cx = -80; cx <= 80; cx++) {
                long decSeed = wgr.setDecorationSeed(TEST_SEED, cx * 16, cz * 16);
                wgr.setFeatureSeed(decSeed, lakeSpec.featureIdx(), lakeSpec.stepIdx());
                if (wgr.nextFloat() >= (1.0f / lakeSpec.rarityChance())) continue;
                int ox = cx * 16 + wgr.nextInt(16);
                int oz = cz * 16 + wgr.nextInt(16);
                int surfY = heightGen.getFirstOccupiedHeight(ox, oz, Heightmap.Types.WORLD_SURFACE_WG, heightAccessor, rs);
                if (surfY <= settings.seaLevel() + 4) continue;
                Holder<Biome> bh = biomeResolver.getNoiseBiome(QuartPos.fromBlock(ox), QuartPos.fromBlock(surfY), QuartPos.fromBlock(oz));
                Integer bId = biomeToId.get(bh);
                if (bId == null || (det.biomeLakeMasks()[bId] & 1) == 0) continue;

                int minRim = Integer.MAX_VALUE;
                int[][] dirs = {{0, -5}, {4, -4}, {5, 0}, {4, 4}, {0, 5}, {-4, 4}, {-5, 0}, {-4, -4}};
                for (int[] d : dirs) {
                    int h = heightGen.getFirstOccupiedHeight(ox + d[0], oz + d[1], Heightmap.Types.WORLD_SURFACE_WG, heightAccessor, rs);
                    minRim = Math.min(minRim, h);
                }
                if (minRim <= surfY - 4) {
                    hillOx = ox;
                    hillOz = oz;
                    hillOy = surfY;
                    foundHillside = true;
                    break outer;
                }
            }
        }
        assertTrue(foundHillside, "Expected to locate a steep hillside lava lake candidate");

        List<BlockState> pal = compiled.materials().blockPalette();
        ByteBuffer spirv = GlslToSpirvCompiler.compileComputeShader(compiled.glslSource(), "hillside_lake.comp");
        try (VulkanComputePipeline pipe = new VulkanComputePipeline(
                vulkan, spirv,
                compiled.noiseTable().buildPermTableArray(),
                compiled.biomes().rTreeBufferData(),
                compiled.materials().clayBandBlockIds(),
                compiled.structureAtlasData(),
                compiled.maxStructurePieceInts(),
                2, 64, WorldShaderAssembler.MAX_BATCH_TILES,
                compiled.maxRunsPerColumn(), compiled.paramsBufferInts()
        )) {
            int intsPerCol = pipe.getIntsPerColumn();
            int[] snap = new int[64 * 64 * intsPerCol];
            int ox = hillOx - 32;
            int oz = hillOz - 32;
            pipe.dispatchAndRead(64, 1, (IntBuffer p, IntBuffer pieces) -> {
                int oct = Math.max(1, compiled.noiseTable().getOctaveCount());
                p.put(0, 64);
                p.put(1, 1);
                p.put(2, oct);
                p.put(3, 1 | 64);
                p.put(4, ox);
                p.put(5, oz);
                p.put(6, 1);
                p.put(7, 0);
                compiled.noiseTable().writeOctavePhases(p, WorldShaderAssembler.PARAMS_HEADER_INTS, ox, oz);
            }, out -> out.get(0, snap, 0, snap.length));

            int surfaceLavaNearCandidate = 0;
            for (int lz = 20; lz <= 44; lz++) {
                for (int lx = 20; lx <= 44; lx++) {
                    int base = (lz * 64 + lx) * intsPerCol;
                    int rc = snap[base];
                    for (int r = 0; r < rc; r++) {
                        int w0 = snap[base + 1 + r * 2];
                        int w1 = snap[base + 2 + r * 2];
                        int top = (w0 >>> 12) & 0xFFF;
                        BlockState st = pal.get(w1 & 0xFFFF);
                        if (st.is(Blocks.LAVA) && top > settings.seaLevel() - settings.noiseSettings().minY()) {
                            surfaceLavaNearCandidate++;
                        }
                    }
                }
            }
            System.out.println("Hillside lava candidate @ (" + hillOx + ", y=" + hillOy + ", " + hillOz
                    + "): surfaceLavaBlocks=" + surfaceLavaNearCandidate);
            assertEquals(0, surfaceLavaNearCandidate,
                    "Hillside lava lake candidate with breached rim must be rejected on GPU");
        } finally {
            MemoryUtil.memFree(spirv);
        }
    }

    @Test
    void testTreesVinesSwampWaterAndNoLeafPillars() {
        NoiseGeneratorSettings settings = lookup.lookupOrThrow(Registries.NOISE_SETTINGS)
                .getOrThrow(NoiseGeneratorSettings.OVERWORLD).value();
        RandomState rs = RandomState.createForTesting(lookup.lookupOrThrow(Registries.NOISE), TEST_SEED, settings);
        BiomeSource bs = MultiNoiseBiomeSource.createFromPreset(
                lookup.lookupOrThrow(Registries.MULTI_NOISE_BIOME_SOURCE_PARAMETER_LIST)
                        .getOrThrow(MultiNoiseBiomeSourceParameterLists.OVERWORLD));
        DhParallelismConfig cfg = new DhParallelismConfig();
        var compiled = WorldShaderAssembler.assemble(settings, rs, bs, true, false, cfg);
        List<BlockState> pal = compiled.materials().blockPalette();
        int seaLevelRel = settings.seaLevel() - settings.noiseSettings().minY();

        var biomeResolver = bs.createUncachedResolver(rs);
        int[] wfPos = null, jgPos = null, swPos = null;
        for (int z = -8000; z <= 8000 && (wfPos == null || jgPos == null || swPos == null); z += 64) {
            for (int x = -8000; x <= 8000; x += 64) {
                String bn = biomeResolver.getNoiseBiome(x >> 2, 24, z >> 2)
                        .unwrapKey().map(k -> k.identifier().getPath()).orElse("");
                if (wfPos == null && bn.equals("windswept_forest")) wfPos = new int[]{x, z};
                if (jgPos == null && bn.equals("jungle")) jgPos = new int[]{x, z};
                if (swPos == null && bn.equals("swamp")) swPos = new int[]{x, z};
            }
        }
        assertNotNull(wfPos);
        assertNotNull(jgPos);
        assertNotNull(swPos);

        ByteBuffer spirv = GlslToSpirvCompiler.compileComputeShader(compiled.glslSource(), "trees_parity.comp");
        try (VulkanComputePipeline pipe = new VulkanComputePipeline(
                vulkan, spirv,
                compiled.noiseTable().buildPermTableArray(),
                compiled.biomes().rTreeBufferData(),
                compiled.materials().clayBandBlockIds(),
                compiled.structureAtlasData(),
                compiled.maxStructurePieceInts(),
                2, 64, WorldShaderAssembler.MAX_BATCH_TILES,
                compiled.maxRunsPerColumn(), compiled.paramsBufferInts()
        )) {
            int intsPerCol = pipe.getIntsPerColumn();
            int[] snap = new int[64 * 64 * intsPerCol];

            // 1. Jungle: vines with directional face, real logs, zero giant leaf pillars (h >= 7 on ground)
            dispatchSingle(pipe, compiled, jgPos[0] - 32, jgPos[1] - 32, snap);
            int jgLogs = 0, jgVisibleVines = 0, jgGiantLeafPillars = 0;
            for (int i = 0; i < 4096; i++) {
                int base = i * intsPerCol;
                int rc = snap[base];
                for (int r = 0; r < rc; r++) {
                    int w0 = snap[base + 1 + r * 2];
                    int w1 = snap[base + 2 + r * 2];
                    int h = ((w0 >>> 12) & 0xFFF) - (w0 & 0xFFF);
                    BlockState st = pal.get(w1 & 0xFFFF);
                    if (st.is(Blocks.JUNGLE_LOG) || st.is(Blocks.OAK_LOG)) jgLogs += h;
                    if (st.is(Blocks.VINE) && (st.getValue(VineBlock.NORTH) || st.getValue(VineBlock.EAST)
                            || st.getValue(VineBlock.SOUTH) || st.getValue(VineBlock.WEST))) {
                        jgVisibleVines += h;
                    }
                    if (r + 1 < rc && st.getBlock().getDescriptionId().contains("leaves") && h >= 7) {
                        BlockState below = pal.get(snap[base + 2 + (r + 1) * 2] & 0xFFFF);
                        if (below.is(Blocks.GRASS_BLOCK) || below.is(Blocks.DIRT) || below.is(Blocks.PODZOL)) {
                            jgGiantLeafPillars++;
                        }
                    }
                }
            }
            System.out.println("Jungle parity: logs=" + jgLogs + " visibleVines=" + jgVisibleVines
                    + " giantLeafPillars(h>=7)=" + jgGiantLeafPillars);
            assertTrue(jgLogs > 200, "Jungle should have substantial wood trunks");
            assertTrue(jgVisibleVines > 100, "Jungle trees should have hanging directional vines (got " + jgVisibleVines + ")");
            assertEquals(0, jgGiantLeafPillars, "Jungle must have zero giant vertical leaf pillars");

            // 2. Swamp (2x2 tiles around swPos to ensure shallow water pools): vines, lily pads, submerged trunks, modest blue orchids
            int swVines = 0, swLilyPads = 0, swOrchids = 0, swSubmergedTrunks = 0;
            for (int tz = 0; tz < 2; tz++) {
                for (int tx = 0; tx < 2; tx++) {
                    dispatchSingle(pipe, compiled, swPos[0] - 64 + tx * 64, swPos[1] - 64 + tz * 64, snap);
                    for (int i = 0; i < 4096; i++) {
                        int base = i * intsPerCol;
                        int rc = snap[base];
                        for (int r = 0; r < rc; r++) {
                            int w0 = snap[base + 1 + r * 2];
                            int w1 = snap[base + 2 + r * 2];
                            int bot = w0 & 0xFFF;
                            int top = (w0 >>> 12) & 0xFFF;
                            int h = top - bot;
                            BlockState st = pal.get(w1 & 0xFFFF);
                            if (st.is(Blocks.VINE) && (st.getValue(VineBlock.NORTH) || st.getValue(VineBlock.EAST)
                                    || st.getValue(VineBlock.SOUTH) || st.getValue(VineBlock.WEST))) {
                                swVines += h;
                            }
                            if (st.is(Blocks.LILY_PAD)) swLilyPads += h;
                            if (st.is(Blocks.BLUE_ORCHID)) swOrchids += h;
                            if (st.is(Blocks.OAK_LOG) && bot < seaLevelRel && top >= seaLevelRel) {
                                swSubmergedTrunks++;
                            }
                        }
                    }
                }
            }
            System.out.println("Swamp parity (2x2 tiles): visibleVines=" + swVines + " lilyPads=" + swLilyPads
                    + " orchids=" + swOrchids + " submergedTrunks=" + swSubmergedTrunks);
            assertTrue(swVines > 100, "Swamp oaks should have hanging vines (got " + swVines + ")");
            assertTrue(swLilyPads > 10, "Swamp water should scatter floating lily pads (got " + swLilyPads + ")");
            assertTrue(swSubmergedTrunks > 0, "Swamp oaks should grow in shallow swamp water (got " + swSubmergedTrunks + ")");
            assertTrue(swOrchids < 120, "Swamp blue_orchid density should stay restrained (got " + swOrchids + ")");
        } finally {
            MemoryUtil.memFree(spirv);
        }
    }

    @Test
    void testVirtualLodCacheClearCompletesInFlightFuturesImmediately() throws Exception {
        VirtualLodCache cache = VirtualLodCache.withMemoryMb(64);
        String dim = "minecraft:overworld";
        long pos = 123456L;
        CompletableFuture<VirtualLodCache.CachedSection> stalledGpuFuture = new CompletableFuture<>();

        // Thread 1 registers an in-flight load that never completes (simulates GPU batch dropped on disconnect)
        CompletableFuture<VirtualLodCache.CachedSection> f1 = cache.getOrCompute(dim, pos, () -> stalledGpuFuture);
        // Thread 2 joins the same single-flight future
        CompletableFuture<VirtualLodCache.CachedSection> f2 = cache.getOrCompute(dim, pos, () -> {
            fail("Second caller should coalesce onto in-flight future, not re-invoke loader");
            return CompletableFuture.completedFuture(null);
        });
        assertSame(f1, f2);

        AtomicReference<VirtualLodCache.CachedSection> consumerResult = new AtomicReference<>();
        CountDownLatch consumerDone = new CountDownLatch(1);
        Thread consumer = new Thread(() -> {
            try {
                consumerResult.set(f2.get(30, TimeUnit.SECONDS));
            } catch (Exception e) {
                fail("Unexpected exception while waiting on cache future: " + e);
            } finally {
                consumerDone.countDown();
            }
        }, "test-consumer");
        consumer.start();
        Thread.sleep(40); // Ensure consumer is blocked on f2.get(30s)

        // Simulate Save & Quit -> clearAll() must immediately unblock consumer with null (not 30s timeout!)
        long clearStart = System.nanoTime();
        cache.clearAll();
        assertTrue(consumerDone.await(500, TimeUnit.MILLISECONDS),
                "VirtualLodCache.clearAll() must unblock waiting threads immediately during Save & Quit");
        long wakeMs = (System.nanoTime() - clearStart) / 1_000_000L;
        assertNull(consumerResult.get(), "Aborted in-flight future should resolve to null");
        assertTrue(wakeMs < 250, "Expected <250 ms unblock on clearAll(), got " + wakeMs + " ms");

        // Also verify clearDimension() unblocks in-flight futures immediately
        CompletableFuture<VirtualLodCache.CachedSection> f3 = cache.getOrCompute(dim, pos + 1, CompletableFuture::new);
        assertFalse(f3.isDone());
        cache.clearDimension(dim);
        assertTrue(f3.isDone(), "clearDimension() must complete pending in-flight futures immediately");
        assertNull(f3.getNow(null));

        consumer.join(2000);
    }

    private static void dispatchSingle(
            VulkanComputePipeline pipe,
            WorldShaderAssembler.CompiledDimensionShader compiled,
            int ox,
            int oz,
            int[] outSnap
    ) {
        pipe.dispatchAndRead(64, 1, (IntBuffer p, IntBuffer pieces) -> {
            int oct = Math.max(1, compiled.noiseTable().getOctaveCount());
            p.put(0, 64);
            p.put(1, 1);
            p.put(2, oct);
            p.put(3, 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128);
            p.put(4, ox);
            p.put(5, oz);
            p.put(6, 1);
            p.put(7, 0);
            compiled.noiseTable().writeOctavePhases(p, WorldShaderAssembler.PARAMS_HEADER_INTS, ox, oz);
        }, out -> out.get(0, outSnap, 0, outSnap.length));
    }
}
