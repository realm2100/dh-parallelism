package com.dhparallelism;

import com.dhparallelism.compiler.WorldShaderAssembler;
import com.dhparallelism.config.DhParallelismConfig;
import com.dhparallelism.generator.SqliteOverlayIndex;
import com.dhparallelism.generator.VirtualLodCache;
import com.dhparallelism.generator.VirtualLodService;
import com.dhparallelism.vulkan.GlslToSpirvCompiler;
import com.dhparallelism.vulkan.VulkanComputeContext;
import com.dhparallelism.vulkan.VulkanComputePipeline;
import com.seibel.distanthorizons.api.enums.config.EDhApiWorldCompressionMode;
import com.seibel.distanthorizons.api.enums.worldGeneration.EDhApiWorldGenerationStep;
import com.seibel.distanthorizons.core.dataObjects.fullData.sources.FullDataSourceV2;
import com.seibel.distanthorizons.core.enums.EDhDirection;
import com.seibel.distanthorizons.core.pos.DhSectionPos;
import com.seibel.distanthorizons.core.util.FullDataPointUtil;
import com.seibel.distanthorizons.core.wrapperInterfaces.block.IBlockStateWrapper;
import com.seibel.distanthorizons.core.wrapperInterfaces.world.IBiomeWrapper;
import it.unimi.dsi.fastutil.longs.LongArrayList;
import net.minecraft.SharedConstants;
import net.minecraft.core.HolderLookup;
import net.minecraft.core.registries.Registries;
import net.minecraft.data.registries.VanillaRegistries;
import net.minecraft.server.Bootstrap;
import net.minecraft.world.level.biome.BiomeSource;
import net.minecraft.world.level.biome.MultiNoiseBiomeSource;
import net.minecraft.world.level.biome.MultiNoiseBiomeSourceParameterLists;
import net.minecraft.world.level.levelgen.NoiseGeneratorSettings;
import net.minecraft.world.level.levelgen.RandomState;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.lwjgl.system.MemoryUtil;

import java.lang.reflect.Proxy;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Unit and hardware Vulkan integration tests for Stateless / Zero-SQLite Virtual LOD Streaming:
 * <ul>
 *   <li>Concurrent single-flight deduplication (16 threads -> 1 dispatch)</li>
 *   <li>Memory-capped LRU eviction with active-neighborhood pinning</li>
 *   <li>Partial {@code LIGHT} SQLite overlay compositing (full &amp; adjacent strips)</li>
 *   <li>Materialized {@link FullDataSourceV2} unpack immutability</li>
 *   <li>Real Vulkan Overworld GPU -> {@link VirtualLodCache.CachedSection} LZ4 round-trip</li>
 *   <li>Ancestor invalidation, epoch guards, and {@link SqliteOverlayIndex} transitions</li>
 * </ul>
 */
public class VirtualLodCacheTest {
    private static final String DIM_OVERWORLD = "minecraft:overworld";
    private static final long TEST_SEED = 9876543210123L;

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
    void testConcurrentSingleFlightDeduplication() throws Exception {
        VirtualLodCache cache = VirtualLodCache.withMemoryMb(64);
        long targetPos = DhSectionPos.encode((byte) 6, 12, -34);

        AtomicInteger dispatchCount = new AtomicInteger(0);
        CountDownLatch startGate = new CountDownLatch(1);
        CountDownLatch loaderEntered = new CountDownLatch(1);
        CountDownLatch releaseLoader = new CountDownLatch(1);
        VirtualLodCache.CachedSection expected = buildSyntheticSection(targetPos, 4, 1);

        int threads = 16;
        ExecutorService pool = Executors.newFixedThreadPool(threads);
        try {
            List<CompletableFuture<VirtualLodCache.CachedSection>> results = new ArrayList<>(threads);
            CountDownLatch allSubmitted = new CountDownLatch(threads);

            for (int i = 0; i < threads; i++) {
                CompletableFuture<VirtualLodCache.CachedSection> callerFut = new CompletableFuture<>();
                results.add(callerFut);
                pool.execute(() -> {
                    try {
                        allSubmitted.countDown();
                        assertTrue(startGate.await(5, TimeUnit.SECONDS));
                        CompletableFuture<VirtualLodCache.CachedSection> fut = cache.getOrCompute(
                                DIM_OVERWORLD,
                                targetPos,
                                () -> CompletableFuture.supplyAsync(() -> {
                                    dispatchCount.incrementAndGet();
                                    loaderEntered.countDown();
                                    try {
                                        assertTrue(releaseLoader.await(5, TimeUnit.SECONDS));
                                    } catch (InterruptedException e) {
                                        Thread.currentThread().interrupt();
                                    }
                                    return expected;
                                })
                        );
                        callerFut.complete(fut.get(5, TimeUnit.SECONDS));
                    } catch (Throwable t) {
                        callerFut.completeExceptionally(t);
                    }
                });
            }

            assertTrue(allSubmitted.await(5, TimeUnit.SECONDS));
            startGate.countDown();
            assertTrue(loaderEntered.await(5, TimeUnit.SECONDS));
            // Give all 15 peer threads time to race into getOrCompute while loader is active
            Thread.sleep(50);
            releaseLoader.countDown();

            for (CompletableFuture<VirtualLodCache.CachedSection> f : results) {
                assertSame(expected, f.get(5, TimeUnit.SECONDS), "All 16 callers must receive the same CachedSection");
            }
            assertEquals(1, dispatchCount.get(), "16 concurrent requests for the same pos must trigger exactly 1 GPU dispatch");
            assertEquals(1, cache.getEntryCount());

            // Subsequent lookup must hit cache with 0 extra dispatches
            VirtualLodCache.CachedSection hit = cache.getOrCompute(
                    DIM_OVERWORLD, targetPos,
                    () -> {
                        dispatchCount.incrementAndGet();
                        return CompletableFuture.completedFuture(expected);
                    }
            ).get(5, TimeUnit.SECONDS);
            assertSame(expected, hit);
            assertEquals(1, dispatchCount.get());
            assertTrue(cache.getHits() >= 1);
        } finally {
            pool.shutdownNow();
            pool.awaitTermination(5, TimeUnit.SECONDS);
        }
    }

    @Test
    void testLruEvictionRespectsCapAndProtectsPinnedNeighbors() {
        // Build incompressible/varied synthetic sections so each occupies ~15-30 KB
        long centerPos = DhSectionPos.encode((byte) 6, 0, 0);
        VirtualLodCache.CachedSection sample = buildNoisySyntheticSection(centerPos, 100);
        int sectionBytes = sample.getEstimatedBytes();
        assertTrue(sectionBytes > 4096, "Synthetic section should be sizable for eviction test, got " + sectionBytes);

        // Set cap to hold roughly 7 sections (center + 4 neighbors = 5 pinned, plus 2 unpinned)
        long capBytes = (long) sectionBytes * 7L;
        VirtualLodCache cache = new VirtualLodCache(capBytes);

        // Pin center + its 4 cardinal neighbors (NORTH, SOUTH, EAST, WEST)
        cache.pinNeighborhood(DIM_OVERWORLD, centerPos);
        long northPos = DhSectionPos.getAdjacentPos(centerPos, EDhDirection.NORTH);
        long southPos = DhSectionPos.getAdjacentPos(centerPos, EDhDirection.SOUTH);
        long eastPos = DhSectionPos.getAdjacentPos(centerPos, EDhDirection.EAST);
        long westPos = DhSectionPos.getAdjacentPos(centerPos, EDhDirection.WEST);

        cache.put(DIM_OVERWORLD, centerPos, sample);
        cache.put(DIM_OVERWORLD, northPos, buildNoisySyntheticSection(northPos, 101));
        cache.put(DIM_OVERWORLD, southPos, buildNoisySyntheticSection(southPos, 102));
        cache.put(DIM_OVERWORLD, eastPos, buildNoisySyntheticSection(eastPos, 103));
        cache.put(DIM_OVERWORLD, westPos, buildNoisySyntheticSection(westPos, 104));

        // Insert 20 additional unpinned sections far away to force heavy LRU eviction pressure
        List<Long> unpinned = new ArrayList<>();
        for (int i = 10; i < 30; i++) {
            long p = DhSectionPos.encode((byte) 6, i, i);
            unpinned.add(p);
            cache.put(DIM_OVERWORLD, p, buildNoisySyntheticSection(p, 200 + i));
        }

        // Total bytes must stay at or below cap, and evictions must have occurred
        assertTrue(cache.getTotalBytes() <= capBytes,
                "Cache bytes " + cache.getTotalBytes() + " exceeded cap " + capBytes);
        assertTrue(cache.getEvictions() >= 15, "Expected LRU evictions, got " + cache.getEvictions());

        // ALL 5 pinned neighborhood entries (center + 4 cardinal neighbors) MUST still be present!
        assertNotNull(cache.getIfPresent(DIM_OVERWORLD, centerPos), "Pinned center must not be evicted");
        assertNotNull(cache.getIfPresent(DIM_OVERWORLD, northPos), "Pinned NORTH neighbor must not be evicted");
        assertNotNull(cache.getIfPresent(DIM_OVERWORLD, southPos), "Pinned SOUTH neighbor must not be evicted");
        assertNotNull(cache.getIfPresent(DIM_OVERWORLD, eastPos), "Pinned EAST neighbor must not be evicted");
        assertNotNull(cache.getIfPresent(DIM_OVERWORLD, westPos), "Pinned WEST neighbor must not be evicted");

        // Oldest unpinned entries must have been evicted, newest unpinned must remain
        assertNull(cache.getIfPresent(DIM_OVERWORLD, unpinned.get(0)), "Oldest unpinned section should be evicted");
        assertNotNull(cache.getIfPresent(DIM_OVERWORLD, unpinned.get(unpinned.size() - 1)), "Most recent unpinned should survive");

        // After unpinning the neighborhood and inserting more entries, the previously pinned entries can evict cleanly
        cache.unpinNeighborhood(DIM_OVERWORLD, centerPos);
        for (int i = 40; i < 55; i++) {
            long p = DhSectionPos.encode((byte) 6, i, i);
            cache.put(DIM_OVERWORLD, p, buildNoisySyntheticSection(p, 300 + i));
        }
        assertTrue(cache.getTotalBytes() <= capBytes);
        assertNull(cache.getIfPresent(DIM_OVERWORLD, centerPos), "Unpinned old center should now be evictable");
    }

    @Test
    void testPartialLightOverlayCompositingFullAndAdjacent() {
        long pos = DhSectionPos.encode((byte) 6, 3, -5);
        IBlockStateWrapper[] blocks = new IBlockStateWrapper[]{
                stubBlock("minecraft:air"),
                stubBlock("minecraft:stone"),
                stubBlock("minecraft:grass_block"),
                stubBlock("minecraft:water"),
                stubBlock("minecraft:diamond_block"),
                stubBlock("minecraft:oak_planks")
        };
        IBiomeWrapper[] biomes = new IBiomeWrapper[]{
                stubBiome("minecraft:plains"),
                stubBiome("minecraft:desert"),
                stubBiome("minecraft:taiga")
        };

        // 1. Materialize virtual GPU section (FEATURES everywhere: stone + grass + air)
        VirtualLodCache.CachedSection cached = buildSyntheticSection(pos, 3, 2);
        try (FullDataSourceV2 virtualDs = FullDataSourceV2.createEmpty(pos);
             FullDataSourceV2 sqliteDs = FullDataSourceV2.createEmpty(pos)) {
            VirtualLodService.unpackCachedSectionDirect(cached, virtualDs, blocks, biomes, null);

            // Populate SQLite overlay with:
            //  - Columns (relX in 0..15, relZ in 0..15): real LIGHT player tower (diamond_block + oak_planks in taiga)
            //  - Columns (relX in 16..31, relZ in 0..15): stale FEATURES data (should NOT overwrite fresh virtual!)
            //  - Remaining columns: EMPTY (should inherit virtual GPU data!)
            int diamondTaigaId = sqliteDs.mapping.addIfNotPresentAndGetId(biomes[2], blocks[4]);
            int planksTaigaId = sqliteDs.mapping.addIfNotPresentAndGetId(biomes[2], blocks[5]);
            int staleWaterDesertId = sqliteDs.mapping.addIfNotPresentAndGetId(biomes[1], blocks[3]);

            long towerTopRun = encodePoint(diamondTaigaId, 40, 200, 15, 12);
            long towerBaseRun = encodePoint(planksTaigaId, 200, 0, 0, 8);
            long staleRun = encodePoint(staleWaterDesertId, 128, 0, 14, 0);

            for (int relX = 0; relX < 16; relX++) {
                for (int relZ = 0; relZ < 16; relZ++) {
                    int colIdx = relX * FullDataSourceV2.WIDTH + relZ;
                    LongArrayList col = new LongArrayList(2);
                    col.add(towerTopRun);
                    col.add(towerBaseRun);
                    sqliteDs.dataPoints[colIdx] = col;
                    sqliteDs.columnGenerationSteps.set(colIdx, EDhApiWorldGenerationStep.LIGHT.value);
                    sqliteDs.columnWorldCompressionMode.set(colIdx, EDhApiWorldCompressionMode.MERGE_SAME_BLOCKS.value);
                }
            }
            for (int relX = 16; relX < 32; relX++) {
                for (int relZ = 0; relZ < 16; relZ++) {
                    int colIdx = relX * FullDataSourceV2.WIDTH + relZ;
                    LongArrayList col = new LongArrayList(1);
                    col.add(staleRun);
                    sqliteDs.dataPoints[colIdx] = col;
                    sqliteDs.columnGenerationSteps.set(colIdx, EDhApiWorldGenerationStep.FEATURES.value);
                    sqliteDs.columnWorldCompressionMode.set(colIdx, EDhApiWorldCompressionMode.MERGE_SAME_BLOCKS.value);
                }
            }
            sqliteDs.isEmpty = false;

            int overwritten = VirtualLodService.compositeLightOverlay(virtualDs, sqliteDs, null);
            assertEquals(16 * 16, overwritten, "Only the 256 LIGHT columns should overwrite virtual data");

            // Verify LIGHT columns match bit-for-bit (heights, bottomY, skyLight, blockLight, block, biome, step)
            for (int relX = 0; relX < 16; relX++) {
                for (int relZ = 0; relZ < 16; relZ++) {
                    int colIdx = relX * FullDataSourceV2.WIDTH + relZ;
                    assertEquals(EDhApiWorldGenerationStep.LIGHT.value, virtualDs.columnGenerationSteps.getByte(colIdx));
                    LongArrayList col = virtualDs.dataPoints[colIdx];
                    assertEquals(2, col.size());

                    long p0 = col.getLong(0);
                    int id0 = FullDataPointUtil.getId(p0);
                    assertEquals("minecraft:diamond_block", virtualDs.mapping.getBlockStateWrapper(id0).getSerialString());
                    assertEquals("minecraft:taiga", virtualDs.mapping.getBiomeWrapper(id0).getSerialString());
                    assertEquals(40, FullDataPointUtil.getHeight(p0));
                    assertEquals(200, FullDataPointUtil.getBottomY(p0));
                    assertEquals(15, FullDataPointUtil.getSkyLight(p0));
                    assertEquals(12, FullDataPointUtil.getBlockLight(p0));

                    long p1 = col.getLong(1);
                    int id1 = FullDataPointUtil.getId(p1);
                    assertEquals("minecraft:oak_planks", virtualDs.mapping.getBlockStateWrapper(id1).getSerialString());
                    assertEquals("minecraft:taiga", virtualDs.mapping.getBiomeWrapper(id1).getSerialString());
                    assertEquals(200, FullDataPointUtil.getHeight(p1));
                    assertEquals(0, FullDataPointUtil.getBottomY(p1));
                    assertEquals(0, FullDataPointUtil.getSkyLight(p1));
                    assertEquals(8, FullDataPointUtil.getBlockLight(p1));
                }
            }

            // Verify stale SQLite FEATURES columns did NOT overwrite virtual GPU columns
            for (int relX = 16; relX < 32; relX++) {
                for (int relZ = 0; relZ < 16; relZ++) {
                    int colIdx = relX * FullDataSourceV2.WIDTH + relZ;
                    assertEquals(EDhApiWorldGenerationStep.FEATURES.value, virtualDs.columnGenerationSteps.getByte(colIdx));
                    LongArrayList col = virtualDs.dataPoints[colIdx];
                    assertEquals(3, col.size(), "Virtual 3-run column must remain intact over stale SQLite FEATURES");
                    int idTop = FullDataPointUtil.getId(col.getLong(0));
                    assertNotEquals("minecraft:water", virtualDs.mapping.getBlockStateWrapper(idTop).getSerialString());
                }
            }

            // Verify untouched EMPTY SQLite columns inherited virtual GPU columns
            int farColIdx = 48 * FullDataSourceV2.WIDTH + 48;
            assertEquals(EDhApiWorldGenerationStep.FEATURES.value, virtualDs.columnGenerationSteps.getByte(farColIdx));
            assertEquals(3, virtualDs.dataPoints[farColIdx].size());

            // Verify adjacent edge-strip compositing (NORTH edge: relZ == 0, relX in 0..63 -> 16 LIGHT cols!)
            try (FullDataSourceV2 virtualNorth = FullDataSourceV2.createEmpty(pos)) {
                VirtualLodService.unpackCachedSectionDirect(cached, virtualNorth, blocks, biomes, EDhDirection.NORTH);
                int edgeOverwritten = VirtualLodService.compositeLightOverlay(virtualNorth, sqliteDs, EDhDirection.NORTH);
                assertEquals(16, edgeOverwritten, "NORTH strip (relZ=0) should composite only the 16 LIGHT columns at relX=0..15");
                assertEquals(EDhApiWorldGenerationStep.LIGHT.value, virtualNorth.columnGenerationSteps.getByte(0));
                assertEquals(EDhApiWorldGenerationStep.FEATURES.value, virtualNorth.columnGenerationSteps.getByte(20 * 64));
                // Non-edge column (relZ == 5) must remain EMPTY in NORTH adjacent strip
                assertEquals(EDhApiWorldGenerationStep.EMPTY.value, virtualNorth.columnGenerationSteps.getByte(5));
            }
        }
    }

    @Test
    void testUnpackImmutabilityAfterMutationAndClose() {
        long pos = DhSectionPos.encode((byte) 7, -4, 9);
        IBlockStateWrapper[] blocks = new IBlockStateWrapper[]{
                stubBlock("minecraft:air"),
                stubBlock("minecraft:stone"),
                stubBlock("minecraft:grass_block"),
                stubBlock("minecraft:sand")
        };
        IBiomeWrapper[] biomes = new IBiomeWrapper[]{
                stubBiome("minecraft:plains"),
                stubBiome("minecraft:desert")
        };

        VirtualLodCache.CachedSection cached = buildSyntheticSection(pos, 3, 5);
        long[][] baselineSnapshot = new long[VirtualLodCache.SECTION_COLUMNS][];

        // Materialize #1, snapshot its values, then aggressively corrupt and close it
        FullDataSourceV2 ds1 = FullDataSourceV2.createEmpty(pos);
        VirtualLodService.unpackCachedSectionDirect(cached, ds1, blocks, biomes, null);
        for (int i = 0; i < VirtualLodCache.SECTION_COLUMNS; i++) {
            baselineSnapshot[i] = ds1.dataPoints[i].toLongArray();
            // Mutate in-place
            ds1.dataPoints[i].clear();
            ds1.dataPoints[i].add(0xDEAD_BEEF_CAFE_BABEL);
            ds1.columnGenerationSteps.set(i, EDhApiWorldGenerationStep.EMPTY.value);
        }
        ds1.isEmpty = true;
        ds1.close();

        // Materialize #2 from the same CachedSection: must be 100% uncorrupted and bit-for-bit identical!
        try (FullDataSourceV2 ds2 = FullDataSourceV2.createEmpty(pos)) {
            VirtualLodService.unpackCachedSectionDirect(cached, ds2, blocks, biomes, null);
            assertFalse(ds2.isEmpty);
            for (int i = 0; i < VirtualLodCache.SECTION_COLUMNS; i++) {
                assertEquals(EDhApiWorldGenerationStep.FEATURES.value, ds2.columnGenerationSteps.getByte(i));
                assertArrayEquals(baselineSnapshot[i], ds2.dataPoints[i].toLongArray(),
                        "Column " + i + " must be identical after mutating and closing prior materialized instance");
            }
        }
    }

    @Test
    void testRealVulkanOverworldCachedSectionRoundTrip() {
        var noiseSettingsLookup = lookup.lookupOrThrow(Registries.NOISE_SETTINGS);
        var noiseLookup = lookup.lookupOrThrow(Registries.NOISE);
        var biomePresetLookup = lookup.lookupOrThrow(Registries.MULTI_NOISE_BIOME_SOURCE_PARAMETER_LIST);

        NoiseGeneratorSettings settings = noiseSettingsLookup.getOrThrow(NoiseGeneratorSettings.OVERWORLD).value();
        RandomState randomState = RandomState.createForTesting(noiseLookup, TEST_SEED, settings);
        BiomeSource biomeSource = MultiNoiseBiomeSource.createFromPreset(
                biomePresetLookup.getOrThrow(MultiNoiseBiomeSourceParameterLists.OVERWORLD));

        DhParallelismConfig cfg = new DhParallelismConfig();

        WorldShaderAssembler.CompiledDimensionShader compiled = WorldShaderAssembler.assemble(
                settings, randomState, biomeSource, true, false, cfg);
        ByteBuffer spirv = GlslToSpirvCompiler.compileComputeShader(compiled.glslSource(), "test_virtual_overworld.comp");

        try (VulkanComputePipeline pipeline = new VulkanComputePipeline(
                vulkan, spirv,
                compiled.noiseTable().buildPermTableArray(),
                compiled.biomes().rTreeBufferData(),
                compiled.materials().clayBandBlockIds(),
                compiled.structureAtlasData(),
                compiled.maxStructurePieceInts(),
                1, 64, 1, compiled.maxRunsPerColumn(), compiled.paramsBufferInts()
        )) {
            int intsPerCol = pipeline.getIntsPerColumn();
            int[] rawGpu = new int[VirtualLodCache.SECTION_COLUMNS * intsPerCol];
            long pos = DhSectionPos.encode((byte) 6, 0, 0);
            int octCount = Math.max(1, compiled.noiseTable().getOctaveCount());

            final VirtualLodCache.CachedSection[] packedHolder = new VirtualLodCache.CachedSection[1];
            pipeline.dispatchAndRead(
                    64, 1,
                    p -> {
                        p.put(0, 64);
                        p.put(1, 1);
                        p.put(2, octCount);
                        p.put(3, 1 | 2 | 4 | 8 | 16);
                        p.put(4, 0);
                        p.put(5, 0);
                        p.put(6, 1);
                        p.put(7, 0);
                        compiled.noiseTable().writeOctavePhases(p, WorldShaderAssembler.PARAMS_HEADER_INTS, 0, 0);
                    },
                    out -> {
                        out.get(0, rawGpu, 0, rawGpu.length);
                        packedHolder[0] = VirtualLodCache.CachedSection.packFromVulkanOutput(
                                pos, out, 0, intsPerCol, compiled.maxRunsPerColumn());
                    }
            );

            VirtualLodCache.CachedSection cached = packedHolder[0];
            assertNotNull(cached);
            assertTrue(cached.isCompressed(), "Real Overworld GPU section should LZ4-compress cleanly");
            assertTrue(cached.getPayloadBytes() < cached.getUncompressedBytes(),
                    "Compressed payload should be smaller than uncompressed SoA bytes");

            System.out.printf(Locale.ROOT,
                    "VirtualLodCache real Overworld 64x64 section: totalRuns=%d, rawSoA=%.1f KB, LZ4=%.1f KB (%.1fx ratio)%n",
                    cached.getTotalRuns(),
                    cached.getUncompressedBytes() / 1024.0,
                    cached.getPayloadBytes() / 1024.0,
                    (double) cached.getUncompressedBytes() / Math.max(1, cached.getPayloadBytes()));

            // Decompress and verify EVERY run across all 4,096 columns matches the raw Vulkan IntBuffer bit-for-bit!
            byte[] decomp = cached.decompressToScratch();
            int w0Base = VirtualLodCache.SECTION_COLUMNS;
            int w1Base = VirtualLodCache.SECTION_COLUMNS + cached.getTotalRuns() * 4;
            int runIdx = 0;
            for (int c = 0; c < VirtualLodCache.SECTION_COLUMNS; c++) {
                int expectedRc = Math.min(rawGpu[c * intsPerCol], compiled.maxRunsPerColumn());
                int actualRc = decomp[c] & 0xFF;
                assertEquals(expectedRc, actualRc, "Run count mismatch at column " + c);
                for (int r = 0; r < actualRc; r++) {
                    int expW0 = rawGpu[c * intsPerCol + 1 + r * 2];
                    int expW1 = rawGpu[c * intsPerCol + 2 + r * 2];
                    int actW0 = VirtualLodCache.CachedSection.readIntLE(decomp, w0Base + (runIdx + r) * 4);
                    int actW1 = VirtualLodCache.CachedSection.readIntLE(decomp, w1Base + (runIdx + r) * 4);
                    assertEquals(expW0, actW0, "w0 mismatch at col=" + c + " run=" + r);
                    assertEquals(expW1, actW1, "w1 mismatch at col=" + c + " run=" + r);
                }
                runIdx += actualRc;
            }
            assertEquals(cached.getTotalRuns(), runIdx);

            // Also verify the fast compressed 4-edge ring matches the full decompressed SoA bit-for-bit
            // across all 4 cardinal directions (NORTH, SOUTH, EAST, WEST)!
            byte[] edgeDecomp = cached.decompressEdgesToScratch();
            int edgeW0Base = VirtualLodCache.EDGE_RING_COLUMNS;
            int edgeW1Base = VirtualLodCache.EDGE_RING_COLUMNS + cached.getTotalEdgeRuns() * 4;
            for (EDhDirection dir : EDhDirection.CARDINAL_COMPASS) {
                assertTrue(cached.hasFastEdge(dir));
                long enc = com.seibel.distanthorizons.core.sql.dto.util.FullDataMinMaxPosUtil.getEncodedMinMaxPos(dir);
                int minX = com.seibel.distanthorizons.core.sql.dto.util.FullDataMinMaxPosUtil.getAdjMinX(enc);
                int minZ = com.seibel.distanthorizons.core.sql.dto.util.FullDataMinMaxPosUtil.getAdjMinZ(enc);
                int maxZ = com.seibel.distanthorizons.core.sql.dto.util.FullDataMinMaxPosUtil.getAdjMaxZ(enc);
                boolean horiz = (maxZ - minZ == 1);
                int dirIdx = VirtualLodCache.CachedSection.cardinalEdgeIndex(dir);
                int edgeRunCursor = cached.getEdgeRunStart(dirIdx);
                for (int i = 0; i < VirtualLodCache.SECTION_WIDTH; i++) {
                    int relX = horiz ? (minX + i) : minX;
                    int relZ = horiz ? minZ : (minZ + i);
                    int c = relZ * VirtualLodCache.SECTION_WIDTH + relX;
                    int expRc = Math.min(rawGpu[c * intsPerCol], compiled.maxRunsPerColumn());
                    int actRc = edgeDecomp[dirIdx * VirtualLodCache.EDGE_STRIP_COLUMNS + i] & 0xFF;
                    assertEquals(expRc, actRc, "Edge run count mismatch for " + dir + " i=" + i);
                    for (int r = 0; r < actRc; r++) {
                        int expW0 = rawGpu[c * intsPerCol + 1 + r * 2];
                        int expW1 = rawGpu[c * intsPerCol + 2 + r * 2];
                        int actW0 = VirtualLodCache.CachedSection.readIntLE(edgeDecomp, edgeW0Base + (edgeRunCursor + r) * 4);
                        int actW1 = VirtualLodCache.CachedSection.readIntLE(edgeDecomp, edgeW1Base + (edgeRunCursor + r) * 4);
                        assertEquals(expW0, actW0, "Edge w0 mismatch for " + dir + " i=" + i + " r=" + r);
                        assertEquals(expW1, actW1, "Edge w1 mismatch for " + dir + " i=" + i + " r=" + r);
                    }
                    edgeRunCursor += actRc;
                }
            }
        } finally {
            MemoryUtil.memFree(spirv);
        }
    }

    @Test
    void testAncestorInvalidationEpochGuardAndOverlayIndex() throws Exception {
        VirtualLodCache cache = VirtualLodCache.withMemoryMb(64);
        long childPos = DhSectionPos.encode((byte) 6, 4, 8);
        long parentPos = DhSectionPos.getParentPos(childPos);
        long grandParentPos = DhSectionPos.getParentPos(parentPos);
        long unrelatedPos = DhSectionPos.encode((byte) 6, 99, 99);

        cache.put(DIM_OVERWORLD, childPos, buildSyntheticSection(childPos, 2, 1));
        cache.put(DIM_OVERWORLD, parentPos, buildSyntheticSection(parentPos, 2, 2));
        cache.put(DIM_OVERWORLD, grandParentPos, buildSyntheticSection(grandParentPos, 2, 3));
        cache.put(DIM_OVERWORLD, unrelatedPos, buildSyntheticSection(unrelatedPos, 2, 4));

        cache.invalidatePosAndAncestors(DIM_OVERWORLD, childPos);
        assertNull(cache.getIfPresent(DIM_OVERWORLD, childPos));
        assertNull(cache.getIfPresent(DIM_OVERWORLD, parentPos));
        assertNull(cache.getIfPresent(DIM_OVERWORLD, grandParentPos));
        assertNotNull(cache.getIfPresent(DIM_OVERWORLD, unrelatedPos), "Unrelated section must survive invalidation");

        // Epoch guard + fast shutdown abort: clearDimension immediately unblocks in-flight futures with null
        // and prevents late stale results from entering the cache.
        long stalePos = DhSectionPos.encode((byte) 6, 7, 7);
        CompletableFuture<VirtualLodCache.CachedSection> deferred = new CompletableFuture<>();
        CompletableFuture<VirtualLodCache.CachedSection> inFlight = cache.getOrCompute(
                DIM_OVERWORLD, stalePos, () -> deferred);
        cache.clearDimension(DIM_OVERWORLD);
        assertNull(inFlight.get(1, TimeUnit.SECONDS),
                "clearDimension must immediately abort pending in-flight futures with null to prevent shutdown hangs");
        deferred.complete(buildSyntheticSection(stalePos, 2, 9));
        assertNull(cache.getIfPresent(DIM_OVERWORLD, stalePos),
                "Stale pre-clear GPU result must not be stored into cache after clearDimension");

        // SqliteOverlayIndex state transitions
        SqliteOverlayIndex idx = new SqliteOverlayIndex();
        assertEquals(SqliteOverlayIndex.STATE_ABSENT, idx.getState(childPos));
        idx.markModified(childPos, SqliteOverlayIndex.STATE_PRESENT_UNKNOWN);
        assertEquals(SqliteOverlayIndex.STATE_PRESENT_UNKNOWN, idx.getState(childPos));
        assertEquals(1, idx.getActiveOverlayKeyCount());
        idx.setState(childPos, SqliteOverlayIndex.STATE_NO_LIGHT);
        assertEquals(0, idx.getActiveOverlayKeyCount(), "Legacy NO_LIGHT rows must not inflate active overlay count");
        idx.setState(childPos, SqliteOverlayIndex.STATE_PARTIAL_LIGHT);
        assertEquals(1, idx.getActiveOverlayKeyCount());
        idx.clear();
        assertEquals(SqliteOverlayIndex.STATE_ABSENT, idx.getState(childPos));
        assertEquals(0, idx.getTotalTrackedKeyCount());
    }

    private static VirtualLodCache.CachedSection buildSyntheticSection(long pos, int runsPerCol, int seedOffset) {
        int intsPerCol = 1 + 2 * runsPerCol;
        int[] raw = new int[VirtualLodCache.SECTION_COLUMNS * intsPerCol];
        for (int c = 0; c < VirtualLodCache.SECTION_COLUMNS; c++) {
            int base = c * intsPerCol;
            raw[base] = runsPerCol;
            int top = 384;
            for (int r = 0; r < runsPerCol; r++) {
                int bot = (r == runsPerCol - 1) ? 0 : Math.max(1, top - (384 / runsPerCol));
                int sky = (r == 0) ? 15 : 0;
                int blk = (r == 1) ? 4 : 0;
                int blockId = (r + seedOffset) % 3;
                int biomeId = (c + seedOffset) % 2;
                raw[base + 1 + r * 2] = (bot & 0xFFF) | ((top & 0xFFF) << 12) | ((sky & 0xF) << 24) | ((blk & 0xF) << 28);
                raw[base + 2 + r * 2] = (blockId & 0xFFFF) | ((biomeId & 0xFFFF) << 16);
                top = bot;
            }
        }
        return VirtualLodCache.CachedSection.packFromRawIntArray(pos, raw, 0, intsPerCol, runsPerCol);
    }

    private static VirtualLodCache.CachedSection buildNoisySyntheticSection(long pos, int salt) {
        int runsPerCol = 4;
        int intsPerCol = 1 + 2 * runsPerCol;
        int[] raw = new int[VirtualLodCache.SECTION_COLUMNS * intsPerCol];
        long rng = 0x9E3779B97F4A7C15L ^ (pos * 31L + salt * 1315423911L);
        for (int c = 0; c < VirtualLodCache.SECTION_COLUMNS; c++) {
            int base = c * intsPerCol;
            raw[base] = runsPerCol;
            int top = 384;
            for (int r = 0; r < runsPerCol; r++) {
                rng ^= (rng << 13);
                rng ^= (rng >>> 7);
                rng ^= (rng << 17);
                int h = 10 + (int) (Math.abs(rng) % 70);
                int bot = (r == runsPerCol - 1) ? 0 : Math.max(runsPerCol - r, top - h);
                int w0 = (bot & 0xFFF) | ((top & 0xFFF) << 12) | (((int) rng & 0xFF) << 24);
                int w1 = (int) (rng >>> 16);
                raw[base + 1 + r * 2] = w0;
                raw[base + 2 + r * 2] = w1;
                top = bot;
            }
        }
        return VirtualLodCache.CachedSection.packFromRawIntArray(pos, raw, 0, intsPerCol, runsPerCol);
    }

    @Test
    void testContainsOrInFlightAndSoftScratchOversizedSection() throws Exception {
        VirtualLodCache cache = VirtualLodCache.withMemoryMb(64);
        long pos = DhSectionPos.encode((byte) 6, 77, -88);
        assertFalse(cache.containsOrInFlight(DIM_OVERWORLD, pos));
        assertEquals(0L, cache.getHits());
        assertEquals(0L, cache.getMisses());

        CompletableFuture<VirtualLodCache.CachedSection> gate = new CompletableFuture<>();
        CompletableFuture<VirtualLodCache.CachedSection> inFlight =
                cache.getOrCompute(DIM_OVERWORLD, pos, () -> gate);
        assertTrue(cache.containsOrInFlight(DIM_OVERWORLD, pos));
        assertEquals(0L, cache.getHits());
        assertEquals(1L, cache.getMisses());

        // Oversized 24-run section exercises dynamic growth of SoftReference scratch buffers (> 516 KB)
        VirtualLodCache.CachedSection bigSection = buildSyntheticSection(pos, 24, 99);
        gate.complete(bigSection);
        assertSame(bigSection, inFlight.get(5, TimeUnit.SECONDS));

        assertTrue(cache.containsOrInFlight(DIM_OVERWORLD, pos));
        // containsOrInFlight must stay stat-neutral
        assertEquals(0L, cache.getHits());
        assertEquals(1L, cache.getMisses());

        byte[] decompressed = bigSection.decompressToScratch();
        assertTrue(decompressed.length >= bigSection.getUncompressedBytes());
        assertEquals(24, decompressed[0] & 0xFF);
    }

    private static long encodePoint(int dhId, int height, int botRel, int skyLight, int blkLight) {
        return (dhId & 0x7FFFFFFFL)
                | ((height & 0xFFFL) << 32)
                | ((botRel & 0xFFFL) << 44)
                | ((skyLight & 0xFL) << 56)
                | ((blkLight & 0xFL) << 60);
    }

    private static IBlockStateWrapper stubBlock(String serial) {
        return (IBlockStateWrapper) Proxy.newProxyInstance(
                IBlockStateWrapper.class.getClassLoader(),
                new Class<?>[]{IBlockStateWrapper.class},
                (proxy, method, args) -> switch (method.getName()) {
                    case "getSerialString", "toString" -> serial;
                    case "hashCode" -> serial.hashCode();
                    case "equals" -> args[0] == proxy
                            || (args[0] instanceof IBlockStateWrapper other && serial.equals(other.getSerialString()));
                    case "isAir" -> serial.equals("minecraft:air");
                    case "isSolid" -> !serial.equals("minecraft:air") && !serial.equals("minecraft:water");
                    case "isLiquid" -> serial.equals("minecraft:water");
                    default -> defaultReturnValue(method.getReturnType());
                }
        );
    }

    private static IBiomeWrapper stubBiome(String serial) {
        return (IBiomeWrapper) Proxy.newProxyInstance(
                IBiomeWrapper.class.getClassLoader(),
                new Class<?>[]{IBiomeWrapper.class},
                (proxy, method, args) -> switch (method.getName()) {
                    case "getSerialString", "getName", "toString" -> serial;
                    case "hashCode" -> serial.hashCode();
                    case "equals" -> args[0] == proxy
                            || (args[0] instanceof IBiomeWrapper other && serial.equals(other.getSerialString()));
                    default -> defaultReturnValue(method.getReturnType());
                }
        );
    }

    private static Object defaultReturnValue(Class<?> type) {
        if (!type.isPrimitive()) return null;
        if (type == boolean.class) return false;
        if (type == byte.class) return (byte) 0;
        if (type == short.class) return (short) 0;
        if (type == int.class) return 0;
        if (type == long.class) return 0L;
        if (type == float.class) return 0f;
        if (type == double.class) return 0d;
        if (type == char.class) return '\0';
        return null;
    }
}
