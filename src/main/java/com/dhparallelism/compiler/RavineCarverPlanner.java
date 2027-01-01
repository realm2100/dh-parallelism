package com.dhparallelism.compiler;

import com.dhparallelism.DhParallelismMod;
import net.minecraft.core.Holder;
import net.minecraft.core.QuartPos;
import net.minecraft.util.Mth;
import net.minecraft.util.RandomSource;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.LevelHeightAccessor;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.biome.BiomeSource;
import net.minecraft.world.level.biome.NoiseBiomeResolver;
import net.minecraft.world.level.levelgen.Heightmap;
import net.minecraft.world.level.levelgen.LegacyRandomSource;
import net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator;
import net.minecraft.world.level.levelgen.NoiseGeneratorSettings;
import net.minecraft.world.level.levelgen.NoiseSettings;
import net.minecraft.world.level.levelgen.RandomState;
import net.minecraft.world.level.levelgen.VerticalAnchor;
import net.minecraft.world.level.levelgen.WorldgenRandom;
import net.minecraft.world.level.levelgen.carver.CanyonWorldCarver;
import net.minecraft.world.level.levelgen.carver.WorldCarver;

import java.nio.IntBuffer;
import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Host-side thread-safe planner and GPU capsule-segment encoder for Minecraft 26.4 surface-breaking
 * {@link CanyonWorldCarver} ravines.
 *
 * <p>Uses the exact same two-tier architecture as {@link LandmarkStructureCompiler}:
 * <ol>
 *   <li>Inspects live {@code BiomeGenerationSettings.getCarvers()} across the dimension's biome
 *       palette to discover every {@link CanyonWorldCarver} and its exact carver index.</li>
 *   <li>Caches planned surface-breaking canyons per {@code 8x8} chunk region in a bounded
 *       {@link ConcurrentHashMap}. Runs exact {@code LegacyRandomSource.setLargeFeatureSeed(worldSeed + carverIdx, cx, cz)}
 *       + {@code isStartChunk(rng)} first so ~99% of chunks reject in a few nanoseconds without
 *       sampling biomes or heightmaps.</li>
 *   <li>Traces triggered canyons along Minecraft's exact 3D spline, filters out buried
 *       underground-only canyons and deep seabed-only canyons, and compresses each surface-breaking
 *       canyon into compact 3D capsule segments (2 {@code ivec4}s = 32 bytes each) uploaded into
 *       the tail of the per-dispatch dynamic geometry SSBO ({@code binding = 6}).</li>
 * </ol>
 */
public final class RavineCarverPlanner {
    /** Maximum detail blockStep at which ravines are carved (Detail 0..2 => blockStep 1..4). */
    public static final int MAX_RAVINE_BLOCK_STEP = 4;
    /** Maximum capsule segments uploaded per batched Vulkan dispatch (512 * 8 ints = 16 KB). */
    public static final int MAX_DISPATCH_RAVINE_SEGS = 512;
    public static final int INTS_PER_SEGMENT = 8; // 2 ivec4s per capsule segment
    /** Extra chunk margin around a tile to catch canyons originating up to 8 chunks away. */
    private static final int CARVER_CHUNK_RADIUS = 8;
    private static final int REGION_SHIFT = 3; // 8x8 chunks per cached region
    private static final int REGION_SIZE = 1 << REGION_SHIFT;
    private static final int MAX_REGION_CACHE_ENTRIES = 2048;
    /** Spline step stride when merging raw 1-block ellipsoid steps into capsule segments. */
    private static final int CAPSULE_STEP_STRIDE = 4;

    public static int maxDispatchRavineInts(int maxBatchTiles) {
        return (maxBatchTiles + MAX_DISPATCH_RAVINE_SEGS * 2) * 4;
    }

    /** A single compressed 3D capsule segment along a surface-breaking ravine spline. */
    public record RavineSegment(
            float x0, float y0, float z0,
            float x1, float y1, float z1,
            float rH0, float rH1,
            float rV0, float rV1,
            int ledgeSeed,
            int minBlockX, int maxBlockX,
            int minBlockZ, int maxBlockZ,
            int minBlockY, int maxBlockY
    ) {}

    /** A surface-breaking canyon traced from a single start chunk. */
    public record PlannedRavine(
            int startChunkX,
            int startChunkZ,
            int carverIdx,
            int minBlockX, int maxBlockX,
            int minBlockZ, int maxBlockZ,
            int minBlockY, int maxBlockY,
            List<RavineSegment> segments
    ) {}

    private record CanyonEntry(int carverIdx, CanyonWorldCarver carver) {}

    private record SplinePoint(float x, float y, float z, float rH, float rV) {}

    private RavineCarverPlanner() {}

    /**
     * Inspects live biome carvers for the dimension and returns a compiled, thread-safe planner if
     * any biome in the dimension contains a {@link CanyonWorldCarver}; returns {@code null} otherwise
     * (e.g. Nether and The End, which incur zero ravine overhead).
     */
    public static CompiledRavines compile(
            NoiseGeneratorSettings settings,
            RandomState randomState,
            BiomeSource biomeSource,
            BiomeTreeCompiler.CompiledBiomes compiledBiomes,
            boolean enabled
    ) {
        if (!enabled || settings == null || randomState == null || biomeSource == null || compiledBiomes == null) {
            return null;
        }

        // Collect unique (carverIdx, CanyonWorldCarver) definitions
        Set<CanyonEntry> uniqueCanyons = new LinkedHashSet<>();
        for (Holder<Biome> holder : compiledBiomes.biomePalette()) {
            int carverIdx = 0;
            for (Holder<WorldCarver> cHolder : holder.value().getGenerationSettings().getCarvers()) {
                WorldCarver carver = cHolder.value();
                if (carver instanceof CanyonWorldCarver canyon) {
                    uniqueCanyons.add(new CanyonEntry(carverIdx, canyon));
                }
                carverIdx++;
            }
        }
        if (uniqueCanyons.isEmpty()) {
            return null;
        }

        List<CanyonEntry> entries = List.copyOf(uniqueCanyons);
        NoiseSettings ns = settings.noiseSettings();
        int minY = ns.minY();
        int height = ns.height();
        int seaLevel = settings.seaLevel();
        // Overworld aquifer lava level is min(-54, seaLevel) per NoiseBasedChunkGenerator.createFluidPicker
        int lavaLevelY = Math.max(minY + 1, Math.min(-54, seaLevel));
        int lavaLevelRel = Math.max(1, lavaLevelY - minY);

        LevelHeightAccessor heightAccessor = LevelHeightAccessor.create(minY, height);
        NoiseBasedChunkGenerator heightGen = new NoiseBasedChunkGenerator(biomeSource, Holder.direct(settings));
        NoiseBiomeResolver biomeResolver = biomeSource.createUncachedResolver(randomState);
        VerticalAnchor.Context anchorContext = new VerticalAnchor.Context(minY, height, seaLevel);

        DhParallelismMod.LOGGER.info(
                "Compiled RavineCarverPlanner ({} canyon carver config(s), minY={}, seaLevel={}, lavaLevel={})",
                entries.size(), minY, seaLevel, lavaLevelY);

        return new CompiledRavines(
                randomState.seed(),
                minY,
                height,
                seaLevel,
                lavaLevelRel,
                entries,
                heightGen,
                biomeResolver,
                randomState,
                heightAccessor,
                anchorContext
        );
    }

    /** Thread-safe runtime planner for a single dimension. */
    public static final class CompiledRavines {
        private final long worldSeed;
        private final int minY;
        private final int height;
        private final int seaLevel;
        private final int lavaLevelRel;
        private final List<CanyonEntry> canyonEntries;
        private final NoiseBasedChunkGenerator heightGen;
        private final NoiseBiomeResolver biomeResolver;
        private final RandomState randomState;
        private final LevelHeightAccessor heightAccessor;
        private final VerticalAnchor.Context anchorContext;

        private final ConcurrentHashMap<Long, List<PlannedRavine>> regionCache = new ConcurrentHashMap<>();

        CompiledRavines(
                long worldSeed,
                int minY,
                int height,
                int seaLevel,
                int lavaLevelRel,
                List<CanyonEntry> canyonEntries,
                NoiseBasedChunkGenerator heightGen,
                NoiseBiomeResolver biomeResolver,
                RandomState randomState,
                LevelHeightAccessor heightAccessor,
                VerticalAnchor.Context anchorContext
        ) {
            this.worldSeed = worldSeed;
            this.minY = minY;
            this.height = height;
            this.seaLevel = seaLevel;
            this.lavaLevelRel = lavaLevelRel;
            this.canyonEntries = canyonEntries;
            this.heightGen = heightGen;
            this.biomeResolver = biomeResolver;
            this.randomState = randomState;
            this.heightAccessor = heightAccessor;
            this.anchorContext = anchorContext;
        }

        public int lavaLevelRel() {
            return lavaLevelRel;
        }

        public int canyonEntryCount() {
            return canyonEntries.size();
        }

        /**
         * Returns all surface-breaking ravines whose XZ bounding box intersects the given world-block rectangle.
         * Completely thread-safe; backed by an {@code 8x8} chunk region cache.
         */
        public List<PlannedRavine> getRavinesInBlockBounds(int minBlockX, int minBlockZ, int maxBlockX, int maxBlockZ) {
            int minCx = Math.floorDiv(minBlockX, 16) - CARVER_CHUNK_RADIUS;
            int maxCx = Math.floorDiv(maxBlockX, 16) + CARVER_CHUNK_RADIUS;
            int minCz = Math.floorDiv(minBlockZ, 16) - CARVER_CHUNK_RADIUS;
            int maxCz = Math.floorDiv(maxBlockZ, 16) + CARVER_CHUNK_RADIUS;

            int minRx = Math.floorDiv(minCx, REGION_SIZE);
            int maxRx = Math.floorDiv(maxCx, REGION_SIZE);
            int minRz = Math.floorDiv(minCz, REGION_SIZE);
            int maxRz = Math.floorDiv(maxCz, REGION_SIZE);

            List<PlannedRavine> result = null;
            for (int rz = minRz; rz <= maxRz; rz++) {
                for (int rx = minRx; rx <= maxRx; rx++) {
                    List<PlannedRavine> regionRavines = getOrComputeRegion(rx, rz);
                    if (regionRavines.isEmpty()) {
                        continue;
                    }
                    for (PlannedRavine r : regionRavines) {
                        if (r.maxBlockX() < minBlockX || r.minBlockX() > maxBlockX
                                || r.maxBlockZ() < minBlockZ || r.minBlockZ() > maxBlockZ) {
                            continue;
                        }
                        if (result == null) {
                            result = new ArrayList<>();
                        }
                        result.add(r);
                    }
                }
            }
            return result != null ? result : List.of();
        }

        public boolean isRegionCached(int rx, int rz) {
            long key = (((long) rx) << 32) | (rz & 0xFFFFFFFFL);
            return regionCache.containsKey(key);
        }

        /**
         * Pre-populates thread-safe 8x8 chunk ravine region caches for a single tile outside the
         * Vulkan dispatch lock.
         */
        public void prewarmTileRegions(
                int minBlockX,
                int minBlockZ,
                int blockStep,
                int gridWidth,
                boolean enabled
        ) {
            prewarmBatchRegions(
                    new int[]{minBlockX}, new int[]{minBlockZ}, new int[]{blockStep},
                    gridWidth, 1, enabled, null);
        }

        /**
         * Deduplicates and pre-populates only uncached 8x8 chunk ravine regions across a batch in
         * parallel on {@code executor} (zero allocations on warm hits).
         */
        public void prewarmBatchRegions(
                int[] minBlockX,
                int[] minBlockZ,
                int[] blockStep,
                int gridWidth,
                int tileCount,
                boolean enabled,
                java.util.concurrent.Executor executor
        ) {
            if (!enabled || tileCount <= 0) {
                return;
            }
            java.util.HashSet<Long> seen = null;
            List<Long> coldKeys = null;
            for (int t = 0; t < tileCount; t++) {
                int step = blockStep[t];
                if (step > MAX_RAVINE_BLOCK_STEP) {
                    continue;
                }
                int span = Math.max(1, gridWidth) * step;
                int minX = minBlockX[t];
                int minZ = minBlockZ[t];
                int maxX = minX + span - 1;
                int maxZ = minZ + span - 1;
                int minCx = Math.floorDiv(minX, 16) - CARVER_CHUNK_RADIUS;
                int maxCx = Math.floorDiv(maxX, 16) + CARVER_CHUNK_RADIUS;
                int minCz = Math.floorDiv(minZ, 16) - CARVER_CHUNK_RADIUS;
                int maxCz = Math.floorDiv(maxZ, 16) + CARVER_CHUNK_RADIUS;
                int minRx = Math.floorDiv(minCx, REGION_SIZE);
                int maxRx = Math.floorDiv(maxCx, REGION_SIZE);
                int minRz = Math.floorDiv(minCz, REGION_SIZE);
                int maxRz = Math.floorDiv(maxCz, REGION_SIZE);
                for (int rz = minRz; rz <= maxRz; rz++) {
                    for (int rx = minRx; rx <= maxRx; rx++) {
                        if (isRegionCached(rx, rz)) {
                            continue;
                        }
                        long key = (((long) rx) << 32) | (rz & 0xFFFFFFFFL);
                        if (seen == null) {
                            seen = new java.util.HashSet<>(16);
                        }
                        if (seen.add(key)) {
                            if (coldKeys == null) {
                                coldKeys = new ArrayList<>(16);
                            }
                            coldKeys.add(key);
                        }
                    }
                }
            }
            if (coldKeys == null || coldKeys.isEmpty()) {
                return;
            }
            if (executor == null || coldKeys.size() == 1) {
                for (long key : coldKeys) {
                    getOrComputeRegion((int) (key >> 32), (int) key);
                }
                return;
            }
            java.util.concurrent.CountDownLatch latch = new java.util.concurrent.CountDownLatch(coldKeys.size());
            for (long key : coldKeys) {
                int rx = (int) (key >> 32);
                int rz = (int) key;
                try {
                    executor.execute(() -> {
                        try {
                            getOrComputeRegion(rx, rz);
                        } finally {
                            latch.countDown();
                        }
                    });
                } catch (java.util.concurrent.RejectedExecutionException rejected) {
                    try {
                        getOrComputeRegion(rx, rz);
                    } finally {
                        latch.countDown();
                    }
                }
            }
            boolean interrupted = false;
            while (true) {
                try {
                    latch.await();
                    break;
                } catch (InterruptedException e) {
                    interrupted = true;
                }
            }
            if (interrupted) {
                Thread.currentThread().interrupt();
            }
        }

        /**
         * Writes per-tile ravine metadata headers and capsule segments into the tail of the dynamic
         * geometry SSBO ({@code binding = 6}) starting at {@code baseIntOffset}.
         *
         * @return total ravine segments uploaded across the batch.
         */
        public int writeBatchRavines(
                IntBuffer pieces,
                int baseIntOffset,
                int[] originBlockX,
                int[] originBlockZ,
                int[] blockStep,
                int gridWidth,
                int tileCount,
                int maxBatchTiles,
                boolean enabled
        ) {
            if (pieces == null) {
                return 0;
            }
            int metaBaseIvec4 = baseIntOffset >>> 2;
            int segCursor = 0;

            for (int t = 0; t < tileCount; t++) {
                int metaIntOff = (metaBaseIvec4 + t) * 4;
                int step = blockStep[t];
                if (!enabled || step > MAX_RAVINE_BLOCK_STEP) {
                    pieces.put(metaIntOff, 0);
                    pieces.put(metaIntOff + 1, 0);
                    pieces.put(metaIntOff + 2, 0);
                    pieces.put(metaIntOff + 3, 0);
                    continue;
                }

                int minX = originBlockX[t];
                int minZ = originBlockZ[t];
                int span = Math.max(1, gridWidth) * step;
                int maxX = minX + span - 1;
                int maxZ = minZ + span - 1;

                List<PlannedRavine> ravines = getRavinesInBlockBounds(minX, minZ, maxX, maxZ);
                if (ravines.isEmpty() || segCursor >= MAX_DISPATCH_RAVINE_SEGS) {
                    pieces.put(metaIntOff, 0);
                    pieces.put(metaIntOff + 1, 0);
                    pieces.put(metaIntOff + 2, 0);
                    pieces.put(metaIntOff + 3, 0);
                    continue;
                }

                int tilesLeft = Math.max(1, tileCount - t);
                int remainingBudget = MAX_DISPATCH_RAVINE_SEGS - segCursor;
                int perTileCap = Math.max(16, remainingBudget / tilesLeft);

                int tileSegStart = segCursor;
                int tileSegCount = 0;
                for (PlannedRavine ravine : ravines) {
                    for (RavineSegment seg : ravine.segments()) {
                        if (segCursor >= MAX_DISPATCH_RAVINE_SEGS || tileSegCount >= perTileCap) {
                            break;
                        }
                        if (seg.maxBlockX() < minX || seg.minBlockX() > maxX
                                || seg.maxBlockZ() < minZ || seg.minBlockZ() > maxZ) {
                            continue;
                        }
                        int segIntOff = (metaBaseIvec4 + maxBatchTiles + segCursor * 2) * 4;
                        int rHPack = (Float.floatToFloat16(seg.rH0()) & 0xFFFF)
                                | ((Float.floatToFloat16(seg.rH1()) & 0xFFFF) << 16);
                        int rV0q = Math.max(1, Math.min(255, Math.round(seg.rV0() * 4.0f)));
                        int rV1q = Math.max(1, Math.min(255, Math.round(seg.rV1() * 4.0f)));
                        int rVLedge = (rV0q & 0xFF) | ((rV1q & 0xFF) << 8) | ((seg.ledgeSeed() & 0xFFFF) << 16);

                        pieces.put(segIntOff, Float.floatToRawIntBits(seg.x0()));
                        pieces.put(segIntOff + 1, Float.floatToRawIntBits(seg.y0()));
                        pieces.put(segIntOff + 2, Float.floatToRawIntBits(seg.z0()));
                        pieces.put(segIntOff + 3, rHPack);
                        pieces.put(segIntOff + 4, Float.floatToRawIntBits(seg.x1()));
                        pieces.put(segIntOff + 5, Float.floatToRawIntBits(seg.y1()));
                        pieces.put(segIntOff + 6, Float.floatToRawIntBits(seg.z1()));
                        pieces.put(segIntOff + 7, rVLedge);

                        segCursor++;
                        tileSegCount++;
                    }
                    if (segCursor >= MAX_DISPATCH_RAVINE_SEGS || tileSegCount >= perTileCap) {
                        break;
                    }
                }

                pieces.put(metaIntOff, tileSegStart);
                pieces.put(metaIntOff + 1, tileSegCount);
                pieces.put(metaIntOff + 2, 0);
                pieces.put(metaIntOff + 3, 0);
            }
            return segCursor;
        }

        private List<PlannedRavine> getOrComputeRegion(int rx, int rz) {
            long key = (((long) rx) << 32) | (rz & 0xFFFFFFFFL);
            List<PlannedRavine> cached = regionCache.get(key);
            if (cached != null) {
                return cached;
            }
            if (regionCache.size() > MAX_REGION_CACHE_ENTRIES) {
                int toEvict = MAX_REGION_CACHE_ENTRIES >>> 2;
                int evicted = 0;
                for (Long k : regionCache.keySet()) {
                    if (evicted++ >= toEvict) break;
                    regionCache.remove(k);
                }
            }
            return regionCache.computeIfAbsent(key, k -> computeRegion(rx, rz));
        }

        private List<PlannedRavine> computeRegion(int rx, int rz) {
            WorldgenRandom rng = new WorldgenRandom(new LegacyRandomSource(0L));
            int baseCx = rx << REGION_SHIFT;
            int baseCz = rz << REGION_SHIFT;
            List<PlannedRavine> found = null;

            for (int dz = 0; dz < REGION_SIZE; dz++) {
                int cz = baseCz + dz;
                for (int dx = 0; dx < REGION_SIZE; dx++) {
                    int cx = baseCx + dx;
                    for (CanyonEntry entry : canyonEntries) {
                        // Exact MC 26.4 NoiseBasedChunkGenerator.generateCarvingMask seeding:
                        //   rng.setLargeFeatureSeed(worldSeed + carverIdx, cx, cz)
                        rng.setLargeFeatureSeed(worldSeed + entry.carverIdx(), cx, cz);
                        if (!entry.carver().isStartChunk(rng)) {
                            continue;
                        }
                        // Verify chunk's carver biome actually has this CanyonWorldCarver at carverIdx
                        if (!chunkHasCanyonCarver(cx, cz, entry)) {
                            continue;
                        }
                        PlannedRavine ravine = traceSurfaceBreakingCanyon(cx, cz, entry, rng);
                        if (ravine != null) {
                            if (found == null) {
                                found = new ArrayList<>();
                            }
                            found.add(ravine);
                        }
                    }
                }
            }
            return found != null ? List.copyOf(found) : List.of();
        }

        private boolean chunkHasCanyonCarver(int cx, int cz, CanyonEntry entry) {
            Holder<Biome> biomeHolder = biomeResolver.getNoiseBiome(
                    QuartPos.fromBlock(cx << 4), 0, QuartPos.fromBlock(cz << 4));
            int idx = 0;
            for (Holder<WorldCarver> cHolder : biomeHolder.value().getGenerationSettings().getCarvers()) {
                if (idx == entry.carverIdx()) {
                    return cHolder.value().equals(entry.carver());
                }
                idx++;
            }
            return false;
        }

        /**
         * Traces Minecraft 26.4's exact {@link CanyonWorldCarver} spline and filters out canyons
         * that stay buried underground or completely submerged beneath oceans.
         */
        private PlannedRavine traceSurfaceBreakingCanyon(int cx, int cz, CanyonEntry entry, WorldgenRandom rng) {
            CanyonWorldCarver canyon = entry.carver();
            CanyonWorldCarver.Shape shape = canyon.shape();
            ChunkPos carverChunk = new ChunkPos(cx, cz);

            int maxDist = (canyon.getRange() * 2 - 1) * 16;
            double x = carverChunk.getBlockX(rng.nextInt(16));
            int yStart = canyon.y().sample(rng, anchorContext);
            double y = yStart;
            double z = carverChunk.getBlockZ(rng.nextInt(16));
            float yRot = rng.nextFloat() * 6.2831855F;
            float xRot = canyon.verticalRotation().sample(rng);
            double yScale = shape.yScale().sample(rng);
            float thickness = shape.thickness().sample(rng);
            int distance = (int) ((float) maxDist * shape.distanceFactor().sample(rng));
            long seed2 = rng.nextLong();

            if (distance <= 2) {
                return null;
            }

            RandomSource r2 = RandomSource.createThreadLocalInstance(seed2);
            // Advance r2 through exact initWidthFactors draws so subsequent spline draws match MC 26.4 bit-for-bit!
            int smooth = Math.max(1, shape.widthSmoothness());
            for (int i = 0; i < anchorContext.height(); i++) {
                if (i == 0 || r2.nextInt(smooth) == 0) {
                    r2.nextFloat();
                    r2.nextFloat();
                }
            }

            List<SplinePoint> points = new ArrayList<>(distance);
            float yRota = 0.0F;
            float xRota = 0.0F;
            int canyonMaxY = Integer.MIN_VALUE;
            int canyonMinY = Integer.MAX_VALUE;
            int highestPointIdx = 0;

            for (int step = 0; step < distance; step++) {
                double horizR = 1.5 + (double) (Mth.sin((float) step * (float) Math.PI / (float) distance) * thickness);
                double vertR = horizR * yScale;
                horizR *= (double) shape.horizontalRadiusFactor().sample(r2);

                float centerFactor = 1.0F - Mth.abs(0.5F - (float) step / (float) distance) * 2.0F;
                float vFactor = shape.verticalRadiusDefaultFactor() + shape.verticalRadiusCenterFactor() * centerFactor;
                vertR = (double) vFactor * vertR * (double) Mth.randomBetween(r2, 0.75F, 1.0F);

                float cosX = Mth.cos(xRot);
                float sinX = Mth.sin(xRot);
                x += (double) (Mth.cos(yRot) * cosX);
                y += (double) sinX;
                z += (double) (Mth.sin(yRot) * cosX);

                xRot *= 0.7F;
                xRot += xRota * 0.05F;
                yRot += yRota * 0.05F;
                xRota *= 0.8F;
                yRota *= 0.5F;
                xRota += (r2.nextFloat() - r2.nextFloat()) * r2.nextFloat() * 2.0F;
                yRota += (r2.nextFloat() - r2.nextFloat()) * r2.nextFloat() * 4.0F;

                if (r2.nextInt(4) == 0) {
                    continue;
                }

                float fh = (float) horizR;
                float fv = (float) vertR;
                int topY = Mth.floor(y + vertR) + 1;
                int botY = Mth.floor(y - vertR) - 1;
                if (topY > canyonMaxY) {
                    canyonMaxY = topY;
                    highestPointIdx = points.size();
                }
                if (botY < canyonMinY) {
                    canyonMinY = botY;
                }
                points.add(new SplinePoint((float) x, (float) y, (float) z, fh, fv));
            }

            if (points.size() < 2) {
                return null;
            }
            // Fast reject: completely buried below sea level
            if (canyonMaxY < seaLevel - 4) {
                return null;
            }

            // Surface-breaking verification: sample exact vanilla surface height at up to 5 points along
            // the canyon spline (including its highest apex). Keep ONLY canyons that actually break
            // through dry land surface (never buried underground canyons or deep seabed-only canyons).
            int nPts = points.size();
            int[] sampleIdxs = {0, nPts / 4, nPts / 2, (3 * nPts) / 4, nPts - 1, highestPointIdx};
            boolean breaksDrySurface = false;
            for (int si : sampleIdxs) {
                SplinePoint sp = points.get(Math.max(0, Math.min(nPts - 1, si)));
                int topY = Mth.floor(sp.y() + sp.rV()) + 1;
                if (topY < seaLevel - 2) {
                    continue;
                }
                int surfY = heightGen.getFirstOccupiedHeight(
                        Mth.floor(sp.x()), Mth.floor(sp.z()),
                        Heightmap.Types.WORLD_SURFACE_WG, heightAccessor, randomState);
                if (surfY >= seaLevel && topY >= surfY - 2) {
                    breaksDrySurface = true;
                    break;
                }
            }
            if (!breaksDrySurface) {
                return null;
            }

            // Compress spline points into compact 3D capsule segments (stride = CAPSULE_STEP_STRIDE)
            int ledgeSeed = (int) ((seed2 ^ (seed2 >>> 32)) & 0xFFFFL);
            List<RavineSegment> segments = new ArrayList<>((nPts / CAPSULE_STEP_STRIDE) + 2);
            int rMinX = Integer.MAX_VALUE, rMaxX = Integer.MIN_VALUE;
            int rMinZ = Integer.MAX_VALUE, rMaxZ = Integer.MIN_VALUE;
            int rMinY = Integer.MAX_VALUE, rMaxY = Integer.MIN_VALUE;

            for (int i = 0; i < nPts - 1; i += CAPSULE_STEP_STRIDE) {
                int j = Math.min(nPts - 1, i + CAPSULE_STEP_STRIDE);
                SplinePoint p0 = points.get(i);
                SplinePoint p1 = points.get(j);

                // Conservative radius max over intermediate skipped points so no canyon pinch occurs
                float maxRH = Math.max(p0.rH(), p1.rH());
                float maxRV = Math.max(p0.rV(), p1.rV());
                for (int k = i + 1; k < j; k++) {
                    SplinePoint pk = points.get(k);
                    if (pk.rH() > maxRH) maxRH = pk.rH();
                    if (pk.rV() > maxRV) maxRV = pk.rV();
                }
                float rH0 = Math.max(1.0f, Math.min(16.0f, (p0.rH() + maxRH) * 0.5f));
                float rH1 = Math.max(1.0f, Math.min(16.0f, (p1.rH() + maxRH) * 0.5f));
                float rV0 = Math.max(1.0f, Math.min(63.0f, (p0.rV() + maxRV) * 0.5f));
                float rV1 = Math.max(1.0f, Math.min(63.0f, (p1.rV() + maxRV) * 0.5f));

                int padH = Mth.ceil(Math.max(rH0, rH1)) + 1;
                int padV = Mth.ceil(Math.max(rV0, rV1)) + 2;
                int sMinX = Mth.floor(Math.min(p0.x(), p1.x())) - padH;
                int sMaxX = Mth.ceil(Math.max(p0.x(), p1.x())) + padH;
                int sMinZ = Mth.floor(Math.min(p0.z(), p1.z())) - padH;
                int sMaxZ = Mth.ceil(Math.max(p0.z(), p1.z())) + padH;
                int sMinY = Math.max(minY + lavaLevelRel, Mth.floor(Math.min(p0.y(), p1.y())) - padV);
                int sMaxY = Math.min(minY + height - 1, Mth.ceil(Math.max(p0.y(), p1.y())) + padV);

                if (sMinX < rMinX) rMinX = sMinX;
                if (sMaxX > rMaxX) rMaxX = sMaxX;
                if (sMinZ < rMinZ) rMinZ = sMinZ;
                if (sMaxZ > rMaxZ) rMaxZ = sMaxZ;
                if (sMinY < rMinY) rMinY = sMinY;
                if (sMaxY > rMaxY) rMaxY = sMaxY;

                segments.add(new RavineSegment(
                        p0.x(), p0.y(), p0.z(),
                        p1.x(), p1.y(), p1.z(),
                        rH0, rH1, rV0, rV1,
                        ledgeSeed,
                        sMinX, sMaxX, sMinZ, sMaxZ, sMinY, sMaxY
                ));
            }

            if (segments.isEmpty()) {
                return null;
            }
            return new PlannedRavine(
                    cx, cz, entry.carverIdx(),
                    rMinX, rMaxX, rMinZ, rMaxZ, rMinY, rMaxY,
                    List.copyOf(segments)
            );
        }
    }

    /**
     * Emits GLSL 450 workgroup-cooperative capsule culling and exact terraced ravine carving helpers.
     * Emitted ONLY when the dimension has canyon carvers ({@code hasRavines == true}).
     */
    public static String emitGlslHelpers(int metaBaseIvec4, int maxBatchTiles, int lavaLevelRel) {
        StringBuilder sb = new StringBuilder(4096);
        sb.append("// --- GPU Surface-Breaking Ravine / Canyon Carver (CanyonWorldCarver capsules) ---\n");
        sb.append("const int RAVINE_META_BASE = ").append(metaBaseIvec4).append(";\n");
        sb.append("const int RAVINE_SEG_BASE = ").append(metaBaseIvec4 + maxBatchTiles).append(";\n");
        sb.append("const int RAVINE_LAVA_LEVEL_REL = ").append(Math.max(1, lavaLevelRel)).append(";\n");
        sb.append("const uint WG_RAVINE_CAP = 32u;\n");
        sb.append("shared int s_wgRavineIdx[32];\n");
        sb.append("shared uint s_wgRavineCnt;\n\n");

        sb.append("""
                float canyonWidthFactor(int relY, int ledgeSeed) {
                    int band = relY / 3;
                    uint wh = hashU32(band, ledgeSeed, 0xCA47041u);
                    float u1 = float(wh & 0xFFFFu) * (1.0 / 65535.0);
                    float u2 = float(wh >> 16u) * (1.0 / 65535.0);
                    float f = 1.0 + u1 * u2;
                    return f * f;
                }

                void cullWorkgroupRavines(
                        int tileIdx, int wgOriginX, int wgOriginZ, int blockStep, int localIdx, bool enableRavines
                ) {
                    if (localIdx == 0) {
                        s_wgRavineCnt = 0u;
                    }
                    barrier();
                    if (!enableRavines || blockStep > 4) {
                        return;
                    }
                    ivec4 rMeta = structPieces.data[RAVINE_META_BASE + tileIdx];
                    int rStart = rMeta.x;
                    int rCount = rMeta.y;
                    if (rCount <= 0) {
                        return;
                    }
                    float wgMinX = float(wgOriginX) - 1.0;
                    float wgMaxX = float(wgOriginX + 7 * blockStep) + 2.0;
                    float wgMinZ = float(wgOriginZ) - 1.0;
                    float wgMaxZ = float(wgOriginZ + 7 * blockStep) + 2.0;

                    for (int i = localIdx; i < rCount; i += 64) {
                        int segBase = RAVINE_SEG_BASE + (rStart + i) * 2;
                        ivec4 s0 = structPieces.data[segBase];
                        ivec4 s1 = structPieces.data[segBase + 1];
                        float x0 = intBitsToFloat(s0.x);
                        float z0 = intBitsToFloat(s0.z);
                        float x1 = intBitsToFloat(s1.x);
                        float z1 = intBitsToFloat(s1.z);
                        vec2 rH01 = unpackHalf2x16(uint(s0.w));
                        float pad = max(rH01.x, rH01.y) + 1.0;
                        if (max(x0, x1) + pad < wgMinX || min(x0, x1) - pad > wgMaxX
                                || max(z0, z1) + pad < wgMinZ || min(z0, z1) - pad > wgMaxZ) {
                            continue;
                        }
                        uint slot = atomicAdd(s_wgRavineCnt, 1u);
                        if (slot < WG_RAVINE_CAP) {
                            s_wgRavineIdx[slot] = rStart + i;
                        }
                    }
                }

                void applyRavineCarving(
                        int wx, int wz,
                        inout int spanCount,
                        inout int spanBot[MAX_SOLID_SPANS],
                        inout int spanTop[MAX_SOLID_SPANS],
                        out bool colCarvedByRavine
                ) {
                    colCarvedByRavine = false;
                    uint wgCnt = min(s_wgRavineCnt, WG_RAVINE_CAP);
                    if (wgCnt == 0u || spanCount <= 0) {
                        return;
                    }
                    int preCarveTop = spanTop[spanCount - 1];
                    // Strict water integrity: NEVER carve underwater ocean or river columns!
                    if (ENABLE_FLUID && !FLUID_IS_LAVA && preCarveTop < SEA_LEVEL_REL) {
                        return;
                    }

                    vec2 pXZ = vec2(float(wx) + 0.5, float(wz) + 0.5);
                    int cBot[4];
                    int cTop[4];
                    int cCount = 0;

                    for (uint ri = 0u; ri < wgCnt; ri++) {
                        int segBase = RAVINE_SEG_BASE + s_wgRavineIdx[ri] * 2;
                        ivec4 s0 = structPieces.data[segBase];
                        ivec4 s1 = structPieces.data[segBase + 1];
                        vec3 p0 = vec3(intBitsToFloat(s0.x), intBitsToFloat(s0.y), intBitsToFloat(s0.z));
                        vec3 p1 = vec3(intBitsToFloat(s1.x), intBitsToFloat(s1.y), intBitsToFloat(s1.z));
                        vec2 rH01 = unpackHalf2x16(uint(s0.w));
                        float rV0 = float(uint(s1.w) & 0xFFu) * 0.25;
                        float rV1 = float((uint(s1.w) >> 8u) & 0xFFu) * 0.25;
                        int ledgeSeed = int((uint(s1.w) >> 16u) & 0xFFFFu);

                        vec2 ab = p1.xz - p0.xz;
                        float ab2 = dot(ab, ab);
                        float t = (ab2 > 1e-4) ? clamp(dot(pXZ - p0.xz, ab) / ab2, 0.0, 1.0) : 0.0;
                        vec2 closestXZ = p0.xz + ab * t;
                        float rH = mix(rH01.x, rH01.y, t);
                        vec2 dXZ = pXZ - closestXZ;
                        float dXZ2 = dot(dXZ, dXZ);
                        float rH2 = max(0.25, rH * rH);
                        if (dXZ2 >= rH2) {
                            continue;
                        }

                        float normXZ2 = dXZ2 / rH2;
                        float cy = mix(p0.y, p1.y, t);
                        float rV = max(1.0, mix(rV0, rV1, t));
                        float invRV = 1.0 / rV;
                        int yLo = clamp(int(floor(cy - rV)) - MIN_Y, RAVINE_LAVA_LEVEL_REL, NOISE_HEIGHT);
                        int yHi = clamp(int(floor(cy + rV)) + 2 - MIN_Y, 0, NOISE_HEIGHT);
                        if (yHi <= yLo) {
                            continue;
                        }

                        // Find top-most and bottom-most carved relY using exact CanyonWorldCarver equation:
                        //   normXZ2 * widthFactor(relY) + (dy * dy) / 6.0 < 1.0
                        int segTop = 0;
                        int segBot = NOISE_HEIGHT;
                        if (normXZ2 < 0.15) {
                            // Deep inside canyon centerline: even max widthFactor ~4.0 + (1.0)^2/6 < 0.77 < 1.0
                            segBot = yLo;
                            segTop = yHi;
                        } else {
                            for (int ry = yHi - 1; ry >= yLo; ry--) {
                                float dy = (float(MIN_Y + ry) - 0.5 - cy) * invRV;
                                if (normXZ2 * canyonWidthFactor(ry, ledgeSeed) + (dy * dy) * (1.0 / 6.0) < 1.0) {
                                    segTop = ry + 1;
                                    break;
                                }
                            }
                            if (segTop > 0) {
                                for (int ry = yLo; ry < segTop; ry++) {
                                    float dy = (float(MIN_Y + ry) - 0.5 - cy) * invRV;
                                    if (normXZ2 * canyonWidthFactor(ry, ledgeSeed) + (dy * dy) * (1.0 / 6.0) < 1.0) {
                                        segBot = ry;
                                        break;
                                    }
                                }
                            }
                        }
                        segBot = max(segBot, RAVINE_LAVA_LEVEL_REL);
                        if (segTop > segBot) {
                            // Merge only overlapping/adjacent carve intervals so stacked ravines preserve rock bridges
                            int mBot = segBot;
                            int mTop = segTop;
                            int writeIdx = 0;
                            for (int k = 0; k < cCount; k++) {
                                if (mBot <= cTop[k] && mTop >= cBot[k]) {
                                    mBot = min(mBot, cBot[k]);
                                    mTop = max(mTop, cTop[k]);
                                } else {
                                    cBot[writeIdx] = cBot[k];
                                    cTop[writeIdx] = cTop[k];
                                    writeIdx++;
                                }
                            }
                            cCount = writeIdx;
                            if (cCount < 4) {
                                cBot[cCount] = mBot;
                                cTop[cCount] = mTop;
                                cCount++;
                            } else {
                                cBot[3] = min(cBot[3], mBot);
                                cTop[3] = max(cTop[3], mTop);
                            }
                        }
                    }

                    if (cCount == 0) {
                        return;
                    }

                    bool anySolidCarved = false;
                    for (int k = 0; k < cCount; k++) {
                        int carveBot = cBot[k];
                        int carveTop = cTop[k];
                        // Guardrail: never carve deeply buried underground pockets (keep only surface-breaking
                        // ravines & shallow natural canyon bridges <= 12 blocks thick!)
                        if (carveTop <= carveBot || carveTop < preCarveTop - 12) {
                            continue;
                        }
                        int newBot[MAX_SOLID_SPANS];
                        int newTop[MAX_SOLID_SPANS];
                        int newCount = 0;
                        for (int s = 0; s < spanCount; s++) {
                            int sb = spanBot[s];
                            int st = spanTop[s];
                            if (carveTop <= sb || carveBot >= st) {
                                if (newCount < MAX_SOLID_SPANS) {
                                    newBot[newCount] = sb;
                                    newTop[newCount] = st;
                                    newCount++;
                                }
                            } else {
                                anySolidCarved = true;
                                if (carveBot > sb && newCount < MAX_SOLID_SPANS) {
                                    newBot[newCount] = sb;
                                    newTop[newCount] = carveBot;
                                    newCount++;
                                }
                                if (carveTop < st && newCount < MAX_SOLID_SPANS) {
                                    newBot[newCount] = carveTop;
                                    newTop[newCount] = st;
                                    newCount++;
                                }
                            }
                        }
                        // Guarantee solid floor at bottom so bedrock/void is never exposed
                        if (newCount == 0) {
                            newBot[0] = 0;
                            newTop[0] = RAVINE_LAVA_LEVEL_REL;
                            newCount = 1;
                        }
                        spanCount = newCount;
                        for (int s = 0; s < spanCount; s++) {
                            spanBot[s] = newBot[s];
                            spanTop[s] = newTop[s];
                        }
                    }
                    colCarvedByRavine = anySolidCarved;
                }
                """);
        return sb.toString();
    }
}
