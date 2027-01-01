package com.dhparallelism.generator;

import com.dhparallelism.DhParallelismMod;
import com.dhparallelism.config.DhParallelismConfig;
import com.seibel.distanthorizons.api.enums.config.EDhApiWorldCompressionMode;
import com.seibel.distanthorizons.api.enums.worldGeneration.EDhApiWorldGenerationStep;
import com.seibel.distanthorizons.api.interfaces.world.IDhApiLevelWrapper;
import com.seibel.distanthorizons.core.dataObjects.fullData.FullDataPointIdMap;
import com.seibel.distanthorizons.core.dataObjects.fullData.sources.FullDataSourceV2;
import com.seibel.distanthorizons.core.enums.EDhDirection;
import com.seibel.distanthorizons.core.file.fullDatafile.V2.FullDataSourceProviderV2;
import com.seibel.distanthorizons.core.pos.DhSectionPos;
import com.seibel.distanthorizons.core.sql.dto.util.FullDataMinMaxPosUtil;
import com.seibel.distanthorizons.core.util.FullDataPointUtil;
import com.seibel.distanthorizons.core.wrapperInterfaces.block.IBlockStateWrapper;
import com.seibel.distanthorizons.core.wrapperInterfaces.world.IBiomeWrapper;
import com.seibel.distanthorizons.core.wrapperInterfaces.world.ILevelWrapper;
import it.unimi.dsi.fastutil.bytes.ByteArrayList;
import it.unimi.dsi.fastutil.longs.LongArrayList;
import net.minecraft.world.level.Level;

import java.util.Arrays;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;

/**
 * Coordinates Stateless / Zero-SQLite Virtual LOD Streaming across Distant Horizons'
 * {@link FullDataSourceProviderV2}, {@link VirtualLodCache}, {@link SqliteOverlayIndex}, and
 * {@link GpuLodWorldGenerator}.
 */
public final class VirtualLodService {
    private static final int SECTION_WIDTH = FullDataSourceV2.WIDTH; // 64
    private static final int SECTION_COLUMNS = SECTION_WIDTH * SECTION_WIDTH; // 4096
    private static final long VIRTUAL_GEN_TIMEOUT_SECONDS = 30L;

    /**
     * Re-entrant per-thread depth counter forcing {@code FullDataSourceProviderV2.get} /
     * {@code getAdjForDirection} to read raw SQLite (bypassing virtual GPU synthesis).
     * Used by {@code FullDataUpdaterV2}, {@code FullDataUpdatePropagatorV2}, and our own
     * sparse SQLite overlay read-through so virtual GPU columns are never persisted to SQLite.
     */
    private static final ThreadLocal<Integer> RAW_SQLITE_READ_DEPTH = ThreadLocal.withInitial(() -> 0);

    private final WorldGeneratorManager manager;
    private final VirtualLodCache cache;
    private final ConcurrentHashMap<FullDataSourceProviderV2, ProviderBinding> bindings = new ConcurrentHashMap<>();

    private record ProviderBinding(String dimId, SqliteOverlayIndex overlayIndex) {}

    private record ActiveContext(String dimId, GpuLodWorldGenerator generator, SqliteOverlayIndex overlayIndex) {}

    public VirtualLodService(WorldGeneratorManager manager, DhParallelismConfig config) {
        this.manager = manager;
        this.cache = VirtualLodCache.withMemoryMb(config.virtualLodCacheMemoryMb);
    }

    public static void enterRawSqliteRead() {
        RAW_SQLITE_READ_DEPTH.set(RAW_SQLITE_READ_DEPTH.get() + 1);
    }

    public static void exitRawSqliteRead() {
        int next = RAW_SQLITE_READ_DEPTH.get() - 1;
        if (next <= 0) {
            RAW_SQLITE_READ_DEPTH.remove();
        } else {
            RAW_SQLITE_READ_DEPTH.set(next);
        }
    }

    public static boolean isRawSqliteReadActive() {
        return RAW_SQLITE_READ_DEPTH.get() > 0;
    }

    public VirtualLodCache getCache() {
        return cache;
    }

    public void updateMemoryBudgetMb(int memoryMb) {
        cache.setMaxMemoryMb(memoryMb);
    }

    /**
     * Returns {@code true} when Virtual LOD Streaming is actively serving {@code pos} for {@code provider}.
     */
    public boolean isVirtualStreamingActiveFor(FullDataSourceProviderV2 provider, long pos) {
        return resolveActiveContext(provider, pos) != null;
    }

    /**
     * Returns {@code true} when Virtual LOD Streaming is active for {@code provider} in general
     * (used for F3 / status diagnostics).
     */
    public boolean isVirtualStreamingActiveForProvider(FullDataSourceProviderV2 provider) {
        DhParallelismConfig cfg = manager.getConfig();
        if (provider == null || !cfg.enabled) {
            return false;
        }
        String dimId = resolveDimensionId(provider);
        if (dimId == null) {
            return false;
        }
        GpuLodWorldGenerator gen = manager.getVirtualGeneratorFor(dimId);
        return gen != null && gen.isGpuActive();
    }

    /**
     * Resolves {@code FullDataSourceProviderV2.get(long pos)} through the Virtual LOD Cache +
     * sparse SQLite {@code LIGHT} overlay.
     *
     * @return a fresh {@link FullDataSourceV2} if fulfilled virtually/composited, or {@code null}
     *         to fall back cleanly to DH's standard SQLite implementation.
     */
    public FullDataSourceV2 resolveVirtualGet(FullDataSourceProviderV2 provider, long pos) {
        if (isRawSqliteReadActive()) {
            return null;
        }
        ActiveContext ctx = resolveActiveContext(provider, pos);
        if (ctx == null) {
            return null;
        }

        ctx.overlayIndex.ensureInitialized(provider.repo);
        long token = ctx.overlayIndex.getVersionedState(pos);
        byte state = SqliteOverlayIndex.unpackState(token);

        // 1. Complete LIGHT section in SQLite: serve directly from SQLite unchanged (zero GPU work)
        if (state == SqliteOverlayIndex.STATE_COMPLETE_LIGHT) {
            return null;
        }

        // 2. Absent from SQLite or known to have 0 LIGHT columns: serve pure virtual GPU section
        if (state == SqliteOverlayIndex.STATE_ABSENT || state == SqliteOverlayIndex.STATE_NO_LIGHT) {
            VirtualLodCache.CachedSection cached = fetchOrGenerateVirtual(ctx.dimId, pos, ctx.generator);
            return cached != null ? ctx.generator.materializeFullDataSource(cached, null) : null;
        }

        // 3. Present in SQLite (unknown or partial LIGHT): read raw SQLite and classify / composite
        FullDataSourceV2 sqliteDs = readRawSqlite(provider, pos);
        if (sqliteDs == null || sqliteDs.isEmpty) {
            if (sqliteDs != null) {
                sqliteDs.close();
            }
            ctx.overlayIndex.compareAndSetState(pos, token, SqliteOverlayIndex.STATE_ABSENT);
            VirtualLodCache.CachedSection cached = fetchOrGenerateVirtual(ctx.dimId, pos, ctx.generator);
            return cached != null ? ctx.generator.materializeFullDataSource(cached, null) : null;
        }

        boolean transferSqliteOwnership = false;
        try {
            int lightCols = countLightColumns(sqliteDs, null);
            if (lightCols >= SECTION_COLUMNS) {
                ctx.overlayIndex.compareAndSetState(pos, token, SqliteOverlayIndex.STATE_COMPLETE_LIGHT);
                transferSqliteOwnership = true;
                return sqliteDs;
            }
            if (lightCols == 0) {
                ctx.overlayIndex.compareAndSetState(pos, token, SqliteOverlayIndex.STATE_NO_LIGHT);
                sqliteDs.close();
                sqliteDs = null;
                VirtualLodCache.CachedSection cached = fetchOrGenerateVirtual(ctx.dimId, pos, ctx.generator);
                return cached != null ? ctx.generator.materializeFullDataSource(cached, null) : null;
            }

            // Partial LIGHT overlay: generate/fetch virtual GPU section and composite SQLite LIGHT columns on top
            ctx.overlayIndex.compareAndSetState(pos, token, SqliteOverlayIndex.STATE_PARTIAL_LIGHT);
            VirtualLodCache.CachedSection cached = fetchOrGenerateVirtual(ctx.dimId, pos, ctx.generator);
            if (cached == null) {
                transferSqliteOwnership = true;
                return sqliteDs;
            }
            FullDataSourceV2 virtualDs = ctx.generator.materializeFullDataSource(cached, null);
            if (virtualDs == null) {
                transferSqliteOwnership = true;
                return sqliteDs;
            }
            try {
                compositeLightOverlay(virtualDs, sqliteDs, null);
                return virtualDs;
            } catch (Throwable t) {
                virtualDs.close();
                throw t;
            }
        } finally {
            if (!transferSqliteOwnership && sqliteDs != null) {
                sqliteDs.close();
            }
        }
    }

    /**
     * Resolves {@code FullDataSourceProviderV2.getAdjForDirection(long pos, EDhDirection adjDir)}
     * through the Virtual LOD Cache + sparse SQLite {@code LIGHT} overlay for seamless cross-section
     * face culling and translucent water meshing.
     */
    public FullDataSourceV2 resolveVirtualGetAdj(FullDataSourceProviderV2 provider, long pos, EDhDirection adjDir) {
        if (isRawSqliteReadActive() || adjDir == null) {
            return null;
        }
        ActiveContext ctx = resolveActiveContext(provider, pos);
        if (ctx == null) {
            return null;
        }

        ctx.overlayIndex.ensureInitialized(provider.repo);
        byte state = ctx.overlayIndex.getState(pos);

        if (state == SqliteOverlayIndex.STATE_COMPLETE_LIGHT) {
            return null;
        }
        if (state == SqliteOverlayIndex.STATE_ABSENT || state == SqliteOverlayIndex.STATE_NO_LIGHT) {
            VirtualLodCache.CachedSection cached = fetchOrGenerateVirtual(ctx.dimId, pos, ctx.generator);
            return cached != null ? ctx.generator.materializeFullDataSource(cached, adjDir) : null;
        }

        FullDataSourceV2 sqliteAdj = readRawSqliteAdj(provider, pos, adjDir);
        if (sqliteAdj == null || sqliteAdj.isEmpty) {
            if (sqliteAdj != null) {
                sqliteAdj.close();
            }
            VirtualLodCache.CachedSection cached = fetchOrGenerateVirtual(ctx.dimId, pos, ctx.generator);
            return cached != null ? ctx.generator.materializeFullDataSource(cached, adjDir) : null;
        }

        boolean transferSqliteOwnership = false;
        try {
            int lightEdgeCols = countLightColumns(sqliteAdj, adjDir);
            int expectedEdgeCols = getRegionColumnCount(adjDir);
            if (lightEdgeCols >= expectedEdgeCols) {
                transferSqliteOwnership = true;
                return sqliteAdj;
            }
            if (lightEdgeCols == 0) {
                sqliteAdj.close();
                sqliteAdj = null;
                VirtualLodCache.CachedSection cached = fetchOrGenerateVirtual(ctx.dimId, pos, ctx.generator);
                return cached != null ? ctx.generator.materializeFullDataSource(cached, adjDir) : null;
            }

            VirtualLodCache.CachedSection cached = fetchOrGenerateVirtual(ctx.dimId, pos, ctx.generator);
            if (cached == null) {
                transferSqliteOwnership = true;
                return sqliteAdj;
            }
            FullDataSourceV2 virtualAdj = ctx.generator.materializeFullDataSource(cached, adjDir);
            if (virtualAdj == null) {
                transferSqliteOwnership = true;
                return sqliteAdj;
            }
            try {
                compositeLightOverlay(virtualAdj, sqliteAdj, adjDir);
                return virtualAdj;
            } catch (Throwable t) {
                virtualAdj.close();
                throw t;
            }
        } finally {
            if (!transferSqliteOwnership && sqliteAdj != null) {
                sqliteAdj.close();
            }
        }
    }

    /**
     * Called right after {@code FullDataUpdaterV2} persists a real/merged section to SQLite.
     * Updates the sparse SQLite overlay index so subsequent render reads composite the new
     * real-chunk {@code LIGHT} columns on top of the cached deterministic GPU base terrain
     * without evicting or regenerating the pure GPU base cache.
     */
    public void onSqliteDataSourceSaved(FullDataSourceProviderV2 provider, FullDataSourceV2 incoming) {
        if (provider == null || incoming == null) {
            return;
        }
        long pos = incoming.getPos();
        ProviderBinding binding = getOrCreateBinding(provider);
        if (binding == null) {
            return;
        }

        int incomingLight = countLightColumns(incoming, null);
        if (incomingLight >= SECTION_COLUMNS) {
            binding.overlayIndex.markModified(pos, SqliteOverlayIndex.STATE_COMPLETE_LIGHT);
        } else {
            // Merged with existing SQLite data; reclassify accurately on next render read
            binding.overlayIndex.markModified(pos, SqliteOverlayIndex.STATE_PRESENT_UNKNOWN);
        }
    }

    public void pinNeighborhood(FullDataSourceProviderV2 provider, long centerPos) {
        if (!isVirtualStreamingActiveForProvider(provider)) {
            return;
        }
        String dimId = resolveDimensionId(provider);
        if (dimId != null) {
            cache.pinNeighborhood(dimId, centerPos);
        }
    }

    /**
     * Pins {@code centerPos} and its 4 cardinal neighbors in {@link VirtualLodCache} AND
     * non-blockingly prefetches any missing virtual sections among all 5 positions into the GPU
     * batcher in a single wave. Eliminates the 5× sequential round-trip stall when DH's
     * {@code LodRenderSection.getAndBuildRenderData()} calls {@code get(center)} followed by 4
     * sequential {@code getAdjForDirection()} calls (most noticeable when zooming into Detail 0).
     *
     * @return {@code true} if the neighborhood was pinned (caller must pair with {@link #unpinNeighborhood}).
     */
    public boolean pinAndPrefetchNeighborhood(FullDataSourceProviderV2 provider, long centerPos) {
        ActiveContext ctx = resolveActiveContext(provider, centerPos);
        if (ctx == null) {
            return false;
        }
        cache.pinNeighborhood(ctx.dimId, centerPos);
        try {
            ctx.overlayIndex.ensureInitialized(provider.repo);
            prefetchVirtualIfNeeded(ctx, centerPos);
            for (EDhDirection dir : EDhDirection.CARDINAL_COMPASS) {
                prefetchVirtualIfNeeded(ctx, DhSectionPos.getAdjacentPos(centerPos, dir));
            }
        } catch (Throwable ignored) {
            // Prefetch is best-effort; foreground get()/getAdjForDirection() will still resolve cleanly
        }
        return true;
    }

    private void prefetchVirtualIfNeeded(ActiveContext ctx, long pos) {
        byte state = ctx.overlayIndex.getState(pos);
        // Only prefetch positions known to need virtual GPU terrain (never waste GPU work on
        // COMPLETE_LIGHT or unclassified PRESENT_UNKNOWN SQLite sections).
        if (state != SqliteOverlayIndex.STATE_ABSENT
                && state != SqliteOverlayIndex.STATE_NO_LIGHT
                && state != SqliteOverlayIndex.STATE_PARTIAL_LIGHT) {
            return;
        }
        if (cache.containsOrInFlight(ctx.dimId, pos)) {
            return;
        }
        cache.getOrCompute(ctx.dimId, pos, () -> ctx.generator.generateVirtualSectionAsync(pos));
    }

    public void unpinNeighborhood(FullDataSourceProviderV2 provider, long centerPos) {
        String dimId = resolveDimensionId(provider);
        if (dimId != null) {
            cache.unpinNeighborhood(dimId, centerPos);
        }
    }

    public void unregisterProvider(FullDataSourceProviderV2 provider) {
        if (provider != null) {
            bindings.remove(provider);
        }
    }

    public void clearOverlayIndexForProvider(FullDataSourceProviderV2 provider) {
        if (provider == null) {
            return;
        }
        ProviderBinding binding = bindings.get(provider);
        if (binding != null) {
            binding.overlayIndex.clear();
        }
    }

    public void clearDimension(String dimId) {
        if (dimId == null) {
            return;
        }
        cache.clearDimension(dimId);
        bindings.entrySet().removeIf(e -> dimId.equals(e.getValue().dimId));
    }

    public void clearCacheForDimension(String dimId) {
        if (dimId != null) {
            cache.clearDimension(dimId);
        }
    }

    public void clearCacheOnly() {
        cache.clearAll();
    }

    public void clearAll() {
        cache.clearAll();
        cache.resetStats();
        bindings.clear();
    }

    public boolean isCompleteLightInSqlite(FullDataSourceProviderV2 provider, long pos) {
        if (provider == null) {
            return false;
        }
        ProviderBinding binding = bindings.get(provider);
        if (binding == null) {
            return false;
        }
        return binding.overlayIndex.getState(pos) == SqliteOverlayIndex.STATE_COMPLETE_LIGHT;
    }

    public int getActiveOverlayKeyCount(String dimIdOrNull) {
        int total = 0;
        for (ProviderBinding b : bindings.values()) {
            if (dimIdOrNull == null || dimIdOrNull.equals(b.dimId)) {
                total += b.overlayIndex.getActiveOverlayKeyCount();
            }
        }
        return total;
    }

    /**
     * Formats the diagnostic status line shown in {@code /dhp status} and F3 debug overlay:
     * {@code Virtual LOD: ON (X sections / Y MB, Z% hit rate, N SQLite overlay keys)}.
     */
    public String formatStatusLine(String dimIdOrNull) {
        DhParallelismConfig cfg = manager.getConfig();
        if (!cfg.enabled) {
            return "Virtual LOD: PAUSED (GPU generation disabled)";
        }
        int sections = dimIdOrNull != null ? cache.getEntryCount(dimIdOrNull) : cache.getEntryCount();
        double mb = cache.getTotalMb();
        double hitRate = cache.getHitRatePercent();
        int overlayKeys = getActiveOverlayKeyCount(dimIdOrNull);
        return String.format(
                Locale.ROOT,
                "Virtual LOD: ON (%,d sections / %.1f MB, %.0f%% hit rate, %,d SQLite overlay keys)",
                sections, mb, hitRate, overlayKeys
        );
    }

    /**
     * Composites all {@code LIGHT} columns from {@code sqliteOverlay} bit-for-bit on top of
     * {@code virtualBase}, remapping block/biome palette IDs cleanly while preserving virtual
     * {@code FEATURES} columns for all non-{@code LIGHT} columns.
     *
     * @param virtualBase   fresh virtual GPU {@link FullDataSourceV2} (mutated in-place)
     * @param sqliteOverlay SQLite {@link FullDataSourceV2} containing partial real {@code LIGHT} columns
     * @param adjDir        {@code null} for full 64×64 section, or cardinal direction for a 64-column edge strip
     * @return number of columns overwritten with SQLite {@code LIGHT} data
     */
    public static int compositeLightOverlay(
            FullDataSourceV2 virtualBase,
            FullDataSourceV2 sqliteOverlay,
            EDhDirection adjDir
    ) {
        if (virtualBase == null || sqliteOverlay == null || sqliteOverlay.isEmpty) {
            return 0;
        }
        int minX = 0;
        int maxX = SECTION_WIDTH;
        int minZ = 0;
        int maxZ = SECTION_WIDTH;
        if (adjDir != null) {
            long enc = FullDataMinMaxPosUtil.getEncodedMinMaxPos(adjDir);
            minX = FullDataMinMaxPosUtil.getAdjMinX(enc);
            maxX = FullDataMinMaxPosUtil.getAdjMaxX(enc);
            minZ = FullDataMinMaxPosUtil.getAdjMinZ(enc);
            maxZ = FullDataMinMaxPosUtil.getAdjMaxZ(enc);
        }

        byte lightStep = EDhApiWorldGenerationStep.LIGHT.value;
        ByteArrayList srcSteps = sqliteOverlay.columnGenerationSteps;
        if (srcSteps == null || srcSteps.size() < SECTION_COLUMNS) {
            return 0;
        }

        boolean anyLight = false;
        outer:
        for (int relX = minX; relX < maxX; relX++) {
            int colBase = relX * SECTION_WIDTH;
            for (int relZ = minZ; relZ < maxZ; relZ++) {
                int colIdx = colBase + relZ;
                if (srcSteps.getByte(colIdx) >= lightStep) {
                    LongArrayList srcCol = sqliteOverlay.dataPoints[colIdx];
                    if (srcCol != null && !srcCol.isEmpty()) {
                        anyLight = true;
                        break outer;
                    }
                }
            }
        }
        if (!anyLight) {
            return 0;
        }

        int[] remappedIds = virtualBase.mapping.mergeAndReturnRemappedEntityIds(sqliteOverlay.mapping);
        ByteArrayList dstSteps = virtualBase.columnGenerationSteps;
        ByteArrayList srcComp = sqliteOverlay.columnWorldCompressionMode;
        ByteArrayList dstComp = virtualBase.columnWorldCompressionMode;
        int overwritten = 0;

        for (int relX = minX; relX < maxX; relX++) {
            int colBase = relX * SECTION_WIDTH;
            for (int relZ = minZ; relZ < maxZ; relZ++) {
                int colIdx = colBase + relZ;
                byte stepVal = srcSteps.getByte(colIdx);
                if (stepVal < lightStep) {
                    continue;
                }
                LongArrayList srcCol = sqliteOverlay.dataPoints[colIdx];
                if (srcCol == null || srcCol.isEmpty()) {
                    continue;
                }

                int runCount = srcCol.size();
                LongArrayList dstCol = virtualBase.dataPoints[colIdx];
                if (dstCol == null) {
                    dstCol = new LongArrayList(runCount);
                    virtualBase.dataPoints[colIdx] = dstCol;
                } else {
                    dstCol.clear();
                }
                for (int r = 0; r < runCount; r++) {
                    dstCol.add(FullDataPointUtil.remap(remappedIds, srcCol.getLong(r)));
                }

                dstSteps.set(colIdx, stepVal);
                if (srcComp != null && dstComp != null && colIdx < srcComp.size() && colIdx < dstComp.size()) {
                    dstComp.set(colIdx, srcComp.getByte(colIdx));
                }
                overwritten++;
            }
        }

        if (overwritten > 0) {
            virtualBase.isEmpty = false;
        }
        return overwritten;
    }

    /**
     * Unpacks an immutable {@link VirtualLodCache.CachedSection} into {@code target} using explicit
     * block and biome wrapper palettes. Shared by tests and direct-materialization paths.
     */
    public static void unpackCachedSectionDirect(
            VirtualLodCache.CachedSection cached,
            FullDataSourceV2 target,
            IBlockStateWrapper[] blocks,
            IBiomeWrapper[] biomes,
            EDhDirection adjDir
    ) {
        if (adjDir != null && cached.hasFastEdge(adjDir)) {
            long enc = FullDataMinMaxPosUtil.getEncodedMinMaxPos(adjDir);
            int minX = FullDataMinMaxPosUtil.getAdjMinX(enc);
            int maxX = FullDataMinMaxPosUtil.getAdjMaxX(enc);
            int minZ = FullDataMinMaxPosUtil.getAdjMinZ(enc);
            int maxZ = FullDataMinMaxPosUtil.getAdjMaxZ(enc);
            int dirIdx = VirtualLodCache.CachedSection.cardinalEdgeIndex(adjDir);
            byte[] edgeRaw = cached.decompressEdgesToScratch();
            int totalEdgeRuns = cached.getTotalEdgeRuns();
            int runIndex = cached.getEdgeRunStart(dirIdx);
            int w0Base = VirtualLodCache.EDGE_RING_COLUMNS;
            int w1Base = VirtualLodCache.EDGE_RING_COLUMNS + totalEdgeRuns * 4;
            int countBase = dirIdx * VirtualLodCache.EDGE_STRIP_COLUMNS;
            boolean horizontalRow = (maxZ - minZ == 1);

            int blockPaletteSize = blocks.length;
            int biomePaletteSize = biomes.length;
            int[] pairCache = new int[Math.max(1, blockPaletteSize * biomePaletteSize)];
            Arrays.fill(pairCache, -1);

            FullDataPointIdMap mapping = target.mapping;
            LongArrayList[] dataPoints = target.dataPoints;
            ByteArrayList genSteps = target.columnGenerationSteps;
            ByteArrayList compModes = target.columnWorldCompressionMode;
            byte stepByte = EDhApiWorldGenerationStep.FEATURES.value;
            byte compByte = EDhApiWorldCompressionMode.MERGE_SAME_BLOCKS.value;

            for (int i = 0; i < SECTION_WIDTH; i++) {
                int runCount = edgeRaw[countBase + i] & 0xFF;
                if (runCount <= 0) {
                    continue;
                }
                int relX = horizontalRow ? (minX + i) : minX;
                int relZ = horizontalRow ? minZ : (minZ + i);
                int colIdx = relX * SECTION_WIDTH + relZ;
                LongArrayList col = dataPoints[colIdx];
                if (col == null) {
                    col = new LongArrayList(runCount);
                    dataPoints[colIdx] = col;
                } else {
                    col.clear();
                }
                for (int r = 0; r < runCount; r++) {
                    int off = (runIndex + r) * 4;
                    int w0 = VirtualLodCache.CachedSection.readIntLE(edgeRaw, w0Base + off);
                    int w1 = VirtualLodCache.CachedSection.readIntLE(edgeRaw, w1Base + off);
                    int botRel = w0 & 0xFFF;
                    int topRel = (w0 >>> 12) & 0xFFF;
                    int height = topRel - botRel;
                    int skyLight = (w0 >>> 24) & 0xF;
                    int blkLight = (w0 >>> 28) & 0xF;
                    int blockId = w1 & 0xFFFF;
                    int biomeId = (w1 >>> 16) & 0xFFFF;
                    if (blockId >= blockPaletteSize) blockId = 0;
                    if (biomeId >= biomePaletteSize) biomeId = 0;
                    int pairKey = blockId * biomePaletteSize + biomeId;
                    int dhId = pairCache[pairKey];
                    if (dhId < 0) {
                        dhId = mapping.addIfNotPresentAndGetId(biomes[biomeId], blocks[blockId]);
                        pairCache[pairKey] = dhId;
                    }
                    long packed = (dhId & 0x7FFFFFFFL)
                            | ((height & 0xFFFL) << 32)
                            | ((botRel & 0xFFFL) << 44)
                            | ((skyLight & 0xFL) << 56)
                            | ((blkLight & 0xFL) << 60);
                    col.add(packed);
                }
                genSteps.set(colIdx, stepByte);
                compModes.set(colIdx, compByte);
                runIndex += runCount;
            }
            target.isEmpty = false;
            return;
        }

        byte[] raw = cached.decompressToScratch();
        int minX = 0;
        int maxX = SECTION_WIDTH;
        int minZ = 0;
        int maxZ = SECTION_WIDTH;
        if (adjDir != null) {
            long enc = FullDataMinMaxPosUtil.getEncodedMinMaxPos(adjDir);
            minX = FullDataMinMaxPosUtil.getAdjMinX(enc);
            maxX = FullDataMinMaxPosUtil.getAdjMaxX(enc);
            minZ = FullDataMinMaxPosUtil.getAdjMinZ(enc);
            maxZ = FullDataMinMaxPosUtil.getAdjMaxZ(enc);
        }

        int blockPaletteSize = blocks.length;
        int biomePaletteSize = biomes.length;
        int[] pairCache = new int[Math.max(1, blockPaletteSize * biomePaletteSize)];
        Arrays.fill(pairCache, -1);

        FullDataPointIdMap mapping = target.mapping;
        LongArrayList[] dataPoints = target.dataPoints;
        ByteArrayList genSteps = target.columnGenerationSteps;
        ByteArrayList compModes = target.columnWorldCompressionMode;
        byte stepByte = EDhApiWorldGenerationStep.FEATURES.value;
        byte compByte = EDhApiWorldCompressionMode.MERGE_SAME_BLOCKS.value;

        int w0Base = VirtualLodCache.SECTION_COLUMNS;
        int w1Base = VirtualLodCache.SECTION_COLUMNS + cached.getTotalRuns() * 4;
        int runIndex = 0;

        for (int relZ = 0; relZ < SECTION_WIDTH; relZ++) {
            int rowBase = relZ * SECTION_WIDTH;
            boolean zInRange = (relZ >= minZ && relZ < maxZ);
            for (int relX = 0; relX < SECTION_WIDTH; relX++) {
                int runCount = raw[rowBase + relX] & 0xFF;
                if (runCount <= 0) {
                    continue;
                }
                if (zInRange && relX >= minX && relX < maxX) {
                    int colIdx = relX * SECTION_WIDTH + relZ;
                    LongArrayList col = dataPoints[colIdx];
                    if (col == null) {
                        col = new LongArrayList(runCount);
                        dataPoints[colIdx] = col;
                    } else {
                        col.clear();
                    }

                    for (int r = 0; r < runCount; r++) {
                        int off = (runIndex + r) * 4;
                        int w0 = VirtualLodCache.CachedSection.readIntLE(raw, w0Base + off);
                        int w1 = VirtualLodCache.CachedSection.readIntLE(raw, w1Base + off);

                        int botRel = w0 & 0xFFF;
                        int topRel = (w0 >>> 12) & 0xFFF;
                        int height = topRel - botRel;
                        int skyLight = (w0 >>> 24) & 0xF;
                        int blkLight = (w0 >>> 28) & 0xF;

                        int blockId = w1 & 0xFFFF;
                        int biomeId = (w1 >>> 16) & 0xFFFF;
                        if (blockId >= blockPaletteSize) blockId = 0;
                        if (biomeId >= biomePaletteSize) biomeId = 0;

                        int pairKey = blockId * biomePaletteSize + biomeId;
                        int dhId = pairCache[pairKey];
                        if (dhId < 0) {
                            dhId = mapping.addIfNotPresentAndGetId(biomes[biomeId], blocks[blockId]);
                            pairCache[pairKey] = dhId;
                        }

                        long packed = (dhId & 0x7FFFFFFFL)
                                | ((height & 0xFFFL) << 32)
                                | ((botRel & 0xFFFL) << 44)
                                | ((skyLight & 0xFL) << 56)
                                | ((blkLight & 0xFL) << 60);
                        col.add(packed);
                    }

                    genSteps.set(colIdx, stepByte);
                    compModes.set(colIdx, compByte);
                }
                runIndex += runCount;
            }
        }
        target.isEmpty = false;
    }

    public static boolean hasAnyLightColumn(FullDataSourceV2 ds) {
        return countLightColumns(ds, null) > 0;
    }

    public static int countLightColumns(FullDataSourceV2 ds, EDhDirection adjDir) {
        if (ds == null || ds.isEmpty || ds.columnGenerationSteps == null || ds.columnGenerationSteps.size() < SECTION_COLUMNS) {
            return 0;
        }
        int minX = 0;
        int maxX = SECTION_WIDTH;
        int minZ = 0;
        int maxZ = SECTION_WIDTH;
        if (adjDir != null) {
            long enc = FullDataMinMaxPosUtil.getEncodedMinMaxPos(adjDir);
            minX = FullDataMinMaxPosUtil.getAdjMinX(enc);
            maxX = FullDataMinMaxPosUtil.getAdjMaxX(enc);
            minZ = FullDataMinMaxPosUtil.getAdjMinZ(enc);
            maxZ = FullDataMinMaxPosUtil.getAdjMaxZ(enc);
        }

        byte lightStep = EDhApiWorldGenerationStep.LIGHT.value;
        int count = 0;
        for (int relX = minX; relX < maxX; relX++) {
            int colBase = relX * SECTION_WIDTH;
            for (int relZ = minZ; relZ < maxZ; relZ++) {
                int colIdx = colBase + relZ;
                if (ds.columnGenerationSteps.getByte(colIdx) >= lightStep) {
                    LongArrayList col = ds.dataPoints[colIdx];
                    if (col != null && !col.isEmpty()) {
                        count++;
                    }
                }
            }
        }
        return count;
    }

    private static int getRegionColumnCount(EDhDirection adjDir) {
        if (adjDir == null) {
            return SECTION_COLUMNS;
        }
        long enc = FullDataMinMaxPosUtil.getEncodedMinMaxPos(adjDir);
        int dx = FullDataMinMaxPosUtil.getAdjMaxX(enc) - FullDataMinMaxPosUtil.getAdjMinX(enc);
        int dz = FullDataMinMaxPosUtil.getAdjMaxZ(enc) - FullDataMinMaxPosUtil.getAdjMinZ(enc);
        return Math.max(0, dx * dz);
    }

    private VirtualLodCache.CachedSection fetchOrGenerateVirtual(String dimId, long pos, GpuLodWorldGenerator generator) {
        // Retry once if an in-flight future was completed with null due to a transient cache clear
        // while the generator is still active, preventing permanent 0-vertex empty LOD holes.
        for (int attempt = 0; attempt < 2; attempt++) {
            if (!generator.isGpuActive()) {
                return null;
            }
            CompletableFuture<VirtualLodCache.CachedSection> fut = cache.getOrCompute(
                    dimId, pos, () -> generator.generateVirtualSectionAsync(pos));
            try {
                VirtualLodCache.CachedSection section = fut.get(VIRTUAL_GEN_TIMEOUT_SECONDS, TimeUnit.SECONDS);
                if (section != null) {
                    return section;
                }
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                return null;
            } catch (TimeoutException e) {
                DhParallelismMod.LOGGER.warn("Timed out waiting for virtual GPU section {} in {}",
                        DhSectionPos.toString(pos), dimId);
                return null;
            } catch (ExecutionException e) {
                DhParallelismMod.LOGGER.warn("Error generating virtual GPU section {} in {}: {}",
                        DhSectionPos.toString(pos), dimId, e.getCause() != null ? e.getCause().getMessage() : e.getMessage());
                return null;
            }
        }
        return null;
    }

    private static FullDataSourceV2 readRawSqlite(FullDataSourceProviderV2 provider, long pos) {
        enterRawSqliteRead();
        try {
            return provider.get(pos);
        } finally {
            exitRawSqliteRead();
        }
    }

    private static FullDataSourceV2 readRawSqliteAdj(FullDataSourceProviderV2 provider, long pos, EDhDirection adjDir) {
        enterRawSqliteRead();
        try {
            return provider.getAdjForDirection(pos, adjDir);
        } finally {
            exitRawSqliteRead();
        }
    }

    private ActiveContext resolveActiveContext(FullDataSourceProviderV2 provider, long pos) {
        DhParallelismConfig cfg = manager.getConfig();
        if (provider == null || !cfg.enabled) {
            return null;
        }
        byte dataDetail = (byte) (DhSectionPos.getDetailLevel(pos) - DhSectionPos.SECTION_MINIMUM_DETAIL_LEVEL);
        if (dataDetail < 0 || dataDetail > DhParallelismConfig.MAX_SUPPORTED_DETAIL_LEVEL) {
            return null;
        }

        ProviderBinding binding = getOrCreateBinding(provider);
        if (binding == null) {
            return null;
        }
        GpuLodWorldGenerator gen = manager.getVirtualGeneratorFor(binding.dimId);
        if (gen == null || !gen.isGpuActive()) {
            return null;
        }
        return new ActiveContext(binding.dimId, gen, binding.overlayIndex);
    }

    private ProviderBinding getOrCreateBinding(FullDataSourceProviderV2 provider) {
        ProviderBinding existing = bindings.get(provider);
        if (existing != null) {
            return existing;
        }
        String dimId = resolveDimensionId(provider);
        if (dimId == null) {
            return null;
        }
        return bindings.computeIfAbsent(provider, p -> new ProviderBinding(dimId, new SqliteOverlayIndex()));
    }

    public static String resolveDimensionId(FullDataSourceProviderV2 provider) {
        if (!(provider instanceof FullDataSourceProviderAccess access)) {
            return null;
        }
        ILevelWrapper wrapper = access.dhParallelism$getLevelWrapper();
        return resolveDimensionId(wrapper);
    }

    public static String resolveDimensionId(IDhApiLevelWrapper wrapper) {
        if (wrapper == null) {
            return null;
        }
        try {
            Object raw = wrapper.getWrappedMcObject();
            if (raw instanceof Level mcLevel) {
                return mcLevel.dimension().identifier().toString();
            }
            String name = wrapper.getDimensionName();
            if (name != null && !name.isBlank()) {
                return normalizeDimensionName(name);
            }
        } catch (Throwable ignored) {
        }
        return null;
    }

    private static String normalizeDimensionName(String raw) {
        String lower = raw.trim().toLowerCase(Locale.ROOT);
        if (lower.contains(":")) {
            return lower;
        }
        return switch (lower) {
            case "overworld" -> "minecraft:overworld";
            case "the_nether", "nether", "dim-1" -> "minecraft:the_nether";
            case "the_end", "end", "dim1" -> "minecraft:the_end";
            default -> "minecraft:" + lower;
        };
    }

    /**
     * Convenience static accessors used by DH mixins.
     */
    public static VirtualLodService getInstance() {
        WorldGeneratorManager mgr = DhParallelismMod.getManager();
        return mgr != null ? mgr.getVirtualLodService() : null;
    }
}
