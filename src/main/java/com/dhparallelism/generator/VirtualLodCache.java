package com.dhparallelism.generator;

import DistantHorizons.libraries.jpountz.lz4.LZ4Compressor;
import DistantHorizons.libraries.jpountz.lz4.LZ4Factory;
import DistantHorizons.libraries.jpountz.lz4.LZ4FastDecompressor;
import com.seibel.distanthorizons.core.dataObjects.fullData.sources.FullDataSourceV2;
import com.seibel.distanthorizons.core.enums.EDhDirection;
import com.seibel.distanthorizons.core.pos.DhSectionPos;
import com.seibel.distanthorizons.core.sql.dto.util.FullDataMinMaxPosUtil;

import java.lang.ref.SoftReference;
import java.nio.IntBuffer;
import java.util.Arrays;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.locks.ReentrantLock;
import java.util.function.Supplier;

/**
 * Compact, thread-safe, dimension-partitioned in-memory cache of immutable GPU-generated LOD
 * sections for Stateless / Zero-SQLite Virtual LOD Streaming.
 *
 * <p>Key design invariants:
 * <ul>
 *   <li><b>Never caches mutable {@link FullDataSourceV2} instances:</b> stores compact SoA + LZ4
 *       immutable {@link CachedSection} payloads (~15–35 KB per 64×64 section) and materializes
 *       fresh {@link FullDataSourceV2} instances on demand.</li>
 *   <li><b>Single-flight deduplication:</b> concurrent threads requesting the same missing
 *       {@code (dimId, pos)} share one {@link CompletableFuture} and trigger exactly ONE GPU job.</li>
 *   <li><b>Memory-bounded LRU with active-neighborhood pinning:</b> evicts least-recently-used
 *       unpinned sections when exceeding {@code maxBytes}, never evicting a section or its 4
 *       cardinal neighbors while {@code LodRenderSection} is actively building a mesh.</li>
 * </ul>
 */
public final class VirtualLodCache {
    public static final int SECTION_WIDTH = FullDataSourceV2.WIDTH; // 64
    public static final int SECTION_COLUMNS = SECTION_WIDTH * SECTION_WIDTH; // 4096
    private static final int MAX_ANCESTOR_DETAIL = 18;
    private static final int ENTRY_OVERHEAD_BYTES = 128;

    private static final LZ4Compressor LZ4_COMPRESSOR;
    private static final LZ4FastDecompressor LZ4_DECOMPRESSOR;

    static {
        LZ4Compressor comp = null;
        LZ4FastDecompressor decomp = null;
        try {
            LZ4Factory factory = LZ4Factory.fastestInstance();
            comp = factory.fastCompressor();
            decomp = factory.fastDecompressor();
        } catch (Throwable ignored) {
            // Fall back cleanly to uncompressed compact SoA payloads
        }
        LZ4_COMPRESSOR = comp;
        LZ4_DECOMPRESSOR = decomp;
    }

    private static final int INITIAL_SCRATCH_BYTES = SECTION_COLUMNS + SECTION_COLUMNS * 16 * 8;
    public static final int EDGE_STRIP_COLUMNS = SECTION_WIDTH; // 64
    public static final int EDGE_RING_COLUMNS = EDGE_STRIP_COLUMNS * 4; // 256 (N, S, E, W)
    private static final int INITIAL_EDGE_SCRATCH_BYTES = EDGE_RING_COLUMNS + EDGE_RING_COLUMNS * 16 * 8;

    private static final EDhDirection[] CARDINAL_DIRS = {
            EDhDirection.NORTH, EDhDirection.SOUTH, EDhDirection.EAST, EDhDirection.WEST
    };
    private static final int[] EDGE_MIN_X = new int[4];
    private static final int[] EDGE_MAX_X = new int[4];
    private static final int[] EDGE_MIN_Z = new int[4];
    private static final int[] EDGE_MAX_Z = new int[4];

    static {
        for (int d = 0; d < 4; d++) {
            long enc = FullDataMinMaxPosUtil.getEncodedMinMaxPos(CARDINAL_DIRS[d]);
            EDGE_MIN_X[d] = FullDataMinMaxPosUtil.getAdjMinX(enc);
            EDGE_MAX_X[d] = FullDataMinMaxPosUtil.getAdjMaxX(enc);
            EDGE_MIN_Z[d] = FullDataMinMaxPosUtil.getAdjMinZ(enc);
            EDGE_MAX_Z[d] = FullDataMinMaxPosUtil.getAdjMaxZ(enc);
        }
    }

    private static final ThreadLocal<SoftReference<byte[]>> PACK_RAW_SCRATCH = new ThreadLocal<>();
    private static final ThreadLocal<SoftReference<byte[]>> PACK_COMP_SCRATCH = new ThreadLocal<>();
    private static final ThreadLocal<SoftReference<byte[]>> DECOMPRESS_SCRATCH = new ThreadLocal<>();
    private static final ThreadLocal<SoftReference<byte[]>> EDGE_RAW_SCRATCH = new ThreadLocal<>();
    private static final ThreadLocal<SoftReference<byte[]>> EDGE_DECOMPRESS_SCRATCH = new ThreadLocal<>();

    /**
     * Immutable, compact GPU RLE section payload stored in SoA layout:
     * <pre>
     *   [0 .. 4095]                           : byte[4096] runCounts in (relZ * 64 + relX) order
     *   [4096 .. 4096 + 4*totalRuns - 1]      : int[totalRuns] w0 (little-endian)
     *   [4096 + 4*totalRuns .. + 8*totalRuns] : int[totalRuns] w1 (little-endian)
     * </pre>
     * LZ4-compressed when compression saves space (~15–35 KB typical per 64×64 section).
     *
     * <p>Also stores a tiny (~1.5–2 KB) LZ4-compressed 4-edge ring (NORTH, SOUTH, EAST, WEST =
     * 256 border columns) so Distant Horizons' 4 cardinal {@code getAdjForDirection()} calls
     * unpack in ~12–15 µs instead of decompressing the entire 152 KB section and scanning 4,096
     * columns.</p>
     */
    public static final class CachedSection {
        private final long pos;
        private final int totalRuns;
        private final int uncompressedBytes;
        private final byte[] payload;
        private final boolean compressed;
        private final int totalEdgeRuns;
        private final int edgeUncompressedBytes;
        private final byte[] edgePayload;
        private final boolean edgeCompressed;
        private final int edgeStart0;
        private final int edgeStart1;
        private final int edgeStart2;
        private final int edgeStart3;
        private final int estimatedBytes;

        private CachedSection(
                long pos,
                int totalRuns,
                int uncompressedBytes,
                byte[] payload,
                boolean compressed,
                int totalEdgeRuns,
                int edgeUncompressedBytes,
                byte[] edgePayload,
                boolean edgeCompressed,
                int edgeStart0,
                int edgeStart1,
                int edgeStart2,
                int edgeStart3
        ) {
            this.pos = pos;
            this.totalRuns = totalRuns;
            this.uncompressedBytes = uncompressedBytes;
            this.payload = payload;
            this.compressed = compressed;
            this.totalEdgeRuns = totalEdgeRuns;
            this.edgeUncompressedBytes = edgeUncompressedBytes;
            this.edgePayload = edgePayload;
            this.edgeCompressed = edgeCompressed;
            this.edgeStart0 = edgeStart0;
            this.edgeStart1 = edgeStart1;
            this.edgeStart2 = edgeStart2;
            this.edgeStart3 = edgeStart3;
            this.estimatedBytes = payload.length + (edgePayload != null ? edgePayload.length : 0) + ENTRY_OVERHEAD_BYTES;
        }

        public static int cardinalEdgeIndex(EDhDirection dir) {
            if (dir == null) return -1;
            return switch (dir) {
                case NORTH -> 0;
                case SOUTH -> 1;
                case EAST -> 2;
                case WEST -> 3;
                default -> -1;
            };
        }

        public boolean hasFastEdge(EDhDirection dir) {
            return edgePayload != null && cardinalEdgeIndex(dir) >= 0;
        }

        public int getTotalEdgeRuns() {
            return totalEdgeRuns;
        }

        public int getEdgeRunStart(int dirIdx) {
            return switch (dirIdx) {
                case 0 -> edgeStart0;
                case 1 -> edgeStart1;
                case 2 -> edgeStart2;
                case 3 -> edgeStart3;
                default -> 0;
            };
        }

        /**
         * Decompresses only the compact 256-column 4-edge ring (~1.5–2 KB LZ4 -> ~9 KB) into a
         * thread-local scratch buffer (zero heap allocation, ~2 µs).
         */
        public byte[] decompressEdgesToScratch() {
            if (!edgeCompressed) {
                return edgePayload;
            }
            byte[] dst = ensureEdgeScratch(EDGE_DECOMPRESS_SCRATCH, edgeUncompressedBytes);
            LZ4_DECOMPRESSOR.decompress(edgePayload, 0, dst, 0, edgeUncompressedBytes);
            return dst;
        }

        public long getPos() {
            return pos;
        }

        public int getTotalRuns() {
            return totalRuns;
        }

        public int getUncompressedBytes() {
            return uncompressedBytes;
        }

        public int getPayloadBytes() {
            return payload.length;
        }

        public int getEstimatedBytes() {
            return estimatedBytes;
        }

        public boolean isCompressed() {
            return compressed;
        }

        /**
         * Decompresses this section's SoA payload into a thread-local scratch buffer (zero heap
         * allocation on the hot path). Callers must consume the returned buffer before calling
         * {@code decompressToScratch()} again on the same thread.
         */
        public byte[] decompressToScratch() {
            if (!compressed) {
                return payload;
            }
            byte[] dst = ensureScratch(DECOMPRESS_SCRATCH, uncompressedBytes);
            LZ4_DECOMPRESSOR.decompress(payload, 0, dst, 0, uncompressedBytes);
            return dst;
        }

        /**
         * Packs a single 64×64 GPU tile directly from a persistently-mapped Vulkan {@link IntBuffer}.
         */
        public static CachedSection packFromVulkanOutput(
                long pos,
                IntBuffer output,
                int tileIntOffset,
                int intsPerCol,
                int maxRuns
        ) {
            int totalRuns = 0;
            for (int c = 0; c < SECTION_COLUMNS; c++) {
                int rc = output.get(tileIntOffset + c * intsPerCol);
                if (rc > 0) {
                    if (rc > maxRuns) rc = maxRuns;
                    totalRuns += rc;
                }
            }

            int rawBytes = SECTION_COLUMNS + totalRuns * 8;
            byte[] raw = ensureScratch(PACK_RAW_SCRATCH, rawBytes);
            int w0Cursor = SECTION_COLUMNS;
            int w1Cursor = SECTION_COLUMNS + totalRuns * 4;

            for (int c = 0; c < SECTION_COLUMNS; c++) {
                int base = tileIntOffset + c * intsPerCol;
                int rc = output.get(base);
                if (rc <= 0) {
                    raw[c] = 0;
                    continue;
                }
                if (rc > maxRuns) rc = maxRuns;
                raw[c] = (byte) rc;
                for (int r = 0; r < rc; r++) {
                    int w0 = output.get(base + 1 + r * 2);
                    int w1 = output.get(base + 2 + r * 2);
                    writeIntLE(raw, w0Cursor, w0);
                    writeIntLE(raw, w1Cursor, w1);
                    w0Cursor += 4;
                    w1Cursor += 4;
                }
            }

            return compressOrCopy(pos, totalRuns, raw, rawBytes);
        }

        /**
         * Packs a single 64×64 GPU tile from a raw {@code int[]} snapshot (used by tests and standalone paths).
         */
        public static CachedSection packFromRawIntArray(
                long pos,
                int[] rawOutput,
                int tileIntOffset,
                int intsPerCol,
                int maxRuns
        ) {
            int totalRuns = 0;
            for (int c = 0; c < SECTION_COLUMNS; c++) {
                int rc = rawOutput[tileIntOffset + c * intsPerCol];
                if (rc > 0) {
                    if (rc > maxRuns) rc = maxRuns;
                    totalRuns += rc;
                }
            }

            int rawBytes = SECTION_COLUMNS + totalRuns * 8;
            byte[] raw = ensureScratch(PACK_RAW_SCRATCH, rawBytes);
            int w0Cursor = SECTION_COLUMNS;
            int w1Cursor = SECTION_COLUMNS + totalRuns * 4;

            for (int c = 0; c < SECTION_COLUMNS; c++) {
                int base = tileIntOffset + c * intsPerCol;
                int rc = rawOutput[base];
                if (rc <= 0) {
                    raw[c] = 0;
                    continue;
                }
                if (rc > maxRuns) rc = maxRuns;
                raw[c] = (byte) rc;
                for (int r = 0; r < rc; r++) {
                    int w0 = rawOutput[base + 1 + r * 2];
                    int w1 = rawOutput[base + 2 + r * 2];
                    writeIntLE(raw, w0Cursor, w0);
                    writeIntLE(raw, w1Cursor, w1);
                    w0Cursor += 4;
                    w1Cursor += 4;
                }
            }

            return compressOrCopy(pos, totalRuns, raw, rawBytes);
        }

        private static CachedSection compressOrCopy(long pos, int totalRuns, byte[] raw, int rawBytes) {
            byte[] payload;
            boolean compressed = false;
            if (LZ4_COMPRESSOR != null && LZ4_DECOMPRESSOR != null && rawBytes > 64) {
                int maxDestLen = LZ4_COMPRESSOR.maxCompressedLength(rawBytes);
                byte[] compScratch = ensureScratch(PACK_COMP_SCRATCH, maxDestLen);
                int compLen = LZ4_COMPRESSOR.compress(raw, 0, rawBytes, compScratch, 0, maxDestLen);
                if (compLen > 0 && compLen < rawBytes) {
                    payload = Arrays.copyOf(compScratch, compLen);
                    compressed = true;
                } else {
                    payload = Arrays.copyOf(raw, rawBytes);
                }
            } else {
                payload = Arrays.copyOf(raw, rawBytes);
            }

            // Build compact 4-edge ring (N, S, E, W = 256 columns) while `raw` is hot in L1 cache.
            // Uses FullDataMinMaxPosUtil coordinates so edge extraction matches DH 100% bit-for-bit.
            int[] colSrcRunIdx = new int[EDGE_RING_COLUMNS];
            int[] colSrcRc = new int[EDGE_RING_COLUMNS];
            int runCursor = 0;
            for (int relZ = 0; relZ < SECTION_WIDTH; relZ++) {
                int rowBase = relZ * SECTION_WIDTH;
                for (int relX = 0; relX < SECTION_WIDTH; relX++) {
                    int rc = raw[rowBase + relX] & 0xFF;
                    for (int d = 0; d < 4; d++) {
                        if (relX >= EDGE_MIN_X[d] && relX < EDGE_MAX_X[d]
                                && relZ >= EDGE_MIN_Z[d] && relZ < EDGE_MAX_Z[d]) {
                            int slot = d * EDGE_STRIP_COLUMNS
                                    + ((EDGE_MAX_Z[d] - EDGE_MIN_Z[d] == 1) ? (relX - EDGE_MIN_X[d]) : (relZ - EDGE_MIN_Z[d]));
                            colSrcRunIdx[slot] = runCursor;
                            colSrcRc[slot] = rc;
                        }
                    }
                    runCursor += rc;
                }
            }

            int[] dirStarts = new int[4];
            int totalEdgeRuns = 0;
            for (int d = 0; d < 4; d++) {
                dirStarts[d] = totalEdgeRuns;
                int baseSlot = d * EDGE_STRIP_COLUMNS;
                for (int i = 0; i < EDGE_STRIP_COLUMNS; i++) {
                    totalEdgeRuns += colSrcRc[baseSlot + i];
                }
            }

            int edgeRawBytes = EDGE_RING_COLUMNS + totalEdgeRuns * 8;
            byte[] edgeRaw = ensureEdgeScratch(EDGE_RAW_SCRATCH, edgeRawBytes);
            int srcW0Base = SECTION_COLUMNS;
            int srcW1Base = SECTION_COLUMNS + totalRuns * 4;
            int dstW0Cursor = EDGE_RING_COLUMNS;
            int dstW1Cursor = EDGE_RING_COLUMNS + totalEdgeRuns * 4;

            for (int slot = 0; slot < EDGE_RING_COLUMNS; slot++) {
                int rc = colSrcRc[slot];
                edgeRaw[slot] = (byte) rc;
                if (rc > 0) {
                    int byteLen = rc * 4;
                    int srcOff = colSrcRunIdx[slot] * 4;
                    System.arraycopy(raw, srcW0Base + srcOff, edgeRaw, dstW0Cursor, byteLen);
                    System.arraycopy(raw, srcW1Base + srcOff, edgeRaw, dstW1Cursor, byteLen);
                    dstW0Cursor += byteLen;
                    dstW1Cursor += byteLen;
                }
            }

            byte[] edgePayload;
            boolean edgeCompressed = false;
            if (LZ4_COMPRESSOR != null && LZ4_DECOMPRESSOR != null && edgeRawBytes > 64) {
                int maxEdgeComp = LZ4_COMPRESSOR.maxCompressedLength(edgeRawBytes);
                byte[] compScratch = ensureScratch(PACK_COMP_SCRATCH, maxEdgeComp);
                int compLen = LZ4_COMPRESSOR.compress(edgeRaw, 0, edgeRawBytes, compScratch, 0, maxEdgeComp);
                if (compLen > 0 && compLen < edgeRawBytes) {
                    edgePayload = Arrays.copyOf(compScratch, compLen);
                    edgeCompressed = true;
                } else {
                    edgePayload = Arrays.copyOf(edgeRaw, edgeRawBytes);
                }
            } else {
                edgePayload = Arrays.copyOf(edgeRaw, edgeRawBytes);
            }

            return new CachedSection(
                    pos, totalRuns, rawBytes, payload, compressed,
                    totalEdgeRuns, edgeRawBytes, edgePayload, edgeCompressed,
                    dirStarts[0], dirStarts[1], dirStarts[2], dirStarts[3]
            );
        }

        public static int readIntLE(byte[] buf, int off) {
            return (buf[off] & 0xFF)
                    | ((buf[off + 1] & 0xFF) << 8)
                    | ((buf[off + 2] & 0xFF) << 16)
                    | ((buf[off + 3] & 0xFF) << 24);
        }

        private static void writeIntLE(byte[] buf, int off, int v) {
            buf[off] = (byte) v;
            buf[off + 1] = (byte) (v >>> 8);
            buf[off + 2] = (byte) (v >>> 16);
            buf[off + 3] = (byte) (v >>> 24);
        }

        private static byte[] ensureEdgeScratch(ThreadLocal<SoftReference<byte[]>> holder, int minLen) {
            SoftReference<byte[]> ref = holder.get();
            byte[] buf = ref != null ? ref.get() : null;
            if (buf == null || buf.length < minLen) {
                int target = buf == null
                        ? Math.max(INITIAL_EDGE_SCRATCH_BYTES, minLen)
                        : Math.max(minLen, buf.length + (buf.length >>> 1));
                buf = new byte[target];
                holder.set(new SoftReference<>(buf));
            }
            return buf;
        }

        private static byte[] ensureScratch(ThreadLocal<SoftReference<byte[]>> holder, int minLen) {
            SoftReference<byte[]> ref = holder.get();
            byte[] buf = ref != null ? ref.get() : null;
            if (buf == null || buf.length < minLen) {
                int target = buf == null
                        ? Math.max(INITIAL_SCRATCH_BYTES, minLen)
                        : Math.max(minLen, buf.length + (buf.length >>> 1));
                buf = new byte[target];
                holder.set(new SoftReference<>(buf));
            }
            return buf;
        }
    }

    private static final class CacheEntry {
        final String dimId;
        final long pos;
        final CachedSection section;
        final int bytes;
        CacheEntry prev;
        CacheEntry next;
        boolean linked;

        CacheEntry(String dimId, long pos, CachedSection section) {
            this.dimId = dimId;
            this.pos = pos;
            this.section = section;
            this.bytes = section.getEstimatedBytes();
        }
    }

    private final ConcurrentHashMap<String, ConcurrentHashMap<Long, CacheEntry>> entriesByDim = new ConcurrentHashMap<>();
    private final ConcurrentHashMap<String, ConcurrentHashMap<Long, CompletableFuture<CachedSection>>> inFlightByDim = new ConcurrentHashMap<>();
    private final ConcurrentHashMap<String, ConcurrentHashMap<Long, AtomicInteger>> pinnedByDim = new ConcurrentHashMap<>();
    private final ConcurrentHashMap<String, AtomicLong> epochByDim = new ConcurrentHashMap<>();

    private final ReentrantLock lruLock = new ReentrantLock();
    private volatile CacheEntry lruHead; // Most recently used
    private CacheEntry lruTail; // Least recently used

    private volatile long maxBytes;
    private final AtomicLong totalBytes = new AtomicLong(0L);
    private final AtomicInteger totalSections = new AtomicInteger(0);
    private final AtomicLong hits = new AtomicLong(0L);
    private final AtomicLong misses = new AtomicLong(0L);
    private final AtomicLong evictions = new AtomicLong(0L);

    public VirtualLodCache(long maxBytes) {
        this.maxBytes = Math.max(64L * 1024L, maxBytes);
    }

    public static VirtualLodCache withMemoryMb(int memoryMb) {
        int clamped = Math.max(64, Math.min(2048, memoryMb));
        return new VirtualLodCache((long) clamped * 1024L * 1024L);
    }

    public void setMaxBytes(long newMaxBytes) {
        this.maxBytes = Math.max(64L * 1024L, newMaxBytes);
        lruLock.lock();
        try {
            evictIfNeededLocked();
        } finally {
            lruLock.unlock();
        }
    }

    public void setMaxMemoryMb(int memoryMb) {
        int clamped = Math.max(64, Math.min(2048, memoryMb));
        setMaxBytes((long) clamped * 1024L * 1024L);
    }

    public long getMaxBytes() {
        return maxBytes;
    }

    /**
     * Lock-free, stat-neutral check for whether {@code (dimId, pos)} is already cached or currently
     * generating in-flight (used by neighborhood prefetching to avoid redundant work or skewed stats).
     */
    public boolean containsOrInFlight(String dimId, long pos) {
        if (dimId == null) {
            return false;
        }
        ConcurrentHashMap<Long, CacheEntry> dimMap = entriesByDim.get(dimId);
        if (dimMap != null && dimMap.containsKey(pos)) {
            return true;
        }
        ConcurrentHashMap<Long, CompletableFuture<CachedSection>> inFlightMap = inFlightByDim.get(dimId);
        return inFlightMap != null && inFlightMap.containsKey(pos);
    }

    /**
     * Looks up a cached section without triggering generation. Promotes the entry to MRU on hit.
     */
    public CachedSection getIfPresent(String dimId, long pos) {
        if (dimId == null) {
            return null;
        }
        ConcurrentHashMap<Long, CacheEntry> dimMap = entriesByDim.get(dimId);
        if (dimMap == null) {
            return null;
        }
        CacheEntry entry = dimMap.get(pos);
        if (entry == null) {
            return null;
        }
        hits.incrementAndGet();
        touchEntry(entry);
        return entry.section;
    }

    /**
     * Concurrent cache lookup with single-flight deduplication: if multiple threads request the
     * same missing {@code (dimId, pos)} simultaneously, {@code loader} is invoked exactly ONCE and
     * all callers share the resulting {@link CompletableFuture}.
     */
    public CompletableFuture<CachedSection> getOrCompute(
            String dimId,
            long pos,
            Supplier<CompletableFuture<CachedSection>> loader
    ) {
        if (dimId == null) {
            return CompletableFuture.completedFuture(null);
        }

        // Fast path: already cached
        CachedSection cached = getIfPresent(dimId, pos);
        if (cached != null) {
            return CompletableFuture.completedFuture(cached);
        }

        ConcurrentHashMap<Long, CompletableFuture<CachedSection>> inFlightMap =
                inFlightByDim.computeIfAbsent(dimId, k -> new ConcurrentHashMap<>());

        CompletableFuture<CachedSection> mine = new CompletableFuture<>();
        CompletableFuture<CachedSection> existing = inFlightMap.putIfAbsent(pos, mine);
        if (existing != null) {
            // Joined an active in-flight generation for the same pos
            return existing;
        }

        // Double-check cache after claiming single-flight ownership in case a previous owner just finished
        CachedSection racedHit = getIfPresent(dimId, pos);
        if (racedHit != null) {
            inFlightMap.remove(pos, mine);
            mine.complete(racedHit);
            return mine;
        }

        misses.incrementAndGet();
        long startEpoch = getDimEpoch(dimId);

        CompletableFuture<CachedSection> loaderFuture;
        try {
            loaderFuture = loader.get();
        } catch (Throwable t) {
            inFlightMap.remove(pos, mine);
            mine.completeExceptionally(t);
            return mine;
        }

        if (loaderFuture == null) {
            inFlightMap.remove(pos, mine);
            mine.complete(null);
            return mine;
        }

        loaderFuture.whenComplete((section, err) -> {
            try {
                if (err == null && section != null) {
                    putIfEpochMatches(dimId, pos, section, startEpoch);
                }
            } finally {
                // Remove from inFlight BEFORE completing callers so subsequent lookups hit the cache
                inFlightMap.remove(pos, mine);
                if (err != null) {
                    mine.completeExceptionally(err);
                } else {
                    mine.complete(section);
                }
            }
        });

        return mine;
    }

    /**
     * Inserts or replaces a section in the cache and evicts unpinned LRU entries if over budget.
     */
    public void put(String dimId, long pos, CachedSection section) {
        if (dimId == null || section == null) {
            return;
        }
        CacheEntry newEntry = new CacheEntry(dimId, pos, section);

        lruLock.lock();
        try {
            putLocked(dimId, pos, newEntry);
        } finally {
            lruLock.unlock();
        }
    }

    /**
     * Atomically verifies that {@code dimId}'s invalidation epoch still equals {@code expectedEpoch}
     * under {@code lruLock} before inserting into the cache, preventing stale pre-clear results
     * from slipping into a freshly cleared cache.
     */
    private void putIfEpochMatches(String dimId, long pos, CachedSection section, long expectedEpoch) {
        if (dimId == null || section == null) {
            return;
        }
        CacheEntry newEntry = new CacheEntry(dimId, pos, section);

        lruLock.lock();
        try {
            if (getDimEpoch(dimId) != expectedEpoch) {
                return;
            }
            putLocked(dimId, pos, newEntry);
        } finally {
            lruLock.unlock();
        }
    }

    private void putLocked(String dimId, long pos, CacheEntry newEntry) {
        ConcurrentHashMap<Long, CacheEntry> dimMap =
                entriesByDim.computeIfAbsent(dimId, k -> new ConcurrentHashMap<>());
        CacheEntry old = dimMap.put(pos, newEntry);
        if (old != null) {
            unlinkLocked(old);
            totalBytes.addAndGet(-old.bytes);
            totalSections.decrementAndGet();
        }
        linkHeadLocked(newEntry);
        totalBytes.addAndGet(newEntry.bytes);
        totalSections.incrementAndGet();
        evictIfNeededLocked();
    }

    /**
     * Pins {@code centerPos} and its 4 cardinal neighbors so LRU eviction cannot discard any of
     * them while {@code LodRenderSection} is actively building a mesh.
     */
    public void pinNeighborhood(String dimId, long centerPos) {
        if (dimId == null) {
            return;
        }
        pin(dimId, centerPos);
        for (EDhDirection dir : EDhDirection.CARDINAL_COMPASS) {
            pin(dimId, DhSectionPos.getAdjacentPos(centerPos, dir));
        }
    }

    /**
     * Releases a previous {@link #pinNeighborhood(String, long)} call.
     */
    public void unpinNeighborhood(String dimId, long centerPos) {
        if (dimId == null) {
            return;
        }
        unpin(dimId, centerPos);
        for (EDhDirection dir : EDhDirection.CARDINAL_COMPASS) {
            unpin(dimId, DhSectionPos.getAdjacentPos(centerPos, dir));
        }
    }

    public void pin(String dimId, long pos) {
        if (dimId == null) {
            return;
        }
        ConcurrentHashMap<Long, AtomicInteger> pins =
                pinnedByDim.computeIfAbsent(dimId, k -> new ConcurrentHashMap<>());
        pins.compute(pos, (k, counter) -> {
            if (counter == null) {
                return new AtomicInteger(1);
            }
            counter.incrementAndGet();
            return counter;
        });
    }

    public void unpin(String dimId, long pos) {
        if (dimId == null) {
            return;
        }
        ConcurrentHashMap<Long, AtomicInteger> pins = pinnedByDim.get(dimId);
        if (pins == null) {
            return;
        }
        pins.computeIfPresent(pos, (k, counter) -> counter.decrementAndGet() <= 0 ? null : counter);
    }

    public boolean isPinned(String dimId, long pos) {
        if (dimId == null) {
            return false;
        }
        ConcurrentHashMap<Long, AtomicInteger> pins = pinnedByDim.get(dimId);
        if (pins == null) {
            return false;
        }
        AtomicInteger count = pins.get(pos);
        return count != null && count.get() > 0;
    }

    /**
     * Removes a single cached section (if present).
     */
    public void invalidate(String dimId, long pos) {
        if (dimId == null) {
            return;
        }
        lruLock.lock();
        try {
            ConcurrentHashMap<Long, CacheEntry> dimMap = entriesByDim.get(dimId);
            if (dimMap == null) {
                return;
            }
            CacheEntry removed = dimMap.remove(pos);
            if (removed != null) {
                unlinkLocked(removed);
                totalBytes.addAndGet(-removed.bytes);
                totalSections.decrementAndGet();
            }
        } finally {
            lruLock.unlock();
        }
    }

    /**
     * Removes {@code pos} and all its ancestor sections up to {@link #MAX_ANCESTOR_DETAIL}.
     */
    public void invalidatePosAndAncestors(String dimId, long pos) {
        if (dimId == null) {
            return;
        }
        lruLock.lock();
        try {
            ConcurrentHashMap<Long, CacheEntry> dimMap = entriesByDim.get(dimId);
            if (dimMap == null || dimMap.isEmpty()) {
                return;
            }
            long cur = pos;
            while (true) {
                CacheEntry removed = dimMap.remove(cur);
                if (removed != null) {
                    unlinkLocked(removed);
                    totalBytes.addAndGet(-removed.bytes);
                    totalSections.decrementAndGet();
                }
                byte detail = DhSectionPos.getDetailLevel(cur);
                if (detail >= MAX_ANCESTOR_DETAIL) {
                    break;
                }
                cur = DhSectionPos.getParentPos(cur);
            }
        } finally {
            lruLock.unlock();
        }
    }

    /**
     * Clears all cached sections and bumps the epoch for one dimension.
     */
    public void clearDimension(String dimId) {
        if (dimId == null) {
            return;
        }
        ConcurrentHashMap<Long, CompletableFuture<CachedSection>> inFlight;
        lruLock.lock();
        try {
            bumpDimEpoch(dimId);
            inFlight = inFlightByDim.remove(dimId);
            ConcurrentHashMap<Long, CacheEntry> dimMap = entriesByDim.remove(dimId);
            if (dimMap != null) {
                for (CacheEntry entry : dimMap.values()) {
                    unlinkLocked(entry);
                    totalBytes.addAndGet(-entry.bytes);
                    totalSections.decrementAndGet();
                }
                dimMap.clear();
            }
            pinnedByDim.remove(dimId);
        } finally {
            lruLock.unlock();
        }
        if (inFlight != null) {
            for (CompletableFuture<CachedSection> fut : inFlight.values()) {
                fut.complete(null);
            }
            inFlight.clear();
        }
    }

    /**
     * Clears all cached sections across all dimensions and bumps every dimension epoch.
     */
    public void clearAll() {
        java.util.List<ConcurrentHashMap<Long, CompletableFuture<CachedSection>>> inFlightMaps;
        lruLock.lock();
        try {
            for (AtomicLong ep : epochByDim.values()) {
                ep.incrementAndGet();
            }
            inFlightMaps = new java.util.ArrayList<>(inFlightByDim.values());
            inFlightByDim.clear();
            // Explicitly unlink every node so concurrent touchEntry() calls holding an old
            // CacheEntry reference see entry.linked == false and never re-attach dead chains.
            for (CacheEntry cur = lruHead; cur != null; ) {
                CacheEntry next = cur.next;
                cur.prev = null;
                cur.next = null;
                cur.linked = false;
                cur = next;
            }
            entriesByDim.clear();
            pinnedByDim.clear();
            lruHead = null;
            lruTail = null;
            totalBytes.set(0L);
            totalSections.set(0);
        } finally {
            lruLock.unlock();
        }
        for (ConcurrentHashMap<Long, CompletableFuture<CachedSection>> dimMap : inFlightMaps) {
            for (CompletableFuture<CachedSection> fut : dimMap.values()) {
                fut.complete(null);
            }
            dimMap.clear();
        }
    }

    public void resetStats() {
        hits.set(0L);
        misses.set(0L);
        evictions.set(0L);
    }

    public int getEntryCount() {
        return Math.max(0, totalSections.get());
    }

    public int getEntryCount(String dimId) {
        ConcurrentHashMap<Long, CacheEntry> map = dimId != null ? entriesByDim.get(dimId) : null;
        return map != null ? map.size() : 0;
    }

    public long getTotalBytes() {
        return Math.max(0L, totalBytes.get());
    }

    public double getTotalMb() {
        return getTotalBytes() / (1024.0 * 1024.0);
    }

    public long getHits() {
        return hits.get();
    }

    public long getMisses() {
        return misses.get();
    }

    public long getEvictions() {
        return evictions.get();
    }

    public double getHitRatePercent() {
        long h = hits.get();
        long m = misses.get();
        long total = h + m;
        return total == 0L ? 0.0 : (100.0 * h) / total;
    }

    private long getDimEpoch(String dimId) {
        return epochByDim.computeIfAbsent(dimId, k -> new AtomicLong(0L)).get();
    }

    private void bumpDimEpoch(String dimId) {
        epochByDim.computeIfAbsent(dimId, k -> new AtomicLong(0L)).incrementAndGet();
    }

    private void touchEntry(CacheEntry entry) {
        if (entry == lruHead) {
            return;
        }
        // Non-blocking tryLock avoids global lock convoying across 8-16 concurrent DH meshing threads
        if (!lruLock.tryLock()) {
            return;
        }
        try {
            if (!entry.linked || entry == lruHead) {
                return;
            }
            unlinkLocked(entry);
            linkHeadLocked(entry);
        } finally {
            lruLock.unlock();
        }
    }

    private void linkHeadLocked(CacheEntry entry) {
        entry.prev = null;
        entry.next = lruHead;
        if (lruHead != null) {
            lruHead.prev = entry;
        } else {
            lruTail = entry;
        }
        lruHead = entry;
        entry.linked = true;
    }

    private void unlinkLocked(CacheEntry entry) {
        if (!entry.linked) {
            return;
        }
        CacheEntry p = entry.prev;
        CacheEntry n = entry.next;
        if (p != null) {
            p.next = n;
        } else {
            lruHead = n;
        }
        if (n != null) {
            n.prev = p;
        } else {
            lruTail = p;
        }
        entry.prev = null;
        entry.next = null;
        entry.linked = false;
    }

    private void evictIfNeededLocked() {
        long limit = this.maxBytes;
        if (totalBytes.get() <= limit) {
            return;
        }
        CacheEntry cur = lruTail;
        while (cur != null && totalBytes.get() > limit) {
            CacheEntry prev = cur.prev;
            if (!isPinned(cur.dimId, cur.pos)) {
                ConcurrentHashMap<Long, CacheEntry> dimMap = entriesByDim.get(cur.dimId);
                if (dimMap != null) {
                    dimMap.remove(cur.pos, cur);
                }
                unlinkLocked(cur);
                totalBytes.addAndGet(-cur.bytes);
                totalSections.decrementAndGet();
                evictions.incrementAndGet();
            }
            cur = prev;
        }
    }
}
