package com.dhparallelism.generator;

import com.dhparallelism.DhParallelismMod;
import com.dhparallelism.compiler.WorldShaderAssembler;
import com.dhparallelism.config.DhParallelismConfig;
import com.dhparallelism.stats.GenerationMetrics;
import com.dhparallelism.vulkan.GlslToSpirvCompiler;
import com.dhparallelism.vulkan.VulkanComputeContext;
import com.dhparallelism.vulkan.VulkanComputePipeline;
import com.seibel.distanthorizons.api.DhApi;
import com.seibel.distanthorizons.api.enums.config.EDhApiWorldCompressionMode;
import com.seibel.distanthorizons.api.enums.worldGeneration.EDhApiDistantGeneratorMode;
import com.seibel.distanthorizons.api.enums.worldGeneration.EDhApiWorldGenerationStep;
import com.seibel.distanthorizons.api.enums.worldGeneration.EDhApiWorldGeneratorReturnType;
import com.seibel.distanthorizons.api.interfaces.block.IDhApiBiomeWrapper;
import com.seibel.distanthorizons.api.interfaces.block.IDhApiBlockStateWrapper;
import com.seibel.distanthorizons.api.interfaces.factories.IDhApiWrapperFactory;
import com.seibel.distanthorizons.api.interfaces.override.worldGenerator.IDhApiWorldGenerator;
import com.seibel.distanthorizons.api.interfaces.world.IDhApiLevelWrapper;
import com.seibel.distanthorizons.api.objects.data.DhApiTerrainDataPoint;
import com.seibel.distanthorizons.api.objects.data.IDhApiFullDataSource;
import com.seibel.distanthorizons.core.dataObjects.fullData.FullDataPointIdMap;
import com.seibel.distanthorizons.core.dataObjects.fullData.sources.FullDataSourceV2;
import com.seibel.distanthorizons.core.enums.EDhDirection;
import com.seibel.distanthorizons.core.pos.DhSectionPos;
import com.seibel.distanthorizons.core.sql.dto.util.FullDataMinMaxPosUtil;
import com.seibel.distanthorizons.core.wrapperInterfaces.block.IBlockStateWrapper;
import com.seibel.distanthorizons.core.wrapperInterfaces.world.IBiomeWrapper;
import it.unimi.dsi.fastutil.bytes.ByteArrayList;
import it.unimi.dsi.fastutil.longs.LongArrayList;
import net.minecraft.core.Holder;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.block.state.BlockState;
import org.lwjgl.system.MemoryUtil;

import java.lang.ref.SoftReference;
import java.nio.ByteBuffer;
import java.nio.IntBuffer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.*;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Consumer;

/**
 * High-throughput Distant Horizons IDhApiWorldGenerator backed by a dimension-compiled Vulkan
 * compute shader with:
 *  - Micro-batched multi-tile Vulkan compute dispatches (up to 16 independent sections per dispatch
 *    = 65,536 threads / 1,024 workgroups to saturate modern discrete GPUs)
 *  - Dedicated GPU batcher + parallel CPU unpacker threads (never starved by DH's CPU thread pool)
 *  - Zero-allocation direct FullDataSourceV2 fast-path packing with per-section (block, biome) ID cache
 */
public final class GpuLodWorldGenerator implements IDhApiWorldGenerator {
    public static final int DEFAULT_DH_SECTION_WIDTH = 64;
    public static final int MAX_BATCH_TILES = WorldShaderAssembler.MAX_BATCH_TILES;
    /** Minimum LOD data detail level routed to the lightweight Coarse Vulkan pipeline (Detail 3..20). */
    public static final int COARSE_PIPELINE_MIN_DETAIL = 3;
    private static final long BATCH_COALESCE_NANOS = 1_500_000L; // 1.5 ms max coalesce window

    private static final AtomicInteger THREAD_COUNTER = new AtomicInteger(0);

    private final String dimensionId;
    private final String gpuName;
    private final String shortGpuName;
    private final WorldShaderAssembler.CompiledDimensionShader compiledShader;
    private final VulkanComputePipeline pipeline;
    private final VulkanComputePipeline coarsePipeline;

    private final IDhApiBlockStateWrapper[] apiBlockWrappers;
    private final IDhApiBiomeWrapper[] apiBiomeWrappers;
    private final IBlockStateWrapper[] internalBlockWrappers;
    private final IBiomeWrapper[] internalBiomeWrappers;
    private final boolean canUseDirectFastPath;

    private final DhParallelismConfig config;
    private final GenerationMetrics metrics;

    private final LinkedBlockingQueue<PendingRequest> pendingQueue = new LinkedBlockingQueue<>();
    private final ExecutorService batchWorkers;
    private final ExecutorService unpackWorkers;
    private final Object throttledDispatchLock = new Object();
    private final Object pacingSleepLock = new Object();
    private final int pairCacheSize;
    private final ThreadLocal<SoftReference<PairCacheScratch>> pairIdCacheScratch = new ThreadLocal<>();
    private final ThreadLocal<SoftReference<ArrayList<DhApiTerrainDataPoint>>> fallbackColScratch = new ThreadLocal<>();

    private PairCacheScratch acquirePairCacheScratch() {
        SoftReference<PairCacheScratch> ref = pairIdCacheScratch.get();
        PairCacheScratch scratch = ref != null ? ref.get() : null;
        if (scratch == null) {
            scratch = new PairCacheScratch(pairCacheSize);
            pairIdCacheScratch.set(new SoftReference<>(scratch));
        }
        return scratch;
    }

    private ArrayList<DhApiTerrainDataPoint> acquireFallbackColScratch() {
        SoftReference<ArrayList<DhApiTerrainDataPoint>> ref = fallbackColScratch.get();
        ArrayList<DhApiTerrainDataPoint> list = ref != null ? ref.get() : null;
        if (list == null) {
            list = new ArrayList<>(compiledShader.maxRunsPerColumn());
            fallbackColScratch.set(new SoftReference<>(list));
        }
        return list;
    }

    private static final class PairCacheScratch {
        final int[] ids;
        final int[] touched = new int[512];

        PairCacheScratch(int size) {
            this.ids = new int[size];
            Arrays.fill(this.ids, -1);
        }

        void reset(int touchedCount) {
            if (touchedCount <= touched.length) {
                for (int i = 0; i < touchedCount; i++) {
                    ids[touched[i]] = -1;
                }
            } else {
                Arrays.fill(ids, -1);
            }
        }
    }

    private volatile boolean closed = false;

    private record PendingRequest(
            int originBlockX,
            int originBlockZ,
            byte detailLevel,
            int widthCols,
            IDhApiFullDataSource dataSource,
            EDhApiDistantGeneratorMode mode,
            Consumer<IDhApiFullDataSource> resultConsumer,
            CompletableFuture<Void> future,
            long virtualSectionPos,
            CompletableFuture<VirtualLodCache.CachedSection> virtualFuture
    ) {
        void completeClosed() {
            if (future != null) {
                future.complete(null);
            }
            if (virtualFuture != null) {
                virtualFuture.complete(null);
            }
        }

        void completeExceptionally(Throwable t) {
            if (future != null) {
                future.completeExceptionally(t);
            }
            if (virtualFuture != null) {
                virtualFuture.completeExceptionally(t);
            }
        }
    }

    public GpuLodWorldGenerator(
            String dimensionId,
            IDhApiLevelWrapper levelWrapper,
            WorldShaderAssembler.CompiledDimensionShader compiledShader,
            VulkanComputeContext vulkanContext,
            DhParallelismConfig config,
            GenerationMetrics metrics
    ) {
        this.dimensionId = dimensionId;
        this.gpuName = vulkanContext.getDeviceName();
        this.shortGpuName = shortenGpuName(this.gpuName);
        this.compiledShader = compiledShader;
        this.config = config;
        this.metrics = metrics;

        // Resolve DH block & biome wrappers once into flat arrays
        IDhApiWrapperFactory factory = DhApi.Delayed.wrapperFactory;
        List<BlockState> blockPalette = compiledShader.materials().blockPalette();
        this.apiBlockWrappers = new IDhApiBlockStateWrapper[blockPalette.size()];
        this.internalBlockWrappers = new IBlockStateWrapper[blockPalette.size()];
        boolean allInternal = true;

        this.apiBlockWrappers[0] = factory.getAirBlockStateWrapper();
        if (this.apiBlockWrappers[0] instanceof IBlockStateWrapper bw) {
            this.internalBlockWrappers[0] = bw;
        } else {
            allInternal = false;
        }
        for (int i = 1; i < blockPalette.size(); i++) {
            BlockState state = blockPalette.get(i);
            IDhApiBlockStateWrapper w = state.isAir()
                    ? this.apiBlockWrappers[0]
                    : factory.getBlockStateWrapper(new Object[]{state}, levelWrapper);
            this.apiBlockWrappers[i] = w;
            if (w instanceof IBlockStateWrapper bw) {
                this.internalBlockWrappers[i] = bw;
            } else {
                allInternal = false;
            }
        }

        List<Holder<Biome>> biomePalette = compiledShader.biomes().biomePalette();
        this.apiBiomeWrappers = new IDhApiBiomeWrapper[biomePalette.size()];
        this.internalBiomeWrappers = new IBiomeWrapper[biomePalette.size()];
        for (int i = 0; i < biomePalette.size(); i++) {
            IDhApiBiomeWrapper w = factory.getBiomeWrapper(new Object[]{biomePalette.get(i)}, levelWrapper);
            this.apiBiomeWrappers[i] = w;
            if (w instanceof IBiomeWrapper bw) {
                this.internalBiomeWrappers[i] = bw;
            } else {
                allInternal = false;
            }
        }
        this.canUseDirectFastPath = allInternal;

        this.pairCacheSize = Math.max(1, blockPalette.size() * biomePalette.size());

        // Launch 2 dedicated low-priority GPU batcher loops (serialized when throttled, overlapping in UNLIMITED)
        // + 1 spare slot for /dhp bench or fence-timeout retirement (avoids allocating 5 unused host-mapped slots)
        int batchWorkerCount = Math.min(2, DhParallelismConfig.COMPUTE_SLOTS);
        int pipelineSlots = Math.min(DhParallelismConfig.COMPUTE_SLOTS, batchWorkerCount + 1);

        // Compile GLSL 450 -> SPIR-V and build Fine (Detail 0..2) + lightweight Coarse (Detail 3..20) pipelines
        int[] permData = compiledShader.noiseTable().buildPermTableArray();
        int[] biomeTreeData = compiledShader.biomes().rTreeBufferData();
        int[] clayBandsData = compiledShader.materials().clayBandBlockIds();
        ByteBuffer spirv = GlslToSpirvCompiler.compileComputeShader(
                compiledShader.glslSource(), "dh_parallelism_" + dimensionId.replace(':', '_') + ".comp");
        try {
            this.pipeline = new VulkanComputePipeline(
                    vulkanContext,
                    spirv,
                    permData,
                    biomeTreeData,
                    clayBandsData,
                    compiledShader.structureAtlasData(),
                    compiledShader.maxStructurePieceInts(),
                    pipelineSlots,
                    DEFAULT_DH_SECTION_WIDTH,
                    MAX_BATCH_TILES,
                    compiledShader.maxRunsPerColumn(),
                    compiledShader.paramsBufferInts()
            );
        } finally {
            MemoryUtil.memFree(spirv);
        }

        VulkanComputePipeline builtCoarse = null;
        if (compiledShader.hasCoarseShader()) {
            ByteBuffer coarseSpirv = GlslToSpirvCompiler.compileComputeShader(
                    compiledShader.coarseGlslSource(),
                    "dh_parallelism_" + dimensionId.replace(':', '_') + "_coarse.comp");
            try {
                builtCoarse = new VulkanComputePipeline(
                        vulkanContext,
                        coarseSpirv,
                        permData,
                        biomeTreeData,
                        clayBandsData,
                        compiledShader.coarseStructureAtlasData(),
                        compiledShader.coarseMaxStructurePieceInts(),
                        Math.max(2, batchWorkerCount),
                        DEFAULT_DH_SECTION_WIDTH,
                        MAX_BATCH_TILES,
                        compiledShader.coarseMaxRunsPerColumn(),
                        compiledShader.paramsBufferInts()
                );
            } catch (Throwable t) {
                this.pipeline.close();
                throw t;
            } finally {
                MemoryUtil.memFree(coarseSpirv);
            }
        }
        this.coarsePipeline = builtCoarse;

        // Capped low-priority CPU unpack pool so Minecraft's render & chunk-meshing threads never starve
        int unpackThreadCount = Math.max(2, Math.min(4, Runtime.getRuntime().availableProcessors() / 3));
        this.batchWorkers = Executors.newFixedThreadPool(batchWorkerCount, r -> {
            Thread t = new Thread(r, "DH-Parallelism-GPU-" + THREAD_COUNTER.incrementAndGet());
            t.setDaemon(true);
            t.setPriority(Thread.MIN_PRIORITY);
            return t;
        });
        this.unpackWorkers = Executors.newFixedThreadPool(unpackThreadCount, r -> {
            Thread t = new Thread(r, "DH-Parallelism-Unpack-" + THREAD_COUNTER.incrementAndGet());
            t.setDaemon(true);
            t.setPriority(Thread.MIN_PRIORITY);
            return t;
        });

        for (int i = 0; i < batchWorkerCount; i++) {
            this.batchWorkers.submit(this::batcherLoop);
        }
    }

    @Override
    public int getPriority() {
        return 200;
    }

    @Override
    public EDhApiWorldGeneratorReturnType getReturnType() {
        return EDhApiWorldGeneratorReturnType.API_DATA_SOURCES;
    }

    @Override
    public byte getSmallestDataDetailLevel() {
        return 0;
    }

    @Override
    public byte getLargestDataDetailLevel() {
        return (byte) DhParallelismConfig.MAX_SUPPORTED_DETAIL_LEVEL;
    }

    @Override
    public boolean runApiValidation() {
        return false;
    }

    @Override
    public void preGeneratorTaskStart() {
    }

    @Override
    public CompletableFuture<Void> generateLod(
            int chunkPosMinX,
            int chunkPosMinZ,
            int lodPosX,
            int lodPosZ,
            byte detailLevel,
            IDhApiFullDataSource pooledFullDataSource,
            EDhApiDistantGeneratorMode generatorMode,
            ExecutorService worldGeneratorThreadPool,
            Consumer<IDhApiFullDataSource> resultConsumer
    ) {
        if (closed || !config.enabled || generatorMode == EDhApiDistantGeneratorMode.PRE_EXISTING_ONLY) {
            return CompletableFuture.completedFuture(null);
        }

        CompletableFuture<Void> future = new CompletableFuture<>();
        PendingRequest req = new PendingRequest(
                chunkPosMinX << 4,
                chunkPosMinZ << 4,
                detailLevel,
                pooledFullDataSource.getWidthInDataColumns(),
                pooledFullDataSource,
                generatorMode,
                resultConsumer,
                future,
                0L,
                null
        );
        pendingQueue.offer(req);
        if (closed && pendingQueue.remove(req)) {
            req.completeClosed();
        }
        return future;
    }

    /**
     * Enqueues an on-demand Virtual LOD section generation request into this generator's GPU
     * micro-batcher and returns a compact immutable {@link VirtualLodCache.CachedSection}.
     */
    public CompletableFuture<VirtualLodCache.CachedSection> generateVirtualSectionAsync(long dhSectionPos) {
        if (closed || !config.enabled) {
            return CompletableFuture.completedFuture(null);
        }
        byte dataDetail = (byte) (DhSectionPos.getDetailLevel(dhSectionPos) - DhSectionPos.SECTION_MINIMUM_DETAIL_LEVEL);
        if (dataDetail < 0 || dataDetail > DhParallelismConfig.MAX_SUPPORTED_DETAIL_LEVEL) {
            return CompletableFuture.completedFuture(null);
        }

        CompletableFuture<VirtualLodCache.CachedSection> virtualFuture = new CompletableFuture<>();
        PendingRequest req = new PendingRequest(
                DhSectionPos.getMinCornerBlockX(dhSectionPos),
                DhSectionPos.getMinCornerBlockZ(dhSectionPos),
                dataDetail,
                DEFAULT_DH_SECTION_WIDTH,
                null,
                EDhApiDistantGeneratorMode.FEATURES,
                null,
                null,
                dhSectionPos,
                virtualFuture
        );
        pendingQueue.offer(req);
        if (closed && pendingQueue.remove(req)) {
            req.completeClosed();
        }
        return virtualFuture;
    }

    /**
     * Materializes a fresh {@link FullDataSourceV2} from an immutable {@link VirtualLodCache.CachedSection}
     * without mutating the cached payload. When {@code adjDir != null}, unpacks only the 64-column
     * adjacent border strip required by Distant Horizons' neighbor meshing.
     */
    public FullDataSourceV2 materializeFullDataSource(VirtualLodCache.CachedSection cached, EDhDirection adjDir) {
        if (cached == null || closed) {
            return null;
        }
        FullDataSourceV2 full = FullDataSourceV2.createEmpty(cached.getPos());
        try {
            byte[] raw = cached.decompressToScratch();
            int minX = 0;
            int maxX = FullDataSourceV2.WIDTH;
            int minZ = 0;
            int maxZ = FullDataSourceV2.WIDTH;
            if (adjDir != null) {
                long enc = FullDataMinMaxPosUtil.getEncodedMinMaxPos(adjDir);
                minX = FullDataMinMaxPosUtil.getAdjMinX(enc);
                maxX = FullDataMinMaxPosUtil.getAdjMaxX(enc);
                minZ = FullDataMinMaxPosUtil.getAdjMinZ(enc);
                maxZ = FullDataMinMaxPosUtil.getAdjMaxZ(enc);
            }

            if (canUseDirectFastPath) {
                unpackCachedSoaDirect(raw, cached.getTotalRuns(), full, minX, maxX, minZ, maxZ, EDhApiWorldGenerationStep.FEATURES);
            } else {
                unpackCachedSoaViaApi(raw, cached.getTotalRuns(), full, minX, maxX, minZ, maxZ, EDhApiWorldGenerationStep.FEATURES);
            }
            full.applyToParent = false;
            full.applyToChildren = false;
            return full;
        } catch (Throwable t) {
            full.close();
            throw t;
        }
    }

    private void batcherLoop() {
        List<PendingRequest> batch = new ArrayList<>(MAX_BATCH_TILES);
        while (!closed) {
            batch.clear();
            try {
                // Honor bounded severe frame-spike pause (max 250 ms) before pulling new work
                if (GpuFrameGovernor.getInstance().shouldPauseQueuePull(config)) {
                    sleepPacing(10_000_000L);
                    continue;
                }
                PendingRequest first = pendingQueue.poll(25, TimeUnit.MILLISECONDS);
                if (first == null) {
                    continue;
                }
                if (closed) {
                    first.completeClosed();
                    return;
                }
                batch.add(first);
                int targetWidth = first.widthCols();
                boolean targetCoarse = isCoarseDetail(first.detailLevel());

                // Micro-batch up to the active throttle / frame-time governor slice cap (short 1.5ms coalesce window)
                int maxTilesNow = GpuFrameGovernor.getInstance().getEffectiveMaxBatchTiles(config);
                long deadline = System.nanoTime() + BATCH_COALESCE_NANOS;
                while (!closed && batch.size() < maxTilesNow) {
                    PendingRequest next = pendingQueue.peek();
                    if (next == null) {
                        long rem = deadline - System.nanoTime();
                        if (rem <= 0) {
                            break;
                        }
                        next = pendingQueue.poll(Math.min(rem, 500_000L), TimeUnit.NANOSECONDS);
                        if (next == null) {
                            break;
                        }
                        if (next.widthCols() == targetWidth && isCoarseDetail(next.detailLevel()) == targetCoarse) {
                            batch.add(next);
                        } else {
                            pendingQueue.offer(next);
                            break;
                        }
                    } else if (next.widthCols() == targetWidth && isCoarseDetail(next.detailLevel()) == targetCoarse) {
                        PendingRequest polled = pendingQueue.poll();
                        if (polled != null) {
                            if (polled.widthCols() == targetWidth && isCoarseDetail(polled.detailLevel()) == targetCoarse) {
                                batch.add(polled);
                            } else {
                                // Another batcher thread took `next` between peek() and poll(); requeue mismatched request
                                pendingQueue.offer(polled);
                                break;
                            }
                        }
                    } else {
                        break;
                    }
                }

                if (closed) {
                    for (PendingRequest req : batch) {
                        req.completeClosed();
                    }
                    return;
                }

                executeBatch(batch, targetWidth, targetCoarse);
            } catch (InterruptedException e) {
                for (PendingRequest req : batch) {
                    req.completeClosed();
                }
                if (closed) {
                    return;
                }
                Thread.currentThread().interrupt();
            } catch (Throwable t) {
                if (closed) {
                    for (PendingRequest req : batch) {
                        req.completeClosed();
                    }
                    return;
                }
                DhParallelismMod.LOGGER.error("GPU batch execution error in {}", dimensionId, t);
                for (PendingRequest req : batch) {
                    req.completeExceptionally(t);
                }
            }
        }
    }

    private boolean isCoarseDetail(byte detailLevel) {
        return coarsePipeline != null && detailLevel >= COARSE_PIPELINE_MIN_DETAIL;
    }

    private void executeBatch(List<PendingRequest> batch, int widthCols, boolean useCoarse) {
        if (closed) {
            for (PendingRequest req : batch) {
                req.completeClosed();
            }
            return;
        }
        Object[] unpackedResults = new Object[batch.size()];
        if (config.isGpuThrottled()) {
            long gpuNanos;
            synchronized (throttledDispatchLock) {
                if (closed) {
                    for (PendingRequest req : batch) {
                        req.completeClosed();
                    }
                    return;
                }
                gpuNanos = executeBatchCore(batch, widthCols, useCoarse, unpackedResults);
            }
            // Complete futures & run DH callbacks AFTER releasing ExecutionSlot and throttledDispatchLock
            completeUnpackedBatch(batch, unpackedResults);
            synchronized (throttledDispatchLock) {
                paceAfterDispatch(gpuNanos, batch.size());
            }
        } else {
            executeBatchCore(batch, widthCols, useCoarse, unpackedResults);
            completeUnpackedBatch(batch, unpackedResults);
        }
    }

    private long executeBatchCore(List<PendingRequest> batch, int widthCols, boolean useCoarse, Object[] unpackedResults) {
        VulkanComputePipeline activePipeline = (useCoarse && coarsePipeline != null) ? coarsePipeline : pipeline;
        int tileCount = batch.size();
        int intsPerCol = activePipeline.getIntsPerColumn();
        int maxRuns = activePipeline.getMaxRunsPerColumn();
        int intsPerTile = widthCols * widthCols * intsPerCol;
        final long[] cpuUnpackTotalNanos = new long[1];

        long gpuNanos = activePipeline.dispatchAndRead(
                widthCols,
                tileCount,
                (params, pieces) -> writeBatchParams(params, pieces, batch, widthCols, useCoarse),
                output -> {
                    if (closed) {
                        return;
                    }
                    long unpackStart = System.nanoTime();
                    if (tileCount == 1) {
                        PendingRequest req = batch.get(0);
                        try {
                            unpackedResults[0] = unpackOnly(req, output, 0, intsPerCol, maxRuns);
                        } catch (Throwable err) {
                            unpackedResults[0] = err;
                        }
                    } else {
                        // Unpack all tiles in the batch in parallel across CPU unpack threads while mapped buffer is live
                        CountDownLatch latch = new CountDownLatch(tileCount);
                        for (int t = 0; t < tileCount; t++) {
                            final int tileIdx = t;
                            final PendingRequest req = batch.get(tileIdx);
                            final int tileIntOffset = tileIdx * intsPerTile;
                            try {
                                unpackWorkers.execute(() -> {
                                    try {
                                        unpackedResults[tileIdx] = unpackOnly(req, output, tileIntOffset, intsPerCol, maxRuns);
                                    } catch (Throwable err) {
                                        unpackedResults[tileIdx] = err;
                                    } finally {
                                        latch.countDown();
                                    }
                                });
                            } catch (RejectedExecutionException rejected) {
                                unpackedResults[tileIdx] = null;
                                latch.countDown();
                            }
                        }
                        // Wait uninterruptibly so mapped Vulkan output memory is NEVER released while an unpack thread reads it
                        boolean wasInterrupted = false;
                        while (true) {
                            try {
                                latch.await();
                                break;
                            } catch (InterruptedException e) {
                                wasInterrupted = true;
                            }
                        }
                        if (wasInterrupted) {
                            Thread.currentThread().interrupt();
                        }
                    }
                    cpuUnpackTotalNanos[0] = System.nanoTime() - unpackStart;
                }
        );

        GpuFrameGovernor.getInstance().recordGpuDispatch(System.nanoTime(), gpuNanos);
        long perTileGpuNanos = gpuNanos / Math.max(1, tileCount);
        long perTileCpuNanos = cpuUnpackTotalNanos[0] / Math.max(1, tileCount);
        for (PendingRequest req : batch) {
            metrics.recordSection(req.widthCols(), req.detailLevel(), perTileGpuNanos, perTileCpuNanos);
        }
        return gpuNanos;
    }

    private void completeUnpackedBatch(List<PendingRequest> batch, Object[] unpackedResults) {
        int tileCount = batch.size();
        for (int t = 0; t < tileCount; t++) {
            PendingRequest req = batch.get(t);
            Object res = unpackedResults[t];
            if (closed || res == null) {
                req.completeClosed();
                continue;
            }
            if (res instanceof Throwable err) {
                req.completeExceptionally(err);
                continue;
            }
            if (req.virtualFuture() != null) {
                req.virtualFuture().complete((VirtualLodCache.CachedSection) res);
            } else {
                try {
                    if (!closed && req.resultConsumer() != null) {
                        req.resultConsumer().accept(req.dataSource());
                    }
                    req.future().complete(null);
                } catch (Throwable err) {
                    if (closed) {
                        req.completeClosed();
                    } else {
                        req.completeExceptionally(err);
                    }
                }
            }
        }
    }

    /**
     * Enforces the configured GPU duty-cycle ceiling, closed-loop frame-time governor pacing,
     * and Distant Horizons CPU-queue backpressure so background LOD generation never causes FPS
     * drops or pegs the CPU via DH's meshing/SQLite pools.
     */
    private void paceAfterDispatch(long gpuNanos, int tileCount) {
        if (closed) {
            return;
        }
        int duty = config.getThrottleDutyCyclePercent();
        if (duty >= 100) {
            return;
        }
        GpuFrameGovernor governor = GpuFrameGovernor.getInstance();
        boolean idleBoost = governor.isActivelyGoverning(config) && governor.isIdleBoostActive();

        long dutyCooldownNanos = idleBoost ? 0L : (gpuNanos * (100L - duty)) / Math.max(1L, duty);
        int maxTiles = Math.max(1, governor.getEffectiveMaxBatchTiles(config));
        // Scale fixed cooldown by batch fill ratio so tiny 1-tile bursts are never over-penalized
        long minCooldownNanos = idleBoost ? 0L
                : (config.getThrottleMinCooldownMs() * 1_000_000L * Math.min(tileCount, maxTiles)) / maxTiles;
        long governorCooldownNanos = governor.computeAdaptiveCooldownMs(config, gpuNanos) * 1_000_000L;
        // Take the most conservative pause across static preset and frame-time governor
        long sleepNanos = Math.min(
                50_000_000L,
                Math.max(Math.max(dutyCooldownNanos, minCooldownNanos), governorCooldownNanos)
        );
        sleepPacing(sleepNanos);
    }

    private void sleepPacing(long sleepNanos) {
        if (sleepNanos <= 0L) {
            return;
        }
        long millis = sleepNanos / 1_000_000L;
        int nanos = (int) (sleepNanos % 1_000_000L);
        synchronized (pacingSleepLock) {
            if (closed) {
                return;
            }
            try {
                pacingSleepLock.wait(millis, nanos);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
        }
    }

    private Object unpackOnly(PendingRequest req, IntBuffer output, int tileIntOffset, int intsPerCol, int maxRuns) {
        if (closed) {
            return null;
        }
        if (req.virtualFuture() != null) {
            return VirtualLodCache.CachedSection.packFromVulkanOutput(
                    req.virtualSectionPos(),
                    output,
                    tileIntOffset,
                    intsPerCol,
                    maxRuns
            );
        }

        EDhApiWorldGenerationStep step = (req.mode() == EDhApiDistantGeneratorMode.FEATURES
                || req.mode() == EDhApiDistantGeneratorMode.INTERNAL_SERVER)
                ? EDhApiWorldGenerationStep.FEATURES
                : EDhApiWorldGenerationStep.SURFACE;

        if (canUseDirectFastPath && req.dataSource() instanceof FullDataSourceV2 full && req.widthCols() == FullDataSourceV2.WIDTH) {
            unpackDirectToFullDataSourceV2(output, tileIntOffset, full, step, intsPerCol, maxRuns);
        } else {
            unpackViaApi(output, tileIntOffset, req.widthCols(), req.dataSource(), step, intsPerCol, maxRuns);
        }
        return Boolean.TRUE;
    }

    /**
     * Zero-allocation fast path unpacking a decompressed {@link VirtualLodCache.CachedSection} SoA
     * buffer (either full 64×64 or an adjacent 64-column edge strip) directly into a fresh
     * {@link FullDataSourceV2}.
     */
    private void unpackCachedSoaDirect(
            byte[] raw,
            int totalRuns,
            FullDataSourceV2 full,
            int minX,
            int maxX,
            int minZ,
            int maxZ,
            EDhApiWorldGenerationStep step
    ) {
        int blockPaletteSize = internalBlockWrappers.length;
        int biomePaletteSize = internalBiomeWrappers.length;

        FullDataPointIdMap mapping = full.mapping;
        LongArrayList[] dataPoints = full.dataPoints;
        ByteArrayList genSteps = full.columnGenerationSteps;
        ByteArrayList compModes = full.columnWorldCompressionMode;
        byte stepByte = step.value;
        byte compByte = EDhApiWorldCompressionMode.MERGE_SAME_BLOCKS.value;

        PairCacheScratch scratch = acquirePairCacheScratch();
        int[] pairCache = scratch.ids;
        int[] touched = scratch.touched;
        int touchedCount = 0;

        int w0Base = VirtualLodCache.SECTION_COLUMNS;
        int w1Base = VirtualLodCache.SECTION_COLUMNS + totalRuns * 4;
        int width = FullDataSourceV2.WIDTH; // 64
        int runIndex = 0;

        try {
            // Fast-skip all rows before minZ without per-column bounds checks
            for (int relZ = 0; relZ < minZ; relZ++) {
                int rowBase = relZ * width;
                for (int relX = 0; relX < width; relX++) {
                    runIndex += raw[rowBase + relX] & 0xFF;
                }
            }

            int clampedMaxZ = Math.min(width, maxZ);
            for (int relZ = Math.max(0, minZ); relZ < clampedMaxZ; relZ++) {
                int rowBase = relZ * width;
                for (int relX = 0; relX < minX; relX++) {
                    runIndex += raw[rowBase + relX] & 0xFF;
                }
                int clampedMaxX = Math.min(width, maxX);
                for (int relX = Math.max(0, minX); relX < clampedMaxX; relX++) {
                    int runCount = raw[rowBase + relX] & 0xFF;
                    if (runCount <= 0) {
                        continue;
                    }
                    int colIdx = relX * width + relZ;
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
                            dhId = mapping.addIfNotPresentAndGetId(
                                    internalBiomeWrappers[biomeId], internalBlockWrappers[blockId]);
                            pairCache[pairKey] = dhId;
                            if (touchedCount < touched.length) {
                                touched[touchedCount++] = pairKey;
                            } else {
                                touchedCount = touched.length + 1;
                            }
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
                if (relZ + 1 < clampedMaxZ) {
                    for (int relX = clampedMaxX; relX < width; relX++) {
                        runIndex += raw[rowBase + relX] & 0xFF;
                    }
                }
            }
        } finally {
            scratch.reset(touchedCount);
        }

        full.isEmpty = false;
    }

    private void unpackCachedSoaViaApi(
            byte[] raw,
            int totalRuns,
            FullDataSourceV2 full,
            int minX,
            int maxX,
            int minZ,
            int maxZ,
            EDhApiWorldGenerationStep step
    ) {
        int blockPaletteSize = apiBlockWrappers.length;
        int biomePaletteSize = apiBiomeWrappers.length;
        ArrayList<DhApiTerrainDataPoint> colList = acquireFallbackColScratch();
        int w0Base = VirtualLodCache.SECTION_COLUMNS;
        int w1Base = VirtualLodCache.SECTION_COLUMNS + totalRuns * 4;
        int width = FullDataSourceV2.WIDTH;
        int runIndex = 0;

        int clampedMaxZ = Math.min(width, maxZ);
        for (int relZ = 0; relZ < clampedMaxZ; relZ++) {
            int rowBase = relZ * width;
            if (relZ < minZ) {
                for (int relX = 0; relX < width; relX++) {
                    runIndex += raw[rowBase + relX] & 0xFF;
                }
                continue;
            }
            for (int relX = 0; relX < width; relX++) {
                int runCount = raw[rowBase + relX] & 0xFF;
                if (runCount <= 0) {
                    continue;
                }
                if (relX >= minX && relX < maxX) {
                    colList.clear();
                    for (int r = 0; r < runCount; r++) {
                        int off = (runIndex + r) * 4;
                        int w0 = VirtualLodCache.CachedSection.readIntLE(raw, w0Base + off);
                        int w1 = VirtualLodCache.CachedSection.readIntLE(raw, w1Base + off);

                        int botRel = w0 & 0xFFF;
                        int topRel = (w0 >>> 12) & 0xFFF;
                        int skyLight = (w0 >>> 24) & 0xF;
                        int blkLight = (w0 >>> 28) & 0xF;

                        int blockId = w1 & 0xFFFF;
                        int biomeId = (w1 >>> 16) & 0xFFFF;
                        if (blockId >= blockPaletteSize) blockId = 0;
                        if (biomeId >= biomePaletteSize) biomeId = 0;

                        colList.add(DhApiTerrainDataPoint.create(
                                (byte) 0, blkLight, skyLight, botRel, topRel,
                                apiBlockWrappers[blockId], apiBiomeWrappers[biomeId]));
                    }
                    full.setApiDataPointColumn(relX, relZ, step, colList);
                }
                runIndex += runCount;
            }
        }
        full.isEmpty = false;
    }

    /**
     * Zero-allocation fast path that writes GPU-packed RLE columns directly into Distant Horizons'
     * FullDataSourceV2 arrays using a flat (blockId, biomeId) -> DH mapping ID cache (~50x faster than
     * per-datapoint API object creation + HashMap lookups).
     */
    private void unpackDirectToFullDataSourceV2(
            IntBuffer output,
            int tileIntOffset,
            FullDataSourceV2 full,
            EDhApiWorldGenerationStep step,
            int intsPerCol,
            int maxRuns
    ) {
        int blockPaletteSize = internalBlockWrappers.length;
        int biomePaletteSize = internalBiomeWrappers.length;

        FullDataPointIdMap mapping = full.mapping;
        LongArrayList[] dataPoints = full.dataPoints;
        ByteArrayList genSteps = full.columnGenerationSteps;
        ByteArrayList compModes = full.columnWorldCompressionMode;
        byte stepByte = step.value;
        byte compByte = EDhApiWorldCompressionMode.MERGE_SAME_BLOCKS.value;

        PairCacheScratch scratch = acquirePairCacheScratch();
        int[] pairCache = scratch.ids;
        int[] touched = scratch.touched;
        int touchedCount = 0;

        int width = FullDataSourceV2.WIDTH; // 64
        try {
            for (int relZ = 0; relZ < width; relZ++) {
                if ((relZ & 3) == 0 && closed) {
                    return;
                }
                int gpuRowBase = relZ * width;
                for (int relX = 0; relX < width; relX++) {
                    // GPU writes coalesced (colZ * width + colX); DH FullDataSourceV2 indexes (colX * width + colZ)
                    int base = tileIntOffset + (gpuRowBase + relX) * intsPerCol;
                    int runCount = output.get(base);
                    if (runCount <= 0) {
                        continue;
                    }
                    if (runCount > maxRuns) {
                        runCount = maxRuns;
                    }

                    int colIdx = relX * width + relZ;
                    LongArrayList col = dataPoints[colIdx];
                    if (col == null) {
                        col = new LongArrayList(runCount);
                        dataPoints[colIdx] = col;
                    } else {
                        col.clear();
                    }

                    for (int r = 0; r < runCount; r++) {
                        int w0 = output.get(base + 1 + r * 2);
                        int w1 = output.get(base + 2 + r * 2);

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
                            dhId = mapping.addIfNotPresentAndGetId(
                                    internalBiomeWrappers[biomeId], internalBlockWrappers[blockId]);
                            pairCache[pairKey] = dhId;
                            if (touchedCount < touched.length) {
                                touched[touchedCount++] = pairKey;
                            } else {
                                touchedCount = touched.length + 1;
                            }
                        }

                        // Exact FullDataPointUtil.encode layout:
                        // bits 0..30: id, bits 32..43: height, bits 44..55: bottomRelY, bits 56..59: skyLight, bits 60..63: blockLight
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
            }
        } finally {
            scratch.reset(touchedCount);
        }

        full.isEmpty = false;
    }

    private void unpackViaApi(
            IntBuffer output,
            int tileIntOffset,
            int widthCols,
            IDhApiFullDataSource dataSource,
            EDhApiWorldGenerationStep step,
            int intsPerCol,
            int maxRuns
    ) {
        int blockPaletteSize = apiBlockWrappers.length;
        int biomePaletteSize = apiBiomeWrappers.length;
        ArrayList<DhApiTerrainDataPoint> colList = acquireFallbackColScratch();

        for (int relZ = 0; relZ < widthCols; relZ++) {
            int rowBase = relZ * widthCols;
            for (int relX = 0; relX < widthCols; relX++) {
                int base = tileIntOffset + (rowBase + relX) * intsPerCol;
                int runCount = output.get(base);
                if (runCount <= 0) {
                    continue;
                }
                if (runCount > maxRuns) {
                    runCount = maxRuns;
                }
                colList.clear();
                for (int r = 0; r < runCount; r++) {
                    int w0 = output.get(base + 1 + r * 2);
                    int w1 = output.get(base + 2 + r * 2);

                    int botRel = w0 & 0xFFF;
                    int topRel = (w0 >>> 12) & 0xFFF;
                    int skyLight = (w0 >>> 24) & 0xF;
                    int blkLight = (w0 >>> 28) & 0xF;

                    int blockId = w1 & 0xFFFF;
                    int biomeId = (w1 >>> 16) & 0xFFFF;
                    if (blockId >= blockPaletteSize) blockId = 0;
                    if (biomeId >= biomePaletteSize) biomeId = 0;

                    colList.add(DhApiTerrainDataPoint.create(
                            (byte) 0, blkLight, skyLight, botRel, topRel,
                            apiBlockWrappers[blockId], apiBiomeWrappers[biomeId]));
                }
                dataSource.setApiDataPointColumn(relX, relZ, step, colList);
            }
        }
        if (dataSource instanceof FullDataSourceV2 full) {
            full.isEmpty = false;
        }
    }

    private int currentFeatureFlags() {
        return 1
                | (config.enableProceduralTrees ? 2 : 0)
                | (config.enableSnowAndIce ? 4 : 0)
                | (config.enableProceduralIceFeatures ? 8 : 0)
                | (config.enableSurfaceFoliage ? 16 : 0)
                | (config.getLandmarkFamilyMask() != 0 ? 32 : 0)
                | (config.enableSurfaceLakes ? 64 : 0)
                | (config.enableSurfaceRavines ? 128 : 0);
    }

    private void writeDynamicBatchGeometry(
            IntBuffer pieces,
            int[] oxArr,
            int[] ozArr,
            int[] stepArr,
            int gridWidth,
            int tileCount,
            int[] tileMetaW,
            boolean includeRavines
    ) {
        if (pieces == null) {
            return;
        }
        var landmarks = compiledShader.landmarks();
        if (landmarks != null) {
            landmarks.writeBatchPieces(
                    pieces, oxArr, ozArr, stepArr, gridWidth, tileCount, config.getLandmarkFamilyMask(), tileMetaW);
        }
        if (includeRavines) {
            var ravines = compiledShader.ravines();
            if (ravines != null) {
                ravines.writeBatchRavines(
                        pieces, compiledShader.ravineDataBaseInts(),
                        oxArr, ozArr, stepArr, gridWidth, tileCount,
                        compiledShader.maxBatchTiles(), config.enableSurfaceRavines);
            }
        }
    }

    private void writeBatchParams(
            IntBuffer params,
            IntBuffer pieces,
            List<PendingRequest> batch,
            int widthCols,
            boolean useCoarse
    ) {
        int tileCount = batch.size();
        int octCount = Math.max(1, compiledShader.noiseTable().getOctaveCount());
        params.put(0, widthCols);
        params.put(1, tileCount);
        params.put(2, octCount);
        params.put(3, currentFeatureFlags());

        int[] tileMetaW = new int[tileCount];
        if (!closed && pieces != null && (compiledShader.hasLandmarks() || (!useCoarse && compiledShader.hasRavines()))) {
            int[] ox = new int[tileCount];
            int[] oz = new int[tileCount];
            int[] step = new int[tileCount];
            for (int t = 0; t < tileCount; t++) {
                PendingRequest req = batch.get(t);
                ox[t] = req.originBlockX();
                oz[t] = req.originBlockZ();
                step[t] = 1 << req.detailLevel();
            }
            writeDynamicBatchGeometry(pieces, ox, oz, step, widthCols, tileCount, tileMetaW, !useCoarse);
        }

        for (int t = 0; t < tileCount; t++) {
            PendingRequest req = batch.get(t);
            int metaBase = 4 + t * 4;
            params.put(metaBase, req.originBlockX());
            params.put(metaBase + 1, req.originBlockZ());
            params.put(metaBase + 2, 1 << req.detailLevel());
            params.put(metaBase + 3, tileMetaW[t]);

            int phaseOffset = WorldShaderAssembler.PARAMS_HEADER_INTS + t * octCount * 4;
            compiledShader.noiseTable().writeOctavePhases(
                    params, phaseOffset, req.originBlockX(), req.originBlockZ());
        }
    }

    private void writeGridBatchParams(
            IntBuffer params,
            IntBuffer pieces,
            int originBlockX,
            int originBlockZ,
            int blockStep,
            int gridWidth,
            int tilesPerRow,
            int tileCount
    ) {
        int octCount = Math.max(1, compiledShader.noiseTable().getOctaveCount());
        params.put(0, gridWidth);
        params.put(1, tileCount);
        params.put(2, octCount);
        params.put(3, currentFeatureFlags());

        int[] oxArr = new int[tileCount];
        int[] ozArr = new int[tileCount];
        int[] stepArr = new int[tileCount];
        for (int t = 0; t < tileCount; t++) {
            int tx = t % tilesPerRow;
            int tz = t / tilesPerRow;
            oxArr[t] = originBlockX + tx * gridWidth * blockStep;
            ozArr[t] = originBlockZ + tz * gridWidth * blockStep;
            stepArr[t] = blockStep;
        }
        int[] tileMetaW = new int[tileCount];
        writeDynamicBatchGeometry(pieces, oxArr, ozArr, stepArr, gridWidth, tileCount, tileMetaW,
                blockStep < (1 << COARSE_PIPELINE_MIN_DETAIL));

        for (int t = 0; t < tileCount; t++) {
            int ox = oxArr[t];
            int oz = ozArr[t];
            int metaBase = 4 + t * 4;
            params.put(metaBase, ox);
            params.put(metaBase + 1, oz);
            params.put(metaBase + 2, blockStep);
            params.put(metaBase + 3, tileMetaW[t]);

            int phaseOffset = WorldShaderAssembler.PARAMS_HEADER_INTS + t * octCount * 4;
            compiledShader.noiseTable().writeOctavePhases(params, phaseOffset, ox, oz);
        }
    }

    public BenchmarkResult runGpuBenchmark(int tileBatches, int detailLevel) {
        int blockStep = 1 << detailLevel;
        int tilesPerBatch = MAX_BATCH_TILES;
        int tilesPerRow = 4;
        VulkanComputePipeline activePipeline = (coarsePipeline != null && detailLevel >= COARSE_PIPELINE_MIN_DETAIL)
                ? coarsePipeline : pipeline;

        activePipeline.dispatchAndRead(
                DEFAULT_DH_SECTION_WIDTH,
                tilesPerBatch,
                (p, pieces) -> writeGridBatchParams(p, pieces, 0, 0, blockStep, DEFAULT_DH_SECTION_WIDTH, tilesPerRow, tilesPerBatch),
                out -> {}
        );

        long totalGpuNanos = 0;
        long wallStart = System.nanoTime();
        for (int b = 0; b < tileBatches; b++) {
            int ox = b * tilesPerRow * DEFAULT_DH_SECTION_WIDTH * blockStep;
            totalGpuNanos += activePipeline.dispatchAndRead(
                    DEFAULT_DH_SECTION_WIDTH,
                    tilesPerBatch,
                    (p, pieces) -> writeGridBatchParams(p, pieces, ox, 0, blockStep, DEFAULT_DH_SECTION_WIDTH, tilesPerRow, tilesPerBatch),
                    out -> {}
            );
        }
        long wallNanos = System.nanoTime() - wallStart;

        long totalSections = (long) tileBatches * tilesPerBatch;
        long chunksPerSection = ((long) DEFAULT_DH_SECTION_WIDTH * blockStep / 16L)
                * ((long) DEFAULT_DH_SECTION_WIDTH * blockStep / 16L);
        long totalChunks = totalSections * chunksPerSection;
        double seconds = wallNanos / 1_000_000_000.0;
        double chunksPerSec = totalChunks / Math.max(1e-9, seconds);

        return new BenchmarkResult(
                dimensionId,
                detailLevel,
                totalSections,
                totalChunks,
                totalGpuNanos / 1_000_000.0,
                wallNanos / 1_000_000.0,
                chunksPerSec
        );
    }

    public record BenchmarkResult(
            String dimensionId,
            int detailLevel,
            long totalSections,
            long totalChunks,
            double gpuMs,
            double wallMs,
            double chunksPerSecond
    ) {}

    public String getDimensionId() {
        return dimensionId;
    }

    public String getGpuName() {
        return gpuName;
    }

    public String getShortGpuName() {
        return shortGpuName;
    }

    public boolean isGpuActive() {
        return !closed && config.enabled;
    }

    public boolean isIdle() {
        return pendingQueue.isEmpty();
    }

    public GenerationMetrics getMetrics() {
        return metrics;
    }

    public static String shortenGpuName(String name) {
        if (name == null || name.isBlank()) {
            return "GPU";
        }
        String s = name.trim();
        for (String prefix : new String[]{"NVIDIA GeForce ", "NVIDIA ", "AMD Radeon ", "AMD ", "Intel(R) ", "Intel "}) {
            if (s.startsWith(prefix) && s.length() > prefix.length() + 2) {
                s = s.substring(prefix.length());
                break;
            }
        }
        int paren = s.indexOf(" (");
        if (paren > 6) {
            s = s.substring(0, paren);
        }
        return s.length() > 24 ? s.substring(0, 24) : s;
    }

    public WorldShaderAssembler.CompiledDimensionShader getCompiledShader() {
        return compiledShader;
    }

    public boolean isClosed() {
        return closed;
    }

    /**
     * Non-blocking fast abort invoked on world disconnect / shutdown before synchronous pipeline
     * teardown: sets {@code closed = true}, wakes any pacing sleep immediately, and completes all
     * queued requests so Distant Horizons threads unblock in &lt;1 ms instead of stalling Save &amp; Quit.
     */
    public void beginFastShutdown() {
        closed = true;
        synchronized (pacingSleepLock) {
            pacingSleepLock.notifyAll();
        }
        PendingRequest pending;
        while ((pending = pendingQueue.poll()) != null) {
            pending.completeClosed();
        }
    }

    public boolean hasLandmarksCompiled() {
        return compiledShader.landmarks() != null;
    }

    @Override
    public synchronized void close() {
        boolean alreadyClosing = closed;
        beginFastShutdown();
        if (alreadyClosing && pipeline.isClosed()) {
            return;
        }

        // 1. Drain any remaining queued requests
        PendingRequest pending;
        while ((pending = pendingQueue.poll()) != null) {
            pending.completeClosed();
        }

        // 2. Gracefully stop batch workers BEFORE unpack workers so in-flight batches finish their
        //    latches cleanly and never release mapped Vulkan buffers while an unpack thread is reading.
        batchWorkers.shutdown();
        awaitPoolUninterruptibly(batchWorkers, 3);

        // Drain any request that raced with closed=true during shutdown
        while ((pending = pendingQueue.poll()) != null) {
            pending.completeClosed();
        }

        // 3. Stop unpack workers after all batch workers have exited
        unpackWorkers.shutdown();
        awaitPoolUninterruptibly(unpackWorkers, 2);

        // 4. Safely destroy Vulkan pipelines (also guarded by pipeline writeLock + synchronized waitDeviceIdle)
        pipeline.close();
        if (coarsePipeline != null) {
            coarsePipeline.close();
        }
        DhParallelismMod.LOGGER.info("Closed GPU LOD generator for dimension {}", dimensionId);
    }

    private static void awaitPoolUninterruptibly(ExecutorService pool, int timeoutSeconds) {
        boolean interrupted = false;
        long deadlineNanos = System.nanoTime() + TimeUnit.SECONDS.toNanos(timeoutSeconds);
        while (!pool.isTerminated()) {
            long remNanos = deadlineNanos - System.nanoTime();
            if (remNanos <= 0L) {
                pool.shutdownNow();
                break;
            }
            try {
                if (pool.awaitTermination(Math.min(remNanos, TimeUnit.MILLISECONDS.toNanos(250)), TimeUnit.NANOSECONDS)) {
                    break;
                }
            } catch (InterruptedException e) {
                interrupted = true;
            }
        }
        if (interrupted) {
            Thread.currentThread().interrupt();
        }
    }
}
