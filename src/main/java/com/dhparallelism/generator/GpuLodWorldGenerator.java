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
import com.seibel.distanthorizons.api.enums.worldGeneration.EDhApiGeneratorPlan;
import com.seibel.distanthorizons.api.enums.worldGeneration.EDhApiWorldGenerationStep;
import com.seibel.distanthorizons.api.enums.worldGeneration.EDhApiWorldGeneratorReturnType;
import com.seibel.distanthorizons.api.interfaces.block.IDhApiBiomeWrapper;
import com.seibel.distanthorizons.api.interfaces.block.IDhApiBlockStateWrapper;
import com.seibel.distanthorizons.api.interfaces.factories.IDhApiWrapperFactory;
import com.seibel.distanthorizons.api.interfaces.override.worldGenerator.IDhApiWorldGenerator;
import com.seibel.distanthorizons.api.interfaces.world.IDhApiLevelWrapper;
import com.seibel.distanthorizons.api.objects.data.DhApiTerrainDataPoint;
import com.seibel.distanthorizons.api.objects.data.IDhApiFullDataSource;
import com.seibel.distanthorizons.core.config.Config;
import com.seibel.distanthorizons.core.dataObjects.fullData.FullDataPointIdMap;
import com.seibel.distanthorizons.core.dataObjects.fullData.sources.FullDataSourceV2;
import com.seibel.distanthorizons.core.generation.DhWorldGenerator;
import com.seibel.distanthorizons.core.level.IDhServerLevel;
import com.seibel.distanthorizons.core.pos.DhSectionPos;
import com.seibel.distanthorizons.core.wrapperInterfaces.block.IBlockStateWrapper;
import com.seibel.distanthorizons.core.wrapperInterfaces.world.IBiomeWrapper;
import it.unimi.dsi.fastutil.bytes.ByteArrayList;
import it.unimi.dsi.fastutil.longs.LongArrayList;
import net.minecraft.core.Holder;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.block.state.BlockState;
import org.lwjgl.system.MemoryUtil;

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
    private static final long BATCH_COALESCE_NANOS = 1_500_000L; // 1.5 ms max coalesce window

    private static final AtomicInteger THREAD_COUNTER = new AtomicInteger(0);

    private final String dimensionId;
    private final String gpuName;
    private final String shortGpuName;
    private final WorldShaderAssembler.CompiledDimensionShader compiledShader;
    private final VulkanComputePipeline pipeline;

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
    private final ThreadLocal<int[]> pairIdCacheScratch;
    private final ThreadLocal<ArrayList<DhApiTerrainDataPoint>> fallbackColScratch;

    private volatile DhWorldGenerator chunkDelegate;
    private volatile boolean closed = false;
    private volatile DhQueueSnapshot lastDhQueueSnapshot = DhQueueSnapshot.EMPTY;

    public record DhQueueSnapshot(long estimatedRemaining, long queuedChunks, long doneAtSnapshot) {
        public static final DhQueueSnapshot EMPTY = new DhQueueSnapshot(0L, 0L, 0L);

        public long totalRemainingAtSnapshot() {
            return estimatedRemaining + queuedChunks;
        }

        /**
         * Stable target total that accounts for chunks already generated since DH's ~1s snapshot,
         * preventing the denominator from inflating mid-second and snapping back down.
         */
        public long targetTotal(long currentDone) {
            long snapRem = estimatedRemaining + queuedChunks;
            if (snapRem <= 0L) {
                return currentDone;
            }
            return Math.max(currentDone, doneAtSnapshot + snapRem);
        }

        public long liveRemaining(long currentDone) {
            return Math.max(0L, targetTotal(currentDone) - currentDone);
        }
    }

    private record PendingRequest(
            int originBlockX,
            int originBlockZ,
            byte detailLevel,
            int widthCols,
            IDhApiFullDataSource dataSource,
            EDhApiDistantGeneratorMode mode,
            Consumer<IDhApiFullDataSource> resultConsumer,
            CompletableFuture<Void> future
    ) {}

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
        this.canUseDirectFastPath = allInternal && !config.runDhApiValidation;

        int pairCacheSize = Math.max(1, blockPalette.size() * biomePalette.size());
        this.pairIdCacheScratch = ThreadLocal.withInitial(() -> new int[pairCacheSize]);
        this.fallbackColScratch = ThreadLocal.withInitial(() -> new ArrayList<>(compiledShader.maxRunsPerColumn()));

        // Compile GLSL 450 -> SPIR-V and build Vulkan compute pipeline
        ByteBuffer spirv = GlslToSpirvCompiler.compileComputeShader(
                compiledShader.glslSource(), "dh_parallelism_" + dimensionId.replace(':', '_') + ".comp");
        try {
            this.pipeline = new VulkanComputePipeline(
                    vulkanContext,
                    spirv,
                    compiledShader.noiseTable().buildPermTableArray(),
                    compiledShader.biomes().rTreeBufferData(),
                    compiledShader.materials().clayBandBlockIds(),
                    config.computeSlots,
                    DEFAULT_DH_SECTION_WIDTH,
                    MAX_BATCH_TILES,
                    compiledShader.maxRunsPerColumn(),
                    compiledShader.paramsBufferInts()
            );
        } finally {
            MemoryUtil.memFree(spirv);
        }

        // Launch 2 dedicated low-priority GPU batcher loops (serialized when throttled, overlapping in UNLIMITED)
        // + capped low-priority CPU unpack pool so Minecraft's render & chunk-meshing threads never starve
        int batchWorkerCount = Math.min(2, config.computeSlots);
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
        return config.forceDetail0Everywhere ? (byte) 0 : (byte) config.maxDetailLevel;
    }

    @Override
    public boolean runApiValidation() {
        return config.runDhApiValidation;
    }

    public synchronized void attachChunkDelegate(IDhServerLevel dhServerLevel) {
        if (closed || dhServerLevel == null || this.chunkDelegate != null) {
            return;
        }
        try {
            this.chunkDelegate = new DhWorldGenerator(dhServerLevel);
        } catch (Throwable t) {
            DhParallelismMod.LOGGER.warn("Failed to attach DH chunk delegate for {}: {}", dimensionId, t.getMessage());
        }
    }

    private boolean shouldDelegateToRealChunkGen(byte detailLevel, EDhApiDistantGeneratorMode mode) {
        if (!config.parityMode || detailLevel > 0) {
            return false;
        }
        EDhApiGeneratorPlan plan = Config.Common.WorldGenerator.generatorPlan.get();
        if (plan == null || !plan.chunkGenEnabled) {
            return false;
        }
        if (plan.surfaceGenEnabled && mode == EDhApiDistantGeneratorMode.PRE_EXISTING_ONLY) {
            return false;
        }
        return this.chunkDelegate != null;
    }

    public boolean isParityChunkModeActive() {
        if (!config.parityMode || chunkDelegate == null) {
            return false;
        }
        EDhApiGeneratorPlan plan = Config.Common.WorldGenerator.generatorPlan.get();
        return plan != null && plan.chunkGenEnabled;
    }

    @Override
    public void preGeneratorTaskStart() {
        DhWorldGenerator delegate = this.chunkDelegate;
        if (delegate != null) {
            delegate.preGeneratorTaskStart();
        }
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
        if (closed || !config.enabled) {
            return CompletableFuture.completedFuture(null);
        }

        // In parity mode, detail 0 delegates to DH's real DhChunkGenerator pipeline
        // (where StepBiomes + StepTerrain are GPU-accelerated via mixins and StepFeatures +
        // DhLightingEngine run 100% real vanilla features: icebergs, trees, snow/freeze, lighting!)
        if (shouldDelegateToRealChunkGen(detailLevel, generatorMode)) {
            DhWorldGenerator delegate = this.chunkDelegate;
            if (delegate != null) {
                long startNanos = System.nanoTime();
                int widthCols = pooledFullDataSource.getWidthInDataColumns();
                return delegate.generateLod(
                        chunkPosMinX,
                        chunkPosMinZ,
                        lodPosX,
                        lodPosZ,
                        detailLevel,
                        pooledFullDataSource,
                        generatorMode,
                        worldGeneratorThreadPool,
                        ds -> {
                            metrics.recordSection(widthCols, detailLevel, 0L, System.nanoTime() - startNanos);
                            resultConsumer.accept(ds);
                        }
                );
            }
        }

        if (generatorMode == EDhApiDistantGeneratorMode.PRE_EXISTING_ONLY) {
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
                future
        );
        pendingQueue.offer(req);
        if (closed && pendingQueue.remove(req)) {
            future.complete(null);
        }
        return future;
    }

    private void batcherLoop() {
        List<PendingRequest> batch = new ArrayList<>(MAX_BATCH_TILES);
        while (!closed) {
            batch.clear();
            try {
                PendingRequest first = pendingQueue.poll(25, TimeUnit.MILLISECONDS);
                if (first == null) {
                    continue;
                }
                if (closed) {
                    first.future().complete(null);
                    return;
                }
                batch.add(first);
                int targetWidth = first.widthCols();

                // Micro-batch up to the active throttle slice cap (short 1.5ms coalesce window)
                int maxTilesNow = Math.max(1, Math.min(MAX_BATCH_TILES, config.getThrottleMaxBatchTiles()));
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
                        if (next.widthCols() == targetWidth) {
                            batch.add(next);
                        } else {
                            pendingQueue.offer(next);
                            break;
                        }
                    } else if (next.widthCols() == targetWidth) {
                        PendingRequest polled = pendingQueue.poll();
                        if (polled != null) {
                            batch.add(polled);
                        }
                    } else {
                        break;
                    }
                }

                if (closed) {
                    for (PendingRequest req : batch) {
                        req.future().complete(null);
                    }
                    return;
                }

                executeBatch(batch, targetWidth);
            } catch (InterruptedException e) {
                for (PendingRequest req : batch) {
                    req.future().complete(null);
                }
                if (closed) {
                    return;
                }
                Thread.currentThread().interrupt();
            } catch (Throwable t) {
                if (closed) {
                    for (PendingRequest req : batch) {
                        req.future().complete(null);
                    }
                    return;
                }
                DhParallelismMod.LOGGER.error("GPU batch execution error in {}", dimensionId, t);
                for (PendingRequest req : batch) {
                    req.future().completeExceptionally(t);
                }
            }
        }
    }

    private void executeBatch(List<PendingRequest> batch, int widthCols) {
        if (config.isGpuThrottled()) {
            synchronized (throttledDispatchLock) {
                long gpuNanos = executeBatchCore(batch, widthCols);
                paceAfterDispatch(gpuNanos, batch.size());
            }
        } else {
            executeBatchCore(batch, widthCols);
        }
    }

    private long executeBatchCore(List<PendingRequest> batch, int widthCols) {
        int tileCount = batch.size();
        int intsPerTile = widthCols * widthCols * pipeline.getIntsPerColumn();

        long gpuNanos = pipeline.dispatchAndRead(
                widthCols,
                tileCount,
                params -> writeBatchParams(params, batch, widthCols),
                output -> {
                    if (closed) {
                        for (PendingRequest req : batch) {
                            req.future().complete(null);
                        }
                        return;
                    }
                    if (tileCount == 1) {
                        PendingRequest req = batch.get(0);
                        unpackAndComplete(req, output, 0, gpuNanosPlaceholder(0));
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
                                        unpackAndComplete(req, output, tileIntOffset, 0L);
                                    } catch (Throwable err) {
                                        if (closed) {
                                            req.future().complete(null);
                                        } else {
                                            req.future().completeExceptionally(err);
                                        }
                                    } finally {
                                        latch.countDown();
                                    }
                                });
                            } catch (RejectedExecutionException rejected) {
                                req.future().complete(null);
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
                }
        );

        long perTileGpuNanos = gpuNanos / Math.max(1, tileCount);
        for (PendingRequest req : batch) {
            metrics.recordSection(req.widthCols(), req.detailLevel(), perTileGpuNanos, 0L);
        }
        return gpuNanos;
    }

    /**
     * Enforces both the configured GPU duty-cycle ceiling and Distant Horizons CPU-queue backpressure
     * so background LOD generation never causes FPS drops or pegs the CPU via DH's meshing/SQLite pools.
     */
    private void paceAfterDispatch(long gpuNanos, int tileCount) {
        if (closed) {
            return;
        }
        int duty = config.getThrottleDutyCyclePercent();
        if (duty >= 100) {
            return;
        }
        long dutyCooldownNanos = (gpuNanos * (100L - duty)) / Math.max(1L, duty);
        int maxTiles = Math.max(1, config.getThrottleMaxBatchTiles());
        // Scale fixed cooldown by batch fill ratio so tiny 1-tile bursts are never over-penalized
        long minCooldownNanos = (config.getThrottleMinCooldownMs() * 1_000_000L * Math.min(tileCount, maxTiles)) / maxTiles;
        long cpuBackpressureNanos = DhCpuBackpressure.getAdaptivePauseMs(config) * 1_000_000L;
        long sleepNanos = Math.min(20_000_000L, Math.max(Math.max(dutyCooldownNanos, minCooldownNanos), cpuBackpressureNanos));
        if (sleepNanos <= 0L) {
            return;
        }
        long millis = sleepNanos / 1_000_000L;
        int nanos = (int) (sleepNanos % 1_000_000L);
        try {
            Thread.sleep(millis, nanos);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
    }

    private static long gpuNanosPlaceholder(long v) {
        return v;
    }

    private void unpackAndComplete(PendingRequest req, IntBuffer output, int tileIntOffset, long unused) {
        if (closed) {
            req.future().complete(null);
            return;
        }
        EDhApiWorldGenerationStep step;
        if (config.parityMode) {
            // Exact parity with DH's DhRoughSurfaceGenerator: mark distant GPU pass as SURFACE so DH
            // upgrades close/medium sections to full vanilla FEATURES chunks and downsamples upward.
            step = EDhApiWorldGenerationStep.SURFACE;
        } else {
            step = (req.mode() == EDhApiDistantGeneratorMode.FEATURES
                    || req.mode() == EDhApiDistantGeneratorMode.INTERNAL_SERVER)
                    ? EDhApiWorldGenerationStep.FEATURES
                    : EDhApiWorldGenerationStep.SURFACE;
        }

        if (canUseDirectFastPath && req.dataSource() instanceof FullDataSourceV2 full && req.widthCols() == FullDataSourceV2.WIDTH) {
            unpackDirectToFullDataSourceV2(output, tileIntOffset, full, step);
        } else {
            unpackViaApi(output, tileIntOffset, req.widthCols(), req.dataSource(), step);
        }
        if (!closed) {
            req.resultConsumer().accept(req.dataSource());
        }
        req.future().complete(null);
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
            EDhApiWorldGenerationStep step
    ) {
        int intsPerCol = pipeline.getIntsPerColumn();
        int maxRuns = compiledShader.maxRunsPerColumn();
        int blockPaletteSize = internalBlockWrappers.length;
        int biomePaletteSize = internalBiomeWrappers.length;

        FullDataPointIdMap mapping = full.mapping;
        LongArrayList[] dataPoints = full.dataPoints;
        ByteArrayList genSteps = full.columnGenerationSteps;
        ByteArrayList compModes = full.columnWorldCompressionMode;
        byte stepByte = step.value;
        byte compByte = EDhApiWorldCompressionMode.MERGE_SAME_BLOCKS.value;

        int[] pairCache = pairIdCacheScratch.get();
        Arrays.fill(pairCache, -1);

        int width = FullDataSourceV2.WIDTH; // 64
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

        full.isEmpty = false;
    }

    private void unpackViaApi(
            IntBuffer output,
            int tileIntOffset,
            int widthCols,
            IDhApiFullDataSource dataSource,
            EDhApiWorldGenerationStep step
    ) {
        int intsPerCol = pipeline.getIntsPerColumn();
        int maxRuns = compiledShader.maxRunsPerColumn();
        int blockPaletteSize = apiBlockWrappers.length;
        int biomePaletteSize = apiBiomeWrappers.length;
        ArrayList<DhApiTerrainDataPoint> colList = fallbackColScratch.get();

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
                | (config.enableSurfaceFoliage ? 16 : 0);
    }

    private void writeBatchParams(IntBuffer params, List<PendingRequest> batch, int widthCols) {
        int tileCount = batch.size();
        int octCount = Math.max(1, compiledShader.noiseTable().getOctaveCount());
        params.put(0, widthCols);
        params.put(1, tileCount);
        params.put(2, octCount);
        params.put(3, currentFeatureFlags());

        for (int t = 0; t < tileCount; t++) {
            PendingRequest req = batch.get(t);
            int metaBase = 4 + t * 4;
            params.put(metaBase, req.originBlockX());
            params.put(metaBase + 1, req.originBlockZ());
            params.put(metaBase + 2, 1 << req.detailLevel());
            params.put(metaBase + 3, 0);

            int phaseOffset = WorldShaderAssembler.PARAMS_HEADER_INTS + t * octCount * 4;
            compiledShader.noiseTable().writeOctavePhases(
                    params, phaseOffset, req.originBlockX(), req.originBlockZ());
        }
    }

    private void writeGridBatchParams(
            IntBuffer params,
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

        for (int t = 0; t < tileCount; t++) {
            int tx = t % tilesPerRow;
            int tz = t / tilesPerRow;
            int ox = originBlockX + tx * gridWidth * blockStep;
            int oz = originBlockZ + tz * gridWidth * blockStep;
            int metaBase = 4 + t * 4;
            params.put(metaBase, ox);
            params.put(metaBase + 1, oz);
            params.put(metaBase + 2, blockStep);
            params.put(metaBase + 3, 0);

            int phaseOffset = WorldShaderAssembler.PARAMS_HEADER_INTS + t * octCount * 4;
            compiledShader.noiseTable().writeOctavePhases(params, phaseOffset, ox, oz);
        }
    }

    public BenchmarkResult runGpuBenchmark(int tileBatches, int detailLevel) {
        int blockStep = 1 << detailLevel;
        int tilesPerBatch = MAX_BATCH_TILES;
        int tilesPerRow = 4;

        pipeline.dispatchAndRead(
                DEFAULT_DH_SECTION_WIDTH,
                tilesPerBatch,
                p -> writeGridBatchParams(p, 0, 0, blockStep, DEFAULT_DH_SECTION_WIDTH, tilesPerRow, tilesPerBatch),
                out -> {}
        );

        long totalGpuNanos = 0;
        long wallStart = System.nanoTime();
        for (int b = 0; b < tileBatches; b++) {
            int ox = b * tilesPerRow * DEFAULT_DH_SECTION_WIDTH * blockStep;
            totalGpuNanos += pipeline.dispatchAndRead(
                    DEFAULT_DH_SECTION_WIDTH,
                    tilesPerBatch,
                    p -> writeGridBatchParams(p, ox, 0, blockStep, DEFAULT_DH_SECTION_WIDTH, tilesPerRow, tilesPerBatch),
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

    public void updateDhQueueSnapshot(long estimatedRemaining, long queuedChunks) {
        long est = Math.max(0L, estimatedRemaining);
        long queued = Math.max(0L, queuedChunks);
        long doneNow = metrics.getTotalChunksEquivalent();
        this.lastDhQueueSnapshot = new DhQueueSnapshot(est, queued, doneNow);
    }

    public DhQueueSnapshot getLastDhQueueSnapshot() {
        return lastDhQueueSnapshot;
    }

    public long getLastDhEstimatedRemaining() {
        return lastDhQueueSnapshot.estimatedRemaining();
    }

    public long getLastDhQueuedChunks() {
        return lastDhQueueSnapshot.queuedChunks();
    }

    /**
     * Synchronously generates a batch of standalone {@link FullDataSourceV2} sections (up to
     * {@link #MAX_BATCH_TILES}) on the GPU and unpacks them directly into the supplied data sources.
     * Used for client-side multiplayer seed generation and background lookahead pre-generation.
     */
    public void generateStandaloneBatch(List<FullDataSourceV2> targets, byte dataDetailLevel) {
        if (closed || !config.enabled || targets == null || targets.isEmpty()) {
            return;
        }
        int sliceCap = Math.max(1, Math.min(MAX_BATCH_TILES, config.getThrottleMaxBatchTiles()));
        int total = Math.min(targets.size(), MAX_BATCH_TILES);
        for (int start = 0; start < total; start += sliceCap) {
            if (closed || !config.enabled) {
                return;
            }
            int end = Math.min(total, start + sliceCap);
            List<FullDataSourceV2> slice = (start == 0 && end == targets.size()) ? targets : targets.subList(start, end);
            if (config.isGpuThrottled()) {
                synchronized (throttledDispatchLock) {
                    long gpuNanos = executeStandaloneSlice(slice, dataDetailLevel);
                    paceAfterDispatch(gpuNanos, slice.size());
                }
            } else {
                executeStandaloneSlice(slice, dataDetailLevel);
            }
        }
    }

    private long executeStandaloneSlice(List<FullDataSourceV2> targets, byte dataDetailLevel) {
        int tileCount = targets.size();
        int blockStep = 1 << dataDetailLevel;
        int intsPerTile = FullDataSourceV2.WIDTH * FullDataSourceV2.WIDTH * pipeline.getIntsPerColumn();
        int octCount = Math.max(1, compiledShader.noiseTable().getOctaveCount());

        long gpuNanos = pipeline.dispatchAndRead(
                FullDataSourceV2.WIDTH,
                tileCount,
                params -> {
                    params.put(0, FullDataSourceV2.WIDTH);
                    params.put(1, tileCount);
                    params.put(2, octCount);
                    params.put(3, currentFeatureFlags());
                    for (int t = 0; t < tileCount; t++) {
                        long pos = targets.get(t).getPos();
                        int ox = DhSectionPos.getMinCornerBlockX(pos);
                        int oz = DhSectionPos.getMinCornerBlockZ(pos);
                        int metaBase = 4 + t * 4;
                        params.put(metaBase, ox);
                        params.put(metaBase + 1, oz);
                        params.put(metaBase + 2, blockStep);
                        params.put(metaBase + 3, 0);
                        int phaseOffset = WorldShaderAssembler.PARAMS_HEADER_INTS + t * octCount * 4;
                        compiledShader.noiseTable().writeOctavePhases(params, phaseOffset, ox, oz);
                    }
                },
                output -> {
                    if (closed) {
                        return;
                    }
                    EDhApiWorldGenerationStep step = EDhApiWorldGenerationStep.FEATURES;
                    for (int t = 0; t < tileCount; t++) {
                        if (closed) {
                            return;
                        }
                        FullDataSourceV2 full = targets.get(t);
                        if (canUseDirectFastPath) {
                            unpackDirectToFullDataSourceV2(output, t * intsPerTile, full, step);
                        } else {
                            unpackViaApi(output, t * intsPerTile, FullDataSourceV2.WIDTH, full, step);
                        }
                        byte sectionDetail = DhSectionPos.getDetailLevel(full.getPos());
                        full.applyToParent = sectionDetail < 14;
                        full.applyToChildren = sectionDetail > DhSectionPos.SECTION_MINIMUM_DETAIL_LEVEL;
                    }
                }
        );

        long perTileGpuNanos = gpuNanos / Math.max(1, tileCount);
        for (int t = 0; t < tileCount; t++) {
            metrics.recordSection(FullDataSourceV2.WIDTH, dataDetailLevel, perTileGpuNanos, 0L);
        }
        return gpuNanos;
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

    @Override
    public synchronized void close() {
        if (closed) {
            return;
        }
        closed = true;

        // 1. Drain queued requests immediately so DH worker threads never block on pending futures
        PendingRequest pending;
        while ((pending = pendingQueue.poll()) != null) {
            pending.future().complete(null);
        }

        // 2. Gracefully stop batch workers BEFORE unpack workers so in-flight batches finish their
        //    latches cleanly and never release mapped Vulkan buffers while an unpack thread is reading.
        batchWorkers.shutdown();
        awaitPoolUninterruptibly(batchWorkers, 10);

        // Drain any request that raced with closed=true during shutdown
        while ((pending = pendingQueue.poll()) != null) {
            pending.future().complete(null);
        }

        // 3. Stop unpack workers after all batch workers have exited
        unpackWorkers.shutdown();
        awaitPoolUninterruptibly(unpackWorkers, 5);

        if (chunkDelegate != null) {
            try {
                chunkDelegate.close();
            } catch (Throwable ignored) {
            }
            chunkDelegate = null;
        }

        // 4. Safely destroy Vulkan pipeline (also guarded by pipeline writeLock + synchronized waitDeviceIdle)
        pipeline.close();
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
