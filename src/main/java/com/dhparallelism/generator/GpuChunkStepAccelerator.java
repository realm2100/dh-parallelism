package com.dhparallelism.generator;

import com.dhparallelism.DhParallelismMod;
import com.dhparallelism.compiler.WorldShaderAssembler;
import com.dhparallelism.config.DhParallelismConfig;
import com.dhparallelism.vulkan.GlslToSpirvCompiler;
import com.dhparallelism.vulkan.VulkanComputeContext;
import com.dhparallelism.vulkan.VulkanComputePipeline;
import it.unimi.dsi.fastutil.longs.LongIterator;
import it.unimi.dsi.fastutil.longs.LongSet;
import net.minecraft.core.Holder;
import net.minecraft.core.QuartPos;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.biome.BiomeSource;
import net.minecraft.world.level.biome.Biomes;
import net.minecraft.world.level.biome.NoiseBiomeChunk;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.chunk.LevelChunkSection;
import net.minecraft.world.level.chunk.PalettedContainerFactory;
import net.minecraft.world.level.chunk.ProtoChunk;
import net.minecraft.world.level.chunk.status.ChunkStatus;
import net.minecraft.world.level.levelgen.Heightmap;
import net.minecraft.world.level.levelgen.NoiseGeneratorSettings;
import net.minecraft.world.level.levelgen.RandomState;
import net.minecraft.world.level.levelgen.structure.Structure;
import net.minecraft.world.level.levelgen.structure.TerrainAdjustment;
import org.lwjgl.system.MemoryUtil;

import java.nio.ByteBuffer;
import java.nio.IntBuffer;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Accelerates Distant Horizons' real chunk generation stages (StepBiomes and StepTerrain) on the
 * Vulkan GPU while leaving StepFeatures (real vanilla trees, icebergs, snow/freeze, ores, modded
 * features) and DhLightingEngine 100% untouched for exact vanilla parity.
 */
public final class GpuChunkStepAccelerator implements AutoCloseable {
    private final String dimensionId;
    private final WorldShaderAssembler.CompiledBiomeChunkShader biomeShader;
    private final WorldShaderAssembler.CompiledDimensionShader terrainShader;
    private final VulkanComputePipeline biomePipeline;
    private final VulkanComputePipeline terrainPipeline;

    private final Holder<Biome>[] biomePalette;
    private final BlockState[] terrainBlockPalette;

    private final AtomicLong gpuBiomeChunks = new AtomicLong();
    private final AtomicLong gpuTerrainChunks = new AtomicLong();
    private volatile boolean closed = false;

    @SuppressWarnings("unchecked")
    public GpuChunkStepAccelerator(
            String dimensionId,
            NoiseGeneratorSettings settings,
            RandomState randomState,
            BiomeSource biomeSource,
            boolean hasSkyLight,
            boolean hasCeiling,
            VulkanComputeContext vulkanContext,
            DhParallelismConfig config
    ) {
        this.dimensionId = dimensionId;
        int slots = Math.max(2, Math.min(6, config.computeSlots));

        // 1. Compile lightweight 3D biome-quart shader for StepBiomes
        this.biomeShader = WorldShaderAssembler.assembleBiomeChunkShader(settings, randomState, biomeSource);
        List<Holder<Biome>> bList = biomeShader.biomes().biomePalette();
        this.biomePalette = bList.toArray(new Holder[0]);

        ByteBuffer biomeSpirv = GlslToSpirvCompiler.compileComputeShader(
                biomeShader.glslSource(), "dh_parallelism_biomes_" + dimensionId.replace(':', '_') + ".comp");
        try {
            this.biomePipeline = new VulkanComputePipeline(
                    vulkanContext,
                    biomeSpirv,
                    biomeShader.noiseTable().buildPermTableArray(),
                    biomeShader.biomes().rTreeBufferData(),
                    new int[]{0},
                    slots,
                    4,
                    4,
                    biomeShader.maxBatchChunks(),
                    biomeShader.quartHeight(),
                    biomeShader.paramsBufferInts()
            );
        } finally {
            MemoryUtil.memFree(biomeSpirv);
        }

        // 2. Compile exact 1-block-precision terrain shader (STEP_Y=1, no fake trees/snow) for StepTerrain
        this.terrainShader = WorldShaderAssembler.assembleChunkTerrainShader(
                settings, randomState, biomeSource, hasSkyLight, hasCeiling, config);
        this.terrainBlockPalette = terrainShader.materials().blockPalette().toArray(new BlockState[0]);

        ByteBuffer terrainSpirv = GlslToSpirvCompiler.compileComputeShader(
                terrainShader.glslSource(), "dh_parallelism_terrain_" + dimensionId.replace(':', '_') + ".comp");
        try {
            this.terrainPipeline = new VulkanComputePipeline(
                    vulkanContext,
                    terrainSpirv,
                    terrainShader.noiseTable().buildPermTableArray(),
                    terrainShader.biomes().rTreeBufferData(),
                    terrainShader.materials().clayBandBlockIds(),
                    slots,
                    16,
                    VulkanComputePipeline.WORKGROUP_SIZE,
                    terrainShader.maxBatchTiles(),
                    1 + 2 * terrainShader.maxRunsPerColumn(),
                    terrainShader.paramsBufferInts()
            );
        } finally {
            MemoryUtil.memFree(terrainSpirv);
        }
    }

    public boolean isClosed() {
        return closed;
    }

    public long getGpuBiomeChunks() {
        return gpuBiomeChunks.get();
    }

    public long getGpuTerrainChunks() {
        return gpuTerrainChunks.get();
    }

    /**
     * Populates {@link NoiseBiomeChunk} on every provided ProtoChunk in batched Vulkan compute dispatches.
     */
    public void generateNoiseBiomes(List<ProtoChunk> chunks, PalettedContainerFactory containerFactory) {
        if (closed || chunks.isEmpty()) {
            return;
        }
        int maxBatch = biomeShader.maxBatchChunks();
        int quartHeight = biomeShader.quartHeight();
        int expectedMinY = biomeShader.minY();
        int expectedHeight = biomeShader.height();

        for (int start = 0; start < chunks.size(); start += maxBatch) {
            int end = Math.min(chunks.size(), start + maxBatch);
            List<ProtoChunk> batch = new ArrayList<>(end - start);
            for (int i = start; i < end; i++) {
                ProtoChunk pc = chunks.get(i);
                if (pc.getNoiseBiomeChunk() == null
                        && pc.getMinY() == expectedMinY
                        && pc.getHeight() == expectedHeight) {
                    batch.add(pc);
                }
            }
            if (batch.isEmpty()) {
                continue;
            }
            dispatchBiomeBatch(batch, containerFactory, quartHeight);
        }
    }

    private void dispatchBiomeBatch(
            List<ProtoChunk> batch,
            PalettedContainerFactory containerFactory,
            int quartHeight
    ) {
        int batchCount = batch.size();
        int octCount = Math.max(1, biomeShader.noiseTable().getOctaveCount());
        int headerInts = biomeShader.paramsHeaderInts();
        int intsPerChunk = 16 * quartHeight;
        int paletteLen = biomePalette.length;

        biomePipeline.dispatchAndRead(
                4,
                batchCount,
                params -> {
                    params.put(0, 4);
                    params.put(1, batchCount);
                    params.put(2, octCount);
                    params.put(3, 0);
                    for (int i = 0; i < batchCount; i++) {
                        ChunkPos pos = batch.get(i).getPos();
                        int ox = pos.getMinBlockX();
                        int oz = pos.getMinBlockZ();
                        int metaBase = 4 + i * 4;
                        params.put(metaBase, ox);
                        params.put(metaBase + 1, oz);
                        params.put(metaBase + 2, 4);
                        params.put(metaBase + 3, 0);
                        biomeShader.noiseTable().writeOctavePhases(params, headerInts + i * octCount * 4, ox, oz);
                    }
                },
                output -> {
                    for (int i = 0; i < batchCount; i++) {
                        ProtoChunk chunk = batch.get(i);
                        ChunkPos pos = chunk.getPos();
                        int minQuartX = QuartPos.fromBlock(pos.getMinBlockX());
                        int minQuartY = QuartPos.fromBlock(chunk.getMinY());
                        int minQuartZ = QuartPos.fromBlock(pos.getMinBlockZ());
                        int chunkOutBase = i * intsPerChunk;

                        NoiseBiomeChunk nbc = new NoiseBiomeChunk(chunk, pos, containerFactory);
                        nbc.fillSections(containerFactory, (qx, qy, qz) -> {
                            int lqx = Math.max(0, Math.min(3, qx - minQuartX));
                            int lqy = Math.max(0, Math.min(quartHeight - 1, qy - minQuartY));
                            int lqz = Math.max(0, Math.min(3, qz - minQuartZ));
                            int biomeId = output.get(chunkOutBase + (lqx * 4 + lqz) * quartHeight + lqy);
                            if (biomeId < 0 || biomeId >= paletteLen) {
                                biomeId = 0;
                            }
                            return biomePalette[biomeId];
                        }, chunk);
                        chunk.setNoiseBiomeChunk(nbc);
                    }
                }
        );

        gpuBiomeChunks.addAndGet(batchCount);
    }

    /**
     * Checks whether a ProtoChunk can be safely generated on the GPU terrain shader with full parity.
     * Only chunks affected by Beardifier terrain adaptation (villages, pillager outposts, ancient cities,
     * etc. where Structure.terrainAdaptation() != NONE and within 3 chunks of the start) or deep
     * Badlands terracotta mesas fall back to vanilla CPU buildTerrain.
     * Structures with TerrainAdjustment.NONE (mineshafts, ruined portals, shipwrecks, buried treasure,
     * ocean ruins, trial chambers, strongholds) do not modify terrain density and run on the GPU!
     */
    public boolean canAccelerateTerrainChunk(ProtoChunk chunk) {
        if (closed) {
            return false;
        }
        if (chunk.getMinY() != terrainShader.minY() || chunk.getHeight() != terrainShader.height()) {
            return false;
        }
        for (Structure s : chunk.getAllStarts().keySet()) {
            if (s.terrainAdaptation() != TerrainAdjustment.NONE) {
                return false;
            }
        }
        ChunkPos pos = chunk.getPos();
        int cx = pos.x();
        int cz = pos.z();
        for (Map.Entry<Structure, LongSet> entry : chunk.getAllReferences().entrySet()) {
            if (entry.getKey().terrainAdaptation() == TerrainAdjustment.NONE) {
                continue;
            }
            LongIterator it = entry.getValue().iterator();
            while (it.hasNext()) {
                long startPos = it.nextLong();
                int sx = ChunkPos.getX(startPos);
                int sz = ChunkPos.getZ(startPos);
                if (Math.abs(sx - cx) <= 3 && Math.abs(sz - cz) <= 3) {
                    return false;
                }
            }
        }
        for (LevelChunkSection section : chunk.getSections()) {
            if (section.getBiomes().maybeHas(b ->
                    b.is(Biomes.ERODED_BADLANDS) || b.is(Biomes.BADLANDS) || b.is(Biomes.WOODED_BADLANDS))) {
                return false;
            }
        }
        return true;
    }

    /**
     * Evaluates exact 1-block-precision 3D terrain + MaterialRules on the Vulkan GPU for a batch of
     * ProtoChunks, writes blocks directly into their LevelChunkSections, and primes terrain Heightmaps.
     */
    public void generateTerrain(List<ProtoChunk> chunks) {
        if (closed || chunks.isEmpty()) {
            return;
        }
        int maxBatch = terrainShader.maxBatchTiles();
        for (int start = 0; start < chunks.size(); start += maxBatch) {
            int end = Math.min(chunks.size(), start + maxBatch);
            List<ProtoChunk> batch = chunks.subList(start, end);
            dispatchTerrainBatch(batch);
        }
    }

    private void dispatchTerrainBatch(List<ProtoChunk> batch) {
        int batchCount = batch.size();
        int octCount = Math.max(1, terrainShader.noiseTable().getOctaveCount());
        int headerInts = terrainShader.paramsHeaderInts();
        int intsPerCol = terrainPipeline.getIntsPerColumn();
        int intsPerChunk = 16 * 16 * intsPerCol;
        int maxRuns = terrainShader.maxRunsPerColumn();
        int paletteLen = terrainBlockPalette.length;
        int worldHeight = terrainShader.height();

        terrainPipeline.dispatchAndRead(
                16,
                batchCount,
                params -> {
                    params.put(0, 16);
                    params.put(1, batchCount);
                    params.put(2, octCount);
                    params.put(3, 0);
                    for (int i = 0; i < batchCount; i++) {
                        ChunkPos pos = batch.get(i).getPos();
                        int ox = pos.getMinBlockX();
                        int oz = pos.getMinBlockZ();
                        int metaBase = 4 + i * 4;
                        params.put(metaBase, ox);
                        params.put(metaBase + 1, oz);
                        params.put(metaBase + 2, 1); // 1x1 block precision
                        params.put(metaBase + 3, 0);
                        terrainShader.noiseTable().writeOctavePhases(params, headerInts + i * octCount * 4, ox, oz);
                    }
                },
                output -> {
                    for (int i = 0; i < batchCount; i++) {
                        unpackChunkTerrain(batch.get(i), output, i * intsPerChunk, intsPerCol, maxRuns, paletteLen, worldHeight);
                    }
                }
        );

        gpuTerrainChunks.addAndGet(batchCount);
    }

    private void unpackChunkTerrain(
            ProtoChunk chunk,
            IntBuffer output,
            int chunkIntOffset,
            int intsPerCol,
            int maxRuns,
            int paletteLen,
            int worldHeight
    ) {
        LevelChunkSection[] sections = chunk.getSections();
        int sectionCount = sections.length;
        for (LevelChunkSection section : sections) {
            section.acquire();
        }
        try {
            for (int lz = 0; lz < 16; lz++) {
                int rowBase = lz * 16;
                for (int lx = 0; lx < 16; lx++) {
                    int base = chunkIntOffset + (rowBase + lx) * intsPerCol;
                    int runCount = output.get(base);
                    if (runCount <= 0) {
                        continue;
                    }
                    if (runCount > maxRuns) {
                        runCount = maxRuns;
                    }
                    for (int r = 0; r < runCount; r++) {
                        int w0 = output.get(base + 1 + r * 2);
                        int w1 = output.get(base + 2 + r * 2);
                        int blockId = w1 & 0xFFFF;
                        if (blockId == 0) {
                            continue; // Sections start filled with AIR
                        }
                        if (blockId >= paletteLen) {
                            blockId = 2; // fallback stone
                        }
                        BlockState state = terrainBlockPalette[blockId];
                        if (state.isAir()) {
                            continue;
                        }
                        int botRel = Math.max(0, w0 & 0xFFF);
                        int topRel = Math.min(worldHeight, (w0 >>> 12) & 0xFFF);
                        for (int relY = botRel; relY < topRel; relY++) {
                            int secIdx = relY >> 4;
                            if (secIdx >= 0 && secIdx < sectionCount) {
                                sections[secIdx].setBlockState(lx, relY & 15, lz, state, false);
                            }
                        }
                    }
                }
            }
        } finally {
            for (LevelChunkSection section : sections) {
                section.release();
            }
        }
        Heightmap.primeHeightmaps(chunk, ChunkStatus.TERRAIN.heightmapsAfter());
    }

    @Override
    public synchronized void close() {
        if (closed) {
            return;
        }
        closed = true;
        try {
            biomePipeline.close();
        } catch (Throwable t) {
            DhParallelismMod.LOGGER.warn("Error closing GPU biome pipeline for {}", dimensionId, t);
        }
        try {
            terrainPipeline.close();
        } catch (Throwable t) {
            DhParallelismMod.LOGGER.warn("Error closing GPU terrain pipeline for {}", dimensionId, t);
        }
    }
}
