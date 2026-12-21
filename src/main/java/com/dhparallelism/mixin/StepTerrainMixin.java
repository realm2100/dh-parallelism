package com.dhparallelism.mixin;

import com.dhparallelism.DhParallelismMod;
import com.dhparallelism.generator.GpuChunkStepAccelerator;
import com.dhparallelism.generator.WorldGeneratorManager;
import com.seibel.distanthorizons.common.wrappers.chunk.ChunkWrapper;
import com.seibel.distanthorizons.common.wrappers.worldGeneration.DhChunkGenerator;
import com.seibel.distanthorizons.common.wrappers.worldGeneration.mimicObject.DhLitWorldGenRegion;
import com.seibel.distanthorizons.common.wrappers.worldGeneration.params.ThreadWorldGenParams;
import com.seibel.distanthorizons.common.wrappers.worldGeneration.step.AbstractWorldGenStep;
import com.seibel.distanthorizons.common.wrappers.worldGeneration.step.StepTerrain;
import com.seibel.distanthorizons.core.util.gridList.ArrayGridList;
import it.unimi.dsi.fastutil.objects.ObjectArraySet;
import net.minecraft.core.Holder;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraft.world.level.chunk.LevelChunkSection;
import net.minecraft.world.level.chunk.ProtoChunk;
import net.minecraft.world.level.levelgen.blending.Blender;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.concurrent.CompletableFuture;

/**
 * Offloads Distant Horizons' StepTerrain.generateGroup() to the Vulkan GPU at 1-block precision
 * for all structure-free chunks, feeding directly into unmodified vanilla StepFeatures (real trees,
 * icebergs, snow/freeze, ores, modded features) and DhLightingEngine.
 * Chunks with structure references (Beardifier) or deep Badlands mesas seamlessly use vanilla CPU buildTerrain.
 */
@Mixin(value = StepTerrain.class, remap = false)
public abstract class StepTerrainMixin extends AbstractWorldGenStep {
    @Shadow
    @Final
    private DhChunkGenerator dhChunkGen;

    @Inject(method = "generateGroup", at = @At("HEAD"), cancellable = true)
    private void dhParallelism$gpuGenerateTerrainGroup(
            ThreadWorldGenParams tParams,
            DhLitWorldGenRegion region,
            ArrayGridList<ChunkWrapper> chunkWrappers,
            CallbackInfo ci
    ) {
        WorldGeneratorManager manager = DhParallelismMod.getManager();
        if (manager == null) {
            return;
        }
        ServerLevel serverLevel = this.dhChunkGen.globalParams.mcServerLevel;
        GpuChunkStepAccelerator accel = manager.getChunkAccelerator(serverLevel);
        if (accel == null) {
            return;
        }

        ArrayList<ChunkWrapper> chunksToGenerate = this.getChunkWrappersToGenerate(chunkWrappers);
        if (chunksToGenerate.isEmpty()) {
            ci.cancel();
            return;
        }

        List<ProtoChunk> gpuBatch = new ArrayList<>(chunksToGenerate.size());
        List<ChunkAccess> cpuFallback = new ArrayList<>();

        for (ChunkWrapper wrapper : chunksToGenerate) {
            ChunkAccess chunk = wrapper.getChunk();
            if (chunk instanceof ProtoChunk pc && accel.canAccelerateTerrainChunk(pc)) {
                gpuBatch.add(pc);
            } else {
                cpuFallback.add(chunk);
            }
        }

        if (!gpuBatch.isEmpty()) {
            try {
                accel.generateTerrain(gpuBatch);
            } catch (Throwable t) {
                DhParallelismMod.LOGGER.warn("GPU StepTerrain dispatch failed; falling back to CPU for batch", t);
                cpuFallback.addAll(gpuBatch);
            }
        }

        // Run unmodified vanilla CPU buildTerrain concurrently for any Beardifier / Badlands / fallback chunks
        if (!cpuFallback.isEmpty()) {
            Blender blender = Blender.of(region);
            var structMgr = tParams.structFeatManager.forWorldGenRegion(region);
            List<CompletableFuture<?>> futures = new ArrayList<>(cpuFallback.size());
            for (ChunkAccess chunk : cpuFallback) {
                Set<Holder<Biome>> biomeSet = new ObjectArraySet<>();
                for (LevelChunkSection section : chunk.getSections()) {
                    section.getBiomes().getAll(biomeSet::add);
                }
                futures.add(this.dhChunkGen.globalParams.generator
                        .buildTerrain(chunk, blender, this.dhChunkGen.globalParams.randomState, structMgr, region, biomeSet));
            }
            for (CompletableFuture<?> f : futures) {
                f.join();
            }
        }

        ci.cancel();
    }
}
