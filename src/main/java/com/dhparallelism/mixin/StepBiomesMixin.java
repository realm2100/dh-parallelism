package com.dhparallelism.mixin;

import com.dhparallelism.DhParallelismMod;
import com.dhparallelism.generator.GpuChunkStepAccelerator;
import com.dhparallelism.generator.WorldGeneratorManager;
import com.seibel.distanthorizons.common.wrappers.chunk.ChunkWrapper;
import com.seibel.distanthorizons.common.wrappers.worldGeneration.DhChunkGenerator;
import com.seibel.distanthorizons.common.wrappers.worldGeneration.mimicObject.DhLitWorldGenRegion;
import com.seibel.distanthorizons.common.wrappers.worldGeneration.step.StepBiomes;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraft.world.level.chunk.PalettedContainerFactory;
import net.minecraft.world.level.chunk.ProtoChunk;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

import java.util.ArrayList;
import java.util.List;

/**
 * Offloads Distant Horizons' StepBiomes.generateNoiseBiomes() to the Vulkan GPU in a single
 * batched compute dispatch across the entire chunk group, preserving 100% vanilla biome parity.
 */
@Mixin(value = StepBiomes.class, remap = false)
public abstract class StepBiomesMixin {
    @Shadow
    @Final
    private DhChunkGenerator dhChunkGen;

    @Inject(method = "generateNoiseBiomes", at = @At("HEAD"), cancellable = true)
    private void dhParallelism$gpuGenerateNoiseBiomes(
            DhLitWorldGenRegion region,
            ArrayList<ChunkWrapper> chunksToGenerate,
            CallbackInfo ci
    ) {
        if (chunksToGenerate == null || chunksToGenerate.isEmpty()) {
            return;
        }
        WorldGeneratorManager manager = DhParallelismMod.getManager();
        if (manager == null) {
            return;
        }
        ServerLevel serverLevel = this.dhChunkGen.globalParams.mcServerLevel;
        GpuChunkStepAccelerator accel = manager.getChunkAccelerator(serverLevel);
        if (accel == null) {
            return;
        }

        List<ProtoChunk> protoChunks = new ArrayList<>(chunksToGenerate.size());
        for (ChunkWrapper wrapper : chunksToGenerate) {
            ChunkAccess chunk = wrapper.getChunk();
            if (chunk instanceof ProtoChunk pc && pc.getNoiseBiomeChunk() == null) {
                protoChunks.add(pc);
            }
        }
        if (protoChunks.isEmpty()) {
            ci.cancel();
            return;
        }

        try {
            PalettedContainerFactory factory = serverLevel.palettedContainerFactory();
            accel.generateNoiseBiomes(protoChunks, factory);
            // Only cancel vanilla CPU method if every ProtoChunk was populated by the GPU
            boolean allFilled = true;
            for (ProtoChunk pc : protoChunks) {
                if (pc.getNoiseBiomeChunk() == null) {
                    allFilled = false;
                    break;
                }
            }
            if (allFilled) {
                ci.cancel();
            }
        } catch (Throwable t) {
            DhParallelismMod.LOGGER.warn("GPU StepBiomes dispatch failed; falling back to CPU for this batch", t);
        }
    }
}
