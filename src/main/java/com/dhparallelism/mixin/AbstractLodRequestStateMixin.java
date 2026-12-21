package com.dhparallelism.mixin;

import com.dhparallelism.generator.GpuLodWorldGenerator;
import com.seibel.distanthorizons.api.interfaces.override.worldGenerator.IDhApiWorldGenerator;
import com.seibel.distanthorizons.core.generation.queues.AbstractLodRequestState;
import com.seibel.distanthorizons.core.generation.queues.IFullDataSourceRetrievalQueue;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

/**
 * Decouples DH Parallelism's progress HUD from Distant Horizons' own progress overlay:
 *  1. Reports true wall-clock GPU chunks/sec to DH's F3 debug screen.
 *  2. Snapshots DH's live remaining/queued chunk counts onto GpuLodWorldGenerator and suppresses
 *     DH's competing overlay messages when GPU generation is active (eliminating "ETA: 0s" flashing
 *     and letting DH Parallelism's own decoupled progressDisplayMode control HUD visibility).
 */
@Mixin(value = AbstractLodRequestState.class, remap = false)
public abstract class AbstractLodRequestStateMixin {
    @Shadow
    @Final
    public IFullDataSourceRetrievalQueue retrievalQueue;

    @Inject(method = "getEstimatedChunksPerSecond", at = @At("HEAD"), cancellable = true)
    private void dhParallelism$useTrueGpuThroughput(CallbackInfoReturnable<Double> cir) {
        GpuLodWorldGenerator gpuGen = dhParallelism$getActiveGpuGenerator();
        if (gpuGen != null) {
            double cps = gpuGen.getMetrics().getRecentChunksPerSecond();
            if (cps > 0.0) {
                cir.setReturnValue(cps);
            }
        }
    }

    @Inject(method = "sendRetrievalProgress", at = @At("HEAD"), cancellable = true)
    private void dhParallelism$captureSnapshotAndSuppressCompetingDhOverlay(CallbackInfo ci) {
        GpuLodWorldGenerator gpuGen = dhParallelism$getActiveGpuGenerator();
        if (gpuGen == null) {
            return;
        }
        long dhEstimatedRemaining = this.retrievalQueue.getRetrievalEstimatedRemainingChunkCount();
        long queuedAndInFlight = this.retrievalQueue.getQueuedChunkCount();
        gpuGen.updateDhQueueSnapshot(dhEstimatedRemaining, queuedAndInFlight);
        // Suppress DH's own overlay/chat progress so it never fights with DH Parallelism's decoupled HUD
        ci.cancel();
    }

    @Unique
    private GpuLodWorldGenerator dhParallelism$getActiveGpuGenerator() {
        if (this.retrievalQueue instanceof WorldGenerationQueueAccessor accessor) {
            IDhApiWorldGenerator gen = accessor.dhParallelism$getGenerator();
            if (gen instanceof GpuLodWorldGenerator gpuGen && gpuGen.isGpuActive()) {
                return gpuGen;
            }
        }
        return null;
    }
}
