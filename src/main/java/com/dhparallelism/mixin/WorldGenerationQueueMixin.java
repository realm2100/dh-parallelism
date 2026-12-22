package com.dhparallelism.mixin;

import com.dhparallelism.DhParallelismMod;
import com.dhparallelism.config.DhParallelismConfig;
import com.dhparallelism.generator.DhCpuBackpressure;
import com.dhparallelism.generator.GpuLodWorldGenerator;
import com.dhparallelism.generator.WorldGeneratorManager;
import com.dhparallelism.stats.GenerationMetrics;
import com.seibel.distanthorizons.api.interfaces.override.worldGenerator.IDhApiWorldGenerator;
import com.seibel.distanthorizons.core.generation.queues.WorldGenerationQueue;
import com.seibel.distanthorizons.core.generation.tasks.DataSourceRetrievalTask;
import com.seibel.distanthorizons.core.level.IDhServerLevel;
import com.seibel.distanthorizons.core.pos.DhSectionPos;
import net.minecraft.server.level.ServerLevel;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

import java.util.List;
import java.util.Locale;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Hooks Distant Horizons' WorldGenerationQueue to:
 *  1. Display GPU / CPU fallback status directly in DH's native actionbar/chat/log progress message and F3 screen.
 *  2. Raise DH's in-flight concurrency limit from numberOfThreads+1 (2-4) to 48 when GPU generation is active,
 *     so our GPU micro-batcher receives full 16-section batches instead of starving the GPU to 0% utilization.
 */
@Mixin(value = WorldGenerationQueue.class, remap = false)
public abstract class WorldGenerationQueueMixin {
    @Shadow
    @Final
    private IDhApiWorldGenerator generator;

    @Shadow
    @Final
    private IDhServerLevel level;

    @Shadow
    @Final
    private ConcurrentHashMap<Long, DataSourceRetrievalTask> inProgressGenTasksByLodPos;

    @Inject(method = "isGeneratorBusy", at = @At("HEAD"), cancellable = true)
    private void dhParallelism$allowDeepGpuQueue(CallbackInfoReturnable<Boolean> cir) {
        if (this.generator instanceof GpuLodWorldGenerator gpuGen && gpuGen.isGpuActive()) {
            WorldGeneratorManager manager = DhParallelismMod.getManager();
            DhParallelismConfig cfg = manager != null ? manager.getConfig() : null;

            // Pause pulling new generation tasks whenever DH's downstream CPU meshing/SQLite pools are backed up
            if (cfg != null && DhCpuBackpressure.isBacklogged(cfg)) {
                cir.setReturnValue(true);
                return;
            }

            if (gpuGen.isParityChunkModeActive()) {
                int detail0InFlight = 0;
                for (Long pos : this.inProgressGenTasksByLodPos.keySet()) {
                    if (DhSectionPos.getDetailLevel(pos) <= DhSectionPos.SECTION_MINIMUM_DETAIL_LEVEL) {
                        detail0InFlight++;
                    }
                }
                int maxDetail0 = Math.max(4, Math.min(12, Runtime.getRuntime().availableProcessors()));
                if (detail0InFlight >= maxDetail0) {
                    cir.setReturnValue(true);
                    return;
                }
            }

            int maxInFlight = cfg != null ? cfg.getMaxInFlightDhTasks() : 16;
            cir.setReturnValue(this.inProgressGenTasksByLodPos.size() >= maxInFlight);
        }
    }

    @Inject(method = "getQueuedChunkCount", at = @At("RETURN"), cancellable = true)
    private void dhParallelism$includeInFlightGpuChunks(CallbackInfoReturnable<Integer> cir) {
        if (this.generator instanceof GpuLodWorldGenerator gpuGen && gpuGen.isGpuActive()) {
            int inProgressChunks = 0;
            for (Long pos : this.inProgressGenTasksByLodPos.keySet()) {
                int chunksWidth = DhSectionPos.getBlockWidth(pos) / 16;
                inProgressChunks += chunksWidth * chunksWidth;
            }
            if (inProgressChunks > 0) {
                cir.setReturnValue(cir.getReturnValue() + inProgressChunks);
            }
        }
    }

    @Inject(method = "getRetrievalTypeName", at = @At("HEAD"), cancellable = true)
    private void dhParallelism$overrideRetrievalTypeName(CallbackInfoReturnable<String> cir) {
        if (this.generator instanceof GpuLodWorldGenerator gpuGen) {
            if (gpuGen.isGpuActive()) {
                cir.setReturnValue("generating chunks [GPU: " + gpuGen.getShortGpuName() + "]");
            } else {
                cir.setReturnValue("generating chunks [GPU paused]");
            }
            return;
        }

        WorldGeneratorManager manager = DhParallelismMod.getManager();
        if (manager != null) {
            String reason = manager.getFallbackReason(dhParallelism$resolveDimId());
            cir.setReturnValue("generating chunks [CPU fallback: " + reason + "]");
        }
    }

    @Inject(method = "addDebugMenuStringsToList", at = @At("TAIL"))
    private void dhParallelism$appendF3Status(List<String> messageList, CallbackInfo ci) {
        if (this.generator instanceof GpuLodWorldGenerator gpuGen) {
            GenerationMetrics m = gpuGen.getMetrics();
            if (gpuGen.isGpuActive()) {
                messageList.add(String.format(
                        Locale.ROOT,
                        "DH Parallelism: GPU ACTIVE (%s) | %,.0f chunks/s | avg GPU %.2f ms",
                        gpuGen.getShortGpuName(),
                        m.getRecentChunksPerSecond(),
                        m.getAvgGpuMs()
                ));
            } else {
                messageList.add("DH Parallelism: GPU PAUSED (toggle with /dhparallelism toggle)");
            }
            return;
        }

        WorldGeneratorManager manager = DhParallelismMod.getManager();
        if (manager != null) {
            String reason = manager.getFallbackReason(dhParallelism$resolveDimId());
            messageList.add("DH Parallelism: CPU FALLBACK (" + reason + ")");
        }
    }

    @Unique
    private String dhParallelism$resolveDimId() {
        try {
            if (this.level != null && this.level.getServerLevelWrapper() != null) {
                Object raw = this.level.getServerLevelWrapper().getWrappedMcObject();
                if (raw instanceof ServerLevel serverLevel) {
                    return serverLevel.dimension().identifier().toString();
                }
                return this.level.getServerLevelWrapper().getDimensionName();
            }
        } catch (Throwable ignored) {
        }
        return null;
    }
}
