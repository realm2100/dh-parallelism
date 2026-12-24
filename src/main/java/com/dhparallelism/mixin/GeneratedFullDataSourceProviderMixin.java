package com.dhparallelism.mixin;

import com.dhparallelism.generator.VirtualLodService;
import com.seibel.distanthorizons.core.file.fullDatafile.GeneratedFullDataSourceProvider;
import com.seibel.distanthorizons.core.file.fullDatafile.V2.FullDataSourceProviderV2;
import com.seibel.distanthorizons.core.generation.tasks.DataSourceRetrievalResult;
import com.seibel.distanthorizons.core.generation.tasks.ERetrievalResultState;
import it.unimi.dsi.fastutil.longs.LongArrayList;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Hooks Distant Horizons' {@link GeneratedFullDataSourceProvider} so that whenever GPU Virtual LOD
 * Streaming is active for a section, redundant {@code WorldGenerationQueue} retrieval tasks are
 * suppressed and pure virtual ({@code FEATURES}-only) sections are never written to SQLite.
 */
@Mixin(value = GeneratedFullDataSourceProvider.class, remap = false)
public abstract class GeneratedFullDataSourceProviderMixin {
    @Shadow
    @Final
    private ConcurrentHashMap<Long, CompletableFuture<DataSourceRetrievalResult>> queuedRetrievalFutureByPos;

    @Inject(
            method = "getPositionsToRetrieve(JB)Lit/unimi/dsi/fastutil/longs/LongArrayList;",
            at = @At("HEAD"),
            cancellable = true
    )
    private void dhParallelism$skipRetrievalWhenVirtualActive(
            long pos,
            byte detailLevel,
            CallbackInfoReturnable<LongArrayList> cir
    ) {
        VirtualLodService service = VirtualLodService.getInstance();
        if (service != null && service.isVirtualStreamingActiveFor((FullDataSourceProviderV2) (Object) this, pos)) {
            // Section is fulfilled on-demand via VirtualLodCache / Vulkan GPU — do not queue
            // duplicate WorldGenerationQueue tasks or SQLite writes.
            cir.setReturnValue(new LongArrayList());
        }
    }

    @Inject(
            method = "onWorldGenTaskComplete(Ljava/lang/Long;Lcom/seibel/distanthorizons/core/generation/tasks/DataSourceRetrievalResult;Ljava/lang/Throwable;)V",
            at = @At("HEAD"),
            cancellable = true
    )
    private void dhParallelism$suppressVirtualSqlitePersistOnLateGenComplete(
            Long pos,
            DataSourceRetrievalResult genTaskResult,
            Throwable exception,
            CallbackInfo ci
    ) {
        if (pos == null || exception != null || genTaskResult == null
                || genTaskResult.state != ERetrievalResultState.SUCCESS
                || genTaskResult.dataSource == null) {
            return;
        }
        VirtualLodService service = VirtualLodService.getInstance();
        if (service != null
                && service.isVirtualStreamingActiveFor((FullDataSourceProviderV2) (Object) this, pos)
                && !VirtualLodService.hasAnyLightColumn(genTaskResult.dataSource)) {
            try {
                genTaskResult.dataSource.close();
            } finally {
                this.queuedRetrievalFutureByPos.remove(pos);
            }
            ci.cancel();
        }
    }
}
