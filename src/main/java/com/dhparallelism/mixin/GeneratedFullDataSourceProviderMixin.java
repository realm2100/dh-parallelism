package com.dhparallelism.mixin;

import com.dhparallelism.DhParallelismMod;
import com.dhparallelism.generator.WorldGeneratorManager;
import com.seibel.distanthorizons.core.file.fullDatafile.GeneratedFullDataSourceProvider;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

/**
 * Raises DH's retrieval queue cap (default 20 * numberOfThreads, which can be as small as 40-80
 * on lower thread presets) when GPU generation is active, preventing frequent save-cache stalls
 * that starve the GPU to 0% utilization.
 */
@Mixin(value = GeneratedFullDataSourceProvider.class, remap = false)
public abstract class GeneratedFullDataSourceProviderMixin {
    @Inject(method = "getMaxRetrievalQueueCount", at = @At("RETURN"), cancellable = true)
    private static void dhParallelism$raiseQueueFloorForGpu(CallbackInfoReturnable<Integer> cir) {
        WorldGeneratorManager manager = DhParallelismMod.getManager();
        if (manager != null && manager.getConfig().enabled && !manager.getActiveGenerators().isEmpty()) {
            int current = cir.getReturnValue();
            int targetFloor = manager.getConfig().getDhQueueFloor();
            if (current < targetFloor) {
                cir.setReturnValue(targetFloor);
            }
        }
    }
}
