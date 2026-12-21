package com.dhparallelism.mixin;

import com.dhparallelism.DhParallelismMod;
import com.dhparallelism.generator.WorldGeneratorManager;
import com.seibel.distanthorizons.core.generation.queues.IFullDataSourceRetrievalQueue;
import com.seibel.distanthorizons.core.level.IDhServerLevel;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

/**
 * Eliminates the race condition in Distant Horizons where LodRequestModule's ticker thread starts
 * inside DhClientServerLevel.<init> and calls createRetrievalQueue() BEFORE DhApiLevelLoadEvent
 * fires (or finishes compiling the Vulkan compute shader).
 */
@Mixin(targets = "com.seibel.distanthorizons.core.level.ServerLevelModule$LodRequestState", remap = false)
public abstract class ServerLevelModuleLodRequestStateMixin {
    @Inject(method = "createRetrievalQueue", at = @At("HEAD"))
    private static void dhParallelism$ensureBoundBeforeQueueCreation(
            IDhServerLevel level,
            CallbackInfoReturnable<IFullDataSourceRetrievalQueue> cir
    ) {
        WorldGeneratorManager manager = DhParallelismMod.getManager();
        if (manager != null && level != null) {
            manager.ensureGeneratorBound(level, level.getLevelWrapper());
        }
    }
}
