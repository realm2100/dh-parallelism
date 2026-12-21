package com.dhparallelism.mixin;

import com.seibel.distanthorizons.api.interfaces.override.worldGenerator.IDhApiWorldGenerator;
import com.seibel.distanthorizons.core.generation.queues.WorldGenerationQueue;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

@Mixin(value = WorldGenerationQueue.class, remap = false)
public interface WorldGenerationQueueAccessor {
    @Accessor("generator")
    IDhApiWorldGenerator dhParallelism$getGenerator();
}
