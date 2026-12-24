package com.dhparallelism.mixin.client;

import com.dhparallelism.client.FrameTimeGovernor;
import net.minecraft.client.Minecraft;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * Lightweight client render-loop hook sampling per-frame wall-clock time for
 * {@link FrameTimeGovernor} with zero allocations.
 */
@Mixin(Minecraft.class)
public abstract class MinecraftFrameTimeMixin {
    @Inject(method = "runTick", at = @At("TAIL"))
    private void dhParallelism$sampleFrameTime(boolean renderLevel, CallbackInfo ci) {
        if (renderLevel) {
            FrameTimeGovernor.onFrameEnd((Minecraft) (Object) this);
        }
    }
}
