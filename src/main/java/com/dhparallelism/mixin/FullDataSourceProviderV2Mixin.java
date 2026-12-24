package com.dhparallelism.mixin;

import com.dhparallelism.DhParallelismMod;
import com.dhparallelism.generator.FullDataSourceProviderAccess;
import com.dhparallelism.generator.GpuLodWorldGenerator;
import com.dhparallelism.generator.VirtualLodService;
import com.dhparallelism.generator.WorldGeneratorManager;
import com.dhparallelism.stats.GenerationMetrics;
import com.seibel.distanthorizons.core.dataObjects.fullData.sources.FullDataSourceV2;
import com.seibel.distanthorizons.core.enums.EDhDirection;
import com.seibel.distanthorizons.core.file.fullDatafile.V2.FullDataSourceProviderV2;
import com.seibel.distanthorizons.core.wrapperInterfaces.world.ILevelWrapper;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

import java.util.List;
import java.util.Locale;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Intercepts Distant Horizons' {@link FullDataSourceProviderV2} read path to serve unvisited
 * sections from {@code VirtualLodCache} / Vulkan compute and composite sparse SQLite {@code LIGHT}
 * overlays on top without writing virtual sections to disk.
 */
@Mixin(value = FullDataSourceProviderV2.class, remap = false)
public abstract class FullDataSourceProviderV2Mixin implements FullDataSourceProviderAccess {
    @Shadow
    @Final
    protected AtomicBoolean isShutdownRef;

    @Shadow
    @Final
    protected ILevelWrapper levelWrapper;

    @Override
    public ILevelWrapper dhParallelism$getLevelWrapper() {
        return this.levelWrapper;
    }

    @Inject(
            method = "get(J)Lcom/seibel/distanthorizons/core/dataObjects/fullData/sources/FullDataSourceV2;",
            at = @At("HEAD"),
            cancellable = true
    )
    private void dhParallelism$serveVirtualGet(long pos, CallbackInfoReturnable<FullDataSourceV2> cir) {
        if (this.isShutdownRef.get()) {
            return;
        }
        VirtualLodService service = VirtualLodService.getInstance();
        if (service == null) {
            return;
        }
        FullDataSourceV2 virtualOrComposited = service.resolveVirtualGet((FullDataSourceProviderV2) (Object) this, pos);
        if (virtualOrComposited != null) {
            cir.setReturnValue(virtualOrComposited);
        }
    }

    @Inject(
            method = "getAdjForDirection(JLcom/seibel/distanthorizons/core/enums/EDhDirection;)Lcom/seibel/distanthorizons/core/dataObjects/fullData/sources/FullDataSourceV2;",
            at = @At("HEAD"),
            cancellable = true
    )
    private void dhParallelism$serveVirtualGetAdj(
            long pos,
            EDhDirection adjDir,
            CallbackInfoReturnable<FullDataSourceV2> cir
    ) {
        if (this.isShutdownRef.get()) {
            return;
        }
        VirtualLodService service = VirtualLodService.getInstance();
        if (service == null) {
            return;
        }
        FullDataSourceV2 virtualOrComposited = service.resolveVirtualGetAdj(
                (FullDataSourceProviderV2) (Object) this, pos, adjDir);
        if (virtualOrComposited != null) {
            cir.setReturnValue(virtualOrComposited);
        }
    }

    @Inject(method = "close()V", at = @At("HEAD"))
    private void dhParallelism$unregisterVirtualProvider(CallbackInfo ci) {
        VirtualLodService service = VirtualLodService.getInstance();
        if (service != null) {
            service.unregisterProvider((FullDataSourceProviderV2) (Object) this);
        }
    }

    @Inject(method = "addDebugMenuStringsToList(Ljava/util/List;)V", at = @At("TAIL"))
    private void dhParallelism$appendVirtualF3Status(List<String> messageList, CallbackInfo ci) {
        WorldGeneratorManager manager = DhParallelismMod.getManager();
        if (manager == null) {
            return;
        }
        FullDataSourceProviderV2 self = (FullDataSourceProviderV2) (Object) this;
        String dimId = VirtualLodService.resolveDimensionId(self);
        if (!manager.getConfig().enabled) {
            messageList.add("DH Parallelism: GPU PAUSED (toggle with /dhparallelism toggle)");
            return;
        }
        GpuLodWorldGenerator gpuGen = manager.getVirtualGeneratorFor(dimId);
        if (gpuGen != null && gpuGen.isGpuActive()) {
            GenerationMetrics m = gpuGen.getMetrics();
            messageList.add(String.format(
                    Locale.ROOT,
                    "DH Parallelism: GPU ACTIVE (%s) | %,.0f chunks/s | avg GPU %.2f ms",
                    gpuGen.getShortGpuName(),
                    m.getRecentChunksPerSecond(),
                    m.getAvgGpuMs()
            ));
            VirtualLodService service = manager.getVirtualLodService();
            if (service != null) {
                messageList.add("DH Parallelism: " + service.formatStatusLine(dimId));
            }
        } else {
            String reason = manager.getFallbackReason(dimId);
            messageList.add("DH Parallelism: CPU FALLBACK (" + reason + ")");
        }
    }
}
