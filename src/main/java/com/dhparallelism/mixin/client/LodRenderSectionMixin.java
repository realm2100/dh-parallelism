package com.dhparallelism.mixin.client;

import com.dhparallelism.client.LodRenderSectionEmptyState;
import com.dhparallelism.generator.VirtualLodService;
import com.llamalad7.mixinextras.injector.wrapmethod.WrapMethod;
import com.llamalad7.mixinextras.injector.wrapoperation.Operation;
import com.seibel.distanthorizons.api.interfaces.render.renderDef.AbstractDhApiRenderDefinition;
import com.seibel.distanthorizons.api.enums.rendering.EDhApiTerrainVertexFormat;
import com.seibel.distanthorizons.core.dataObjects.render.ColumnRenderSource;
import com.seibel.distanthorizons.core.dataObjects.render.bufferBuilding.LodBufferContainer;
import com.seibel.distanthorizons.core.dataObjects.render.bufferBuilding.LodQuadBuilder;
import com.seibel.distanthorizons.core.enums.EDhDirection;
import com.seibel.distanthorizons.core.file.fullDatafile.V2.FullDataSourceProviderV2;
import com.seibel.distanthorizons.core.render.QuadTree.LodRenderSection;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

import java.lang.ref.WeakReference;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.concurrent.CompletableFuture;

/**
 * Tracks whether a {@link LodRenderSection}'s active {@link LodBufferContainer} was built from an
 * empty (missing-in-SQLite / ungenerated) data source, and pins the section + its 4 cardinal
 * neighbors in {@code VirtualLodCache} while actively building a mesh so LRU eviction never causes
 * chunk-border walls or translucent water seams.
 */
@Mixin(value = LodRenderSection.class, remap = false)
public class LodRenderSectionMixin implements LodRenderSectionEmptyState {

    @Shadow
    @Final
    public long pos;

    @Shadow
    @Final
    private FullDataSourceProviderV2 fullDataSourceProvider;

    @Shadow
    public volatile LodBufferContainer renderBufferContainer;

    @Unique
    private volatile boolean dhParallelism$buildingEmptyDataSource;

    @Unique
    private volatile WeakReference<LodBufferContainer> dhParallelism$emptyBufferRef;

    @Unique
    private final Object dhParallelism$pinLock = new Object();

    @Unique
    private boolean dhParallelism$neighborhoodPinned;

    @WrapMethod(
            method = "getAndBuildRenderData()Lcom/seibel/distanthorizons/core/dataObjects/render/bufferBuilding/LodQuadBuilder;"
    )
    private LodQuadBuilder dhParallelism$pinAndPrefetchVirtualNeighborhood(Operation<LodQuadBuilder> original) {
        boolean pinnedHere = false;
        VirtualLodService service = VirtualLodService.getInstance();
        if (service != null) {
            synchronized (this.dhParallelism$pinLock) {
                if (!this.dhParallelism$neighborhoodPinned
                        && service.pinAndPrefetchNeighborhood(this.fullDataSourceProvider, this.pos)) {
                    this.dhParallelism$neighborhoodPinned = true;
                    pinnedHere = true;
                }
            }
        }
        try {
            return original.call();
        } finally {
            if (pinnedHere) {
                synchronized (this.dhParallelism$pinLock) {
                    if (this.dhParallelism$neighborhoodPinned) {
                        this.dhParallelism$neighborhoodPinned = false;
                        VirtualLodService svc = VirtualLodService.getInstance();
                        if (svc != null) {
                            svc.unpinNeighborhood(this.fullDataSourceProvider, this.pos);
                        }
                    }
                }
            }
        }
    }

    @Inject(
            method = "getRenderSourceForPos(JLcom/seibel/distanthorizons/core/enums/EDhDirection;Lcom/seibel/distanthorizons/api/interfaces/render/renderDef/AbstractDhApiRenderDefinition;)Lcom/seibel/distanthorizons/core/dataObjects/render/ColumnRenderSource;",
            at = @At("RETURN")
    )
    private void dhParallelism$recordCenterSourceEmpty(
            long pos,
            EDhDirection direction,
            AbstractDhApiRenderDefinition renderDef,
            CallbackInfoReturnable<ColumnRenderSource> cir
    ) {
        if (direction == null) {
            ColumnRenderSource source = cir.getReturnValue();
            this.dhParallelism$buildingEmptyDataSource = (source == null || source.isEmpty());
        }
    }

    @Inject(
            method = "uploadToGpuAsync(Ljava/util/concurrent/CompletableFuture;Ljava/util/ArrayList;Ljava/util/ArrayList;Ljava/util/ArrayList;Lcom/seibel/distanthorizons/api/enums/rendering/EDhApiTerrainVertexFormat;)Ljava/util/concurrent/CompletableFuture;",
            at = @At("RETURN")
    )
    private void dhParallelism$tagEmptyBufferContainer(
            CompletableFuture<Void> getAndBuildFuture,
            ArrayList<ByteBuffer> opaqueVbos,
            ArrayList<ByteBuffer> transparentVbos,
            ArrayList<ByteBuffer> withoutSsaoVbos,
            EDhApiTerrainVertexFormat vertexFormat,
            CallbackInfoReturnable<CompletableFuture<LodBufferContainer>> cir
    ) {
        if (!this.dhParallelism$buildingEmptyDataSource) {
            // Do not clear emptyBufferRef early: as soon as DH assigns the new non-empty container
            // to this.renderBufferContainer, identity comparison (current == ref.get()) flips to false atomically.
            return;
        }
        CompletableFuture<LodBufferContainer> uploadFuture = cir.getReturnValue();
        if (uploadFuture != null) {
            uploadFuture.whenComplete(new LodRenderSectionEmptyState.EmptyBufferTagger(this));
        }
    }

    @Inject(method = "close()V", at = @At("TAIL"))
    private void dhParallelism$clearEmptyStateOnClose(CallbackInfo ci) {
        synchronized (this.dhParallelism$pinLock) {
            if (this.dhParallelism$neighborhoodPinned) {
                this.dhParallelism$neighborhoodPinned = false;
                VirtualLodService service = VirtualLodService.getInstance();
                if (service != null) {
                    service.unpinNeighborhood(this.fullDataSourceProvider, this.pos);
                }
            }
        }
        this.dhParallelism$buildingEmptyDataSource = false;
        this.dhParallelism$emptyBufferRef = null;
    }

    @Override
    public void dhParallelism$markEmptyBufferContainer(LodBufferContainer container) {
        if (container != null) {
            this.dhParallelism$emptyBufferRef = new WeakReference<>(container);
        }
    }

    @Override
    public boolean dhParallelism$isEmptyDataSource() {
        LodBufferContainer current = this.renderBufferContainer;
        if (current == null) {
            return false;
        }
        WeakReference<LodBufferContainer> ref = this.dhParallelism$emptyBufferRef;
        return ref != null && ref.get() == current;
    }
}
