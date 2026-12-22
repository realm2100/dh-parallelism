package com.dhparallelism.mixin.client;

import com.dhparallelism.client.LodRenderSectionEmptyState;
import com.seibel.distanthorizons.api.interfaces.render.renderDef.AbstractDhApiRenderDefinition;
import com.seibel.distanthorizons.api.enums.rendering.EDhApiTerrainVertexFormat;
import com.seibel.distanthorizons.core.dataObjects.render.ColumnRenderSource;
import com.seibel.distanthorizons.core.dataObjects.render.bufferBuilding.LodBufferContainer;
import com.seibel.distanthorizons.core.enums.EDhDirection;
import com.seibel.distanthorizons.core.render.QuadTree.LodRenderSection;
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
 * empty (missing-in-SQLite / ungenerated) data source.
 *
 * <p>Uses a {@link WeakReference} identity check against {@code this.renderBufferContainer} so the
 * empty-to-populated transition is atomic with DH's buffer swap and never retains closed buffers.
 */
@Mixin(value = LodRenderSection.class, remap = false)
public class LodRenderSectionMixin implements LodRenderSectionEmptyState {

    @Shadow
    public volatile LodBufferContainer renderBufferContainer;

    @Unique
    private volatile boolean dhParallelism$buildingEmptyDataSource;

    @Unique
    private volatile WeakReference<LodBufferContainer> dhParallelism$emptyBufferRef;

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
