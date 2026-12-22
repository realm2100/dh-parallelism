package com.dhparallelism.client;

import com.seibel.distanthorizons.core.dataObjects.render.bufferBuilding.LodBufferContainer;

import java.util.function.BiConsumer;

/**
 * Duck interface mixed onto Distant Horizons' {@code LodRenderSection} so {@code LodQuadTreeMixin}
 * can tell whether a section's currently uploaded render buffer came from an empty (ungenerated /
 * missing-in-SQLite) {@code FullDataSourceV2} rather than real generated terrain (including valid
 * void sections such as The End, whose SQLite rows have {@code isEmpty == false}).
 *
 * <p>Kept outside {@code com.dhparallelism.mixin.*} because SpongePowered Mixin forbids loading
 * non-mixin classes directly from a declared mixin package.
 */
public interface LodRenderSectionEmptyState {
    boolean dhParallelism$isEmptyDataSource();

    void dhParallelism$markEmptyBufferContainer(LodBufferContainer container);

    /**
     * Explicit {@link BiConsumer} kept outside {@code LodRenderSectionMixin} so Fabric Mixin never
     * has to rewrite an {@code invokedynamic} lambda inside the target class.
     */
    final class EmptyBufferTagger implements BiConsumer<LodBufferContainer, Throwable> {
        private final LodRenderSectionEmptyState section;

        public EmptyBufferTagger(LodRenderSectionEmptyState section) {
            this.section = section;
        }

        @Override
        public void accept(LodBufferContainer container, Throwable err) {
            if (err == null && container != null && container.buffersUploaded) {
                this.section.dhParallelism$markEmptyBufferContainer(container);
            }
        }
    }
}
