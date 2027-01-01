package com.dhparallelism.generator;

/**
 * Duck interface implemented by {@code LodQuadTreeMixin} allowing thread-safe selective section
 * reloads without nuking already-rendered {@code COMPLETE_LIGHT} (visited real-chunk) VBOs.
 */
public interface LodQuadTreeSelectiveReload {
    /**
     * Queues all rendered or uploading non-{@code COMPLETE_LIGHT} sections in this QuadTree to
     * reload seamlessly (setting {@code renderDataDirty = true} without discarding existing VBOs).
     *
     * @return number of sections queued for reload
     */
    int dhParallelism$reloadNonCompleteLightSections(VirtualLodService service);
}
