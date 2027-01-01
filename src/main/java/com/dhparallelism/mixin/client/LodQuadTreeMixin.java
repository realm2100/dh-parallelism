package com.dhparallelism.mixin.client;

import com.dhparallelism.DhParallelismMod;
import com.dhparallelism.client.LodRenderSectionEmptyState;
import com.dhparallelism.config.DhParallelismConfig;
import com.dhparallelism.generator.LodQuadTreeSelectiveReload;
import com.dhparallelism.generator.VirtualLodService;
import com.dhparallelism.generator.WorldGeneratorManager;
import com.seibel.distanthorizons.core.file.fullDatafile.V2.FullDataSourceProviderV2;
import com.seibel.distanthorizons.core.pos.DhSectionPos;
import com.seibel.distanthorizons.core.pos.blockPos.DhBlockPos2D;
import com.seibel.distanthorizons.core.render.CameraZoom;
import com.seibel.distanthorizons.core.render.QuadTree.LodQuadTree;
import com.seibel.distanthorizons.core.render.QuadTree.LodRenderSection;
import com.seibel.distanthorizons.core.render.QuadTree.QuadTreeTickNodeHolder;
import com.seibel.distanthorizons.core.util.objects.quadTree.QuadNode;
import net.minecraft.client.Minecraft;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.Redirect;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.Iterator;
import java.util.concurrent.locks.ReentrantLock;

/**
 * Client QuadTree enhancements for Distant Horizons:
 * <ol>
 *   <li>Lazy / zoom-aware Detail-0 LOD gating outside {@link DhParallelismConfig#lazyDetail0RadiusChunks}.</li>
 *   <li>While actively zoomed in ({@code CameraZoom.INSTANCE.magnification > 1.0}), prevents DH's
 *       zoom-induced detail subdivision from hiding an already-rendered coarse leaf behind
 *       ungenerated 0-vertex empty children while still forwarding those empty child leaves to
 *       DH's retrieval queue so they generate and swap in seamlessly.</li>
 * </ol>
 */
@Mixin(value = LodQuadTree.class, remap = false)
public abstract class LodQuadTreeMixin implements LodQuadTreeSelectiveReload {

    @Shadow
    @Final
    private FullDataSourceProviderV2 fullDataSourceProvider;

    @Shadow
    @Final
    private ReentrantLock treeTickLock;

    @Shadow
    private int waitingRenderLoadCount;

    @Shadow
    @Final
    private QuadTreeTickNodeHolder tickNodeHolder;

    @Shadow
    private byte maxLeafRenderDetailLevel;

    @Shadow
    private byte minRootRenderDetailLevel;

    @Shadow
    private double detailDropOffDistanceUnit;

    @Shadow
    private double detailDropOffLogBase;

    /**
     * Lazily allocated (no field initializer in {@code @Mixin} {@code <init>}) to hold zoom-suppressed
     * empty leaf nodes for the current tick so they still get queued for world generation.
     */
    @Unique
    private ArrayList<QuadNode<LodRenderSection>> dhParallelism$suppressedEmptyLeaves;

    @Unique
    private ArrayList<QuadNode<LodRenderSection>> dhParallelism$getSuppressedEmptyLeaves() {
        ArrayList<QuadNode<LodRenderSection>> list = this.dhParallelism$suppressedEmptyLeaves;
        if (list == null) {
            list = new ArrayList<>();
            this.dhParallelism$suppressedEmptyLeaves = list;
        }
        return list;
    }

    @Inject(
            method = "updateAllRenderSections(Lcom/seibel/distanthorizons/core/pos/blockPos/DhBlockPos2D;)V",
            at = @At("HEAD")
    )
    private void dhParallelism$clearSuppressedEmptyLeaves(DhBlockPos2D targetPos, CallbackInfo ci) {
        if (this.dhParallelism$suppressedEmptyLeaves != null) {
            this.dhParallelism$suppressedEmptyLeaves.clear();
        }
    }

    /**
     * Defers Distant Horizons render-section loading while DH Parallelism is actively compiling
     * the Vulkan compute shader for this dimension so DH does not waste CPU meshing throwaway
     * SQLite/0-vertex LOD buffers that would immediately be discarded once the shader finishes.
     */
    @Inject(
            method = "loadQueuedSections(Lcom/seibel/distanthorizons/core/pos/blockPos/DhBlockPos2D;Ljava/util/HashSet;)V",
            at = @At("HEAD"),
            cancellable = true
    )
    private void dhParallelism$deferLoadsWhileCompiling(
            DhBlockPos2D targetPos,
            HashSet<LodRenderSection> loadSections,
            CallbackInfo ci
    ) {
        if (this.fullDataSourceProvider == null) {
            return;
        }
        String dimId = VirtualLodService.resolveDimensionId(this.fullDataSourceProvider);
        if (WorldGeneratorManager.isDimensionCompiling(dimId)) {
            this.waitingRenderLoadCount = (loadSections != null ? loadSections.size() : 0)
                    + (this.tickNodeHolder != null ? this.tickNodeHolder.getWaitingForParentCount() : 0);
            ci.cancel();
        }
    }

    @Override
    public int dhParallelism$reloadNonCompleteLightSections(VirtualLodService service) {
        int queued = 0;
        this.treeTickLock.lock();
        try {
            LodQuadTree self = (LodQuadTree) (Object) this;
            Iterator<QuadNode<LodRenderSection>> it = self.nodeIterator();
            while (it.hasNext()) {
                QuadNode<LodRenderSection> node = it.next();
                if (node == null || node.value == null) {
                    continue;
                }
                LodRenderSection section = node.value;
                if (!section.canRender() && !section.gpuUploadInProgress()) {
                    continue;
                }
                if (service != null
                        && !dhParallelism$isEmptySection(section)
                        && service.isCompleteLightInSqlite(this.fullDataSourceProvider, node.sectionPos)) {
                    // Already rendered from complete visited SQLite LIGHT data: leave VBO untouched
                    continue;
                }
                self.queuePosToReload(node.sectionPos);
                queued++;
            }
        } finally {
            this.treeTickLock.unlock();
        }
        return queued;
    }

    @Inject(
            method = "onDetailLevelTooLow(Lcom/seibel/distanthorizons/core/pos/blockPos/DhBlockPos2D;Lcom/seibel/distanthorizons/core/util/objects/quadTree/QuadNode;Lcom/seibel/distanthorizons/core/util/objects/quadTree/QuadNode;Z)Z",
            at = @At("RETURN"),
            require = 0
    )
    private void dhParallelism$keepParentWhileChildrenAreEmpty(
            DhBlockPos2D targetPos,
            QuadNode<LodRenderSection> rootNode,
            QuadNode<LodRenderSection> parentNode,
            boolean parentEnabled,
            CallbackInfoReturnable<Boolean> cir
    ) {
        // Strictly zoom-only: never interfere with normal unzoomed QuadTree loading/subdivision
        CameraZoom zoom = CameraZoom.INSTANCE;
        if (zoom == null || zoom.magnification <= 1.0) {
            return;
        }
        if (targetPos == null || !cir.getReturnValue() || parentNode == null || parentNode == rootNode) {
            return;
        }
        QuadTreeTickNodeHolder holder = this.tickNodeHolder;
        if (holder == null) {
            return;
        }
        HashSet<QuadNode<LodRenderSection>> disableNodes = holder.getDisableNodes();
        if (disableNodes == null || !disableNodes.contains(parentNode)) {
            return;
        }
        LodRenderSection parentSection = parentNode.value;
        if (parentSection == null || !parentSection.canRender() || dhParallelism$isEmptySection(parentSection)) {
            return;
        }

        // Only protect a node that was a rendered leaf (or finer) before zoom and was forced to
        // subdivide *because* of zoom — never let a coarse Detail 10/11 ancestor suppress normal children.
        long parentPos = parentNode.sectionPos;
        byte parentDetail = DhSectionPos.getDetailLevel(parentPos);
        if (parentDetail >= 12) {
            return;
        }
        double radius = DhSectionPos.getBlockWidth(parentPos) * (Math.sqrt(2.0) / 2.0);
        int centerX = DhSectionPos.getCenterBlockPosX(parentPos);
        int centerZ = DhSectionPos.getCenterBlockPosZ(parentPos);
        if (!zoom.coneIntersectsCircle(targetPos.x, targetPos.z, centerX, centerZ, radius)) {
            return;
        }
        if (!dhParallelism$isZoomInducedSubdivision(targetPos, parentDetail, centerX, centerZ, radius)) {
            return;
        }

        ArrayList<QuadNode<LodRenderSection>> suppressed = dhParallelism$getSuppressedEmptyLeaves();
        if (!dhParallelism$collectActiveEmptyDescendants(parentNode, disableNodes, suppressed)) {
            return;
        }

        // Keep the valid coarse leaf rendered instead of punching a hole with empty zoom children,
        // while keeping the suppressed empty leaves queued for generation.
        disableNodes.remove(parentNode);
        holder.getEnabledNodes().add(parentNode);
        dhParallelism$disableSubtree(parentNode, holder);
    }

    @Redirect(
            method = "updateAllRenderSections(Lcom/seibel/distanthorizons/core/pos/blockPos/DhBlockPos2D;)V",
            at = @At(
                    value = "INVOKE",
                    target = "Lcom/seibel/distanthorizons/core/render/QuadTree/QuadTreeTickNodeHolder;getWorldGenNodesNearToFar(Lcom/seibel/distanthorizons/core/pos/blockPos/DhBlockPos2D;)Ljava/util/ArrayList;"
            )
    )
    private ArrayList<QuadNode<LodRenderSection>> dhParallelism$includeSuppressedEmptyLeavesInWorldGen(
            QuadTreeTickNodeHolder holder,
            DhBlockPos2D targetPos
    ) {
        ArrayList<QuadNode<LodRenderSection>> nodes = holder.getWorldGenNodesNearToFar(targetPos);
        ArrayList<QuadNode<LodRenderSection>> suppressed = this.dhParallelism$suppressedEmptyLeaves;
        if (suppressed != null && !suppressed.isEmpty()) {
            // Prepend suppressed empty leaves so zoom-requested finer sections are inspected first
            nodes.addAll(0, suppressed);
            suppressed.clear();
        }
        return nodes;
    }

    @Unique
    private boolean dhParallelism$isZoomInducedSubdivision(
            DhBlockPos2D targetPos,
            byte parentDetail,
            int centerX,
            int centerZ,
            double radius
    ) {
        double unit = this.detailDropOffDistanceUnit;
        double logBase = this.detailDropOffLogBase;
        if (unit <= 0.0 || logBase <= 0.0) {
            return false;
        }
        double dist = targetPos.dist(centerX, centerZ);
        int dropOff = (int) (Math.log(dist / unit) / logBase);
        byte unzoomedDataDetail = (byte) Math.max((int) this.maxLeafRenderDetailLevel, Math.min(14, dropOff));
        if (unzoomedDataDetail == 0
                && dhParallelism$shouldGateDetail0WhenUnzoomed(targetPos, parentDetail, centerX, centerZ, radius)) {
            unzoomedDataDetail = 1;
        }
        byte unzoomedSectionDetail = (byte) (Math.min((int) unzoomedDataDetail, (int) this.minRootRenderDetailLevel) + 6);
        return parentDetail <= unzoomedSectionDetail;
    }

    @Unique
    private static void dhParallelism$disableSubtree(
            QuadNode<LodRenderSection> parent,
            QuadTreeTickNodeHolder holder
    ) {
        for (int i = 0; i < 4; i++) {
            QuadNode<LodRenderSection> child = parent.getChildByIndex(i);
            if (child != null) {
                holder.removeEnableAndDisableNode(child);
                dhParallelism$disableSubtree(child, holder);
            }
        }
    }

    @Unique
    private static boolean dhParallelism$isEmptySection(LodRenderSection section) {
        return section instanceof LodRenderSectionEmptyState state && state.dhParallelism$isEmptyDataSource();
    }

    /**
     * Walks active (non-disabled) rendered descendants under {@code parent} and appends any whose
     * uploaded buffer came from an empty/missing SQLite data source.
     */
    @Unique
    private static boolean dhParallelism$collectActiveEmptyDescendants(
            QuadNode<LodRenderSection> parent,
            HashSet<QuadNode<LodRenderSection>> disableNodes,
            ArrayList<QuadNode<LodRenderSection>> outEmptyLeaves
    ) {
        boolean foundAny = false;
        for (int i = 0; i < 4; i++) {
            QuadNode<LodRenderSection> child = parent.getChildByIndex(i);
            if (child == null) {
                continue;
            }
            if (!disableNodes.contains(child)) {
                // Active rendered node for this quadrant; stop recursing below it
                if (child.value != null && dhParallelism$isEmptySection(child.value)) {
                    outEmptyLeaves.add(child);
                    foundAny = true;
                }
            } else {
                // Disabled (either subdivided to finer children or out of bounds) — descend
                if (dhParallelism$collectActiveEmptyDescendants(child, disableNodes, outEmptyLeaves)) {
                    foundAny = true;
                }
            }
        }
        return foundAny;
    }

    @Unique
    private static boolean dhParallelism$shouldGateDetail0WhenUnzoomed(
            DhBlockPos2D targetPos,
            byte sectionDetail,
            int centerX,
            int centerZ,
            double radius
    ) {
        WorldGeneratorManager manager = DhParallelismMod.getManager();
        if (manager == null) {
            return false;
        }
        DhParallelismConfig config = manager.getConfig();
        if (!config.enabled || config.lazyDetail0RadiusChunks < 0) {
            return false;
        }

        int effectiveChunks = config.lazyDetail0RadiusChunks;
        if (effectiveChunks == 0) {
            // "Zoom Only": keep Detail 0 only right at the vanilla chunk boundary (+2 chunks) so real chunks
            // meet LODs seamlessly, deferring all further Detail 0 until zoomed or approached.
            Minecraft mc = Minecraft.getInstance();
            int mcRd = (mc != null && mc.options != null) ? mc.options.getEffectiveRenderDistance() : 12;
            effectiveChunks = Math.max(4, mcRd + 2);
        }

        // For Detail-0 (section detail 6) and Detail-1 (section detail 7) nodes, evaluate distance
        // using the shared 128x128 Detail-1 parent cell center & radius so a Detail-1 parent and all
        // 4 of its Detail-0 children ALWAYS agree on the gating decision (eliminates neighbor detail
        // mismatches and extra skirt geometry along the Detail-0 ring boundary).
        double evalCenterX = centerX;
        double evalCenterZ = centerZ;
        double evalRadius = radius;
        if (sectionDetail <= 7) {
            evalCenterX = (Math.floorDiv(centerX, 128) * 128) + 64.0;
            evalCenterZ = (Math.floorDiv(centerZ, 128) * 128) + 64.0;
            evalRadius = 128.0 * (Math.sqrt(2.0) / 2.0);
        }

        double edgeDistBlocks = Math.hypot(evalCenterX - targetPos.x, evalCenterZ - targetPos.z) - evalRadius;
        return edgeDistBlocks > effectiveChunks * 16.0;
    }

    @Inject(
            method = "calcExpectedDetailLevel(Lcom/seibel/distanthorizons/core/pos/blockPos/DhBlockPos2D;JIID)B",
            at = @At("RETURN"),
            cancellable = true
    )
    private void dhParallelism$gateDistantDetail0(
            DhBlockPos2D targetPos,
            long pos,
            int centerX,
            int centerZ,
            double radius,
            CallbackInfoReturnable<Byte> cir
    ) {
        if (cir.getReturnValue() != 0 || targetPos == null) {
            return;
        }

        // Allow Detail 0 immediately whenever the player zooms into this section (spyglass / zoom mods)
        CameraZoom zoom = CameraZoom.INSTANCE;
        if (zoom != null && zoom.magnification > 1.0
                && zoom.coneIntersectsCircle(targetPos.x, targetPos.z, centerX, centerZ, radius)) {
            return;
        }

        byte sectionDetail = DhSectionPos.getDetailLevel(pos);
        if (dhParallelism$shouldGateDetail0WhenUnzoomed(targetPos, sectionDetail, centerX, centerZ, radius)) {
            cir.setReturnValue((byte) 1);
        }
    }
}
