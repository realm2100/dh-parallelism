package com.dhparallelism.mixin.client;

import com.dhparallelism.DhParallelismMod;
import com.dhparallelism.generator.WorldGeneratorManager;
import com.seibel.distanthorizons.core.api.internal.rendering.DhRenderState;
import com.seibel.distanthorizons.core.render.CameraZoom;
import com.seibel.distanthorizons.core.util.math.DhMat4f;
import net.minecraft.client.Camera;
import net.minecraft.client.Minecraft;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.core.BlockPos;
import net.minecraft.world.level.ClipContext;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.phys.BlockHitResult;
import net.minecraft.world.phys.HitResult;
import net.minecraft.world.phys.Vec3;
import net.minecraft.world.phys.shapes.CollisionContext;
import org.joml.Vector3fc;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * Prevents Distant Horizons' 2D XZ zoom cone from generating occluded distant LODs when the entire
 * zoomed viewport is blocked by solid vanilla terrain, ground, hills, or walls inside Minecraft's
 * loaded chunk radius.
 *
 * <p>Only ever tightens {@code maxViewDistanceInBlocks} when ALL 6 zoomed viewport sample rays
 * (center, top-center, and all 4 corners) hit opaque, solid-rendering vanilla blocks. If even a
 * single ray reaches sky, passes through glass/leaves/water, or exits loaded vanilla chunks,
 * zoom behavior is left completely untouched.</p>
 */
@Mixin(value = CameraZoom.class, remap = false)
public abstract class CameraZoomOcclusionMixin {

    @Shadow
    public double magnification;

    @Shadow
    public double maxViewDistanceInBlocks;

    @Unique
    private static final double[][] SAMPLE_OFFSETS = {
            {0.0, 0.0},
            {0.0, 0.90},
            {-0.85, 0.85},
            {0.85, 0.85},
            {-0.85, -0.85},
            {0.85, -0.85}
    };

    @Inject(method = "update(Lcom/seibel/distanthorizons/core/api/internal/rendering/DhRenderState;)V", at = @At("TAIL"))
    private void dhParallelism$clampOccludedZoomCone(DhRenderState renderState, CallbackInfo ci) {
        if (this.magnification <= 1.0 || renderState == null) {
            return;
        }
        WorldGeneratorManager manager = DhParallelismMod.getManager();
        if (manager == null || !manager.getConfig().enabled) {
            return;
        }
        Minecraft mc = Minecraft.getInstance();
        if (mc == null || mc.level == null || mc.gameRenderer == null || mc.options == null) {
            return;
        }
        ClientLevel level = mc.level;
        Camera camera = mc.gameRenderer.mainCamera();
        if (camera == null) {
            return;
        }
        DhMat4f proj = renderState.mcProjectionMatrix;
        if (proj == null) {
            return;
        }
        if (proj.equals(DhMat4f.IDENTITY)) {
            proj = renderState.mcModelViewMatrix;
            if (proj == null) {
                return;
            }
        }

        double m0Len = Math.sqrt(proj.m00 * proj.m00 + proj.m01 * proj.m01 + proj.m02 * proj.m02);
        double m1Len = Math.sqrt(proj.m10 * proj.m10 + proj.m11 * proj.m11 + proj.m12 * proj.m12);
        if (m0Len < 1e-4 || m1Len < 1e-4) {
            return;
        }
        double tanHalfH = 1.0 / m0Len;
        double tanHalfV = 1.0 / m1Len;

        int vanillaRdBlocks = Math.max(32, mc.options.getEffectiveRenderDistance() * 16);
        double maxRayDist = Math.min(256.0, vanillaRdBlocks + 16.0);

        Vec3 eye = camera.position();
        Vector3fc fwd = camera.forwardVector();
        Vector3fc left = camera.leftVector();
        Vector3fc up = camera.upVector();

        double maxHitHorizDist = 0.0;
        for (double[] off : SAMPLE_OFFSETS) {
            // leftVector points left, so negative horizontal offset uses +left and positive uses -left
            double sx = -off[0] * tanHalfH;
            double sy = off[1] * tanHalfV;
            double dx = fwd.x() + left.x() * sx + up.x() * sy;
            double dy = fwd.y() + left.y() * sx + up.y() * sy;
            double dz = fwd.z() + left.z() * sx + up.z() * sy;
            double len = Math.sqrt(dx * dx + dy * dy + dz * dz);
            if (len < 1e-6) {
                return;
            }
            double invLen = maxRayDist / len;
            Vec3 end = new Vec3(eye.x + dx * invLen, eye.y + dy * invLen, eye.z + dz * invLen);

            BlockHitResult hit = level.clip(new ClipContext(
                    eye, end, ClipContext.Block.VISUAL, ClipContext.Fluid.NONE, CollisionContext.empty()));
            if (hit == null || hit.getType() != HitResult.Type.BLOCK) {
                // At least one ray reaches sky or exits vanilla render distance: not occluded
                return;
            }
            BlockPos hitPos = hit.getBlockPos();
            if (!level.isLoaded(hitPos)) {
                return;
            }
            BlockState state = level.getBlockState(hitPos);
            // Non-occluding blocks (glass, leaves, fences, grass, water, etc.) may reveal distant LODs behind them
            if (!state.canOcclude()) {
                return;
            }
            Vec3 loc = hit.getLocation();
            double hDist = Math.hypot(loc.x - eye.x, loc.z - eye.z);
            if (hDist > maxHitHorizDist) {
                maxHitHorizDist = hDist;
            }
        }

        // Every sampled ray across the entire zoomed viewport hit solid opaque vanilla blocks!
        if (maxHitHorizDist <= vanillaRdBlocks - 16.0) {
            // 100% of zoomed viewport terminates well inside vanilla chunks: suppress distant LOD zoom entirely
            this.maxViewDistanceInBlocks = -1.0e9;
        } else {
            this.maxViewDistanceInBlocks = Math.min(this.maxViewDistanceInBlocks, maxHitHorizDist + 32.0);
        }
    }
}
