package com.dhparallelism.mixin;

import com.dhparallelism.DhParallelismMod;
import com.dhparallelism.config.DhParallelismConfig;
import com.dhparallelism.generator.WorldGeneratorManager;
import com.seibel.distanthorizons.common.wrappers.worldGeneration.mimicObject.DhLitWorldGenRegion;
import net.minecraft.core.BlockPos;
import net.minecraft.util.RandomSource;
import net.minecraft.world.level.WorldGenLevel;
import net.minecraft.world.level.levelgen.feature.*;
import net.minecraft.world.level.levelgen.placement.FeaturePlacer;
import net.minecraft.world.level.levelgen.placement.PlacedFeature;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

/**
 * Skips purely subterranean features (buried ores, geodes, monster rooms, fossils, cave dripstone,
 * glow lichen, sculk, cave springs) ONLY inside Distant Horizons' temporary LOD chunks
 * ({@link DhLitWorldGenRegion}), never touching real Minecraft server chunks.
 *
 * Because ChunkGenerator.applyBiomeDecoration() resets WorldgenRandom.setFeatureSeed(decorationSeed,
 * featureIndex, stepIndex) independently before every feature, skipping these invisible buried features
 * has zero effect on the RNG state or block-for-block placement of any surface feature (trees, icebergs,
 * snow/freeze, lakes, structures, or modded surface features).
 */
@Mixin(FeaturePlacer.class)
public abstract class FeaturePlacerMixin {
    @Shadow
    @Final
    private WorldGenLevel level;

    @Inject(method = "placeWithBiomeCheck", at = @At("HEAD"), cancellable = true)
    private void dhParallelism$skipBuriedLodFeatures(
            PlacedFeature placedFeature,
            RandomSource random,
            BlockPos origin,
            CallbackInfoReturnable<Boolean> cir
    ) {
        if (!(this.level instanceof DhLitWorldGenRegion dhRegion)) {
            return;
        }
        WorldGeneratorManager manager = DhParallelismMod.getManager();
        if (manager == null) {
            return;
        }
        DhParallelismConfig cfg = manager.getConfig();
        if (!cfg.enabled || !cfg.skipInvisibleUndergroundFeatures) {
            return;
        }

        Feature feature = placedFeature.feature().value();
        boolean hasCeiling = dhRegion.serverLevel.dimensionType().hasCeiling();
        if (dhParallelism$isInvisibleUndergroundFeature(feature, hasCeiling)) {
            cir.setReturnValue(false);
        }
    }

    @Unique
    private static boolean dhParallelism$isInvisibleUndergroundFeature(Feature feature, boolean hasCeiling) {
        if (feature instanceof AbstractOreFeature
                || feature instanceof MonsterRoomFeature
                || feature instanceof GeodeFeature
                || feature instanceof FossilFeature
                || feature instanceof LargeSpeleothemFeature
                || feature instanceof SpeleothemClusterFeature
                || feature instanceof SpeleothemFeature
                || feature instanceof SculkPatchFeature
                || feature instanceof MultifaceGrowthFeature
                || feature instanceof RootSystemFeature
                || feature instanceof UnderwaterMagmaFeature) {
            return true;
        }
        // Keep lava/water springs in ceiling dimensions (Nether lava falls are visible!), skip in Overworld
        return !hasCeiling && feature instanceof SpringFeature;
    }
}
