package com.dhparallelism.compiler;

import com.dhparallelism.DhParallelismMod;
import net.minecraft.core.Holder;
import net.minecraft.core.HolderSet;
import net.minecraft.util.random.Weighted;
import net.minecraft.util.random.WeightedList;
import net.minecraft.util.valueproviders.ConstantInt;
import net.minecraft.util.valueproviders.IntProvider;
import net.minecraft.util.valueproviders.UniformInt;
import net.minecraft.util.valueproviders.WeightedListInt;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.biome.BiomeSource;
import net.minecraft.world.level.biome.FeatureSorter;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.levelgen.blockpredicates.BlockPredicate;
import net.minecraft.world.level.levelgen.blockpredicates.MatchingBlocksPredicate;
import net.minecraft.world.level.levelgen.blockpredicates.MatchingFluidsPredicate;
import net.minecraft.world.level.levelgen.feature.*;
import net.minecraft.world.level.levelgen.feature.foliageplacers.*;
import net.minecraft.world.level.levelgen.feature.stateproviders.*;
import net.minecraft.world.level.levelgen.feature.trunkplacers.*;
import net.minecraft.world.level.levelgen.placement.*;

import java.lang.reflect.Field;
import java.util.*;
import java.util.function.ToIntFunction;

/**
 * Compiles live Minecraft 26.4 {@link FeatureSorter} decoration indices and {@link PlacedFeature}
 * definitions directly from the dimension's {@link BiomeSource} into deterministic, bit-exact
 * {@code Xoroshiro128++} GPU compute simulation for:
 * <ul>
 *   <li><b>Icebergs</b> ({@link IcebergFeature}: packed ice &amp; blue ice, Rings 0–2)</li>
 *   <li><b>Ocean / river / surface disks</b> ({@link DiskFeature}: sand, gravel, clay, grass, ice_patch, Rings 0–2)</li>
 *   <li><b>Ice spikes</b> ({@link SpikeFeature}: ice_spike, Rings 0–1)</li>
 *   <li><b>Trees</b> ({@link TreeFeature} &amp; {@link RandomSelectorFeature}, Rings 0–1 via workgroup-cooperative shared memory)</li>
 * </ul>
 */
public final class DeterministicFeatureCompiler {
    private static final int MAX_BERGS = 16;
    private static final int MAX_DISKS = 16;
    private static final int MAX_SPIKES = 8;
    private static final int MAX_TREES = 32;
    private static final int MAX_TREE_BRANCHES = 6;

    // Disk target block class bits (aligned with MaterialRuleGlslCompiler.classifyDiskBlockClass)
    public static final int DISK_TARGET_DIRT = 1 << 0;
    public static final int DISK_TARGET_GRASS = 1 << 1;
    public static final int DISK_TARGET_CLAY = 1 << 2;
    public static final int DISK_TARGET_MUD = 1 << 3;
    public static final int DISK_TARGET_SNOW_BLOCK = 1 << 4;
    public static final int DISK_TARGET_SPECIAL_SOIL = 1 << 5; // podzol, coarse_dirt, mycelium
    public static final int DISK_TARGET_ICE = 1 << 6;

    private static final Field FIELD_MATCHING_BLOCKS = findField(MatchingBlocksPredicate.class, "blocks");
    private static final Field FIELD_WEIGHTED_DIST = findField(WeightedListInt.class, "distribution");
    private static final Field FIELD_TRUNK_BASE_HEIGHT = findField(TrunkPlacer.class, "baseHeight");
    private static final Field FIELD_TRUNK_RAND_A = findField(TrunkPlacer.class, "heightRandA");
    private static final Field FIELD_TRUNK_RAND_B = findField(TrunkPlacer.class, "heightRandB");

    public record IcebergSpec(int stepIdx, int featureIdx, int rarityChance, int iceBlockId) {}

    public record DiskSpec(
            int stepIdx,
            int featureIdx,
            int count,
            int radMin,
            int radMax,
            int halfHeight,
            int blockId,
            int altBlockId,
            int targetMask,
            int flags // bit 0: requiresWaterAbove, bit 1: requiresSnowBlock, bit 2: surfaceGrassAlt
    ) {}

    public record SpikeSpec(int stepIdx, int featureIdx, int count, int blockId) {}

    public record TreeBranch(
            float chance, // < 0 for default branch
            int style,    // 0=skip/fallen, 1=oak/birch, 2=spruce/pine, 3=giant2x2_spruce, 4=acacia, 5=dark_oak2x2, 6=cherry, 7=mangrove, 8=jungle1x1, 9=giant2x2_jungle, 10=fancy_oak, 11=bush
            int trunkBlockId,
            int leafBlockId,
            int baseHeight,
            int randA,
            int randB
    ) {}

    public record TreePlacementSpec(
            int stepIdx,
            int featureIdx,
            int rarityChance, // > 1 if RarityFilter present, else 1
            int count0,
            int weight0,
            int count1,
            int weight1,      // 0 if constant count0
            int maxWaterDepth,
            List<TreeBranch> branches, // up to MAX_TREE_BRANCHES chance branches
            TreeBranch defaultBranch
    ) {}

    public record CompiledFeatures(
            List<IcebergSpec> icebergs,
            List<DiskSpec> disks,
            List<SpikeSpec> spikes,
            List<TreePlacementSpec> trees,
            int[] biomeBergMasks,
            int[] biomeDiskMasks,
            int[] biomeSpikeMasks,
            int[] biomeTreeMasks,
            String glslSource
    ) {
        public static CompiledFeatures empty(int biomeCount) {
            int n = Math.max(1, biomeCount);
            return new CompiledFeatures(
                    List.of(), List.of(), List.of(), List.of(),
                    new int[n], new int[n], new int[n], new int[n],
                    emitGlsl(List.of(), List.of(), List.of(), List.of(),
                            new int[n], new int[n], new int[n], new int[n])
            );
        }
    }

    private DeterministicFeatureCompiler() {}

    public static CompiledFeatures compile(
            BiomeSource biomeSource,
            BiomeTreeCompiler.CompiledBiomes compiledBiomes,
            ToIntFunction<BlockState> blockInterner,
            boolean enabled
    ) {
        int biomeCount = Math.max(1, compiledBiomes.biomePalette().size());
        if (!enabled || biomeSource == null || compiledBiomes.biomePalette().isEmpty()) {
            return CompiledFeatures.empty(biomeCount);
        }

        List<FeatureSorter.StepFeatureData> sortedSteps;
        try {
            sortedSteps = FeatureSorter.buildFeaturesPerStep(
                    List.copyOf(biomeSource.possibleBiomes()),
                    b -> b.value().getGenerationSettings().features(),
                    true
            );
        } catch (Throwable t) {
            DhParallelismMod.LOGGER.warn("Failed to build FeatureSorter for deterministic GPU features: {}", t.getMessage());
            return CompiledFeatures.empty(biomeCount);
        }

        List<IcebergSpec> bergSpecs = new ArrayList<>();
        Map<Long, Integer> bergKeyToIdx = new HashMap<>();
        List<DiskSpec> diskSpecs = new ArrayList<>();
        Map<Long, Integer> diskKeyToIdx = new HashMap<>();
        List<SpikeSpec> spikeSpecs = new ArrayList<>();
        Map<Long, Integer> spikeKeyToIdx = new HashMap<>();
        List<TreePlacementSpec> treeSpecs = new ArrayList<>();
        Map<Long, Integer> treeKeyToIdx = new HashMap<>();

        int[] biomeBergMasks = new int[biomeCount];
        int[] biomeDiskMasks = new int[biomeCount];
        int[] biomeSpikeMasks = new int[biomeCount];
        int[] biomeTreeMasks = new int[biomeCount];

        List<Holder<Biome>> palette = compiledBiomes.biomePalette();
        for (int biomeId = 0; biomeId < palette.size(); biomeId++) {
            Biome biome = palette.get(biomeId).value();
            List<HolderSet<PlacedFeature>> biomeSteps = biome.getGenerationSettings().features();
            for (int stepIdx = 0; stepIdx < biomeSteps.size() && stepIdx < sortedSteps.size(); stepIdx++) {
                FeatureSorter.StepFeatureData stepData = sortedSteps.get(stepIdx);
                for (Holder<PlacedFeature> pfHolder : biomeSteps.get(stepIdx)) {
                    PlacedFeature pf = pfHolder.value();
                    int featureIdx = stepData.indexMapping().applyAsInt(pf);
                    if (featureIdx < 0) {
                        continue;
                    }
                    long key = (((long) stepIdx) << 32) | (featureIdx & 0xFFFFFFFFL);
                    Feature feat = pf.feature().value();

                    if (feat instanceof IcebergFeature iceberg) {
                        Integer idx = bergKeyToIdx.get(key);
                        if (idx == null && bergSpecs.size() < MAX_BERGS) {
                            IcebergSpec spec = parseIceberg(stepIdx, featureIdx, pf, iceberg, blockInterner);
                            if (spec != null) {
                                idx = bergSpecs.size();
                                bergSpecs.add(spec);
                                bergKeyToIdx.put(key, idx);
                            }
                        }
                        if (idx != null) {
                            biomeBergMasks[biomeId] |= (1 << idx);
                        }
                    } else if (feat instanceof DiskFeature disk) {
                        Integer idx = diskKeyToIdx.get(key);
                        if (idx == null && diskSpecs.size() < MAX_DISKS) {
                            DiskSpec spec = parseDisk(stepIdx, featureIdx, pf, disk, blockInterner);
                            if (spec != null) {
                                idx = diskSpecs.size();
                                diskSpecs.add(spec);
                                diskKeyToIdx.put(key, idx);
                            }
                        }
                        if (idx != null) {
                            biomeDiskMasks[biomeId] |= (1 << idx);
                        }
                    } else if (feat instanceof SpikeFeature spike) {
                        Integer idx = spikeKeyToIdx.get(key);
                        if (idx == null && spikeSpecs.size() < MAX_SPIKES) {
                            SpikeSpec spec = parseSpike(stepIdx, featureIdx, pf, spike, blockInterner);
                            if (spec != null) {
                                idx = spikeSpecs.size();
                                spikeSpecs.add(spec);
                                spikeKeyToIdx.put(key, idx);
                            }
                        }
                        if (idx != null) {
                            biomeSpikeMasks[biomeId] |= (1 << idx);
                        }
                    } else if (isTreeFeatureRoot(feat)) {
                        Integer idx = treeKeyToIdx.get(key);
                        if (idx == null && treeSpecs.size() < MAX_TREES) {
                            TreePlacementSpec spec = parseTreePlacement(stepIdx, featureIdx, pf, feat, blockInterner);
                            if (spec != null) {
                                idx = treeSpecs.size();
                                treeSpecs.add(spec);
                                treeKeyToIdx.put(key, idx);
                            }
                        }
                        if (idx != null) {
                            biomeTreeMasks[biomeId] |= (1 << idx);
                        }
                    }
                }
            }
        }

        String glsl = emitGlsl(bergSpecs, diskSpecs, spikeSpecs, treeSpecs,
                biomeBergMasks, biomeDiskMasks, biomeSpikeMasks, biomeTreeMasks);
        return new CompiledFeatures(
                List.copyOf(bergSpecs),
                List.copyOf(diskSpecs),
                List.copyOf(spikeSpecs),
                List.copyOf(treeSpecs),
                biomeBergMasks,
                biomeDiskMasks,
                biomeSpikeMasks,
                biomeTreeMasks,
                glsl
        );
    }

    /** Classifies any block into disk target mask bits so GLSL can check {@code DiskFeature.target} in 1 AND op. */
    public static int classifyDiskBlockClass(BlockState state) {
        if (state.is(Blocks.DIRT)) return DISK_TARGET_DIRT;
        if (state.is(Blocks.GRASS_BLOCK)) return DISK_TARGET_GRASS;
        if (state.is(Blocks.CLAY)) return DISK_TARGET_CLAY;
        if (state.is(Blocks.MUD)) return DISK_TARGET_MUD;
        if (state.is(Blocks.SNOW_BLOCK)) return DISK_TARGET_SNOW_BLOCK;
        if (state.is(Blocks.PODZOL) || state.is(Blocks.COARSE_DIRT) || state.is(Blocks.MYCELIUM)) {
            return DISK_TARGET_SPECIAL_SOIL;
        }
        if (state.is(Blocks.ICE)) return DISK_TARGET_ICE;
        return 0;
    }

    private static IcebergSpec parseIceberg(
            int stepIdx, int featureIdx, PlacedFeature pf, IcebergFeature iceberg,
            ToIntFunction<BlockState> blockInterner
    ) {
        int rarity = 1;
        for (PlacementModifier mod : pf.placement()) {
            if (mod instanceof RarityFilter rf) {
                rarity = Math.max(1, rf.chance());
            }
        }
        int iceBlk = blockInterner.applyAsInt(iceberg.state());
        return new IcebergSpec(stepIdx, featureIdx, rarity, iceBlk);
    }

    private static DiskSpec parseDisk(
            int stepIdx, int featureIdx, PlacedFeature pf, DiskFeature disk,
            ToIntFunction<BlockState> blockInterner
    ) {
        int count = 1;
        int flags = 0;
        for (PlacementModifier mod : pf.placement()) {
            if (mod instanceof CountPlacement cp) {
                if (cp.count() instanceof ConstantInt ci) {
                    count = Math.max(1, ci.value());
                } else {
                    count = Math.max(1, cp.count().minInclusive());
                }
            } else if (mod instanceof BlockPredicateFilter bpf) {
                BlockPredicate pred = bpf.predicate();
                if (pred instanceof MatchingFluidsPredicate) {
                    flags |= 1; // requiresWaterAbove
                } else if (pred instanceof MatchingBlocksPredicate mbp) {
                    int m = extractBlockPredicateMask(mbp);
                    if ((m & DISK_TARGET_SNOW_BLOCK) != 0) {
                        flags |= 2; // requiresSnowBlock (ice_patch)
                    }
                }
            }
        }

        int radMin;
        int radMax;
        IntProvider rad = disk.radius();
        if (rad instanceof UniformInt ui) {
            radMin = ui.minInclusive();
            radMax = ui.maxInclusive();
        } else if (rad instanceof ConstantInt ci) {
            radMin = ci.value();
            radMax = ci.value();
        } else {
            radMin = Math.max(1, rad.minInclusive());
            radMax = Math.max(radMin, rad.maxInclusive());
        }

        int targetMask = 0;
        if (disk.target() instanceof MatchingBlocksPredicate mbp) {
            targetMask = extractBlockPredicateMask(mbp);
        }
        if (targetMask == 0) {
            return null;
        }

        BlockState primary = resolvePrimaryState(disk.stateProvider().value());
        if (primary == null || primary.isAir()) {
            return null;
        }
        int primaryId = blockInterner.applyAsInt(primary);
        int altId = primaryId;

        // disk_grass uses RuleBasedStateProvider(fallback=DIRT, rule: exposed top -> GRASS_BLOCK)
        if (disk.stateProvider().value() instanceof RuleBasedStateProvider rbsp) {
            BlockState fallback = resolvePrimaryState(rbsp.fallback().value());
            if (fallback != null && fallback.is(Blocks.DIRT)) {
                primaryId = blockInterner.applyAsInt(Blocks.GRASS_BLOCK.defaultBlockState());
                altId = blockInterner.applyAsInt(Blocks.DIRT.defaultBlockState());
                flags |= 4; // top exposed layer gets GRASS_BLOCK, lower layers get DIRT
            }
        }

        return new DiskSpec(stepIdx, featureIdx, count, radMin, radMax,
                Math.max(0, disk.halfHeight()), primaryId, altId, targetMask, flags);
    }

    private static SpikeSpec parseSpike(
            int stepIdx, int featureIdx, PlacedFeature pf, SpikeFeature spike,
            ToIntFunction<BlockState> blockInterner
    ) {
        int count = 1;
        for (PlacementModifier mod : pf.placement()) {
            if (mod instanceof CountPlacement cp) {
                if (cp.count() instanceof ConstantInt ci) {
                    count = Math.max(1, ci.value());
                } else {
                    count = Math.max(1, cp.count().minInclusive());
                }
            }
        }
        int blockId = blockInterner.applyAsInt(spike.state());
        return new SpikeSpec(stepIdx, featureIdx, count, blockId);
    }

    private static boolean isTreeFeatureRoot(Feature feat) {
        if (feat instanceof TreeFeature || feat instanceof AbstractHugeMushroomFeature) {
            return true;
        }
        if (feat instanceof RandomSelectorFeature rsf) {
            if (containsTreeFeature(rsf.defaultFeature().value().feature().value())) {
                return true;
            }
            for (WeightedPlacedFeature wpf : rsf.features()) {
                if (containsTreeFeature(wpf.feature().value().feature().value())) {
                    return true;
                }
            }
        }
        if (feat instanceof RandomBooleanSelectorFeature rbsf) {
            return containsTreeFeature(rbsf.featureTrue().value().feature().value())
                    || containsTreeFeature(rbsf.featureFalse().value().feature().value());
        }
        return false;
    }

    private static boolean containsTreeFeature(Feature feat) {
        if (feat instanceof TreeFeature || feat instanceof AbstractHugeMushroomFeature) return true;
        if (feat instanceof RandomSelectorFeature rsf) {
            if (containsTreeFeature(rsf.defaultFeature().value().feature().value())) return true;
            for (WeightedPlacedFeature wpf : rsf.features()) {
                if (containsTreeFeature(wpf.feature().value().feature().value())) return true;
            }
        }
        if (feat instanceof RandomBooleanSelectorFeature rbsf) {
            return containsTreeFeature(rbsf.featureTrue().value().feature().value())
                    || containsTreeFeature(rbsf.featureFalse().value().feature().value());
        }
        return false;
    }

    private static TreePlacementSpec parseTreePlacement(
            int stepIdx, int featureIdx, PlacedFeature pf, Feature feat,
            ToIntFunction<BlockState> blockInterner
    ) {
        int rarity = 1;
        int count0 = 1;
        int weight0 = 1;
        int count1 = 1;
        int weight1 = 0;
        int maxWaterDepth = 0;
        boolean hasInSquare = false;

        for (PlacementModifier mod : pf.placement()) {
            if (mod instanceof CountOnEveryLayerPlacement || mod instanceof NoiseBasedCountPlacement) {
                return null; // Leave Nether multi-layer & noise-count vegetation on procedural fallback
            } else if (mod instanceof RarityFilter rf) {
                rarity = Math.max(1, rf.chance());
            } else if (mod instanceof InSquarePlacement) {
                hasInSquare = true;
            } else if (mod instanceof SurfaceWaterDepthFilter swdf) {
                maxWaterDepth = Math.max(0, swdf.maxWaterDepth());
            } else if (mod instanceof CountPlacement cp) {
                IntProvider ip = cp.count();
                if (ip instanceof ConstantInt ci) {
                    count0 = ci.value();
                    weight0 = 1;
                    weight1 = 0;
                } else if (ip instanceof WeightedListInt wli) {
                    WeightedList<IntProvider> dist = readWeightedDist(wli);
                    if (dist == null || dist.isEmpty()) {
                        return null;
                    }
                    List<Weighted<IntProvider>> items = dist.unwrap();
                    if (items.size() == 1) {
                        count0 = items.get(0).value().minInclusive();
                        weight0 = items.get(0).weight();
                        weight1 = 0;
                    } else if (items.size() == 2) {
                        count0 = items.get(0).value().minInclusive();
                        weight0 = items.get(0).weight();
                        count1 = items.get(1).value().minInclusive();
                        weight1 = items.get(1).weight();
                    } else {
                        return null;
                    }
                } else {
                    return null;
                }
            }
        }
        if (!hasInSquare) {
            return null;
        }

        List<TreeBranch> branches = new ArrayList<>();
        TreeBranch defaultBranch;
        if (feat instanceof TreeFeature || feat instanceof AbstractHugeMushroomFeature) {
            defaultBranch = parseTreeBranch(-1.0f, feat, blockInterner);
        } else if (feat instanceof RandomSelectorFeature rsf) {
            for (WeightedPlacedFeature wpf : rsf.features()) {
                if (branches.size() >= MAX_TREE_BRANCHES) break;
                Feature sub = wpf.feature().value().feature().value();
                branches.add(parseTreeBranch(wpf.chance(), sub, blockInterner));
            }
            defaultBranch = parseTreeBranch(-1.0f, rsf.defaultFeature().value().feature().value(), blockInterner);
        } else if (feat instanceof RandomBooleanSelectorFeature rbsf) {
            branches.add(parseTreeBranch(0.5f, rbsf.featureTrue().value().feature().value(), blockInterner));
            defaultBranch = parseTreeBranch(-1.0f, rbsf.featureFalse().value().feature().value(), blockInterner);
        } else {
            return null;
        }

        // Must have at least one actual renderable tree branch
        boolean anyRenderable = defaultBranch.style() > 0;
        for (TreeBranch b : branches) {
            if (b.style() > 0) anyRenderable = true;
        }
        if (!anyRenderable) {
            return null;
        }

        return new TreePlacementSpec(stepIdx, featureIdx, rarity, count0, weight0, count1, weight1,
                maxWaterDepth, List.copyOf(branches), defaultBranch);
    }

    private static TreeBranch parseTreeBranch(
            float chance, Feature feat, ToIntFunction<BlockState> blockInterner
    ) {
        if (feat instanceof AbstractHugeMushroomFeature hmf) {
            BlockState stemState = resolvePrimaryState(hmf.stemProvider().value());
            BlockState capState = resolvePrimaryState(hmf.capProvider().value());
            if (stemState == null || stemState.isAir()) stemState = Blocks.MUSHROOM_STEM.defaultBlockState();
            boolean isRed = (feat instanceof HugeRedMushroomFeature);
            if (capState == null || capState.isAir()) {
                capState = (isRed ? Blocks.RED_MUSHROOM_BLOCK : Blocks.BROWN_MUSHROOM_BLOCK).defaultBlockState();
            }
            int stemId = blockInterner.applyAsInt(stemState);
            int capId = blockInterner.applyAsInt(capState);
            // Style 12 = Huge Red Mushroom dome, Style 13 = Huge Brown Mushroom flat umbrella (height 4..6)
            return new TreeBranch(chance, isRed ? 12 : 13, stemId, capId, 4, 2, 0);
        }
        if (!(feat instanceof TreeFeature tf)) {
            // Preserve FallenTreeFeature / non-tree chance roll in RandomSelectorFeature without placing a broken trunk!
            return new TreeBranch(chance, 0, 0, 0, 5, 0, 0);
        }
        BlockState trunkState = resolvePrimaryState(tf.trunkProvider().value());
        BlockState leafState = resolvePrimaryState(tf.foliageProvider().value());
        if (trunkState == null || trunkState.isAir()) trunkState = Blocks.OAK_LOG.defaultBlockState();
        if (leafState == null || leafState.isAir()) leafState = Blocks.OAK_LEAVES.defaultBlockState();
        int trunkId = blockInterner.applyAsInt(trunkState);
        int leafId = blockInterner.applyAsInt(leafState);

        TrunkPlacer tp = tf.trunkPlacer();
        FoliagePlacer fp = tf.foliagePlacer();
        int baseH = readIntField(FIELD_TRUNK_BASE_HEIGHT, tp, 5);
        int randA = readIntField(FIELD_TRUNK_RAND_A, tp, 2);
        int randB = readIntField(FIELD_TRUNK_RAND_B, tp, 0);

        int style = classifyTreeStyle(tp, fp, leafState);
        return new TreeBranch(chance, style, trunkId, leafId, baseH, randA, randB);
    }

    private static int classifyTreeStyle(TrunkPlacer tp, FoliagePlacer fp, BlockState leafState) {
        if (fp instanceof BushFoliagePlacer) return 11;
        if (tp instanceof MegaJungleTrunkPlacer || fp instanceof MegaJungleFoliagePlacer) return 9;
        if (tp instanceof GiantTrunkPlacer || fp instanceof MegaPineFoliagePlacer) return 3;
        if (tp instanceof DarkOakTrunkPlacer || fp instanceof DarkOakFoliagePlacer) return 5;
        if (tp instanceof CherryTrunkPlacer || fp instanceof CherryFoliagePlacer) return 6;
        if (tp instanceof ForkingTrunkPlacer || fp instanceof AcaciaFoliagePlacer) return 4;
        if (tp instanceof UpwardsBranchingTrunkPlacer) return 7;
        if (tp instanceof FancyTrunkPlacer || fp instanceof FancyFoliagePlacer) return 10;
        if (fp instanceof SpruceFoliagePlacer || fp instanceof PineFoliagePlacer) return 2;
        if (leafState.is(Blocks.JUNGLE_LEAVES)) return 8;
        return 1; // Oak / Birch / Poplar / Swamp Oak
    }

    private static BlockState resolvePrimaryState(BlockStateProvider provider) {
        if (provider instanceof SimpleStateProvider ssp) {
            return ssp.state();
        }
        if (provider instanceof RotatedBlockProvider rbp) {
            return resolvePrimaryState(rbp.state().value());
        }
        if (provider instanceof WeightedStateProvider wsp) {
            List<Weighted<BlockState>> items = wsp.weightedList().unwrap();
            if (!items.isEmpty()) {
                return items.get(0).value();
            }
        }
        if (provider instanceof RuleBasedStateProvider rbsp) {
            return resolvePrimaryState(rbsp.fallback().value());
        }
        return null;
    }

    @SuppressWarnings("unchecked")
    private static int extractBlockPredicateMask(MatchingBlocksPredicate pred) {
        if (FIELD_MATCHING_BLOCKS == null) return 0;
        try {
            HolderSet<Block> blocks = (HolderSet<Block>) FIELD_MATCHING_BLOCKS.get(pred);
            int mask = 0;
            for (Holder<Block> h : blocks) {
                mask |= classifyDiskBlockClass(h.value().defaultBlockState());
            }
            return mask;
        } catch (Throwable ignored) {
            return 0;
        }
    }

    @SuppressWarnings("unchecked")
    private static WeightedList<IntProvider> readWeightedDist(WeightedListInt wli) {
        if (FIELD_WEIGHTED_DIST == null) return null;
        try {
            return (WeightedList<IntProvider>) FIELD_WEIGHTED_DIST.get(wli);
        } catch (Throwable ignored) {
            return null;
        }
    }

    private static int readIntField(Field f, Object obj, int fallback) {
        if (f == null || obj == null) return fallback;
        try {
            return f.getInt(obj);
        } catch (Throwable ignored) {
            return fallback;
        }
    }

    private static Field findField(Class<?> cls, String name) {
        try {
            Field f = cls.getDeclaredField(name);
            f.setAccessible(true);
            return f;
        } catch (Throwable ignored) {
            return null;
        }
    }

    private static String emitGlsl(
            List<IcebergSpec> bergSpecs,
            List<DiskSpec> diskSpecs,
            List<SpikeSpec> spikeSpecs,
            List<TreePlacementSpec> treeSpecs,
            int[] biomeBergMasks,
            int[] biomeDiskMasks,
            int[] biomeSpikeMasks,
            int[] biomeTreeMasks
    ) {
        int biomeCount = Math.max(1, biomeBergMasks.length);
        StringBuilder sb = new StringBuilder(16384);

        // 1. Per-biome deterministic feature bitmasks
        sb.append("const int DET_BERG_SPEC_COUNT = ").append(bergSpecs.size()).append(";\n");
        sb.append("const int DET_DISK_SPEC_COUNT = ").append(diskSpecs.size()).append(";\n");
        sb.append("const int DET_SPIKE_SPEC_COUNT = ").append(spikeSpecs.size()).append(";\n");
        sb.append("const int DET_TREE_SPEC_COUNT = ").append(treeSpecs.size()).append(";\n\n");

        emitUintTable(sb, "BIOME_DET_BERG_MASK", biomeBergMasks, biomeCount);
        emitUintTable(sb, "BIOME_DET_DISK_MASK", biomeDiskMasks, biomeCount);
        emitUintTable(sb, "BIOME_DET_SPIKE_MASK", biomeSpikeMasks, biomeCount);
        emitUintTable(sb, "BIOME_DET_TREE_MASK", biomeTreeMasks, biomeCount);

        sb.append("uint getBiomeDetBergMask(uint b) { return BIOME_DET_BERG_MASK[min(b, ").append(biomeCount - 1).append("u)]; }\n");
        sb.append("uint getBiomeDetDiskMask(uint b) { return BIOME_DET_DISK_MASK[min(b, ").append(biomeCount - 1).append("u)]; }\n");
        sb.append("uint getBiomeDetSpikeMask(uint b) { return BIOME_DET_SPIKE_MASK[min(b, ").append(biomeCount - 1).append("u)]; }\n");
        sb.append("uint getBiomeDetTreeMask(uint b) { return BIOME_DET_TREE_MASK[min(b, ").append(biomeCount - 1).append("u)]; }\n\n");

        // 2. Iceberg spec table: ivec4(stepIdx, featureIdx, rarityChance, iceBlockId)
        int bergLen = Math.max(1, bergSpecs.size());
        sb.append("const ivec4 DET_BERG_SPEC[").append(bergLen).append("] = ivec4[](");
        if (bergSpecs.isEmpty()) {
            sb.append("ivec4(0)");
        } else {
            for (int i = 0; i < bergSpecs.size(); i++) {
                if (i > 0) sb.append(", ");
                IcebergSpec s = bergSpecs.get(i);
                sb.append("ivec4(").append(s.stepIdx()).append(", ").append(s.featureIdx())
                        .append(", ").append(s.rarityChance()).append(", ").append(s.iceBlockId()).append(")");
            }
        }
        sb.append(");\n");

        // 3. Disk spec tables:
        //    DET_DISK_A: ivec4(stepIdx, featureIdx, count, (radMin & 255) | ((radMax & 255)<<8) | ((halfH & 255)<<16))
        //    DET_DISK_B: ivec4(blockId, altBlockId, targetMask, flags)
        int diskLen = Math.max(1, diskSpecs.size());
        sb.append("const ivec4 DET_DISK_A[").append(diskLen).append("] = ivec4[](");
        if (diskSpecs.isEmpty()) {
            sb.append("ivec4(0)");
        } else {
            for (int i = 0; i < diskSpecs.size(); i++) {
                if (i > 0) sb.append(", ");
                DiskSpec s = diskSpecs.get(i);
                int packedR = (s.radMin() & 0xFF) | ((s.radMax() & 0xFF) << 8) | ((s.halfHeight() & 0xFF) << 16);
                sb.append("ivec4(").append(s.stepIdx()).append(", ").append(s.featureIdx())
                        .append(", ").append(s.count()).append(", ").append(packedR).append(")");
            }
        }
        sb.append(");\n");
        sb.append("const ivec4 DET_DISK_B[").append(diskLen).append("] = ivec4[](");
        if (diskSpecs.isEmpty()) {
            sb.append("ivec4(0)");
        } else {
            for (int i = 0; i < diskSpecs.size(); i++) {
                if (i > 0) sb.append(", ");
                DiskSpec s = diskSpecs.get(i);
                sb.append("ivec4(").append(s.blockId()).append(", ").append(s.altBlockId())
                        .append(", ").append(s.targetMask()).append(", ").append(s.flags()).append(")");
            }
        }
        sb.append(");\n");

        // 4. Spike spec table: ivec4(stepIdx, featureIdx, count, blockId)
        int spikeLen = Math.max(1, spikeSpecs.size());
        sb.append("const ivec4 DET_SPIKE_SPEC[").append(spikeLen).append("] = ivec4[](");
        if (spikeSpecs.isEmpty()) {
            sb.append("ivec4(0)");
        } else {
            for (int i = 0; i < spikeSpecs.size(); i++) {
                if (i > 0) sb.append(", ");
                SpikeSpec s = spikeSpecs.get(i);
                sb.append("ivec4(").append(s.stepIdx()).append(", ").append(s.featureIdx())
                        .append(", ").append(s.count()).append(", ").append(s.blockId()).append(")");
            }
        }
        sb.append(");\n");

        // 5. Tree placement spec tables:
        //    DET_TREE_HDR: ivec4(stepIdx, featureIdx, rarity | (branchStart<<16) | (branchCount<<24), (count0&255)|((w0&255)<<8)|((count1&255)<<16)|((w1&255)<<24))
        //    DET_TREE_META: ivec4(maxWaterDepth, defaultBranchIdx, 0, 0)
        //    DET_TREE_BRANCH_I: ivec4(style, trunkBlk | (leafBlk<<16), baseH | (randA<<8) | (randB<<16), floatBitsToInt(chance))
        List<TreeBranch> allBranches = new ArrayList<>();
        int[] branchStarts = new int[treeSpecs.size()];
        int[] branchCounts = new int[treeSpecs.size()];
        int[] defaultBranchIdxs = new int[treeSpecs.size()];
        for (int i = 0; i < treeSpecs.size(); i++) {
            TreePlacementSpec ts = treeSpecs.get(i);
            branchStarts[i] = allBranches.size();
            branchCounts[i] = ts.branches().size();
            allBranches.addAll(ts.branches());
            defaultBranchIdxs[i] = allBranches.size();
            allBranches.add(ts.defaultBranch());
        }

        int treeLen = Math.max(1, treeSpecs.size());
        sb.append("const ivec4 DET_TREE_HDR[").append(treeLen).append("] = ivec4[](");
        if (treeSpecs.isEmpty()) {
            sb.append("ivec4(0)");
        } else {
            for (int i = 0; i < treeSpecs.size(); i++) {
                if (i > 0) sb.append(", ");
                TreePlacementSpec ts = treeSpecs.get(i);
                int packed2 = (ts.rarityChance() & 0xFFFF) | ((branchStarts[i] & 0xFF) << 16) | ((branchCounts[i] & 0xFF) << 24);
                int packed3 = (ts.count0() & 0xFF) | ((ts.weight0() & 0xFF) << 8)
                        | ((ts.count1() & 0xFF) << 16) | ((ts.weight1() & 0xFF) << 24);
                sb.append("ivec4(").append(ts.stepIdx()).append(", ").append(ts.featureIdx())
                        .append(", ").append(packed2).append(", ").append(packed3).append(")");
            }
        }
        sb.append(");\n");

        sb.append("const ivec2 DET_TREE_META[").append(treeLen).append("] = ivec2[](");
        if (treeSpecs.isEmpty()) {
            sb.append("ivec2(0)");
        } else {
            for (int i = 0; i < treeSpecs.size(); i++) {
                if (i > 0) sb.append(", ");
                sb.append("ivec2(").append(treeSpecs.get(i).maxWaterDepth())
                        .append(", ").append(defaultBranchIdxs[i]).append(")");
            }
        }
        sb.append(");\n");

        int brLen = Math.max(1, allBranches.size());
        sb.append("const ivec4 DET_TREE_BRANCH[").append(brLen).append("] = ivec4[](");
        if (allBranches.isEmpty()) {
            sb.append("ivec4(0)");
        } else {
            for (int i = 0; i < allBranches.size(); i++) {
                if (i > 0) sb.append(", ");
                TreeBranch b = allBranches.get(i);
                int packedBlks = (b.trunkBlockId() & 0xFFFF) | ((b.leafBlockId() & 0xFFFF) << 16);
                int packedH = (b.baseHeight() & 0xFF) | ((b.randA() & 0xFF) << 8) | ((b.randB() & 0xFF) << 16);
                sb.append("ivec4(").append(b.style()).append(", ").append(packedBlks)
                        .append(", ").append(packedH).append(", ").append(Float.floatToRawIntBits(b.chance())).append(")");
            }
        }
        sb.append(");\n\n");

        // 6. Workgroup-cooperative shared memory (~1.7 KB total) + deterministic feature roll & evaluators
        sb.append("""
                const uint DET_BERG_CAP = 4u;
                const uint DET_DISK_CAP = 32u;
                const uint DET_SPIKE_CAP = 16u;
                const uint DET_TREE_CAP = 64u;

                shared uint s_wgBergMask;
                shared uint s_wgDiskMask;
                shared uint s_wgSpikeMask;
                shared uint s_wgTreeMask;
                shared uint s_detBergCnt;
                shared uint s_detDiskCnt;
                shared uint s_detSpikeCnt;
                shared uint s_detTreeCnt;

                // Each iceberg: [0] = ivec4(ox, oz, height, keelDepth)
                //               [1] = ivec4(radius, ellipseA, ellipseC, flags)  (flags: b0=isSnowy, b1=isEllipse, b2..7=specIdx, b8..23=iceBlk)
                //               [2] = float(angle) packed in s_detBergAng
                shared ivec4 s_detBerg0[4];
                shared ivec4 s_detBerg1[4];
                shared float s_detBergAng[4];
                // Each disk: ivec4(dx, dz, rad | (halfH<<8) | (specIdx<<16) | (flags<<24), blockId | (altBlockId<<16))
                shared ivec4 s_detDisks[32];
                // Each spike: ivec4(sx, sz, height | (width<<8) | (yOff<<16) | (specIdx<<24), extraLift | (blockId<<16))
                shared ivec4 s_detSpikes[16];
                // Each tree: ivec4(tx, tz, style | (treeH<<8) | (specIdx<<16) | (maxWater<<24), trunkBlk | (leafBlk<<16))
                shared ivec4 s_detTrees[64];

                void populateDeterministicFeatures(int wgOriginX, int wgOriginZ, int blockStep, int localIdx, bool allowTrees, bool allowIce) {
                    int wgMaxX = wgOriginX + 7 * blockStep;
                    int wgMaxZ = wgOriginZ + 7 * blockStep;

                    // A. Deterministic Vanilla Icebergs (Rings 0..2: blockStep <= 4, out to 1,536 blocks!)
                    if (allowIce && DET_BERG_SPEC_COUNT > 0 && blockStep <= 4 && s_wgBergMask != 0u) {
                        const int BERG_PAD = 16;
                        int minCx = floorDiv(wgOriginX - BERG_PAD, 16);
                        int maxCx = floorDiv(wgMaxX + BERG_PAD, 16);
                        int minCz = floorDiv(wgOriginZ - BERG_PAD, 16);
                        int maxCz = floorDiv(wgMaxZ + BERG_PAD, 16);
                        int spanX = maxCx - minCx + 1;
                        int totalChunks = spanX * (maxCz - minCz + 1);

                        for (int ci = localIdx; ci < totalChunks; ci += 64) {
                            int cx = minCx + (ci % spanX);
                            int cz = minCz + (ci / spanX);
                            U64 decSeed = fastDecorationSeed(cx * 16, cz * 16);

                            for (int si = 0; si < DET_BERG_SPEC_COUNT; si++) {
                                if (((s_wgBergMask >> uint(si)) & 1u) == 0u) continue;
                                ivec4 sp = DET_BERG_SPEC[si];
                                XoroRng r = wgrSetFeatureSeed(decSeed, sp.y, sp.x);
                                // Exact RarityFilter.shouldPlace: random.nextFloat() < 1.0f / (float) chance
                                if (sp.z > 1 && wgrNextFloat(r) >= (1.0 / float(sp.z))) {
                                    continue;
                                }
                                int ox = cx * 16 + wgrNextIntBound(r, 16);
                                int oz = cz * 16 + wgrNextIntBound(r, 16);
                                if (ox + 15 < wgOriginX || ox - 15 > wgMaxX || oz + 15 < wgOriginZ || oz - 15 > wgMaxZ) {
                                    continue;
                                }
                                // Exact IcebergFeature.place RNG sequence (11 draws)
                                bool isSnowy = wgrNextDoubleAsFloat(r) > 0.7;
                                float angle = wgrNextDoubleAsFloat(r) * 6.28318530718;
                                int ellipseA = 11 - wgrNextIntBound(r, 5);
                                int ellipseC = 3 + wgrNextIntBound(r, 3);
                                bool isEllipse = wgrNextDoubleAsFloat(r) > 0.7;
                                int height = isEllipse ? (wgrNextIntBound(r, 6) + 6) : (wgrNextIntBound(r, 15) + 3);
                                if (!isEllipse && wgrNextDoubleAsFloat(r) > 0.9) {
                                    height += wgrNextIntBound(r, 19) + 7;
                                }
                                int keelDepth = min(height + wgrNextIntBound(r, 11), 18);
                                int radius = min(height + wgrNextIntBound(r, 7) - wgrNextIntBound(r, 5), 11);
                                int bound = isEllipse ? ellipseA : 11;
                                if (ox + bound < wgOriginX || ox - bound > wgMaxX || oz + bound < wgOriginZ || oz - bound > wgMaxZ) {
                                    continue;
                                }
                                uint slot = atomicAdd(s_detBergCnt, 1u);
                                if (slot < DET_BERG_CAP) {
                                    int flags = (isSnowy ? 1 : 0) | (isEllipse ? 2 : 0) | ((si & 63) << 2) | ((sp.w & 0xFFFF) << 8);
                                    s_detBerg0[slot] = ivec4(ox, oz, height, keelDepth);
                                    s_detBerg1[slot] = ivec4(radius, ellipseA, ellipseC, flags);
                                    s_detBergAng[slot] = angle;
                                }
                            }
                        }
                    }

                    // B. Deterministic Vanilla Ocean/River/Surface Disks (Rings 0..2: blockStep <= 4)
                    if (DET_DISK_SPEC_COUNT > 0 && blockStep <= 4 && s_wgDiskMask != 0u) {
                        const int DISK_PAD = 7;
                        int minCx = floorDiv(wgOriginX - DISK_PAD, 16);
                        int maxCx = floorDiv(wgMaxX + DISK_PAD, 16);
                        int minCz = floorDiv(wgOriginZ - DISK_PAD, 16);
                        int maxCz = floorDiv(wgMaxZ + DISK_PAD, 16);
                        int spanX = maxCx - minCx + 1;
                        int totalChunks = spanX * (maxCz - minCz + 1);

                        for (int ci = localIdx; ci < totalChunks; ci += 64) {
                            int cx = minCx + (ci % spanX);
                            int cz = minCz + (ci / spanX);
                            U64 decSeed = fastDecorationSeed(cx * 16, cz * 16);

                            for (int si = 0; si < DET_DISK_SPEC_COUNT; si++) {
                                if (((s_wgDiskMask >> uint(si)) & 1u) == 0u) continue;
                                ivec4 da = DET_DISK_A[si];
                                ivec4 db = DET_DISK_B[si];
                                XoroRng r = wgrSetFeatureSeed(decSeed, da.y, da.x);
                                int cnt = da.z;
                                int radMin = da.w & 0xFF;
                                int radMax = (da.w >> 8) & 0xFF;
                                int halfH = (da.w >> 16) & 0xFF;
                                for (int k = 0; k < cnt; k++) {
                                    int dx = cx * 16 + wgrNextIntBound(r, 16);
                                    int dz = cz * 16 + wgrNextIntBound(r, 16);
                                    int rad = wgrNextIntBetweenInclusive(r, radMin, radMax);
                                    if (dx + rad < wgOriginX || dx - rad > wgMaxX || dz + rad < wgOriginZ || dz - rad > wgMaxZ) {
                                        continue;
                                    }
                                    uint slot = atomicAdd(s_detDiskCnt, 1u);
                                    if (slot < DET_DISK_CAP) {
                                        int packedMeta = (rad & 0xFF) | ((halfH & 0xFF) << 8) | ((si & 0xFF) << 16) | ((db.w & 0xFF) << 24);
                                        int packedBlks = (db.x & 0xFFFF) | ((db.y & 0xFFFF) << 16);
                                        s_detDisks[slot] = ivec4(dx, dz, packedMeta, packedBlks);
                                    }
                                }
                            }
                        }
                    }

                    // C. Deterministic Vanilla Ice Spikes (Rings 0..1: blockStep <= 2)
                    if (allowIce && DET_SPIKE_SPEC_COUNT > 0 && blockStep <= 2 && s_wgSpikeMask != 0u) {
                        const int SPIKE_PAD = 4;
                        int minCx = floorDiv(wgOriginX - SPIKE_PAD, 16);
                        int maxCx = floorDiv(wgMaxX + SPIKE_PAD, 16);
                        int minCz = floorDiv(wgOriginZ - SPIKE_PAD, 16);
                        int maxCz = floorDiv(wgMaxZ + SPIKE_PAD, 16);
                        int spanX = maxCx - minCx + 1;
                        int totalChunks = spanX * (maxCz - minCz + 1);

                        for (int ci = localIdx; ci < totalChunks; ci += 64) {
                            int cx = minCx + (ci % spanX);
                            int cz = minCz + (ci / spanX);
                            U64 decSeed = fastDecorationSeed(cx * 16, cz * 16);

                            for (int si = 0; si < DET_SPIKE_SPEC_COUNT; si++) {
                                if (((s_wgSpikeMask >> uint(si)) & 1u) == 0u) continue;
                                ivec4 sp = DET_SPIKE_SPEC[si];
                                XoroRng r = wgrSetFeatureSeed(decSeed, sp.y, sp.x);
                                int cnt = sp.z;
                                for (int k = 0; k < cnt; k++) {
                                    int sx = cx * 16 + wgrNextIntBound(r, 16);
                                    int sz = cz * 16 + wgrNextIntBound(r, 16);
                                    int yOff = wgrNextIntBound(r, 4);
                                    int h = wgrNextIntBound(r, 4) + 7;
                                    int w = h / 4 + wgrNextIntBound(r, 2);
                                    int extraLift = 0;
                                    if (w > 1 && wgrNextIntBound(r, 60) == 0) {
                                        extraLift = 10 + wgrNextIntBound(r, 30);
                                    }
                                    // Advance outer-ring edge nextFloat() draws to keep Spike #1/#2 aligned
                                    for (int dy = 0; dy < h; dy++) {
                                        float f = (1.0 - float(dy) / float(h)) * float(w);
                                        int l = int(ceil(f));
                                        for (int ox = -l; ox <= l; ox++) {
                                            float fx = abs(float(ox)) - 0.25;
                                            for (int oz = -l; oz <= l; oz++) {
                                                float fz = abs(float(oz)) - 0.25;
                                                if ((ox != 0 || oz != 0) && (fx * fx + fz * fz > f * f)) continue;
                                                if (ox == -l || ox == l || oz == -l || oz == l) {
                                                    wgrNextFloat(r);
                                                }
                                            }
                                        }
                                    }
                                    if (sx + w + 1 < wgOriginX || sx - w - 1 > wgMaxX || sz + w + 1 < wgOriginZ || sz - w - 1 > wgMaxZ) {
                                        continue;
                                    }
                                    uint slot = atomicAdd(s_detSpikeCnt, 1u);
                                    if (slot < DET_SPIKE_CAP) {
                                        int packed0 = (h & 0xFF) | ((w & 0xFF) << 8) | ((yOff & 0xFF) << 16) | ((si & 0xFF) << 24);
                                        int packed1 = (extraLift & 0xFFFF) | ((sp.w & 0xFFFF) << 16);
                                        s_detSpikes[slot] = ivec4(sx, sz, packed0, packed1);
                                    }
                                }
                            }
                        }
                    }

                    // D. Deterministic Vanilla Trees & Giant Mushrooms (Rings 0..1: blockStep <= 2)
                    if (allowTrees && DET_TREE_SPEC_COUNT > 0 && blockStep <= 2 && s_wgTreeMask != 0u) {
                        const int TREE_PAD = 6;
                        int minCx = floorDiv(wgOriginX - TREE_PAD, 16);
                        int maxCx = floorDiv(wgMaxX + TREE_PAD, 16);
                        int minCz = floorDiv(wgOriginZ - TREE_PAD, 16);
                        int maxCz = floorDiv(wgMaxZ + TREE_PAD, 16);
                        int spanX = maxCx - minCx + 1;
                        int totalChunks = spanX * (maxCz - minCz + 1);

                        for (int ci = localIdx; ci < totalChunks; ci += 64) {
                            int cx = minCx + (ci % spanX);
                            int cz = minCz + (ci / spanX);
                            U64 decSeed = fastDecorationSeed(cx * 16, cz * 16);

                            for (int si = 0; si < DET_TREE_SPEC_COUNT; si++) {
                                if (((s_wgTreeMask >> uint(si)) & 1u) == 0u) continue;
                                ivec4 hdr = DET_TREE_HDR[si];
                                ivec2 meta = DET_TREE_META[si];
                                XoroRng r = wgrSetFeatureSeed(decSeed, hdr.y, hdr.x);
                                int rarity = hdr.z & 0xFFFF;
                                if (rarity > 1 && wgrNextFloat(r) >= (1.0 / float(rarity))) {
                                    continue;
                                }
                                int c0 = hdr.w & 0xFF;
                                int w0 = (hdr.w >> 8) & 0xFF;
                                int c1 = (hdr.w >> 16) & 0xFF;
                                int w1 = (hdr.w >> 24) & 0xFF;
                                int cnt = c0;
                                if (w1 > 0) {
                                    int pick = wgrNextIntBound(r, w0 + w1);
                                    cnt = (pick < w0) ? c0 : c1;
                                }
                                int bStart = (hdr.z >> 16) & 0xFF;
                                int bCnt = (hdr.z >> 24) & 0xFF;
                                int defIdx = meta.y;

                                for (int k = 0; k < cnt; k++) {
                                    int tx = cx * 16 + wgrNextIntBound(r, 16);
                                    int tz = cz * 16 + wgrNextIntBound(r, 16);
                                    int chosenIdx = defIdx;
                                    for (int bi = 0; bi < bCnt; bi++) {
                                        float ch = intBitsToFloat(DET_TREE_BRANCH[bStart + bi].w);
                                        if (wgrNextFloat(r) < ch) {
                                            chosenIdx = bStart + bi;
                                            break;
                                        }
                                    }
                                    ivec4 br = DET_TREE_BRANCH[chosenIdx];
                                    int style = br.x;
                                    if (style <= 0) {
                                        continue; // Fallen tree or non-tree branch
                                    }
                                    int baseH = br.z & 0xFF;
                                    int randA = (br.z >> 8) & 0xFF;
                                    int randB = (br.z >> 16) & 0xFF;
                                    int treeH = baseH + wgrNextIntBound(r, randA + 1) + wgrNextIntBound(r, randB + 1);
                                    if (tx + 6 < wgOriginX || tx - 6 > wgMaxX || tz + 6 < wgOriginZ || tz - 6 > wgMaxZ) {
                                        continue;
                                    }
                                    if (blockStep == 2) {
                                        tx = tx & ~1;
                                        tz = tz & ~1;
                                    }
                                    uint slot = atomicAdd(s_detTreeCnt, 1u);
                                    if (slot < DET_TREE_CAP) {
                                        int packed0 = (style & 0xFF) | ((min(treeH, 48) & 0xFF) << 8)
                                                | ((si & 0xFF) << 16) | ((meta.x & 0xFF) << 24);
                                        s_detTrees[slot] = ivec4(tx, tz, packed0, br.y);
                                    }
                                }
                            }
                        }

                        // Deterministic trunk-overlap spacing filter (simulates vanilla TreeFeature collision rejection
                        // so dense Dark Forest & Cherry Grove rolls don't fuse into solid wall-to-wall canopies!)
                        barrier();
                        uint tCount = min(s_detTreeCnt, DET_TREE_CAP);
                        if (uint(localIdx) < tCount) {
                            ivec4 me = s_detTrees[localIdx];
                            int myStyle = me.z & 0xFF;
                            bool myWide = (myStyle == 3 || myStyle == 5 || myStyle == 6 || myStyle == 9);
                            uint myPrio = hashU32(me.x, me.y, 0x517CC1B7u);
                            bool rejected = false;
                            for (uint j = 0u; j < tCount; j++) {
                                if (j == uint(localIdx)) continue;
                                ivec4 other = s_detTrees[j];
                                int oStyle = other.z & 0xFF;
                                if (oStyle == 11) continue; // Low jungle bushes don't block tall trees
                                int distCheb = max(abs(me.x - other.x), abs(me.y - other.y));
                                bool oWide = (oStyle == 3 || oStyle == 6 || oStyle == 9);
                                bool myVeryWide = (myStyle == 3 || myStyle == 6 || myStyle == 9);
                                int minSpace = (myVeryWide || oWide) ? 4 : 3;
                                if (myStyle == 11) minSpace = 2;
                                if (distCheb <= minSpace) {
                                    uint oPrio = hashU32(other.x, other.y, 0x517CC1B7u);
                                    bool otherWins = (oPrio < myPrio)
                                            || (oPrio == myPrio && (other.x < me.x || (other.x == me.x && other.y < me.y)))
                                            || (other.x == me.x && other.y == me.y && j < uint(localIdx));
                                    if (otherWins) {
                                        rejected = true;
                                        break;
                                    }
                                }
                            }
                            if (rejected) {
                                s_detTrees[localIdx].z = me.z & ~0xFF; // style = 0 (skipped in evalDetTree)
                            }
                        }
                    }
                }

                // --- Exact Vanilla IcebergFeature Column Evaluator ---
                float detSignedDistEllipse(float dx, float dz, float a, float c, float ca, float sa) {
                    float rx = (dx * ca - dz * sa) / max(1.0, a);
                    float rz = (dx * sa + dz * ca) / max(1.0, c);
                    return rx * rx + rz * rz - 1.0;
                }

                int detGetEllipseC(int y, int height, int baseC) {
                    int c = baseC;
                    if (y > 0 && height - y <= 3) {
                        c -= 4 - (height - y);
                    }
                    return max(1, c);
                }

                IcebergCol evalDetIceberg(int wx, int wz, uint skyBiome, int waterDepth, int airHeadroom) {
                    IcebergCol res = IcebergCol(false, 0, 0, 0, 0u, 0u);
                    if (waterDepth < 3 || airHeadroom < 2) return res;
                    uint bMask = getBiomeDetBergMask(skyBiome);
                    if (bMask == 0u) return res;

                    uint count = min(s_detBergCnt, DET_BERG_CAP);
                    int bestAbove = 0;
                    int bestKeel = 0;
                    int bestSnow = 0;
                    uint bestIceBlk = 0u;

                    for (uint i = 0u; i < count; i++) {
                        ivec4 b0 = s_detBerg0[i];
                        ivec4 b1 = s_detBerg1[i];
                        int flags = b1.w;
                        int specIdx = (flags >> 2) & 63;
                        if (((bMask >> uint(specIdx)) & 1u) == 0u) continue;

                        int ox = b0.x;
                        int oz = b0.y;
                        int height = b0.z;
                        int keelDepth = b0.w;
                        int radius = b1.x;
                        int ellipseA = b1.y;
                        int ellipseC = b1.z;
                        bool isSnowy = (flags & 1) != 0;
                        bool isEllipse = (flags & 2) != 0;
                        uint iceBlk = uint((flags >> 8) & 0xFFFF);

                        int dx = wx - ox;
                        int dz = wz - oz;
                        int bound = isEllipse ? ellipseA : 11;
                        if (abs(dx) > bound || abs(dz) > bound) continue;

                        float fdx = float(dx);
                        float fdz = float(dz);
                        int colAbove = 0;
                        int colKeel = 0;
                        float ang = s_detBergAng[i];
                        uint colSalt = hashU32(ox, oz, 0x1CEB001u);

                        // Match IcebergFeature.generateCutOut: 90% of elliptical bergs & 30% of round bergs
                        // have a curved elliptical scoop/notch carved out of one side (y = 0 .. height - 4).
                        bool hasCutout = isEllipse ? ((colSalt & 15u) >= 2u) : ((colSalt & 15u) >= 11u);
                        float cutOx = 0.0;
                        float cutOz = 0.0;
                        float cutCa = 1.0;
                        float cutSa = 0.0;
                        if (hasCutout) {
                            float signX = ((colSalt & 16u) != 0u) ? -1.0 : 1.0;
                            float signZ = ((colSalt & 32u) != 0u) ? -1.0 : 1.0;
                            if (isEllipse) {
                                int span = max(1, ellipseA - 5);
                                float off = float(int((colSalt >> 6u) % uint(span)));
                                cutOx = signX * off;
                                cutOz = signZ * off;
                                float cutAng = ang + 1.5707963;
                                cutCa = cos(cutAng);
                                cutSa = sin(cutAng);
                            } else {
                                int halfR = max(1, radius / 2 - 2);
                                int offX = int((colSalt >> 6u) % uint(halfR));
                                if ((colSalt & 64u) != 0u) {
                                    offX = (radius / 2 + 1) - int((colSalt >> 10u) % uint(max(1, radius - radius / 2 - 1)));
                                }
                                int offZ = int((colSalt >> 14u) % uint(halfR));
                                if ((colSalt & 128u) != 0u) {
                                    offZ = (radius / 2 + 1) - int((colSalt >> 18u) % uint(max(1, radius - radius / 2 - 1)));
                                }
                                cutOx = signX * float(offX);
                                cutOz = signZ * float(offZ);
                                float cutAng = float((colSalt >> 22u) & 255u) * (6.2831853 / 256.0);
                                cutCa = cos(cutAng);
                                cutSa = sin(cutAng);
                            }
                        }

                        if (isEllipse) {
                            float ca = cos(ang);
                            float sa = sin(ang);
                            // Above sea level: y = height - 1 down to 0
                            for (int y = height - 1; y >= 0; y--) {
                                int c = detGetEllipseC(y, height, ellipseC);
                                float sd = detSignedDistEllipse(fdx, fdz, float(bound), float(c), ca, sa);
                                if (sd >= 0.0) continue;
                                // Match generateIcebergBlock 10% outer-edge erosion (sd > -0.5)
                                if (sd > -0.5 && (hashU32(wx, wz, uint(y) ^ colSalt) % 10u) == 0u) continue;
                                // Match generateCutOut carving for y < height - 3
                                if (hasCutout && y < height - 3) {
                                    float cRf = (1.0 - float(y * y) / max(1.0, float(height) * 3.0)) * float(radius);
                                    int cutR = int(ceil(cRf * 0.5));
                                    float cutA = float(max(1, cutR + 1 + ellipseA / 3));
                                    float cutC = float(max(1, min(cutR - 3, 3) + ellipseC / 2 - 1));
                                    if (detSignedDistEllipse(fdx - cutOx, fdz - cutOz, cutA, cutC, cutCa, cutSa) < 0.0) {
                                        continue;
                                    }
                                }
                                colAbove = y + 1;
                                break;
                            }
                            // Submerged keel: y = -1 down to -(keelDepth - 1)
                            for (int y = keelDepth - 1; y >= 1; y--) {
                                float rEll = ceil(float(bound) * (1.0 - float(y * y) / max(1.0, float(keelDepth) * 8.0)));
                                if (rEll >= 1.0 && detSignedDistEllipse(fdx, fdz, rEll, float(ellipseC), ca, sa) < 0.0) {
                                    colKeel = y;
                                    break;
                                }
                            }
                        } else {
                            float dist2 = fdx * fdx + fdz * fdz;
                            // Faceted angular crag modulation + vanilla smooth() needle pruning so round icebergs
                            // look like rugged sculpted vanilla chunks rather than smooth domes or skinny wizard hats
                            float theta = atan(fdz, fdx);
                            float lobe = 1.0 + 0.16 * sin(theta * 2.0 + ang) + 0.11 * cos(theta * 3.0 - ang * 1.7);
                            float effDist2 = dist2 * lobe * lobe;
                            bool isTallSpire = (height > 15 + int((colSalt >> 20u) % 5u));
                            int spireKnee = 3 + int((colSalt >> 24u) % 6u);
                            for (int y = height - 1; y >= 0; y--) {
                                // Per-column+height roughness matching IcebergFeature.heightDependentRadiusRound
                                uint yHash = hashU32(wx + y * 5, wz - y * 7, colSalt);
                                float fyJit = 3.5 - float(yHash & 255u) * (1.0 / 255.0);
                                float rf;
                                if (isTallSpire) {
                                    int yEff = (y < spireKnee) ? (y / 2) : y;
                                    rf = (1.0 - float(yEff) / max(1.0, float(height) * fyJit * 0.4)) * float(radius);
                                } else {
                                    rf = (1.0 - float(y * y) / max(1.0, float(height) * fyJit)) * float(radius);
                                }
                                float rY = ceil(rf * 0.5);
                                // Vanilla smooth() removes any block with < 2 cardinal iceberg neighbors (prunes 1-block needles)
                                if (rY < 2.0) continue;
                                float jitter = (2.0 + float((yHash >> 8u) & 255u) * (6.0 / 255.0)) / rY;
                                float sd = effDist2 + jitter - rY * rY;
                                if (sd >= 0.0) continue;
                                // Match generateIcebergBlock outer-rim 10% erosion (sd > -6)
                                if (sd > -6.0 && ((yHash >> 16u) % 10u) == 0u) continue;
                                // Match generateCutOut carving for y < height - 3
                                if (hasCutout && y < height - 3) {
                                    float cRf = (1.0 - float(y * y) / max(1.0, float(height) * 3.0)) * float(radius);
                                    int cutR = int(ceil(cRf * 0.5));
                                    float cutA = float(max(1, cutR + 1 + ellipseA / 3));
                                    float cutC = float(max(1, min(cutR - 3, 3) + ellipseC / 2 - 1));
                                    if (detSignedDistEllipse(fdx - cutOx, fdz - cutOz, cutA, cutC, cutCa, cutSa) < 0.0) {
                                        continue;
                                    }
                                }
                                colAbove = y + 1;
                                break;
                            }
                            for (int y = keelDepth - 1; y >= 1; y--) {
                                float rf = (1.0 - float(y) / max(1.0, float(keelDepth) * 1.25)) * float(radius);
                                float rY = ceil(rf * 0.5);
                                if (rY >= 1.5 && effDist2 + (5.0 / rY) < rY * rY) {
                                    colKeel = y;
                                    break;
                                }
                            }
                        }

                        if (colAbove > bestAbove) {
                            bestAbove = colAbove;
                            bestKeel = max(bestKeel, colKeel);
                            bestIceBlk = iceBlk;
                            if (isSnowy && colAbove >= 3) {
                                // Match setIcebergBlock noisy snow mantle on top of snowy icebergs
                                uint sHash = hashU32(wx, wz, colSalt ^ 0x5A0B01u);
                                int snowDiv = isEllipse ? 3 : 2;
                                int randBand = int(sHash % uint(max(1, height / snowDiv)));
                                int snowThresh = int(float(height) * 0.4) - randBand / 2;
                                int snowAmt = max(0, colAbove - max(2, snowThresh));
                                if (isEllipse && ((sHash >> 8u) % 20u) == 0u) {
                                    snowAmt = 0; // 5% packed-ice speckle on snowy elliptical tops
                                }
                                bestSnow = snowAmt;
                            } else {
                                bestSnow = 0;
                            }
                        } else if (colAbove == 0 && colKeel > bestKeel && bestAbove == 0) {
                            bestKeel = colKeel;
                            bestIceBlk = iceBlk;
                        }
                    }

                    bestAbove = min(bestAbove, airHeadroom);
                    if (bestAbove <= 0) return res;
                    res.hit = true;
                    res.aboveH = bestAbove;
                    res.keelD = min(waterDepth, max(2, bestKeel));
                    res.snowCap = min(bestSnow, max(0, bestAbove - 1));
                    res.iceBlk = bestIceBlk;
                    res.snowBlk = BLOCK_SNOW_BLOCK;
                    return res;
                }

                // --- Exact Vanilla DiskFeature Surface Patch Applicator ---
                void applyDetDisks(
                        int wx, int wz, uint spanBiome, int sTop, bool isUnderwater,
                        int segBegin, int segEnd,
                        int allSegBot[32], int allSegTop[32], inout uint allSegBlk[32]
                ) {
                    uint dMask = getBiomeDetDiskMask(spanBiome);
                    if (dMask == 0u || segBegin >= segEnd) return;
                    uint count = min(s_detDiskCnt, DET_DISK_CAP);

                    for (uint i = 0u; i < count; i++) {
                        ivec4 d = s_detDisks[i];
                        int specIdx = (d.z >> 16) & 0xFF;
                        if (((dMask >> uint(specIdx)) & 1u) == 0u) continue;
                        int flags = (d.z >> 24) & 0xFF;
                        bool reqWater = (flags & 1) != 0;
                        bool reqSnow = (flags & 2) != 0;
                        if (reqWater && !isUnderwater) continue;
                        if (reqSnow && isUnderwater) continue;

                        int rad = d.z & 0xFF;
                        int dx = wx - d.x;
                        int dz = wz - d.y;
                        if (dx * dx + dz * dz > rad * rad) continue;

                        int halfH = (d.z >> 8) & 0xFF;
                        int targetMask = DET_DISK_B[specIdx].z;
                        uint primaryBlk = uint(d.w & 0xFFFF);
                        uint altBlk = uint((d.w >> 16) & 0xFFFF);
                        bool grassAlt = (flags & 4) != 0;
                        int yMin = sTop - (halfH + 1);

                        for (int k = segBegin; k < segEnd; k++) {
                            if (allSegTop[k] <= yMin) break;
                            uint curBlk = allSegBlk[k];
                            if ((getBlockDiskClass(curBlk) & uint(targetMask)) != 0u) {
                                allSegBlk[k] = (grassAlt && (k > segBegin || isUnderwater)) ? altBlk : primaryBlk;
                            }
                        }
                    }
                }

                // --- Exact Vanilla SpikeFeature Column Evaluator ---
                TreeColumn evalDetSpike(
                        int wx, int wz, int wgOriginX, int wgOriginZ, int blockStep,
                        uint spanBiome, uint soilKind, int sTop, int cursorRel
                ) {
                    TreeColumn res = TreeColumn(false, 0, 0, 0, 0u, 0u, false, false);
                    uint sMask = getBiomeDetSpikeMask(spanBiome);
                    if (sMask == 0u || cursorRel - sTop < 2) return res;
                    uint count = min(s_detSpikeCnt, DET_SPIKE_CAP);
                    int bestTop = sTop;
                    uint bestBlk = 0u;

                    for (uint i = 0u; i < count; i++) {
                        ivec4 sp = s_detSpikes[i];
                        int specIdx = (sp.z >> 24) & 0xFF;
                        if (((sMask >> uint(specIdx)) & 1u) == 0u) continue;

                        int sx = sp.x;
                        int sz = sp.y;
                        int h = sp.z & 0xFF;
                        int w = (sp.z >> 8) & 0xFF;
                        int yOff = (sp.z >> 16) & 0xFF;
                        int extraLift = sp.w & 0xFFFF;
                        uint blk = uint((sp.w >> 16) & 0xFFFF);

                        int dx = wx - sx;
                        int dz = wz - sz;
                        int adx = abs(dx);
                        int adz = abs(dz);
                        if (adx > w + 1 || adz > w + 1) continue;

                        // Anchor spike base to center column ground height (must stand on snow_block / soil)
                        int ltx = floorDiv(sx - wgOriginX, blockStep);
                        int ltz = floorDiv(sz - wgOriginZ, blockStep);
                        int clx = clamp(ltx, 0, 7);
                        int clz = clamp(ltz, 0, 7);
                        int baseGroundY = s_topY[clx][clz];
                        if (baseGroundY <= 0) continue;
                        if (ENABLE_FLUID && !FLUID_IS_LAVA && baseGroundY < SEA_LEVEL_REL) continue;
                        uint centerSoil = s_topMeta[clx][clz] >> 24u;
                        if (centerSoil != 1u && centerSoil != 6u) continue;

                        int originY = baseGroundY - 1 + yOff + extraLift;
                        float fx = float(adx) - 0.25;
                        float fz = float(adz) - 0.25;
                        float d2 = fx * fx + fz * fz;

                        int hitTop = 0;
                        // Upper cone: dy = h - 1 down to 0
                        for (int dy = h - 1; dy >= 0; dy--) {
                            float f = (1.0 - float(dy) / float(h)) * float(w);
                            if ((dx == 0 && dz == 0) || d2 <= f * f) {
                                hitTop = originY + dy + 1;
                                break;
                            }
                        }
                        // Root pillar beneath originY for |dx| <= clamp(w-1, 0, 1)
                        int rootR = clamp(w - 1, 0, 1);
                        if (hitTop == 0 && adx <= rootR && adz <= rootR) {
                            hitTop = originY;
                        }
                        if (hitTop > bestTop) {
                            bestTop = min(cursorRel, hitTop);
                            bestBlk = blk;
                        }
                    }

                    if (bestTop > sTop) {
                        res.hit = true;
                        res.trunkTopRel = bestTop;
                        res.trunkBlk = bestBlk;
                        res.leafBlk = bestBlk;
                    }
                    return res;
                }

                // --- Deterministic Vanilla TreeFeature Column Evaluator (Rings 0..1) ---
                TreeColumn evalDetTree(
                        int wx, int wz, int wgOriginX, int wgOriginZ, int blockStep,
                        uint spanBiome, uint soilKind, int sTop, int cursorRel, int colMaxSlope
                ) {
                    TreeColumn res = TreeColumn(false, 0, 0, 0, 0u, 0u, false, false);
                    uint tMask = getBiomeDetTreeMask(spanBiome);
                    if (tMask == 0u || cursorRel - sTop < 4) return res;
                    uint count = min(s_detTreeCnt, DET_TREE_CAP);

                    int bestTrunkTop = 0;
                    uint bestTrunkBlk = 0u;
                    int bestLeafBot = WORLD_HEIGHT;
                    int bestLeafTop = 0;
                    uint bestLeafBlk = 0u;

                    for (uint i = 0u; i < count; i++) {
                        ivec4 tr = s_detTrees[i];
                        int style = tr.z & 0xFF;
                        if (style <= 0) continue; // Culled by deterministic spacing filter
                        int specIdx = (tr.z >> 16) & 0xFF;
                        if (((tMask >> uint(specIdx)) & 1u) == 0u) continue;

                        int tx = tr.x;
                        int tz = tr.y;
                        int treeH = (tr.z >> 8) & 0xFF;
                        int maxWater = (tr.z >> 24) & 0xFF;
                        uint trunkBlk = uint(tr.w & 0xFFFF);
                        uint leafBlk = uint((tr.w >> 16) & 0xFFFF);

                        int dx = wx - tx;
                        int dz = wz - tz;
                        int adx = abs(dx);
                        int adz = abs(dz);
                        int maxReach = (style == 9 || style == 3 || style == 5) ? 4 : ((style == 4 || style == 6 || style == 7 || style == 10 || style == 13) ? 3 : 2);
                        if (style == 5 && blockStep == 2) maxReach = 2;
                        if (adx > maxReach || adz > maxReach) continue;

                        // Validate trunk ground height, water depth, soil, slope & biome via shared memory
                        int ltx = floorDiv(tx - wgOriginX, blockStep);
                        int ltz = floorDiv(tz - wgOriginZ, blockStep);
                        bool insideWg = (ltx >= 0 && ltx <= 7 && ltz >= 0 && ltz <= 7);
                        int clx = clamp(ltx, 0, 7);
                        int clz = clamp(ltz, 0, 7);
                        int trunkGroundY = s_topY[clx][clz];
                        if (trunkGroundY <= 0) continue;
                        if (ENABLE_FLUID && !FLUID_IS_LAVA && trunkGroundY < SEA_LEVEL_REL - maxWater) continue;
                        uint trunkMeta = s_topMeta[clx][clz];
                        uint trunkSoil = trunkMeta >> 24u;
                        int trunkSlope = int((trunkMeta >> 16u) & 0xFFu);
                        uint trunkBiome = trunkMeta & 0xFFFFu;
                        bool isHugeMushroom = (style == 12 || style == 13);
                        if (trunkSoil != 1u && !(isHugeMushroom && trunkSoil == 3u)) continue;
                        if (((getBiomeDetTreeMask(trunkBiome) >> uint(specIdx)) & 1u) == 0u) continue;
                        int maxSlope = (blockStep == 1) ? 3 : 4;
                        if (insideWg) {
                            if (trunkSlope >= maxSlope) continue;
                        } else {
                            if (trunkSlope >= maxSlope - 1 || colMaxSlope >= maxSlope || abs(trunkGroundY - sTop) > 2) continue;
                        }

                        int cheb = max(adx, adz);
                        int manh = adx + adz;
                        int dist2 = dx * dx + dz * dz;
                        int colTrunkTop = 0;
                        int colLeafBot = WORLD_HEIGHT;
                        int colLeafTop = 0;

                        if (style == 11) {
                            // Jungle bush
                            if (dx == 0 && dz == 0) colTrunkTop = trunkGroundY + 1;
                            if (cheb <= 2 && manh <= 3) {
                                colLeafBot = trunkGroundY;
                                colLeafTop = trunkGroundY + (cheb <= 1 ? 2 : 1);
                            }
                        } else if (style == 2) {
                            // 1x1 Spruce / Pine
                            int h = max(6, treeH);
                            if (dx == 0 && dz == 0) colTrunkTop = trunkGroundY + h;
                            if (cheb <= 2 && manh <= 3) {
                                int cBot = trunkGroundY + max(2, h / 3);
                                int cTop = (cheb == 0) ? (trunkGroundY + h + 2)
                                         : (cheb == 1) ? (trunkGroundY + h + (manh == 1 ? 1 : 0))
                                         : (trunkGroundY + h - 2);
                                if (cTop > cBot) { colLeafBot = cBot; colLeafTop = cTop; }
                            }
                        } else if (style == 3) {
                            // Giant 2x2 Spruce / Pine (symmetric at Detail 1!)
                            int h = max(13, treeH);
                            bool inTrunk2x2 = (blockStep == 2) ? (dx == 0 && dz == 0) : (dx >= 0 && dx <= 1 && dz >= 0 && dz <= 1);
                            int gdx = (blockStep == 2) ? adx : ((dx <= 0) ? -dx : (dx - 1));
                            int gdz = (blockStep == 2) ? adz : ((dz <= 0) ? -dz : (dz - 1));
                            int gCheb = max(gdx, gdz);
                            int gManh = gdx + gdz;
                            if (inTrunk2x2) colTrunkTop = trunkGroundY + h;
                            if (gCheb <= 3 && gManh <= 4) {
                                int cBot = trunkGroundY + max(4, h - 10);
                                int cTop = (gCheb == 0) ? (trunkGroundY + h + 2)
                                         : (gCheb == 1) ? (trunkGroundY + h)
                                         : (gCheb == 2) ? (trunkGroundY + h - 3)
                                         : (trunkGroundY + h - 6);
                                if (cTop > cBot) { colLeafBot = cBot; colLeafTop = cTop; }
                            }
                        } else if (style == 9) {
                            // Giant 2x2 Jungle (symmetric at Detail 1!)
                            int h = max(14, treeH);
                            bool inTrunk2x2 = (blockStep == 2) ? (dx == 0 && dz == 0) : (dx >= 0 && dx <= 1 && dz >= 0 && dz <= 1);
                            int gdx = (blockStep == 2) ? adx : ((dx <= 0) ? -dx : (dx - 1));
                            int gdz = (blockStep == 2) ? adz : ((dz <= 0) ? -dz : (dz - 1));
                            int gCheb = max(gdx, gdz);
                            int gDist2 = gdx * gdx + gdz * gdz;
                            if (inTrunk2x2) colTrunkTop = trunkGroundY + h;
                            if (gDist2 <= 10) {
                                colLeafBot = trunkGroundY + h - 3;
                                colLeafTop = trunkGroundY + h + (gCheb <= 1 ? 2 : 1);
                            }
                        } else if (style == 5) {
                            // Exact vanilla DarkOakFoliagePlacer (attachment at h-1: wide 8x8 umbrella, 6x6 top, short exposed 2x2 trunk)
                            int h = max(6, treeH);
                            uint crownHash = hashU32(tx, tz, 0xDA4C0A1u);
                            bool hasTopCap = (crownHash & 1u) != 0u;
                            if (blockStep == 2) {
                                // Detail 1: 2x2 trunk at (0,0), symmetric wide rounded Dark Oak canopy
                                if (dx == 0 && dz == 0) colTrunkTop = trunkGroundY + h - 1;
                                if (cheb <= 2 && !(adx == 2 && adz == 2 && (crownHash & 2u) != 0u)) {
                                    colLeafBot = trunkGroundY + h - 2;
                                    colLeafTop = trunkGroundY + h + ((cheb == 0 && hasTopCap) ? 1 : (cheb <= 1 ? 1 : 0));
                                }
                            } else {
                                bool inTrunk2x2 = (dx >= 0 && dx <= 1 && dz >= 0 && dz <= 1);
                                int gdx = (dx <= 0) ? -dx : (dx - 1);
                                int gdz = (dz <= 0) ? -dz : (dz - 1);
                                int gCheb = max(gdx, gdz);
                                int gManh = gdx + gdz;
                                if (inTrunk2x2) colTrunkTop = trunkGroundY + h - 1;
                                if (gCheb == 0) {
                                    colLeafBot = trunkGroundY + h - 2;
                                    colLeafTop = trunkGroundY + h + (hasTopCap ? 2 : 1);
                                } else if (gCheb <= 2 && gManh <= 2) {
                                    // Full 6x6 rounded upper dome + lower skirt
                                    colLeafBot = trunkGroundY + h - 2;
                                    colLeafTop = trunkGroundY + h + 1;
                                } else if (gCheb <= 2) {
                                    // Inner 6x6 corners: y = h-2 .. h-1 (2 blocks thick)
                                    colLeafBot = trunkGroundY + h - 2;
                                    colLeafTop = trunkGroundY + h;
                                } else if (gCheb == 3 && !(gdx >= 2 && gdz >= 2)) {
                                    // Wide 8x8 middle umbrella lip (offset 0 = h-1, 1 block thick)
                                    colLeafBot = trunkGroundY + h - 1;
                                    colLeafTop = trunkGroundY + h;
                                }
                            }
                        } else if (style == 4) {
                            // Acacia (flat wide umbrella)
                            int h = max(5, treeH);
                            if (dx == 0 && dz == 0) colTrunkTop = trunkGroundY + h;
                            if (dist2 <= 9) {
                                colLeafBot = trunkGroundY + h - 1;
                                colLeafTop = trunkGroundY + h + (cheb <= 1 ? 1 : 0);
                            }
                        } else if (style == 6) {
                            // Vanilla CherryFoliagePlacer: wide billowing 7x7 pink crown with soft hanging petal rim
                            int h = max(7, treeH);
                            if (dx == 0 && dz == 0) colTrunkTop = trunkGroundY + h - 1;
                            if (blockStep == 2) {
                                if (cheb <= 2 && manh <= 3) {
                                    colLeafBot = trunkGroundY + h - 2;
                                    colLeafTop = trunkGroundY + h + (cheb == 0 ? 2 : 1);
                                }
                            } else {
                                uint petalH = hashU32(wx, wz, uint(tx * 73856093 ^ tz * 19349663));
                                int hang = ((petalH & 3u) == 0u) ? 1 : 0;
                                if (cheb <= 1) {
                                    colLeafBot = trunkGroundY + h - 2;
                                    colLeafTop = trunkGroundY + h + 2;
                                } else if (cheb <= 2 && manh <= 3) {
                                    colLeafBot = trunkGroundY + h - 2 - hang;
                                    colLeafTop = trunkGroundY + h + 1;
                                } else if (cheb <= 3 && manh <= 5 && !(adx == 3 && adz == 3)) {
                                    // Skip ~25% of extreme outer corners for organic billowing silhouette
                                    if (!(manh == 5 && ((petalH >> 2u) & 3u) == 0u)) {
                                        colLeafBot = trunkGroundY + h - 2 - hang;
                                        colLeafTop = trunkGroundY + h;
                                    }
                                }
                            }
                        } else if (style == 12) {
                            // Huge Red Mushroom (vanilla dome: 3x3 cap + 5x5 hollow skirt)
                            int h = max(4, treeH);
                            if (dx == 0 && dz == 0) colTrunkTop = trunkGroundY + h;
                            if (blockStep == 2) {
                                if (cheb == 0) {
                                    colLeafBot = trunkGroundY + h;
                                    colLeafTop = trunkGroundY + h + 1;
                                } else if (cheb == 2 && manh == 2) {
                                    colLeafBot = trunkGroundY + max(2, h - 2);
                                    colLeafTop = trunkGroundY + h;
                                }
                            } else {
                                if (cheb <= 1) {
                                    colLeafBot = trunkGroundY + h;
                                    colLeafTop = trunkGroundY + h + 1;
                                } else if (cheb == 2 && manh <= 3) {
                                    colLeafBot = trunkGroundY + max(2, h - 3);
                                    colLeafTop = trunkGroundY + h;
                                }
                            }
                        } else if (style == 13) {
                            // Huge Brown Mushroom (vanilla flat 7x7 umbrella minus corners)
                            int h = max(4, treeH);
                            if (dx == 0 && dz == 0) colTrunkTop = trunkGroundY + h;
                            if (blockStep == 2) {
                                if (cheb <= 2 && manh <= 3) {
                                    colLeafBot = trunkGroundY + h;
                                    colLeafTop = trunkGroundY + h + 1;
                                }
                            } else {
                                if (cheb <= 3 && !(adx == 3 && adz == 3)) {
                                    colLeafBot = trunkGroundY + h;
                                    colLeafTop = trunkGroundY + h + 1;
                                }
                            }
                        } else if (style == 7) {
                            // Mangrove
                            int h = max(6, treeH);
                            if (dx == 0 && dz == 0) colTrunkTop = trunkGroundY + h;
                            if (dist2 <= 12) {
                                colLeafBot = trunkGroundY + h - 2;
                                colLeafTop = trunkGroundY + h + (cheb <= 2 ? 2 : 1);
                            }
                        } else if (style == 10) {
                            // Fancy Oak (large round crown)
                            int h = max(7, treeH);
                            if (dx == 0 && dz == 0) colTrunkTop = trunkGroundY + h - 1;
                            if (dist2 <= 10) {
                                colLeafBot = trunkGroundY + max(3, h - 4);
                                colLeafTop = trunkGroundY + h + (cheb <= 1 ? 2 : (cheb <= 2 ? 1 : 0));
                            }
                        } else {
                            // Standard Oak / Birch / Jungle 1x1 / Swamp Oak
                            int h = max(4, treeH);
                            if (dx == 0 && dz == 0) colTrunkTop = trunkGroundY + h;
                            if (cheb <= 2) {
                                bool corner = (adx == 2 && adz == 2);
                                int cBot = trunkGroundY + h - 2;
                                int cTop = (cheb <= 1) ? (trunkGroundY + h + 1) : (trunkGroundY + h - (corner ? 1 : 0));
                                if (cTop > cBot) { colLeafBot = cBot; colLeafTop = cTop; }
                            }
                        }

                        if (colTrunkTop > sTop && colTrunkTop > bestTrunkTop) {
                            bestTrunkTop = min(cursorRel, colTrunkTop);
                            bestTrunkBlk = trunkBlk;
                        }
                        if (colLeafTop > sTop && colLeafTop > colLeafBot) {
                            int clampedTop = min(cursorRel, colLeafTop);
                            int clampedBot = max(sTop, colLeafBot);
                            if (clampedTop > clampedBot && clampedTop > bestLeafTop) {
                                bestLeafTop = clampedTop;
                                bestLeafBot = min(bestLeafBot, clampedBot);
                                bestLeafBlk = leafBlk;
                            }
                        }
                    }

                    if (bestTrunkTop > sTop || (bestLeafTop > bestLeafBot && bestLeafTop > sTop)) {
                        res.hit = true;
                        res.trunkTopRel = bestTrunkTop;
                        res.trunkBlk = bestTrunkBlk;
                        res.leafBotRel = bestLeafBot;
                        res.leafTopRel = bestLeafTop;
                        res.leafBlk = bestLeafBlk;
                        res.shadesGround = (bestLeafTop > bestLeafBot);
                        res.canHoldSnow = true;
                    }
                    return res;
                }
                """);

        return sb.toString();
    }

    private static void emitUintTable(StringBuilder sb, String name, int[] values, int len) {
        sb.append("const uint ").append(name).append("[").append(len).append("] = uint[](");
        for (int i = 0; i < len; i++) {
            if (i > 0) sb.append(", ");
            int v = (i < values.length) ? values[i] : 0;
            sb.append(Integer.toUnsignedString(v)).append("u");
        }
        sb.append(");\n");
    }
}
