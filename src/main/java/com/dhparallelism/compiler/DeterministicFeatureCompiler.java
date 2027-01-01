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
import net.minecraft.world.level.block.ChorusFlowerBlock;
import net.minecraft.world.level.block.PipeBlock;
import net.minecraft.world.level.block.VineBlock;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.levelgen.blockpredicates.BlockPredicate;
import net.minecraft.world.level.levelgen.blockpredicates.MatchingBlocksPredicate;
import net.minecraft.world.level.levelgen.blockpredicates.MatchingFluidsPredicate;
import net.minecraft.world.level.levelgen.feature.*;
import net.minecraft.world.level.levelgen.feature.foliageplacers.*;
import net.minecraft.world.level.levelgen.feature.stateproviders.*;
import net.minecraft.world.level.levelgen.feature.treedecorators.LeaveVineDecorator;
import net.minecraft.world.level.levelgen.feature.treedecorators.TreeDecorator;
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
    private static final int MAX_CHORUS = 4;
    private static final int MAX_LAKES = 8;
    private static final int MAX_DELTAS = 4;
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

    public record ChorusSpec(
            int stepIdx,
            int featureIdx,
            int countMin,
            int countMax,
            int plantBlockId,
            int[] plantStateIds,
            int flowerBlockId,
            int endStoneBlockId
    ) {}

    public record LakeSpec(
            int stepIdx,
            int featureIdx,
            int rarityChance,
            int fluidBlockId,
            int barrierBlockId,
            boolean isLava,
            boolean isSurfaceOnly
    ) {}

    public record DeltaSpec(
            int stepIdx,
            int featureIdx,
            int contentsBlockId,
            int rimBlockId,
            int sizeMin,
            int sizeMax,
            int rimMin,
            int rimMax
    ) {}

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
            List<ChorusSpec> chorus,
            List<LakeSpec> lakes,
            List<DeltaSpec> deltas,
            int[] biomeBergMasks,
            int[] biomeDiskMasks,
            int[] biomeSpikeMasks,
            int[] biomeTreeMasks,
            int[] biomeChorusMasks,
            int[] biomeLakeMasks,
            int[] biomeDeltaMasks,
            String glslSource
    ) {
        public boolean hasChorus() {
            return !chorus.isEmpty();
        }

        public boolean hasLakes() {
            return !lakes.isEmpty();
        }

        public boolean hasDeltas() {
            return !deltas.isEmpty();
        }

        public static CompiledFeatures empty(int biomeCount) {
            int n = Math.max(1, biomeCount);
            return new CompiledFeatures(
                    List.of(), List.of(), List.of(), List.of(), List.of(), List.of(), List.of(),
                    new int[n], new int[n], new int[n], new int[n], new int[n], new int[n], new int[n],
                    emitGlsl(List.of(), List.of(), List.of(), List.of(), List.of(), List.of(), List.of(),
                            new int[n], new int[n], new int[n], new int[n], new int[n], new int[n], new int[n],
                            new int[4])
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
        List<ChorusSpec> chorusSpecs = new ArrayList<>();
        Map<Long, Integer> chorusKeyToIdx = new HashMap<>();
        List<LakeSpec> lakeSpecs = new ArrayList<>();
        Map<Long, Integer> lakeKeyToIdx = new HashMap<>();
        List<DeltaSpec> deltaSpecs = new ArrayList<>();
        Map<Long, Integer> deltaKeyToIdx = new HashMap<>();

        int[] biomeBergMasks = new int[biomeCount];
        int[] biomeDiskMasks = new int[biomeCount];
        int[] biomeSpikeMasks = new int[biomeCount];
        int[] biomeTreeMasks = new int[biomeCount];
        int[] biomeChorusMasks = new int[biomeCount];
        int[] biomeLakeMasks = new int[biomeCount];
        int[] biomeDeltaMasks = new int[biomeCount];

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
                    } else if (feat instanceof ChorusPlantFeature) {
                        Integer idx = chorusKeyToIdx.get(key);
                        if (idx == null && chorusSpecs.size() < MAX_CHORUS) {
                            ChorusSpec spec = parseChorus(stepIdx, featureIdx, pf, blockInterner);
                            if (spec != null) {
                                idx = chorusSpecs.size();
                                chorusSpecs.add(spec);
                                chorusKeyToIdx.put(key, idx);
                            }
                        }
                        if (idx != null) {
                            biomeChorusMasks[biomeId] |= (1 << idx);
                        }
                    } else if (feat instanceof LakeFeature lake) {
                        Integer idx = lakeKeyToIdx.get(key);
                        if (idx == null && lakeSpecs.size() < MAX_LAKES) {
                            LakeSpec spec = parseLake(stepIdx, featureIdx, pf, lake, blockInterner);
                            if (spec != null) {
                                idx = lakeSpecs.size();
                                lakeSpecs.add(spec);
                                lakeKeyToIdx.put(key, idx);
                            }
                        }
                        if (idx != null) {
                            biomeLakeMasks[biomeId] |= (1 << idx);
                        }
                    } else if (feat instanceof DeltaFeature delta) {
                        Integer idx = deltaKeyToIdx.get(key);
                        if (idx == null && deltaSpecs.size() < MAX_DELTAS) {
                            DeltaSpec spec = parseDelta(stepIdx, featureIdx, delta, blockInterner);
                            if (spec != null) {
                                idx = deltaSpecs.size();
                                deltaSpecs.add(spec);
                                deltaKeyToIdx.put(key, idx);
                            }
                        }
                        if (idx != null) {
                            biomeDeltaMasks[biomeId] |= (1 << idx);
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

        int[] vineIds = new int[4];
        if (!treeSpecs.isEmpty()) {
            vineIds[0] = blockInterner.applyAsInt(Blocks.VINE.defaultBlockState().setValue(VineBlock.NORTH, true));
            vineIds[1] = blockInterner.applyAsInt(Blocks.VINE.defaultBlockState().setValue(VineBlock.EAST, true));
            vineIds[2] = blockInterner.applyAsInt(Blocks.VINE.defaultBlockState().setValue(VineBlock.SOUTH, true));
            vineIds[3] = blockInterner.applyAsInt(Blocks.VINE.defaultBlockState().setValue(VineBlock.WEST, true));
        }

        String glsl = emitGlsl(bergSpecs, diskSpecs, spikeSpecs, treeSpecs, chorusSpecs, lakeSpecs, deltaSpecs,
                biomeBergMasks, biomeDiskMasks, biomeSpikeMasks, biomeTreeMasks, biomeChorusMasks,
                biomeLakeMasks, biomeDeltaMasks, vineIds);
        return new CompiledFeatures(
                List.copyOf(bergSpecs),
                List.copyOf(diskSpecs),
                List.copyOf(spikeSpecs),
                List.copyOf(treeSpecs),
                List.copyOf(chorusSpecs),
                List.copyOf(lakeSpecs),
                List.copyOf(deltaSpecs),
                biomeBergMasks,
                biomeDiskMasks,
                biomeSpikeMasks,
                biomeTreeMasks,
                biomeChorusMasks,
                biomeLakeMasks,
                biomeDeltaMasks,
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

    private static ChorusSpec parseChorus(
            int stepIdx, int featureIdx, PlacedFeature pf,
            ToIntFunction<BlockState> blockInterner
    ) {
        int countMin = 0;
        int countMax = 4;
        for (PlacementModifier mod : pf.placement()) {
            if (mod instanceof CountPlacement cp) {
                IntProvider ip = cp.count();
                if (ip instanceof UniformInt ui) {
                    countMin = Math.max(0, ui.minInclusive());
                    countMax = Math.max(countMin, ui.maxInclusive());
                } else if (ip instanceof ConstantInt ci) {
                    countMin = Math.max(0, ci.value());
                    countMax = countMin;
                } else {
                    countMin = Math.max(0, ip.minInclusive());
                    countMax = Math.max(countMin, ip.maxInclusive());
                }
            }
        }
        BlockState basePlant = Blocks.CHORUS_PLANT.defaultBlockState();
        int[] plantStateIds = new int[64];
        for (int mask = 0; mask < 64; mask++) {
            BlockState connected = basePlant
                    .setValue(PipeBlock.NORTH, (mask & 1) != 0)
                    .setValue(PipeBlock.EAST, (mask & 2) != 0)
                    .setValue(PipeBlock.SOUTH, (mask & 4) != 0)
                    .setValue(PipeBlock.WEST, (mask & 8) != 0)
                    .setValue(PipeBlock.UP, (mask & 16) != 0)
                    .setValue(PipeBlock.DOWN, (mask & 32) != 0);
            plantStateIds[mask] = blockInterner.applyAsInt(connected);
        }
        int plantBlk = plantStateIds[0];
        int flowerBlk = blockInterner.applyAsInt(
                Blocks.CHORUS_FLOWER.defaultBlockState().setValue(ChorusFlowerBlock.AGE, ChorusFlowerBlock.DEAD_AGE));
        int endStoneBlk = blockInterner.applyAsInt(Blocks.END_STONE.defaultBlockState());
        return new ChorusSpec(stepIdx, featureIdx, countMin, countMax, plantBlk, plantStateIds, flowerBlk, endStoneBlk);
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

    private static LakeSpec parseLake(
            int stepIdx, int featureIdx, PlacedFeature pf, LakeFeature lake,
            ToIntFunction<BlockState> blockInterner
    ) {
        int rarity = 1;
        boolean hasInSquare = false;
        boolean hasHeightmap = false;
        boolean isUndergroundOnly = false;
        for (PlacementModifier mod : pf.placement()) {
            if (mod instanceof RarityFilter rf) {
                rarity = Math.max(1, rf.chance());
            } else if (mod instanceof InSquarePlacement) {
                hasInSquare = true;
            } else if (mod instanceof HeightmapPlacement) {
                hasHeightmap = true;
            } else if (mod instanceof SurfaceRelativeThresholdFilter || mod instanceof EnvironmentScanPlacement) {
                // Skip underground-only lakes (e.g. lake_lava_underground uses SurfaceRelativeThresholdFilter(max=-5) + EnvironmentScan)
                isUndergroundOnly = true;
            }
        }
        if (!hasInSquare || !hasHeightmap || isUndergroundOnly) {
            return null;
        }
        BlockState fluidState = resolvePrimaryState(lake.fluid().value());
        if (fluidState == null || fluidState.isAir()) {
            return null;
        }
        BlockState barrierState = resolvePrimaryState(lake.barrier().value());
        int fluidId = blockInterner.applyAsInt(fluidState);
        int barrierId = (barrierState != null && !barrierState.isAir())
                ? blockInterner.applyAsInt(barrierState) : 0;
        boolean isLava = fluidState.is(Blocks.LAVA);
        return new LakeSpec(stepIdx, featureIdx, rarity, fluidId, barrierId, isLava, true);
    }

    private static DeltaSpec parseDelta(
            int stepIdx, int featureIdx, DeltaFeature delta,
            ToIntFunction<BlockState> blockInterner
    ) {
        BlockState contents = delta.contents();
        if (contents == null || contents.isAir()) {
            return null;
        }
        BlockState rim = delta.rim();
        int contentsId = blockInterner.applyAsInt(contents);
        int rimId = (rim != null && !rim.isAir()) ? blockInterner.applyAsInt(rim) : 0;
        int sizeMin = Math.max(1, delta.size().minInclusive());
        int sizeMax = Math.max(sizeMin, delta.size().maxInclusive());
        int rimMin = Math.max(0, delta.rimSize().minInclusive());
        int rimMax = Math.max(rimMin, delta.rimSize().maxInclusive());
        return new DeltaSpec(stepIdx, featureIdx, contentsId, rimId, sizeMin, sizeMax, rimMin, rimMax);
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
            // wgrNextFloat(r) < 0.5 tests MSB bit 63 == 0, whereas vanilla nextBoolean() tests bit 63 == 1;
            // map featureFalse to < 0.5 and featureTrue to default (>= 0.5) for bit-exact parity!
            branches.add(parseTreeBranch(0.5f, rbsf.featureFalse().value().feature().value(), blockInterner));
            defaultBranch = parseTreeBranch(-1.0f, rbsf.featureTrue().value().feature().value(), blockInterner);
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

        boolean hasLeaveVines = false;
        for (TreeDecorator dec : tf.decorators()) {
            if (dec instanceof LeaveVineDecorator) {
                hasLeaveVines = true;
                break;
            }
        }
        int style = classifyTreeStyle(tp, fp, leafState, hasLeaveVines);
        return new TreeBranch(chance, style, trunkId, leafId, baseH, randA, randB);
    }

    private static int classifyTreeStyle(TrunkPlacer tp, FoliagePlacer fp, BlockState leafState, boolean hasLeaveVines) {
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
        if (hasLeaveVines && leafState.is(Blocks.OAK_LEAVES)) return 14; // Swamp Oak (7x7 canopy + hanging vines!)
        return 1; // Oak / Birch / Poplar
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
            List<ChorusSpec> chorusSpecs,
            List<LakeSpec> lakeSpecs,
            List<DeltaSpec> deltaSpecs,
            int[] biomeBergMasks,
            int[] biomeDiskMasks,
            int[] biomeSpikeMasks,
            int[] biomeTreeMasks,
            int[] biomeChorusMasks,
            int[] biomeLakeMasks,
            int[] biomeDeltaMasks,
            int[] vineIds
    ) {
        int biomeCount = Math.max(1, biomeBergMasks.length);
        StringBuilder sb = new StringBuilder(16384);

        // 0. Cardinal hanging vine block IDs (for Swamp Oak & Jungle tree LeaveVineDecorator)
        sb.append("const uint BLOCK_VINE_N = ").append(vineIds[0]).append("u;\n");
        sb.append("const uint BLOCK_VINE_E = ").append(vineIds[1]).append("u;\n");
        sb.append("const uint BLOCK_VINE_S = ").append(vineIds[2]).append("u;\n");
        sb.append("const uint BLOCK_VINE_W = ").append(vineIds[3]).append("u;\n");

        // 1. Per-biome deterministic feature bitmasks
        sb.append("const int DET_BERG_SPEC_COUNT = ").append(bergSpecs.size()).append(";\n");
        sb.append("const int DET_DISK_SPEC_COUNT = ").append(diskSpecs.size()).append(";\n");
        sb.append("const int DET_SPIKE_SPEC_COUNT = ").append(spikeSpecs.size()).append(";\n");
        sb.append("const int DET_TREE_SPEC_COUNT = ").append(treeSpecs.size()).append(";\n");
        sb.append("const int DET_CHORUS_SPEC_COUNT = ").append(chorusSpecs.size()).append(";\n");
        sb.append("const int DET_LAKE_SPEC_COUNT = ").append(lakeSpecs.size()).append(";\n");
        sb.append("const int DET_DELTA_SPEC_COUNT = ").append(deltaSpecs.size()).append(";\n\n");

        emitUintTable(sb, "BIOME_DET_BERG_MASK", biomeBergMasks, biomeCount);
        emitUintTable(sb, "BIOME_DET_DISK_MASK", biomeDiskMasks, biomeCount);
        emitUintTable(sb, "BIOME_DET_SPIKE_MASK", biomeSpikeMasks, biomeCount);
        emitUintTable(sb, "BIOME_DET_TREE_MASK", biomeTreeMasks, biomeCount);
        emitUintTable(sb, "BIOME_DET_CHORUS_MASK", biomeChorusMasks, biomeCount);
        emitUintTable(sb, "BIOME_DET_LAKE_MASK", biomeLakeMasks, biomeCount);
        emitUintTable(sb, "BIOME_DET_DELTA_MASK", biomeDeltaMasks, biomeCount);

        sb.append("uint getBiomeDetBergMask(uint b) { return BIOME_DET_BERG_MASK[min(b, ").append(biomeCount - 1).append("u)]; }\n");
        sb.append("uint getBiomeDetDiskMask(uint b) { return BIOME_DET_DISK_MASK[min(b, ").append(biomeCount - 1).append("u)]; }\n");
        sb.append("uint getBiomeDetSpikeMask(uint b) { return BIOME_DET_SPIKE_MASK[min(b, ").append(biomeCount - 1).append("u)]; }\n");
        sb.append("uint getBiomeDetTreeMask(uint b) { return BIOME_DET_TREE_MASK[min(b, ").append(biomeCount - 1).append("u)]; }\n");
        sb.append("uint getBiomeDetChorusMask(uint b) { return BIOME_DET_CHORUS_MASK[min(b, ").append(biomeCount - 1).append("u)]; }\n");
        sb.append("uint getBiomeDetLakeMask(uint b) { return BIOME_DET_LAKE_MASK[min(b, ").append(biomeCount - 1).append("u)]; }\n");
        sb.append("uint getBiomeDetDeltaMask(uint b) { return BIOME_DET_DELTA_MASK[min(b, ").append(biomeCount - 1).append("u)]; }\n\n");

        int chorusPlantBlk = chorusSpecs.isEmpty() ? 0 : chorusSpecs.get(0).plantBlockId();
        int chorusFlowerBlk = chorusSpecs.isEmpty() ? 0 : chorusSpecs.get(0).flowerBlockId();
        int chorusEndStoneBlk = chorusSpecs.isEmpty() ? 0 : chorusSpecs.get(0).endStoneBlockId();
        sb.append("const uint BLOCK_CHORUS_PLANT = ").append(chorusPlantBlk).append("u;\n");
        sb.append("const uint BLOCK_CHORUS_FLOWER = ").append(chorusFlowerBlk).append("u;\n");
        sb.append("const uint BLOCK_CHORUS_SOIL = ").append(chorusEndStoneBlk).append("u;\n");
        if (!chorusSpecs.isEmpty()) {
            int[] plantStates = chorusSpecs.get(0).plantStateIds();
            sb.append("const uint BLOCK_CHORUS_PLANT_STATES[64] = uint[](");
            for (int i = 0; i < 64; i++) {
                if (i > 0) sb.append(", ");
                sb.append(plantStates[i]).append("u");
            }
            sb.append(");\n");
        }
        int chorusLen = Math.max(1, chorusSpecs.size());
        sb.append("const ivec4 DET_CHORUS_SPEC[").append(chorusLen).append("] = ivec4[](");
        if (chorusSpecs.isEmpty()) {
            sb.append("ivec4(0)");
        } else {
            for (int i = 0; i < chorusSpecs.size(); i++) {
                if (i > 0) sb.append(", ");
                ChorusSpec cs = chorusSpecs.get(i);
                sb.append("ivec4(").append(cs.stepIdx()).append(", ").append(cs.featureIdx())
                        .append(", ").append(cs.countMin()).append(", ").append(cs.countMax()).append(")");
            }
        }
        sb.append(");\n\n");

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
                        bool myTreeRejected = false;
                        ivec4 myTreeEntry = ivec4(0);
                        if (uint(localIdx) < tCount) {
                            myTreeEntry = s_detTrees[localIdx];
                            int myStyle = myTreeEntry.z & 0xFF;
                            uint myPrio = hashU32(myTreeEntry.x, myTreeEntry.y, 0x517CC1B7u);
                            for (uint j = 0u; j < tCount; j++) {
                                if (j == uint(localIdx)) continue;
                                ivec4 other = s_detTrees[j];
                                int oStyle = other.z & 0xFF;
                                if (oStyle == 11) continue; // Low jungle bushes don't block tall trees
                                int distCheb = max(abs(myTreeEntry.x - other.x), abs(myTreeEntry.y - other.y));
                                bool oWide = (oStyle == 3 || oStyle == 6 || oStyle == 9);
                                bool myVeryWide = (myStyle == 3 || myStyle == 6 || myStyle == 9);
                                int minSpace = (myVeryWide || oWide) ? 4 : 3;
                                if (myStyle == 11) minSpace = 2;
                                if (distCheb <= minSpace) {
                                    uint oPrio = hashU32(other.x, other.y, 0x517CC1B7u);
                                    bool otherWins = (oPrio < myPrio)
                                            || (oPrio == myPrio && (other.x < myTreeEntry.x || (other.x == myTreeEntry.x && other.y < myTreeEntry.y)))
                                            || (other.x == myTreeEntry.x && other.y == myTreeEntry.y && j < uint(localIdx));
                                    if (otherWins) {
                                        myTreeRejected = true;
                                        break;
                                    }
                                }
                            }
                        }
                        // Barrier between all s_detTrees[] reads and writes prevents cross-warp data races
                        barrier();
                        if (myTreeRejected && uint(localIdx) < tCount) {
                            s_detTrees[localIdx].z = myTreeEntry.z & ~0xFF; // style = 0 (skipped in evalDetTree)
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
                    if (bestAbove <= 0 && bestKeel <= 0) return res;
                    res.hit = true;
                    res.aboveH = max(0, bestAbove);
                    res.keelD = min(waterDepth, max(2, bestKeel));
                    res.snowCap = (bestAbove > 0) ? min(bestSnow, max(0, bestAbove - 1)) : 0;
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
                            // Never overwrite a thick buried underground segment that extends below yMin
                            if (allSegBot[k] < yMin && (allSegTop[k] - allSegBot[k]) > 1) break;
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
                    TreeColumn res = TreeColumn(false, 0, 0, 0, 0u, 0u, false, false, 0, 0u);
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
                    TreeColumn res = TreeColumn(false, 0, 0, 0, 0u, 0u, false, false, 0, 0u);
                    uint tMask = getBiomeDetTreeMask(spanBiome);
                    if (tMask == 0u || cursorRel - sTop < 4) return res;
                    uint count = min(s_detTreeCnt, DET_TREE_CAP);

                    int bestTrunkTop = 0;
                    uint bestTrunkBlk = 0u;
                    bool hasRealTrunk = false;
                    int bestLeafBot = WORLD_HEIGHT;
                    int bestLeafTop = 0;
                    uint bestLeafBlk = 0u;
                    int bestVineBot = WORLD_HEIGHT;
                    uint bestVineBlk = 0u;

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
                        int maxReach = (style == 9 || style == 3 || style == 5 || style == 14) ? 4
                                : ((style == 4 || style == 6 || style == 7 || style == 8 || style == 10 || style == 13) ? 3 : 2);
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
                        bool allowWaterSoil = (maxWater > 0) && (trunkSoil == 1u || trunkSoil == 2u);
                        if (trunkSoil != 1u && !allowWaterSoil && !(isHugeMushroom && trunkSoil == 3u)) continue;
                        if (((getBiomeDetTreeMask(trunkBiome) >> uint(specIdx)) & 1u) == 0u) continue;
                        int maxSlope = (blockStep == 1) ? 3 : 4;
                        if (trunkSlope >= maxSlope) continue;
                        if (!insideWg && (colMaxSlope >= maxSlope || abs(trunkGroundY - sTop) > 2)) continue;

                        int cheb = max(adx, adz);
                        int manh = adx + adz;
                        int dist2 = dx * dx + dz * dz;
                        int colTrunkTop = 0;
                        int colLeafBot = WORLD_HEIGHT;
                        int colLeafTop = 0;
                        int colVineBot = WORLD_HEIGHT;
                        uint colVineBlk = 0u;

                        if (style == 11) {
                            // Jungle bush
                            if (dx == 0 && dz == 0) colTrunkTop = trunkGroundY + 1;
                            if (cheb <= 2 && manh <= 3) {
                                colLeafBot = trunkGroundY;
                                colLeafTop = trunkGroundY + (cheb <= 1 ? 2 : 1);
                            }
                        } else if (style == 2) {
                            // 1x1 Spruce / Pine (keep trunk wood intact at center column!)
                            int h = max(6, treeH);
                            if (dx == 0 && dz == 0) {
                                colTrunkTop = trunkGroundY + h;
                                colLeafBot = trunkGroundY + h;
                                colLeafTop = trunkGroundY + h + 2;
                            } else if (cheb <= 2 && manh <= 3) {
                                int cBot = trunkGroundY + max(2, h / 3);
                                int cTop = (cheb == 1) ? (trunkGroundY + h + (manh == 1 ? 1 : 0))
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
                            if (inTrunk2x2) {
                                colTrunkTop = trunkGroundY + h;
                                colLeafBot = trunkGroundY + h;
                                colLeafTop = trunkGroundY + h + 2;
                            } else if (gCheb <= 3 && gManh <= 4) {
                                int cBot = trunkGroundY + max(4, h - 10);
                                int cTop = (gCheb == 1) ? (trunkGroundY + h)
                                         : (gCheb == 2) ? (trunkGroundY + h - 3)
                                         : (trunkGroundY + h - 6);
                                if (cTop > cBot) { colLeafBot = cBot; colLeafTop = cTop; }
                            }
                        } else if (style == 9) {
                            // Giant 2x2 Jungle (symmetric at Detail 1! + hanging LeaveVineDecorator / TrunkVineDecorator!)
                            int h = max(14, treeH);
                            bool inTrunk2x2 = (blockStep == 2) ? (dx == 0 && dz == 0) : (dx >= 0 && dx <= 1 && dz >= 0 && dz <= 1);
                            int gdx = (blockStep == 2) ? adx : ((dx <= 0) ? -dx : (dx - 1));
                            int gdz = (blockStep == 2) ? adz : ((dz <= 0) ? -dz : (dz - 1));
                            int gCheb = max(gdx, gdz);
                            int gManh = gdx + gdz;
                            int gDist2 = gdx * gdx + gdz * gdz;
                            if (inTrunk2x2) {
                                colTrunkTop = trunkGroundY + h;
                                colLeafBot = trunkGroundY + h;
                                colLeafTop = trunkGroundY + h + 2;
                            } else if (gDist2 <= 10) {
                                colLeafBot = trunkGroundY + h - 3;
                                colLeafTop = trunkGroundY + h + (gCheb <= 1 ? 2 : 1);
                                if (blockStep == 1 && BLOCK_VINE_N != 0u) {
                                    uint vh = hashU32(wx, wz, uint(tx) * 2654435761u ^ uint(tz) * 2246822519u);
                                    if (gManh == 1 && (vh & 3u) == 0u) {
                                        // Hanging trunk-side vine along the 2x2 jungle trunk
                                        colVineBot = max(sTop + 1, trunkGroundY + 2 + int((vh >> 4u) % 5u));
                                        colVineBlk = (dx < 0) ? BLOCK_VINE_E : (dx > 1 ? BLOCK_VINE_W : (dz < 0 ? BLOCK_VINE_S : BLOCK_VINE_N));
                                    } else if (gCheb >= 2 && (vh & 3u) == 0u) {
                                        // Hanging canopy rim vine curtain (4..8 blocks)
                                        int vLen = 4 + int((vh >> 4u) % 5u);
                                        colVineBot = max(sTop + 1, colLeafBot - vLen);
                                        colVineBlk = (gdx >= gdz) ? (dx > 0 ? BLOCK_VINE_W : BLOCK_VINE_E) : (dz > 0 ? BLOCK_VINE_N : BLOCK_VINE_S);
                                    }
                                }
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
                                    colLeafBot = trunkGroundY + h - 1;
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
                                colLeafBot = (dx == 0 && dz == 0) ? (trunkGroundY + h) : (trunkGroundY + h - 1);
                                colLeafTop = trunkGroundY + h + (cheb <= 1 ? 1 : 0);
                            }
                        } else if (style == 6) {
                            // Vanilla CherryFoliagePlacer: wide billowing 7x7 pink crown with soft hanging petal rim
                            int h = max(7, treeH);
                            if (dx == 0 && dz == 0) colTrunkTop = trunkGroundY + h - 1;
                            if (blockStep == 2) {
                                if (cheb <= 2 && manh <= 3) {
                                    colLeafBot = (dx == 0 && dz == 0) ? (trunkGroundY + h - 1) : (trunkGroundY + h - 2);
                                    colLeafTop = trunkGroundY + h + (cheb == 0 ? 2 : 1);
                                }
                            } else {
                                uint petalH = hashU32(wx, wz, uint(tx * 73856093 ^ tz * 19349663));
                                int hang = ((petalH & 3u) == 0u) ? 1 : 0;
                                if (dx == 0 && dz == 0) {
                                    colLeafBot = trunkGroundY + h - 1;
                                    colLeafTop = trunkGroundY + h + 2;
                                } else if (cheb <= 1) {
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
                                colLeafBot = (dx == 0 && dz == 0) ? (trunkGroundY + h) : (trunkGroundY + h - 2);
                                colLeafTop = trunkGroundY + h + (cheb <= 2 ? 2 : 1);
                            }
                        } else if (style == 10) {
                            // Fancy Oak (large round crown, keep trunk wood intact at center!)
                            int h = max(7, treeH);
                            if (dx == 0 && dz == 0) {
                                colTrunkTop = trunkGroundY + h - 1;
                                colLeafBot = trunkGroundY + h - 1;
                                colLeafTop = trunkGroundY + h + 2;
                            } else if (dist2 <= 10) {
                                colLeafBot = trunkGroundY + max(3, h - 4);
                                colLeafTop = trunkGroundY + h + (cheb <= 1 ? 2 : (cheb <= 2 ? 1 : 0));
                            }
                        } else if (style == 14) {
                            // Swamp Oak (vanilla radius-3 7x7 canopy + LeaveVineDecorator hanging vines!)
                            int h = max(5, treeH);
                            if (dx == 0 && dz == 0) {
                                colTrunkTop = trunkGroundY + h;
                                colLeafBot = trunkGroundY + h - 1;
                                colLeafTop = trunkGroundY + h + 1;
                            } else if (cheb <= 3 && !(adx == 3 && adz == 3)) {
                                colLeafBot = trunkGroundY + h - 2;
                                colLeafTop = (cheb <= 1) ? (trunkGroundY + h + 1)
                                         : (cheb == 2 ? (trunkGroundY + h + (manh <= 3 ? 1 : 0)) : (trunkGroundY + h));
                                if (blockStep == 1 && BLOCK_VINE_N != 0u && cheb >= 2) {
                                    uint vh = hashU32(wx, wz, uint(tx * 1664525 ^ tz * 1013904223));
                                    if ((vh & 3u) == 0u) {
                                        int vLen = 3 + int((vh >> 4u) % 3u);
                                        int floorLim = max(sTop + 1, (ENABLE_FLUID && !FLUID_IS_LAVA) ? SEA_LEVEL_REL : 0);
                                        colVineBot = max(floorLim, colLeafBot - vLen);
                                        colVineBlk = (adx >= adz) ? (dx > 0 ? BLOCK_VINE_W : BLOCK_VINE_E) : (dz > 0 ? BLOCK_VINE_N : BLOCK_VINE_S);
                                    }
                                }
                            }
                        } else if (style == 8) {
                            // 1x1 Jungle Tree (tall straight trunk + 5x5 canopy + hanging vines!)
                            int h = max(4, treeH);
                            if (dx == 0 && dz == 0) {
                                colTrunkTop = trunkGroundY + h;
                                colLeafBot = trunkGroundY + h - 1;
                                colLeafTop = trunkGroundY + h + 1;
                            } else if (cheb <= 2) {
                                bool corner = (adx == 2 && adz == 2);
                                int cBot = trunkGroundY + h - 2;
                                int cTop = (cheb <= 1) ? (trunkGroundY + h + 1) : (trunkGroundY + h - (corner ? 1 : 0));
                                if (cTop > cBot) { colLeafBot = cBot; colLeafTop = cTop; }
                                if (blockStep == 1 && BLOCK_VINE_N != 0u && cheb == 2 && !corner) {
                                    uint vh = hashU32(wx, wz, uint(tx) * 2246822519u ^ uint(tz) * 3266489917u);
                                    if ((vh & 3u) == 0u) {
                                        int vLen = 3 + int((vh >> 4u) % 4u);
                                        colVineBot = max(sTop + 1, cBot - vLen);
                                        colVineBlk = (adx >= adz) ? (dx > 0 ? BLOCK_VINE_W : BLOCK_VINE_E) : (dz > 0 ? BLOCK_VINE_N : BLOCK_VINE_S);
                                    }
                                }
                            }
                        } else {
                            // Standard Oak / Birch / Poplar
                            int h = max(4, treeH);
                            if (dx == 0 && dz == 0) {
                                colTrunkTop = trunkGroundY + h;
                                colLeafBot = trunkGroundY + h - 1;
                                colLeafTop = trunkGroundY + h + 1;
                            } else if (cheb <= 2) {
                                bool corner = (adx == 2 && adz == 2);
                                int cBot = trunkGroundY + h - 2;
                                int cTop = (cheb <= 1) ? (trunkGroundY + h + 1) : (trunkGroundY + h - (corner ? 1 : 0));
                                if (cTop > cBot) { colLeafBot = cBot; colLeafTop = cTop; }
                            }
                        }

                        if (colTrunkTop > sTop && colTrunkTop > bestTrunkTop) {
                            bestTrunkTop = min(cursorRel, colTrunkTop);
                            bestTrunkBlk = trunkBlk;
                            if (style != 11) {
                                hasRealTrunk = true;
                            }
                        }
                        if (colLeafTop > sTop && colLeafTop > colLeafBot) {
                            int clampedTop = min(cursorRel, colLeafTop);
                            int clampedBot = max(sTop, colLeafBot);
                            if (clampedTop > clampedBot) {
                                if (bestLeafTop <= bestLeafBot) {
                                    bestLeafTop = clampedTop;
                                    bestLeafBot = clampedBot;
                                    bestLeafBlk = leafBlk;
                                    if (colVineBlk != 0u && colVineBot < clampedBot) {
                                        bestVineBot = colVineBot;
                                        bestVineBlk = colVineBlk;
                                    }
                                } else if (clampedBot <= bestLeafTop && clampedTop >= bestLeafBot) {
                                    // Overlapping/touching canopies: merge cleanly without bridging air!
                                    bestLeafBot = min(bestLeafBot, clampedBot);
                                    if (clampedTop >= bestLeafTop) {
                                        bestLeafTop = clampedTop;
                                        bestLeafBlk = leafBlk;
                                    }
                                    if (colVineBlk != 0u && colVineBot < bestLeafBot) {
                                        bestVineBot = min(bestVineBot, colVineBot);
                                        bestVineBlk = colVineBlk;
                                    }
                                } else if (clampedTop > bestLeafTop) {
                                    // Vertically separated higher canopy (e.g. mega jungle tree above ground bush):
                                    // keep higher canopy and NEVER bridge the empty air gap into a leaf pillar!
                                    bestLeafTop = clampedTop;
                                    bestLeafBot = clampedBot;
                                    bestLeafBlk = leafBlk;
                                    bestVineBot = (colVineBlk != 0u && colVineBot < clampedBot) ? colVineBot : WORLD_HEIGHT;
                                    bestVineBlk = (colVineBlk != 0u && colVineBot < clampedBot) ? colVineBlk : 0u;
                                }
                            }
                        }
                    }

                    // Protect real wood trunks from ever being overwritten down to the ground by overlapping leaves!
                    if (hasRealTrunk && bestTrunkTop > sTop && bestLeafTop > bestLeafBot) {
                        int minLeafForTrunk = (bestTrunkTop - sTop <= 2) ? bestTrunkTop : max(sTop + 2, bestTrunkTop - 1);
                        if (bestLeafBot < minLeafForTrunk) {
                            bestLeafBot = minLeafForTrunk;
                        }
                        if (bestLeafTop <= bestLeafBot) {
                            bestLeafBot = WORLD_HEIGHT;
                            bestLeafTop = 0;
                        }
                        bestVineBlk = 0u;
                        bestVineBot = WORLD_HEIGHT;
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
                        res.vineBotRel = (bestVineBlk != 0u && bestVineBot < bestLeafBot) ? max(sTop, bestVineBot) : 0;
                        res.vineBlk = (bestVineBlk != 0u && bestVineBot < bestLeafBot) ? bestVineBlk : 0u;
                    }
                    return res;
                }
                """);

        if (!chorusSpecs.isEmpty()) {
            sb.append("""

                    // --- Deterministic Vanilla Chorus Fruit (ChorusPlantFeature + ChorusFlowerBlock.growTreeRecursive) ---
                    const int CHORUS_DX[4] = int[](0, 1, 0, -1); // NORTH, EAST, SOUTH, WEST
                    const int CHORUS_DZ[4] = int[](-1, 0, 1, 0);

                    shared uint s_wgChorusMask;
                    shared uint s_chorusGrid[61];        // Exact 9x9x24 (1944-bit) single-plant occupancy grid (max depth=4 => |lx|,|lz|<=4)
                    shared uint s_chorusPlantMask[100];  // 10x10 padded (-1..8) 32-bit vertical bitmask for CHORUS_PLANT
                    shared uint s_chorusFlowerMask[100]; // 10x10 padded (-1..8) 32-bit vertical bitmask for CHORUS_FLOWER
                    shared int s_chorusColBaseY[100];    // 10x10 padded (-1..8) base relative Y for bit 0
                    shared uvec4 s_chorusRng;            // Workgroup-uniform RNG state broadcast after plant growth
                    shared uint s_chorusChunkBiome[9];   // Cached End chunk biomes for all candidate chunks in parallel
                    shared uint s_chorusProbeFound;      // Fast-path solid flag for out-of-reach halo surface probes

                    bool chorusHasAt(int gx, int gz, int relY) {
                        int cIdx = (gz + 1) * 10 + (gx + 1);
                        int bY = s_chorusColBaseY[cIdx];
                        if (bY < 0) {
                            return false;
                        }
                        int bit = relY - bY;
                        if (bit < 0 || bit >= 32) {
                            return false;
                        }
                        uint m = 1u << uint(bit);
                        return ((s_chorusPlantMask[cIdx] | s_chorusFlowerMask[cIdx]) & m) != 0u;
                    }

                    struct ChorusFrame {
                        int lx;
                        int ly;
                        int lz;
                        int height;
                        int depth;
                        int j;
                        int branchCnt;
                        bool branched;
                    };

                    int chorusBitIdx(int lx, int ly, int lz) {
                        return (ly * 9 + (lz + 4)) * 9 + (lx + 4);
                    }

                    bool chorusGridIsEmpty(int lx, int ly, int lz) {
                        if (lx < -4 || lx > 4 || lz < -4 || lz > 4 || ly < 0 || ly >= 24) {
                            return true;
                        }
                        int b = chorusBitIdx(lx, ly, lz);
                        return ((s_chorusGrid[b >> 5] >> uint(b & 31)) & 1u) == 0u;
                    }

                    void chorusGridSet(int lx, int ly, int lz) {
                        if (lx < -4 || lx > 4 || lz < -4 || lz > 4 || ly < 0 || ly >= 24) {
                            return;
                        }
                        int b = chorusBitIdx(lx, ly, lz);
                        s_chorusGrid[b >> 5] |= (1u << uint(b & 31));
                    }

                    bool chorusAllNeighborsEmpty(int lx, int ly, int lz, int excludeDir) {
                        for (int d = 0; d < 4; d++) {
                            if (d == excludeDir) continue;
                            if (!chorusGridIsEmpty(lx + CHORUS_DX[d], ly, lz + CHORUS_DZ[d])) {
                                return false;
                            }
                        }
                        return true;
                    }

                    void chorusStampCell(int gx, int gz, int vRelY, bool isFlower) {
                        if (vRelY < 0 || vRelY >= WORLD_HEIGHT) {
                            return;
                        }
                        if (gx < -1 || gx > 8 || gz < -1 || gz > 8) {
                            return;
                        }
                        int cIdx = (gz + 1) * 10 + (gx + 1);
                        int baseY = s_chorusColBaseY[cIdx];
                        if (baseY < 0) {
                            baseY = max(0, vRelY - 6);
                            s_chorusColBaseY[cIdx] = baseY;
                        } else if (vRelY < baseY) {
                            // Dynamically shift window downward if a lower branch/plant stamps after a higher one
                            int shift = baseY - vRelY;
                            if (shift >= 32) {
                                return;
                            }
                            s_chorusPlantMask[cIdx] <<= uint(shift);
                            s_chorusFlowerMask[cIdx] <<= uint(shift);
                            baseY = vRelY;
                            s_chorusColBaseY[cIdx] = baseY;
                        }
                        int bit = vRelY - baseY;
                        if (bit < 0 || bit >= 32) {
                            return;
                        }
                        uint m = 1u << uint(bit);
                        if (isFlower) {
                            s_chorusPlantMask[cIdx] &= ~m;
                            s_chorusFlowerMask[cIdx] |= m;
                        } else {
                            if ((s_chorusFlowerMask[cIdx] & m) == 0u) {
                                s_chorusPlantMask[cIdx] |= m;
                            }
                        }
                    }

                    void chorusStampVoxel(
                        int vx, int vRelY, int vz, bool isFlower,
                        int wgOriginX, int wgOriginZ
                    ) {
                        chorusStampCell(vx - wgOriginX, vz - wgOriginZ, vRelY, isFlower);
                    }

                    int evalChorusSurfaceY(
                        int rx, int rz,
                        int tileOriginX, int tileOriginZ,
                        int wgOriginX, int wgOriginZ, int blockStep,
                        out uint outBiome
                    ) {
                        if (blockStep == 1 && rx >= wgOriginX && rx < wgOriginX + 8 && rz >= wgOriginZ && rz < wgOriginZ + 8) {
                            int gx = rx - wgOriginX;
                            int gz = rz - wgOriginZ;
                            outBiome = s_topMeta[gx][gz] & 0xFFFFu;
                            return s_topY[gx][gz];
                        }
                        int c0x = floorDiv(rx, CELL_X) * CELL_X;
                        int c0z = floorDiv(rz, CELL_Z) * CELL_Z;
                        int c1x = c0x + CELL_X;
                        int c1z = c0z + CELL_Z;
                        float flx0 = float(c0x - tileOriginX);
                        float flz0 = float(c0z - tileOriginZ);
                        float flx1 = float(c1x - tileOriginX);
                        float flz1 = float(c1z - tileOriginZ);
                        Column2D c00 = evalColumn2D(flx0, flz0, c0x, c0z);
                        outBiome = classifyBiome(rx, MIN_Y + 60, rz, c00.temperature, c00.vegetation, c00.continents, c00.erosion, 0.0, c00.ridges);
                        if (getBiomeDetChorusMask(outBiome) == 0u) {
                            return 0;
                        }
                        Column2D c10 = evalColumn2D(flx1, flz0, c1x, c0z);
                        Column2D c01 = evalColumn2D(flx0, flz1, c0x, c1z);
                        Column2D c11 = evalColumn2D(flx1, flz1, c1x, c1z);
                        float fx = float(rx - c0x) * (1.0 / float(CELL_X));
                        float fz = float(rz - c0z) * (1.0 / float(CELL_Z));
                        int cyHi = min(CELL_SLICES_Y - 1, 22);
                        int cyLo = 4;
                        int wyHi = MIN_Y + cyHi * CELL_Y;
                        float fwyHi = float(wyHi);
                        float coreHi = mix(
                                mix(evalCellCore3D(flx0, fwyHi, flz0, c0x, wyHi, c0z, c00),
                                    evalCellCore3D(flx1, fwyHi, flz0, c1x, wyHi, c0z, c10), fx),
                                mix(evalCellCore3D(flx0, fwyHi, flz1, c0x, wyHi, c1z, c01),
                                    evalCellCore3D(flx1, fwyHi, flz1, c1x, wyHi, c1z, c11), fx), fz);
                        for (int cy = cyHi - 1; cy >= cyLo; cy--) {
                            int yBot = cy * CELL_Y;
                            int wyBot = MIN_Y + yBot;
                            float fwyBot = float(wyBot);
                            float coreLo = mix(
                                    mix(evalCellCore3D(flx0, fwyBot, flz0, c0x, wyBot, c0z, c00),
                                        evalCellCore3D(flx1, fwyBot, flz0, c1x, wyBot, c0z, c10), fx),
                                    mix(evalCellCore3D(flx0, fwyBot, flz1, c0x, wyBot, c1z, c01),
                                        evalCellCore3D(flx1, fwyBot, flz1, c1x, wyBot, c1z, c11), fx), fz);
                            if (coreLo > 0.0 || coreHi > 0.0) {
                                for (int subY = CELL_Y - 1; subY >= 0; subY--) {
                                    float fy = float(subY) * (1.0 / float(CELL_Y));
                                    if (mix(coreLo, coreHi, fy) > 0.0) {
                                        return yBot + subY + 1;
                                    }
                                }
                            }
                            coreHi = coreLo;
                        }
                        return 0;
                    }

                    void chorusStampCoarseFlowerTip(
                        int rootX, int rootRelY, int rootZ,
                        int fx, int fy, int fz,
                        int wgOriginX, int wgOriginZ,
                        int rootGx, int rootGz,
                        inout int rootStemTop
                    ) {
                        int gx = floorDiv(rootX + fx - wgOriginX, 2);
                        int gz = floorDiv(rootZ + fz - wgOriginZ, 2);
                        if (gx < 0 || gx >= 8 || gz < 0 || gz >= 8) {
                            return;
                        }
                        if (gx == rootGx && gz == rootGz) {
                            rootStemTop = max(rootStemTop, fy);
                            chorusStampCell(gx, gz, rootRelY + fy, true);
                        } else if (abs(gx - rootGx) <= 2 && abs(gz - rootGz) <= 2) {
                            // Slim upper fork tip (2-block stem + flower cap) so Detail 1 keeps the iconic
                            // branching chorus silhouette without fusing into solid 2x2 ground-to-sky blocks.
                            int armBot = max(2, fy - 2);
                            for (int ay = armBot; ay < fy; ay++) {
                                chorusStampCell(gx, gz, rootRelY + ay, false);
                            }
                            chorusStampCell(gx, gz, rootRelY + fy, true);
                        }
                    }

                    void growChorusPlantExact(
                        int rootX, int rootRelY, int rootZ,
                        inout XoroRng r,
                        int wgOriginX, int wgOriginZ,
                        int blockStep,
                        bool stampOutput
                    ) {
                        for (int i = 0; i < 61; i++) {
                            s_chorusGrid[i] = 0u;
                        }
                        chorusGridSet(0, 0, 0);
                        bool exactD0 = (blockStep == 1);
                        bool stampD0 = exactD0 && stampOutput;
                        int rootGx = exactD0 ? (rootX - wgOriginX) : floorDiv(rootX - wgOriginX, blockStep);
                        int rootGz = exactD0 ? (rootZ - wgOriginZ) : floorDiv(rootZ - wgOriginZ, blockStep);
                        int maxPlantH = 0;
                        int rootStemTop = 0;
                        if (stampD0) {
                            chorusStampVoxel(rootX, rootRelY, rootZ, false, wgOriginX, wgOriginZ);
                        }

                        ChorusFrame stack[5];
                        int sp = 0;

                        // Enter root frame (depth = 0)
                        int curX = 0;
                        int curY = 0;
                        int curZ = 0;
                        int curDepth = 0;
                        bool entering = true;

                        for (int guard = 0; guard < 512; guard++) {
                            if (entering) {
                                entering = false;
                                int h = wgrNextIntBound(r, 4) + 1 + ((curDepth == 0) ? 1 : 0);
                                bool blocked = false;
                                for (int i = 0; i < h; i++) {
                                    int py = curY + i + 1;
                                    if (py >= 24 || !chorusAllNeighborsEmpty(curX, py, curZ, -1)) {
                                        blocked = true;
                                        break;
                                    }
                                    chorusGridSet(curX, py, curZ);
                                    maxPlantH = max(maxPlantH, py);
                                    if (curX == 0 && curZ == 0) {
                                        rootStemTop = max(rootStemTop, py);
                                    }
                                    if (stampD0) {
                                        chorusStampVoxel(rootX + curX, rootRelY + py, rootZ + curZ, false, wgOriginX, wgOriginZ);
                                    }
                                }
                                if (!blocked) {
                                    if (curDepth < 4) {
                                        int bCnt = wgrNextIntBound(r, 4) + ((curDepth == 0) ? 1 : 0);
                                        if (sp < 5) {
                                            stack[sp] = ChorusFrame(curX, curY, curZ, h, curDepth, 0, bCnt, false);
                                            sp++;
                                        }
                                    } else {
                                        int fy = curY + h;
                                        maxPlantH = max(maxPlantH, fy);
                                        if (stampD0) {
                                            chorusStampVoxel(rootX + curX, rootRelY + fy, rootZ + curZ, true, wgOriginX, wgOriginZ);
                                        } else if (blockStep == 2 && stampOutput) {
                                            chorusStampCoarseFlowerTip(rootX, rootRelY, rootZ, curX, fy, curZ,
                                                    wgOriginX, wgOriginZ, rootGx, rootGz, rootStemTop);
                                        }
                                    }
                                }
                            } else {
                                if (sp <= 0) {
                                    break;
                                }
                                int topIdx = sp - 1;
                                if (stack[topIdx].j < stack[topIdx].branchCnt) {
                                    int dir = wgrNextIntBound(r, 4);
                                    stack[topIdx].j++;
                                    int nx = stack[topIdx].lx + CHORUS_DX[dir];
                                    int ny = stack[topIdx].ly + stack[topIdx].height;
                                    int nz = stack[topIdx].lz + CHORUS_DZ[dir];
                                    int oppDir = (dir + 2) & 3;
                                    if (abs(nx) <= 4 && abs(nz) <= 4 && ny >= 1 && ny < 24
                                            && chorusGridIsEmpty(nx, ny, nz)
                                            && chorusGridIsEmpty(nx, ny - 1, nz)
                                            && chorusAllNeighborsEmpty(nx, ny, nz, oppDir)) {
                                        stack[topIdx].branched = true;
                                        chorusGridSet(nx, ny, nz);
                                        maxPlantH = max(maxPlantH, ny);
                                        if (stampD0) {
                                            chorusStampVoxel(rootX + nx, rootRelY + ny, rootZ + nz, false, wgOriginX, wgOriginZ);
                                        }
                                        curX = nx;
                                        curY = ny;
                                        curZ = nz;
                                        curDepth = stack[topIdx].depth + 1;
                                        entering = true;
                                    }
                                } else {
                                    if (!stack[topIdx].branched) {
                                        int fx = stack[topIdx].lx;
                                        int fy = stack[topIdx].ly + stack[topIdx].height;
                                        int fz = stack[topIdx].lz;
                                        maxPlantH = max(maxPlantH, fy);
                                        if (stampD0) {
                                            chorusStampVoxel(rootX + fx, rootRelY + fy, rootZ + fz, true, wgOriginX, wgOriginZ);
                                        } else if (blockStep == 2 && stampOutput) {
                                            chorusStampCoarseFlowerTip(rootX, rootRelY, rootZ, fx, fy, fz,
                                                    wgOriginX, wgOriginZ, rootGx, rootGz, rootStemTop);
                                        }
                                    }
                                    sp--;
                                }
                            }
                        }

                        // Coarse LOD root stalk emission (Detail 1 = slim stalk + forked flower tips,
                        // Detail 2 = single slender vertical stalk + flower cap for tall plants).
                        if (!exactD0 && stampOutput && maxPlantH >= 3 && rootGx >= 0 && rootGx < 8 && rootGz >= 0 && rootGz < 8) {
                            if (blockStep == 2) {
                                int stalkTop = max(rootStemTop, min(maxPlantH - 1, 6));
                                for (int sy = 0; sy <= stalkTop; sy++) {
                                    chorusStampCell(rootGx, rootGz, rootRelY + sy, false);
                                }
                                if (stalkTop >= maxPlantH - 1) {
                                    chorusStampCell(rootGx, rootGz, rootRelY + maxPlantH, true);
                                }
                            } else if (blockStep == 4 && maxPlantH >= 8) {
                                int flowerBot = max(2, maxPlantH - 1);
                                for (int sy = 0; sy < flowerBot; sy++) {
                                    chorusStampCell(rootGx, rootGz, rootRelY + sy, false);
                                }
                                chorusStampCell(rootGx, rootGz, rootRelY + flowerBot, true);
                                chorusStampCell(rootGx, rootGz, rootRelY + maxPlantH, true);
                            }
                        }
                    }

                    void populateDeterministicChorus(
                        int wgOriginX, int wgOriginZ, int tileOriginX, int tileOriginZ,
                        int blockStep, int localIdx, bool allowTrees,
                        int tilePieceStart, int tilePieceCount, bool allowEndCities
                    ) {
                        if (!allowTrees || blockStep > 4 || s_wgChorusMask == 0u) {
                            return;
                        }
                        // Exact max horizontal chorus reach is 4 blocks (max branching depth = 4, 1 block/branch)
                        // + 1-voxel halo for 6-way connection states = 5 blocks. This reduces every 8x8 Detail-0
                        // workgroup from 3x3 (9 chunks) to 2x2 (4 chunks) with 100% bit-exact voxel parity!
                        int chorusPad = (blockStep == 1) ? 5 : 0;
                        int wgMaxX = wgOriginX + 7 * blockStep;
                        int wgMaxZ = wgOriginZ + 7 * blockStep;
                        int minCx = floorDiv(wgOriginX - chorusPad, 16);
                        int maxCx = floorDiv(wgMaxX + chorusPad, 16);
                        int minCz = floorDiv(wgOriginZ - chorusPad, 16);
                        int maxCz = floorDiv(wgMaxZ + chorusPad, 16);
                        int spanCx = maxCx - minCx + 1;
                        int spanCz = maxCz - minCz + 1;
                        int totalChunks = spanCx * spanCz;

                        // Pre-classify all candidate End chunks (<= 4 at D0/D2, 1 at D1) in parallel in 1 barrier!
                        if (IS_END_BIOME_MODE) {
                            if (localIdx < totalChunks && localIdx < 9) {
                                int ccx = minCx + (localIdx % spanCx);
                                int ccz = minCz + (localIdx / spanCx);
                                s_chorusChunkBiome[localIdx] = classifyBiome(
                                        ccx * 16 + 8, MIN_Y + 60, ccz * 16 + 8,
                                        0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
                            }
                            barrier();
                        }

                        bool hasEndCityCheck = HAS_END_CITIES && allowEndCities && (tilePieceCount > 0);
                        int chunkIdx = 0;
                        for (int cz = minCz; cz <= maxCz; cz++) {
                            for (int cx = minCx; cx <= maxCx; cx++) {
                                uint curChunkBiome = IS_END_BIOME_MODE ? s_chorusChunkBiome[chunkIdx] : 0u;
                                chunkIdx++;
                                if (IS_END_BIOME_MODE && getBiomeDetChorusMask(curChunkBiome) == 0u) {
                                    continue;
                                }
                                U64 decSeed = fastDecorationSeed(cx * 16, cz * 16);
                                for (int si = 0; si < DET_CHORUS_SPEC_COUNT; si++) {
                                    if (((s_wgChorusMask >> uint(si)) & 1u) == 0u) continue;
                                    if (IS_END_BIOME_MODE && ((getBiomeDetChorusMask(curChunkBiome) >> uint(si)) & 1u) == 0u) {
                                        continue;
                                    }
                                    ivec4 sp = DET_CHORUS_SPEC[si];
                                    XoroRng r = wgrSetFeatureSeed(decSeed, sp.y, sp.x);
                                    int cnt = wgrNextIntBetweenInclusive(r, sp.z, sp.w);
                                    for (int k = 0; k < cnt; k++) {
                                        int rx = cx * 16 + wgrNextIntBound(r, 16);
                                        int rz = cz * 16 + wgrNextIntBound(r, 16);
                                        bool inReach = (blockStep > 1)
                                                ? (rx >= wgOriginX && rx <= wgMaxX + blockStep - 1
                                                    && rz >= wgOriginZ && rz <= wgMaxZ + blockStep - 1)
                                                : (rx >= wgOriginX - 5 && rx <= wgOriginX + 12
                                                    && rz >= wgOriginZ - 5 && rz <= wgOriginZ + 12);
                                        // Last root in chunk needs no RNG continuation: skip if out of max plant reach
                                        if (blockStep == 1 && k == cnt - 1 && !inReach) {
                                            break;
                                        }
                                        uint rootBiome = 0u;
                                        int ry = 0;
                                        if (blockStep > 1) {
                                            int gx = floorDiv(rx - wgOriginX, blockStep);
                                            int gz = floorDiv(rz - wgOriginZ, blockStep);
                                            if (gx >= 0 && gx < 8 && gz >= 0 && gz < 8) {
                                                rootBiome = s_topMeta[gx][gz] & 0xFFFFu;
                                                ry = s_topY[gx][gz];
                                            }
                                        } else if (rx >= wgOriginX && rx < wgOriginX + 8 && rz >= wgOriginZ && rz < wgOriginZ + 8) {
                                            int gx = rx - wgOriginX;
                                            int gz = rz - wgOriginZ;
                                            rootBiome = s_topMeta[gx][gz] & 0xFFFFu;
                                            ry = s_topY[gx][gz];
                                        } else if (USE_CELL_GRID) {
                                            // Parallel 64-lane halo surface probe reusing dead s_cornerCol2D[0..3] & s_cellCore[0..75]
                                            barrier();
                                            int c0x = floorDiv(rx, CELL_X) * CELL_X;
                                            int c0z = floorDiv(rz, CELL_Z) * CELL_Z;
                                            int c1x = c0x + CELL_X;
                                            int c1z = c0z + CELL_Z;
                                            if (localIdx < 4) {
                                                int sx = ((localIdx & 1) != 0) ? c1x : c0x;
                                                int sz = ((localIdx & 2) != 0) ? c1z : c0z;
                                                s_cornerCol2D[localIdx] = evalColumn2D(
                                                        float(sx - tileOriginX), float(sz - tileOriginZ), sx, sz);
                                            }
                                            barrier();
                                            if (IS_END_BIOME_MODE) {
                                                rootBiome = curChunkBiome;
                                            } else {
                                                Column2D c00 = s_cornerCol2D[0];
                                                rootBiome = classifyBiome(rx, MIN_Y + 60, rz,
                                                        c00.temperature, c00.vegetation, c00.continents, c00.erosion, 0.0, c00.ridges);
                                            }
                                            if (((getBiomeDetChorusMask(rootBiome) >> uint(si)) & 1u) != 0u) {
                                                float fx = float(rx - c0x) * (1.0 / float(CELL_X));
                                                float fz = float(rz - c0z) * (1.0 / float(CELL_Z));
                                                if (!inReach && !hasEndCityCheck) {
                                                    // Out-of-reach plant only needs boolean (ry > 0) for RNG continuation!
                                                    // Probe the 16 middle slices (cy=6..21 -> 64 points = 1 single wave!) in 1 pass.
                                                    int cyBase = 6;
                                                    int corner = localIdx & 3;
                                                    int cy = cyBase + (localIdx >> 2);
                                                    int sx = ((corner & 1) != 0) ? c1x : c0x;
                                                    int sz = ((corner & 2) != 0) ? c1z : c0z;
                                                    int swy = MIN_Y + cy * CELL_Y;
                                                    s_cellCore[localIdx] = (cy < CELL_SLICES_Y)
                                                            ? evalCellCore3D(float(sx - tileOriginX), float(swy), float(sz - tileOriginZ),
                                                                    sx, swy, sz, s_cornerCol2D[corner])
                                                            : -1.0;
                                                    if (localIdx == 0) {
                                                        s_chorusProbeFound = 0u;
                                                    }
                                                    barrier();
                                                    if (localIdx < 16) {
                                                        int base = localIdx * 4;
                                                        float v = mix(
                                                                mix(s_cellCore[base], s_cellCore[base + 1], fx),
                                                                mix(s_cellCore[base + 2], s_cellCore[base + 3], fx), fz);
                                                        if (v > 0.0) {
                                                            atomicOr(s_chorusProbeFound, 1u);
                                                        }
                                                    }
                                                    barrier();
                                                    if (s_chorusProbeFound != 0u) {
                                                        ry = 60; // Known solid (exact Y unused when !inReach && !hasEndCityCheck)
                                                    }
                                                } else {
                                                    // In-reach halo plant (or End City overlap check): exact 1-wave probe
                                                    // of the primary island band cy=10..22 (13 slices x 4 = 52 pts <= 64 lanes!)
                                                    int cyLoFast = 10;
                                                    int cyHi = min(CELL_SLICES_Y - 1, 22);
                                                    int fastPts = (cyHi - cyLoFast + 1) * 4;
                                                    if (localIdx < fastPts) {
                                                        int corner = localIdx & 3;
                                                        int cy = cyLoFast + (localIdx >> 2);
                                                        int sx = ((corner & 1) != 0) ? c1x : c0x;
                                                        int sz = ((corner & 2) != 0) ? c1z : c0z;
                                                        int swy = MIN_Y + cy * CELL_Y;
                                                        s_cellCore[localIdx] = evalCellCore3D(
                                                                float(sx - tileOriginX), float(swy), float(sz - tileOriginZ),
                                                                sx, swy, sz, s_cornerCol2D[corner]);
                                                    }
                                                    barrier();
                                                    int hiBase = (cyHi - cyLoFast) * 4;
                                                    float coreHi = mix(
                                                            mix(s_cellCore[hiBase], s_cellCore[hiBase + 1], fx),
                                                            mix(s_cellCore[hiBase + 2], s_cellCore[hiBase + 3], fx), fz);
                                                    for (int cy = cyHi - 1; cy >= cyLoFast; cy--) {
                                                        int loBase = (cy - cyLoFast) * 4;
                                                        float coreLo = mix(
                                                                mix(s_cellCore[loBase], s_cellCore[loBase + 1], fx),
                                                                mix(s_cellCore[loBase + 2], s_cellCore[loBase + 3], fx), fz);
                                                        if (coreLo > 0.0 || coreHi > 0.0) {
                                                            int yBot = cy * CELL_Y;
                                                            for (int subY = CELL_Y - 1; subY >= 0; subY--) {
                                                                float fy = float(subY) * (1.0 / float(CELL_Y));
                                                                if (mix(coreLo, coreHi, fy) > 0.0) {
                                                                    ry = yBot + subY + 1;
                                                                    break;
                                                                }
                                                            }
                                                            if (ry > 0) break;
                                                        }
                                                        coreHi = coreLo;
                                                    }
                                                    // Rare low island fallback (cy=4..10, 7 slices x 4 = 28 pts <= 64 lanes)
                                                    if (ry == 0) {
                                                        int cyLoSlow = 4;
                                                        int slowPts = (cyLoFast - cyLoSlow + 1) * 4;
                                                        barrier();
                                                        if (localIdx < slowPts) {
                                                            int corner = localIdx & 3;
                                                            int cy = cyLoSlow + (localIdx >> 2);
                                                            int sx = ((corner & 1) != 0) ? c1x : c0x;
                                                            int sz = ((corner & 2) != 0) ? c1z : c0z;
                                                            int swy = MIN_Y + cy * CELL_Y;
                                                            s_cellCore[localIdx] = evalCellCore3D(
                                                                    float(sx - tileOriginX), float(swy), float(sz - tileOriginZ),
                                                                    sx, swy, sz, s_cornerCol2D[corner]);
                                                        }
                                                        barrier();
                                                        int hiBase2 = (cyLoFast - cyLoSlow) * 4;
                                                        float coreHi2 = mix(
                                                                mix(s_cellCore[hiBase2], s_cellCore[hiBase2 + 1], fx),
                                                                mix(s_cellCore[hiBase2 + 2], s_cellCore[hiBase2 + 3], fx), fz);
                                                        for (int cy = cyLoFast - 1; cy >= cyLoSlow; cy--) {
                                                            int loBase2 = (cy - cyLoSlow) * 4;
                                                            float coreLo2 = mix(
                                                                    mix(s_cellCore[loBase2], s_cellCore[loBase2 + 1], fx),
                                                                    mix(s_cellCore[loBase2 + 2], s_cellCore[loBase2 + 3], fx), fz);
                                                            if (coreLo2 > 0.0 || coreHi2 > 0.0) {
                                                                int yBot = cy * CELL_Y;
                                                                for (int subY = CELL_Y - 1; subY >= 0; subY--) {
                                                                    float fy = float(subY) * (1.0 / float(CELL_Y));
                                                                    if (mix(coreLo2, coreHi2, fy) > 0.0) {
                                                                        ry = yBot + subY + 1;
                                                                        break;
                                                                    }
                                                                }
                                                                if (ry > 0) break;
                                                            }
                                                            coreHi2 = coreLo2;
                                                        }
                                                    }
                                                }
                                            }
                                        } else {
                                            if (localIdx == 0) {
                                                uint rb = 0u;
                                                int sy = evalChorusSurfaceY(rx, rz, tileOriginX, tileOriginZ, wgOriginX, wgOriginZ, 1, rb);
                                                s_chorusChunkBiome[0] = rb;
                                                s_chorusRng.x = uint(sy);
                                            }
                                            barrier();
                                            rootBiome = s_chorusChunkBiome[0];
                                            ry = int(s_chorusRng.x);
                                        }
                                        if (ry <= 0 || ((getBiomeDetChorusMask(rootBiome) >> uint(si)) & 1u) == 0u) {
                                            continue;
                                        }
                                        if (hasEndCityCheck && ecIsOccupiedAtWorld(rx, MIN_Y + ry, rz, tilePieceStart, tilePieceCount)) {
                                            continue;
                                        }
                                        if (localIdx == 0) {
                                            growChorusPlantExact(rx, ry, rz, r, wgOriginX, wgOriginZ, blockStep, inReach);
                                            s_chorusRng = uvec4(r.lo.x, r.lo.y, r.hi.x, r.hi.y);
                                        }
                                        barrier();
                                        r = XoroRng(U64(s_chorusRng.x, s_chorusRng.y), U64(s_chorusRng.z, s_chorusRng.w));
                                    }
                                }
                            }
                        }
                    }
                    """);
        }

        if (!lakeSpecs.isEmpty()) {
            int lakeLen = lakeSpecs.size();
            sb.append("\n// --- Deterministic Vanilla Surface Lakes (LakeFeature: lake_lava_surface & datapack surface lakes) ---\n");
            sb.append("const ivec4 DET_LAKE_A[").append(lakeLen).append("] = ivec4[](");
            for (int i = 0; i < lakeLen; i++) {
                if (i > 0) sb.append(", ");
                LakeSpec ls = lakeSpecs.get(i);
                sb.append("ivec4(").append(ls.stepIdx()).append(", ").append(ls.featureIdx())
                        .append(", ").append(ls.rarityChance()).append(", ").append(ls.isLava() ? 1 : 0).append(")");
            }
            sb.append(");\n");
            sb.append("const ivec4 DET_LAKE_B[").append(lakeLen).append("] = ivec4[](");
            for (int i = 0; i < lakeLen; i++) {
                if (i > 0) sb.append(", ");
                LakeSpec ls = lakeSpecs.get(i);
                sb.append("ivec4(").append(ls.fluidBlockId()).append(", ").append(ls.barrierBlockId()).append(", 0, 0)");
            }
            sb.append(");\n");
            sb.append("""
                    const uint DET_LAKE_CAP = 2u;
                    shared uint s_detLakeCnt;
                    shared ivec4 s_detLakeMeta[2];  // (ox, oz, specIdx, nEll)
                    shared int s_detLakeOriginY[2]; // resolved surface relY at (ox, oz)
                    shared uint s_detLakeValid[2];  // 1u if biome, elevation & solid-rim checks pass
                    shared uint s_detLakeRimFail[2];// 1u if any lower-basin rim voxel is air/breached (hillside rejection!)
                    shared vec4 s_detLakeEll0[14];  // (px, py, pz, invRxHalf2)
                    shared vec2 s_detLakeEll1[14];  // (invRyHalf2, invRzHalf2)
                    shared Column2D s_detLakeCol2D[2];
                    shared float s_detLakeCore[DET_LAKE_SLICES_Y];

                    void populateDeterministicLakesPre(
                            int wgOriginX, int wgOriginZ, int blockStep, int localIdx, bool allowLakes
                    ) {
                        if (localIdx == 0) {
                            s_detLakeCnt = 0u;
                            s_detLakeRimFail[0] = 0u;
                            s_detLakeRimFail[1] = 0u;
                        }
                        barrier();
                        if (!allowLakes || blockStep > 4) {
                            return;
                        }
                        int wgMaxX = wgOriginX + 7 * blockStep;
                        int wgMaxZ = wgOriginZ + 7 * blockStep;
                        // LakeFeature offsets (-8, -4, -8) and spans 16x8x16 => [ox - 8, ox + 7]
                        int minCx = floorDiv(wgOriginX - 8, 16);
                        int maxCx = floorDiv(wgMaxX + 8, 16);
                        int minCz = floorDiv(wgOriginZ - 8, 16);
                        int maxCz = floorDiv(wgMaxZ + 8, 16);
                        int spanX = maxCx - minCx + 1;
                        int totalChunks = spanX * (maxCz - minCz + 1);

                        for (int ci = localIdx; ci < totalChunks; ci += 64) {
                            int cx = minCx + (ci % spanX);
                            int cz = minCz + (ci / spanX);
                            U64 decSeed = fastDecorationSeed(cx * 16, cz * 16);

                            for (int si = 0; si < DET_LAKE_SPEC_COUNT; si++) {
                                ivec4 la = DET_LAKE_A[si];
                                XoroRng r = wgrSetFeatureSeed(decSeed, la.y, la.x);
                                // Exact RarityFilter.shouldPlace (e.g. 1/200 -> 99.5% exit immediately!)
                                if (la.z > 1 && wgrNextFloat(r) >= (1.0 / float(la.z))) {
                                    continue;
                                }
                                int ox = cx * 16 + wgrNextIntBound(r, 16);
                                int oz = cz * 16 + wgrNextIntBound(r, 16);
                                if (ox + 7 < wgOriginX || ox - 8 > wgMaxX || oz + 7 < wgOriginZ || oz - 8 > wgMaxZ) {
                                    continue;
                                }
                                // Exact vanilla LakeFeature.place ellipsoid generation (4..7 ellipsoids)
                                int nEll = wgrNextIntBound(r, 4) + 4;
                                uint slot = atomicAdd(s_detLakeCnt, 1u);
                                if (slot < DET_LAKE_CAP) {
                                    s_detLakeMeta[slot] = ivec4(ox, oz, si, nEll);
                                    s_detLakeOriginY[slot] = 0;
                                    s_detLakeValid[slot] = 0u;
                                    int baseE = int(slot) * 7;
                                    for (int e = 0; e < nEll; e++) {
                                        float rx = wgrNextDoubleAsFloat(r) * 6.0 + 3.0;
                                        float ry = wgrNextDoubleAsFloat(r) * 4.0 + 2.0;
                                        float rz = wgrNextDoubleAsFloat(r) * 6.0 + 3.0;
                                        float px = wgrNextDoubleAsFloat(r) * (16.0 - rx - 2.0) + 1.0 + rx * 0.5;
                                        float py = wgrNextDoubleAsFloat(r) * (8.0 - ry - 4.0) + 2.0 + ry * 0.5;
                                        float pz = wgrNextDoubleAsFloat(r) * (16.0 - rz - 2.0) + 1.0 + rz * 0.5;
                                        float hx = rx * 0.5;
                                        float hy = ry * 0.5;
                                        float hz = rz * 0.5;
                                        s_detLakeEll0[baseE + e] = vec4(px, py, pz, 1.0 / max(1e-4, hx * hx));
                                        s_detLakeEll1[baseE + e] = vec2(1.0 / max(1e-4, hy * hy), 1.0 / max(1e-4, hz * hz));
                                    }
                                }
                            }
                        }
                    }

                    bool detLakePointInside(int baseE, int nEll, int lx, int ly, int lz) {
                        if (lx < 1 || lx > 14 || lz < 1 || lz > 14 || ly < 1 || ly > 6) {
                            return false;
                        }
                        float flx = float(lx);
                        float fly = float(ly);
                        float flz = float(lz);
                        for (int e = 0; e < nEll; e++) {
                            vec4 e0 = s_detLakeEll0[baseE + e];
                            vec2 e1 = s_detLakeEll1[baseE + e];
                            float dx = flx - e0.x;
                            float dy = fly - e0.y;
                            float dz = flz - e0.z;
                            if (dx * dx * e0.w + dy * dy * e1.x + dz * dz * e1.y < 1.0) {
                                return true;
                            }
                        }
                        return false;
                    }

                    // Finds the exact outermost lower-basin rim border cell along one of 8 compass directions
                    // so GPU matches vanilla LakeFeature.place()'s solid-rim check (rejects hillside false positives!).
                    ivec2 detLakeRimSamplePos(int ox, int oz, int baseE, int nEll, int dirIdx) {
                        const int DX[8] = int[](0, 1, 1, 1, 0, -1, -1, -1);
                        const int DZ[8] = int[](-1, -1, 0, 1, 1, 1, 0, -1);
                        int stepX = DX[dirIdx & 7];
                        int stepZ = DZ[dirIdx & 7];
                        int bestX = 8 + stepX * 4;
                        int bestZ = 8 + stepZ * 4;
                        for (int r = 7; r >= 1; r--) {
                            int lx = clamp(8 + stepX * r, 0, 15);
                            int lz = clamp(8 + stepZ * r, 0, 15);
                            bool in3 = detLakePointInside(baseE, nEll, lx, 3, lz);
                            bool in2 = detLakePointInside(baseE, nEll, lx, 2, lz);
                            if (in3 || in2) {
                                bestX = clamp(lx + stepX, 0, 15);
                                bestZ = clamp(lz + stepZ, 0, 15);
                                break;
                            }
                        }
                        return ivec2(ox - 8 + bestX, oz - 8 + bestZ);
                    }

                    bool evalDetLakeColumn(
                            int wx, int wz, int terrainTop,
                            out uint outInsideMask,
                            out uint outBorderMask,
                            out int outBaseRelY,
                            out uint outFluidBlk,
                            out uint outBarrierBlk,
                            out bool outIsLava
                    ) {
                        outInsideMask = 0u;
                        outBorderMask = 0u;
                        outBaseRelY = 0;
                        outFluidBlk = 0u;
                        outBarrierBlk = 0u;
                        outIsLava = false;
                        uint cnt = min(s_detLakeCnt, DET_LAKE_CAP);
                        if (cnt == 0u) {
                            return false;
                        }
                        // Water integrity guardrail: never place surface lava/water lakes over oceans or rivers!
                        if (ENABLE_FLUID && !FLUID_IS_LAVA && terrainTop < SEA_LEVEL_REL) {
                            return false;
                        }
                        for (uint lk = 0u; lk < cnt; lk++) {
                            if (s_detLakeValid[lk] == 0u) continue;
                            ivec4 meta = s_detLakeMeta[lk];
                            int lx = wx - (meta.x - 8);
                            int lz = wz - (meta.y - 8);
                            if (lx < 0 || lx > 15 || lz < 0 || lz > 15) continue;
                            int oyRel = s_detLakeOriginY[lk];
                            int baseRelY = oyRel - 4;
                            // Skip columns on sheer cliffs completely below the lake basin floor
                            if (terrainTop < baseRelY + 2) continue;

                            int baseE = int(lk) * 7;
                            int nEll = meta.w;
                            uint inMask = 0u;
                            for (int ly = 1; ly <= 6; ly++) {
                                if (detLakePointInside(baseE, nEll, lx, ly, lz)) {
                                    inMask |= (1u << uint(ly));
                                }
                            }
                            uint rimMask = 0u;
                            for (int ly = 0; ly <= 7; ly++) {
                                if (((inMask >> uint(ly)) & 1u) != 0u) continue;
                                bool adj = ((ly > 0) && (((inMask >> uint(ly - 1)) & 1u) != 0u))
                                        || ((ly < 7) && (((inMask >> uint(ly + 1)) & 1u) != 0u))
                                        || (lx > 0 && detLakePointInside(baseE, nEll, lx - 1, ly, lz))
                                        || (lx < 15 && detLakePointInside(baseE, nEll, lx + 1, ly, lz))
                                        || (lz > 0 && detLakePointInside(baseE, nEll, lx, ly, lz - 1))
                                        || (lz < 15 && detLakePointInside(baseE, nEll, lx, ly, lz + 1));
                                if (adj) {
                                    rimMask |= (1u << uint(ly));
                                }
                            }
                            if (inMask != 0u || rimMask != 0u) {
                                int si = meta.z;
                                outInsideMask = inMask;
                                outBorderMask = rimMask;
                                outBaseRelY = baseRelY;
                                outFluidBlk = uint(DET_LAKE_B[si].x);
                                outBarrierBlk = uint(DET_LAKE_B[si].y);
                                outIsLava = (DET_LAKE_A[si].w != 0);
                                return true;
                            }
                        }
                        return false;
                    }
                    """);
        }

        if (!deltaSpecs.isEmpty()) {
            int deltaLen = deltaSpecs.size();
            sb.append("\n// --- Deterministic Basalt Deltas Lava/Magma Puddles (DeltaFeature) ---\n");
            sb.append("const ivec4 DET_DELTA_A[").append(deltaLen).append("] = ivec4[](");
            for (int i = 0; i < deltaLen; i++) {
                if (i > 0) sb.append(", ");
                DeltaSpec ds = deltaSpecs.get(i);
                sb.append("ivec4(").append(ds.stepIdx()).append(", ").append(ds.featureIdx())
                        .append(", ").append(ds.contentsBlockId()).append(", ").append(ds.rimBlockId()).append(")");
            }
            sb.append(");\n");
            sb.append("const ivec4 DET_DELTA_B[").append(deltaLen).append("] = ivec4[](");
            for (int i = 0; i < deltaLen; i++) {
                if (i > 0) sb.append(", ");
                DeltaSpec ds = deltaSpecs.get(i);
                sb.append("ivec4(").append(ds.sizeMin()).append(", ").append(ds.sizeMax())
                        .append(", ").append(ds.rimMin()).append(", ").append(ds.rimMax()).append(")");
            }
            sb.append(");\n");
            sb.append("""
                    void applyDetDeltas(
                            int wx, int wz, uint spanBiome, int sTop, int colMaxSlope,
                            int segBegin, int segEnd,
                            int allSegBot[32], int allSegTop[32], inout uint allSegBlk[32]
                    ) {
                        uint dm = getBiomeDetDeltaMask(spanBiome);
                        // Guard against Nether ceiling bedrock roof and thick unsplit buried segments
                        if (dm == 0u || segBegin >= segEnd || colMaxSlope > 1 || sTop <= SEA_LEVEL_REL
                                || sTop >= NOISE_HEIGHT - 2
                                || (allSegTop[segBegin] - allSegBot[segBegin]) > 2) {
                            return;
                        }
                        const int DELTA_CELL = 10;
                        int baseCx = floorDiv(wx, DELTA_CELL);
                        int baseCz = floorDiv(wz, DELTA_CELL);
                        uint seedBase = DET_WORLD_SEED.x ^ DET_WORLD_SEED.y ^ 0xDE17A501u;
                        for (int si = 0; si < DET_DELTA_SPEC_COUNT; si++) {
                            if (((dm >> uint(si)) & 1u) == 0u) continue;
                            ivec4 da = DET_DELTA_A[si];
                            ivec4 db = DET_DELTA_B[si];
                            uint salt = seedBase ^ uint(da.x * 10000 + da.y);
                            uint bestKind = 0u; // 1 = rim, 2 = contents
                            for (int oz = -1; oz <= 1; oz++) {
                                for (int ox = -1; ox <= 1; ox++) {
                                    int cx = baseCx + ox;
                                    int cz = baseCz + oz;
                                    uint h = hashU32(cx, cz, salt);
                                    // ~38% of flat basalt cells host a recessed lava/magma delta puddle
                                    if ((h & 0xFFu) >= 98u) continue;
                                    int px = cx * DELTA_CELL + 2 + int((h >> 8u) % 6u);
                                    int pz = cz * DELTA_CELL + 2 + int((h >> 12u) % 6u);
                                    int sizeSpan = max(1, db.y - db.x + 1);
                                    int szX = db.x + int((h >> 16u) % uint(sizeSpan));
                                    int szZ = db.x + int((h >> 20u) % uint(sizeSpan));
                                    int maxManh = max(szX, szZ);
                                    int adx = abs(wx - px);
                                    int adz = abs(wz - pz);
                                    if (adx > szX || adz > szZ || (adx + adz) > maxManh) continue;
                                    bool hasRim = ((h >> 24u) % 10u) < 9u;
                                    int rimSpan = max(1, db.w - db.z + 1);
                                    int rOff = hasRim ? (db.z + int((h >> 28u) % uint(rimSpan))) : 0;
                                    if (rOff > 0 && (adx + adz) >= max(1, maxManh - rOff)) {
                                        if (bestKind < 1u) bestKind = 1u;
                                    } else {
                                        bestKind = 2u;
                                    }
                                }
                            }
                            if (bestKind == 2u && da.z != 0) {
                                allSegBlk[segBegin] = uint(da.z);
                                return;
                            } else if (bestKind == 1u && da.w != 0) {
                                allSegBlk[segBegin] = uint(da.w);
                            }
                        }
                    }
                    """);
        }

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
