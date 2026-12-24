package com.dhparallelism.compiler;

import net.minecraft.core.Holder;
import net.minecraft.core.HolderLookup;
import net.minecraft.resources.ResourceKey;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.biome.BiomeSource;
import net.minecraft.world.level.block.BambooStalkBlock;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.block.state.properties.BambooLeaves;
import net.minecraft.world.level.levelgen.NoiseGeneratorSettings;
import net.minecraft.world.level.levelgen.Noises;
import net.minecraft.world.level.levelgen.RandomState;
import net.minecraft.world.level.levelgen.VerticalAnchor;
import net.minecraft.world.level.levelgen.material.MaterialSystem;
import net.minecraft.world.level.levelgen.material.condition.*;
import net.minecraft.world.level.levelgen.material.rule.*;
import net.minecraft.world.level.levelgen.placement.CaveSurface;
import net.minecraft.world.level.levelgen.structure.templatesystem.StructureTemplateManager;
import net.minecraft.world.level.levelgen.synth.Noise;
import net.minecraft.world.level.levelgen.synth.NormalNoise;

import java.util.*;

/**
 * Compiles Minecraft 26.4's MaterialRule AST into compact GLSL 450 using data-driven
 * evalNoiseStack calls and direct statement emission (no per-BlockRule wrapper bloat).
 */
public final class MaterialRuleGlslCompiler {
    public static final int BLOCK_ID_AIR = 0;
    public static final int BLOCK_ID_FLUID = 1;
    public static final int BLOCK_ID_FALLBACK_SOLID = 2;

    public record CompiledMaterials(
            List<BlockState> blockPalette,
            int[] clayBandBlockIds,
            String helpersGlsl,
            String evalSurfaceDepthGlsl,
            String evalMaterialGlsl,
            boolean fluidIsLava,
            boolean fluidIsAir,
            int iceBlockId,
            int snowLayerBlockId,
            int snowBlockId,
            int spruceLeavesBlockId,
            DeterministicFeatureCompiler.CompiledFeatures deterministicFeatures,
            EndCityStructureCompiler.CompiledEndCities endCities,
            LandmarkStructureCompiler.CompiledLandmarks landmarks
    ) {}

    private final RandomState randomState;
    private final VerticalAnchor.Context verticalAnchors;
    private final NoiseLayerTable noiseTable;
    private final BiomeTreeCompiler.CompiledBiomes compiledBiomes;

    private final List<BlockState> blockPalette = new ArrayList<>();
    private final Map<BlockState, Integer> blockToId = new HashMap<>();
    private final Map<String, NoiseLayerTable.NoiseStackRef> noiseCache = new HashMap<>();
    private final StringBuilder helpers = new StringBuilder();

    private MaterialRuleGlslCompiler(
            RandomState randomState,
            NoiseLayerTable noiseTable,
            BiomeTreeCompiler.CompiledBiomes compiledBiomes
    ) {
        this.randomState = randomState;
        this.verticalAnchors = randomState.verticalAnchors();
        this.noiseTable = noiseTable;
        this.compiledBiomes = compiledBiomes;
    }

    public static CompiledMaterials compile(
            NoiseGeneratorSettings settings,
            RandomState randomState,
            NoiseLayerTable noiseTable,
            BiomeSource biomeSource,
            BiomeTreeCompiler.CompiledBiomes compiledBiomes,
            boolean enableMaterialRules,
            boolean enableProceduralTrees,
            boolean enableSnowAndIce
    ) {
        return compile(settings, randomState, noiseTable, biomeSource, compiledBiomes,
                enableMaterialRules, enableProceduralTrees, enableSnowAndIce, null, false);
    }

    public static CompiledMaterials compile(
            NoiseGeneratorSettings settings,
            RandomState randomState,
            NoiseLayerTable noiseTable,
            BiomeSource biomeSource,
            BiomeTreeCompiler.CompiledBiomes compiledBiomes,
            boolean enableMaterialRules,
            boolean enableProceduralTrees,
            boolean enableSnowAndIce,
            StructureTemplateManager templateManager,
            boolean compileLandmarks
    ) {
        return compile(settings, randomState, noiseTable, biomeSource, compiledBiomes,
                enableMaterialRules, enableProceduralTrees, enableSnowAndIce,
                null, templateManager, compileLandmarks);
    }

    public static CompiledMaterials compile(
            NoiseGeneratorSettings settings,
            RandomState randomState,
            NoiseLayerTable noiseTable,
            BiomeSource biomeSource,
            BiomeTreeCompiler.CompiledBiomes compiledBiomes,
            boolean enableMaterialRules,
            boolean enableProceduralTrees,
            boolean enableSnowAndIce,
            HolderLookup.Provider registryAccess,
            StructureTemplateManager templateManager,
            boolean compileLandmarks
    ) {
        MaterialRuleGlslCompiler compiler = new MaterialRuleGlslCompiler(randomState, noiseTable, compiledBiomes);
        return compiler.compileInternal(settings, biomeSource, enableMaterialRules, enableProceduralTrees,
                enableSnowAndIce, registryAccess, templateManager, compileLandmarks);
    }

    private CompiledMaterials compileInternal(
            NoiseGeneratorSettings settings,
            BiomeSource biomeSource,
            boolean enableMaterialRules,
            boolean enableProceduralTrees,
            boolean enableSnowAndIce,
            HolderLookup.Provider registryAccess,
            StructureTemplateManager templateManager,
            boolean compileLandmarks
    ) {
        BlockState defaultFluid = settings.defaultFluid();
        boolean fluidIsAir = defaultFluid.isAir();
        boolean fluidIsLava = defaultFluid.is(Blocks.LAVA);

        // Fixed palette indices 0, 1, 2
        blockPalette.add(Blocks.AIR.defaultBlockState());
        blockToId.put(Blocks.AIR.defaultBlockState(), BLOCK_ID_AIR);

        blockPalette.add(defaultFluid);
        if (!fluidIsAir) {
            blockToId.put(defaultFluid, BLOCK_ID_FLUID);
        }

        BlockState fallbackSolid = settings.materialRule() != null
                ? inferDefaultSolidBlock(settings.materialRule().value())
                : null;
        if (fallbackSolid == null || fallbackSolid.isAir()) {
            fallbackSolid = Blocks.STONE.defaultBlockState();
        }
        blockPalette.add(fallbackSolid);
        blockToId.put(fallbackSolid, BLOCK_ID_FALLBACK_SOLID);

        // Extract MaterialSystem noises & clay bands
        MaterialSystem materialSystem = randomState.materialSystem();
        BlockState[] rawBands = NoiseReflector.getClayBands(materialSystem);
        int[] clayBandIds = new int[rawBands.length];
        for (int i = 0; i < rawBands.length; i++) {
            clayBandIds[i] = internBlock(rawBands[i]);
        }

        NoiseLayerTable.NoiseStackRef surfaceRef = registerNoise("mat_surface", NoiseReflector.getSurfaceNoise(materialSystem), 1.0, 0.0);
        NoiseLayerTable.NoiseStackRef surfaceSecRef = registerNoise("mat_surface_sec", NoiseReflector.getSurfaceSecondaryNoise(materialSystem), 1.0, 0.0);
        NoiseLayerTable.NoiseStackRef clayOffRef = registerNoise("mat_clay_off", NoiseReflector.getClayBandsOffsetNoise(materialSystem), 1.0, 0.0);

        helpers.append("int evalSurfaceDepth(float lx, float lz, int wx, int wz, out float outSurfaceNoise) {\n");
        helpers.append("    float n = ").append(surfaceRef.glslFuncName()).append("(").append(surfaceRef.firstOctaveIndex()).append(", ")
                .append(surfaceRef.octaveCount()).append(", lx, 0.0, lz);\n");
        helpers.append("    outSurfaceNoise = n;\n");
        helpers.append("    float r = hash01(wx, 0, wz, 0x9E3779B9u) * 0.25;\n");
        helpers.append("    return int(n * 2.75 + 3.0 + r);\n");
        helpers.append("}\n");
        helpers.append("float evalSurfaceSecondary(float lx, float lz) {\n");
        helpers.append("    return ").append(surfaceSecRef.glslFuncName()).append("(").append(surfaceSecRef.firstOctaveIndex()).append(", ")
                .append(surfaceSecRef.octaveCount()).append(", lx, 0.0, lz);\n");
        helpers.append("}\n");
        helpers.append("uint evalClayBand(float lx, float lz, int wy) {\n");
        helpers.append("    int off = int(round(").append(clayOffRef.glslFuncName()).append("(").append(clayOffRef.firstOctaveIndex()).append(", ")
                .append(clayOffRef.octaveCount()).append(", lx, 0.0, lz) * 4.0));\n");
        helpers.append("    int idx = imod(wy + off, ").append(clayBandIds.length).append(");\n");
        helpers.append("    return clayBands.ids[idx];\n");
        helpers.append("}\n");
        helpers.append("bool matchBiomeMask(uint b, uvec4 mask) {\n");
        helpers.append("    return b < 128u && ((mask[b >> 5u] >> (b & 31u)) & 1u) != 0u;\n");
        helpers.append("}\n");

        emitBiomeTempHelper();
        emitFrozenOceanExtensionHelpers(enableProceduralTrees);

        StringBuilder evalMat = new StringBuilder();
        evalMat.append("uint evalMaterialBlock(\n");
        evalMat.append("    float lx, float lz, int wx, int wy, int wz,\n");
        evalMat.append("    uint biomeId, int stoneDepthAbove, int stoneDepthBelow,\n");
        evalMat.append("    int waterHeight, int surfaceDepth, float surfaceNoiseVal, float surfaceSecondary,\n");
        evalMat.append("    int prelimSurface, bool isSteep\n");
        evalMat.append(") {\n");

        if (enableMaterialRules && settings.materialRule() != null) {
            emitRuleStatements(settings.materialRule().value(), evalMat, "    ");
        }
        evalMat.append("    return ").append(BLOCK_ID_FALLBACK_SOLID).append("u;\n");
        evalMat.append("}\n");

        // Intern surface snow/ice blocks and biome-specific tree/feature blocks
        int iceBlockId = enableSnowAndIce ? internBlock(Blocks.ICE.defaultBlockState()) : BLOCK_ID_FLUID;
        int snowLayerBlockId = enableSnowAndIce ? internBlock(Blocks.SNOW.defaultBlockState()) : BLOCK_ID_AIR;
        int snowBlockId = internBlock(Blocks.SNOW_BLOCK.defaultBlockState());
        int spruceLeavesBlockId = enableProceduralTrees ? internBlock(Blocks.SPRUCE_LEAVES.defaultBlockState()) : BLOCK_ID_AIR;

        // Compile deterministic vanilla Xoroshiro128++ feature specs (icebergs, seabed/river disks, ice spikes, trees, chorus)
        // and unified Landmark Structure voxel atlas BEFORE emitting block metadata tables so all feature/structure blocks get light/soil metadata!
        DeterministicFeatureCompiler.CompiledFeatures detFeatures = DeterministicFeatureCompiler.compile(
                biomeSource, compiledBiomes, this::internBlock, enableProceduralTrees);
        LandmarkStructureCompiler.CompiledLandmarks landmarks = compileLandmarks
                ? LandmarkStructureCompiler.compile(
                        settings, randomState, biomeSource, compiledBiomes,
                        registryAccess, templateManager, this::internBlock, true)
                : null;
        EndCityStructureCompiler.CompiledEndCities endCities = landmarks != null ? landmarks.legacyEndCities() : null;

        emitBiomeTreeTable(enableProceduralTrees);
        emitBiomeFoliageTable(enableProceduralTrees);
        emitBiomeAquaticTable(enableProceduralTrees);
        emitBlockMetadataTables();

        return new CompiledMaterials(
                blockPalette,
                clayBandIds,
                helpers.toString(),
                "",
                evalMat.toString(),
                fluidIsLava,
                fluidIsAir,
                iceBlockId,
                snowLayerBlockId,
                snowBlockId,
                spruceLeavesBlockId,
                detFeatures,
                endCities,
                landmarks
        );
    }

    /** Picks the most representative visual BlockState (e.g. UPPER half for double-tall flowers/grass). */
    private static BlockState displayState(net.minecraft.world.level.block.Block b) {
        BlockState st = b.defaultBlockState();
        if (st.hasProperty(net.minecraft.world.level.block.DoublePlantBlock.HALF)) {
            return st.setValue(
                    net.minecraft.world.level.block.DoublePlantBlock.HALF,
                    net.minecraft.world.level.block.state.properties.DoubleBlockHalf.UPPER);
        }
        return st;
    }

    private static BlockState matureState(net.minecraft.world.level.block.Block b) {
        BlockState st = b.defaultBlockState();
        for (var prop : st.getProperties()) {
            if ("age".equals(prop.getName())
                    && prop instanceof net.minecraft.world.level.block.state.properties.IntegerProperty ip) {
                int max = 0;
                for (int v : ip.getPossibleValues()) {
                    if (v > max) max = v;
                }
                return st.setValue(ip, max);
            }
        }
        return st;
    }

    private record TreeSpec(
            int style,
            int cellDensity,
            int coarseCoverage,
            int altChance,
            BlockState trunk1,
            BlockState leaf1,
            BlockState trunk2,
            BlockState leaf2
    ) {}

    private static TreeSpec treeSpecForBiome(String path) {
        return switch (path) {
            case "forest" -> new TreeSpec(1, 160, 175, 51,
                    Blocks.OAK_LOG.defaultBlockState(), Blocks.OAK_LEAVES.defaultBlockState(),
                    Blocks.BIRCH_LOG.defaultBlockState(), Blocks.BIRCH_LEAVES.defaultBlockState());
            case "flower_forest" -> new TreeSpec(1, 125, 135, 64,
                    Blocks.OAK_LOG.defaultBlockState(), Blocks.OAK_LEAVES.defaultBlockState(),
                    Blocks.BIRCH_LOG.defaultBlockState(), Blocks.BIRCH_LEAVES.defaultBlockState());
            case "birch_forest" -> new TreeSpec(1, 165, 175, 0,
                    Blocks.BIRCH_LOG.defaultBlockState(), Blocks.BIRCH_LEAVES.defaultBlockState(),
                    Blocks.BIRCH_LOG.defaultBlockState(), Blocks.BIRCH_LEAVES.defaultBlockState());
            case "old_growth_birch_forest" -> new TreeSpec(13, 165, 180, 0,
                    Blocks.BIRCH_LOG.defaultBlockState(), Blocks.BIRCH_LEAVES.defaultBlockState(),
                    Blocks.BIRCH_LOG.defaultBlockState(), Blocks.BIRCH_LEAVES.defaultBlockState());
            case "dappled_forest" -> new TreeSpec(1, 165, 180, 128,
                    Blocks.POPLAR_LOG.defaultBlockState(), Blocks.ORANGE_POPLAR_LEAVES.defaultBlockState(),
                    Blocks.POPLAR_LOG.defaultBlockState(), Blocks.YELLOW_POPLAR_LEAVES.defaultBlockState());
            case "dark_forest" -> new TreeSpec(4, 220, 235, 20,
                    Blocks.DARK_OAK_LOG.defaultBlockState(), Blocks.DARK_OAK_LEAVES.defaultBlockState(),
                    Blocks.OAK_LOG.defaultBlockState(), Blocks.OAK_LEAVES.defaultBlockState());
            case "pale_garden" -> new TreeSpec(4, 215, 230, 0,
                    Blocks.PALE_OAK_LOG.defaultBlockState(), Blocks.PALE_OAK_LEAVES.defaultBlockState(),
                    Blocks.PALE_OAK_LOG.defaultBlockState(), Blocks.PALE_OAK_LEAVES.defaultBlockState());
            case "taiga" -> new TreeSpec(2, 175, 185, 0,
                    Blocks.SPRUCE_LOG.defaultBlockState(), Blocks.SPRUCE_LEAVES.defaultBlockState(),
                    Blocks.SPRUCE_LOG.defaultBlockState(), Blocks.SPRUCE_LEAVES.defaultBlockState());
            case "snowy_taiga" -> new TreeSpec(2, 165, 175, 0,
                    Blocks.SPRUCE_LOG.defaultBlockState(), Blocks.SPRUCE_LEAVES.defaultBlockState(),
                    Blocks.SPRUCE_LOG.defaultBlockState(), Blocks.SPRUCE_LEAVES.defaultBlockState());
            case "old_growth_pine_taiga" -> new TreeSpec(3, 185, 200, 0,
                    Blocks.SPRUCE_LOG.defaultBlockState(), Blocks.SPRUCE_LEAVES.defaultBlockState(),
                    Blocks.SPRUCE_LOG.defaultBlockState(), Blocks.SPRUCE_LEAVES.defaultBlockState());
            case "old_growth_spruce_taiga" -> new TreeSpec(3, 190, 205, 0,
                    Blocks.SPRUCE_LOG.defaultBlockState(), Blocks.SPRUCE_LEAVES.defaultBlockState(),
                    Blocks.SPRUCE_LOG.defaultBlockState(), Blocks.SPRUCE_LEAVES.defaultBlockState());
            case "grove" -> new TreeSpec(2, 150, 165, 0,
                    Blocks.SPRUCE_LOG.defaultBlockState(), Blocks.SPRUCE_LEAVES.defaultBlockState(),
                    Blocks.SPRUCE_LOG.defaultBlockState(), Blocks.SPRUCE_LEAVES.defaultBlockState());
            case "jungle" -> new TreeSpec(3, 215, 230, 45,
                    Blocks.JUNGLE_LOG.defaultBlockState(), Blocks.JUNGLE_LEAVES.defaultBlockState(),
                    Blocks.OAK_LOG.defaultBlockState(), Blocks.JUNGLE_LEAVES.defaultBlockState());
            case "bamboo_jungle" -> new TreeSpec(3, 180, 195, 0,
                    Blocks.JUNGLE_LOG.defaultBlockState(), Blocks.JUNGLE_LEAVES.defaultBlockState(),
                    Blocks.JUNGLE_LOG.defaultBlockState(), Blocks.JUNGLE_LEAVES.defaultBlockState());
            case "sparse_jungle" -> new TreeSpec(1, 85, 95, 0,
                    Blocks.JUNGLE_LOG.defaultBlockState(), Blocks.JUNGLE_LEAVES.defaultBlockState(),
                    Blocks.JUNGLE_LOG.defaultBlockState(), Blocks.JUNGLE_LEAVES.defaultBlockState());
            case "savanna" -> new TreeSpec(5, 50, 45, 0,
                    Blocks.ACACIA_LOG.defaultBlockState(), Blocks.ACACIA_LEAVES.defaultBlockState(),
                    Blocks.ACACIA_LOG.defaultBlockState(), Blocks.ACACIA_LEAVES.defaultBlockState());
            case "savanna_plateau" -> new TreeSpec(5, 70, 65, 0,
                    Blocks.ACACIA_LOG.defaultBlockState(), Blocks.ACACIA_LEAVES.defaultBlockState(),
                    Blocks.ACACIA_LOG.defaultBlockState(), Blocks.ACACIA_LEAVES.defaultBlockState());
            case "windswept_savanna" -> new TreeSpec(5, 40, 35, 0,
                    Blocks.ACACIA_LOG.defaultBlockState(), Blocks.ACACIA_LEAVES.defaultBlockState(),
                    Blocks.ACACIA_LOG.defaultBlockState(), Blocks.ACACIA_LEAVES.defaultBlockState());
            case "cherry_grove" -> new TreeSpec(6, 145, 160, 0,
                    Blocks.CHERRY_LOG.defaultBlockState(), Blocks.CHERRY_LEAVES.defaultBlockState(),
                    Blocks.CHERRY_LOG.defaultBlockState(), Blocks.CHERRY_LEAVES.defaultBlockState());
            case "swamp" -> new TreeSpec(7, 115, 125, 0,
                    Blocks.OAK_LOG.defaultBlockState(), Blocks.OAK_LEAVES.defaultBlockState(),
                    Blocks.OAK_LOG.defaultBlockState(), Blocks.OAK_LEAVES.defaultBlockState());
            case "mangrove_swamp" -> new TreeSpec(7, 165, 180, 0,
                    Blocks.MANGROVE_LOG.defaultBlockState(), Blocks.MANGROVE_LEAVES.defaultBlockState(),
                    Blocks.MANGROVE_LOG.defaultBlockState(), Blocks.MANGROVE_LEAVES.defaultBlockState());
            case "windswept_forest" -> new TreeSpec(2, 100, 105, 75,
                    Blocks.SPRUCE_LOG.defaultBlockState(), Blocks.SPRUCE_LEAVES.defaultBlockState(),
                    Blocks.OAK_LOG.defaultBlockState(), Blocks.OAK_LEAVES.defaultBlockState());
            case "windswept_hills", "windswept_gravelly_hills" -> new TreeSpec(2, 22, 18, 64,
                    Blocks.SPRUCE_LOG.defaultBlockState(), Blocks.SPRUCE_LEAVES.defaultBlockState(),
                    Blocks.OAK_LOG.defaultBlockState(), Blocks.OAK_LEAVES.defaultBlockState());
            case "wooded_badlands" -> new TreeSpec(1, 115, 125, 0,
                    Blocks.OAK_LOG.defaultBlockState(), Blocks.OAK_LEAVES.defaultBlockState(),
                    Blocks.OAK_LOG.defaultBlockState(), Blocks.OAK_LEAVES.defaultBlockState());
            case "plains", "sunflower_plains" -> new TreeSpec(1, 14, 10, 0,
                    Blocks.OAK_LOG.defaultBlockState(), Blocks.OAK_LEAVES.defaultBlockState(),
                    Blocks.OAK_LOG.defaultBlockState(), Blocks.OAK_LEAVES.defaultBlockState());
            case "meadow" -> new TreeSpec(1, 18, 14, 128,
                    Blocks.OAK_LOG.defaultBlockState(), Blocks.OAK_LEAVES.defaultBlockState(),
                    Blocks.BIRCH_LOG.defaultBlockState(), Blocks.BIRCH_LEAVES.defaultBlockState());
            case "snowy_plains" -> new TreeSpec(2, 14, 10, 0,
                    Blocks.SPRUCE_LOG.defaultBlockState(), Blocks.SPRUCE_LEAVES.defaultBlockState(),
                    Blocks.SPRUCE_LOG.defaultBlockState(), Blocks.SPRUCE_LEAVES.defaultBlockState());
            case "ice_spikes" -> new TreeSpec(11, 28, 18, 0,
                    Blocks.PACKED_ICE.defaultBlockState(), Blocks.PACKED_ICE.defaultBlockState(),
                    Blocks.PACKED_ICE.defaultBlockState(), Blocks.PACKED_ICE.defaultBlockState());
            case "mushroom_fields" -> new TreeSpec(8, 95, 90, 128,
                    Blocks.MUSHROOM_STEM.defaultBlockState(), Blocks.RED_MUSHROOM_BLOCK.defaultBlockState(),
                    Blocks.MUSHROOM_STEM.defaultBlockState(), Blocks.BROWN_MUSHROOM_BLOCK.defaultBlockState());
            case "desert" -> new TreeSpec(9, 16, 0, 0,
                    Blocks.CACTUS.defaultBlockState(), Blocks.CACTUS.defaultBlockState(),
                    Blocks.CACTUS.defaultBlockState(), Blocks.CACTUS.defaultBlockState());
            case "crimson_forest" -> new TreeSpec(10, 150, 160, 0,
                    Blocks.CRIMSON_STEM.defaultBlockState(), Blocks.NETHER_WART_BLOCK.defaultBlockState(),
                    Blocks.CRIMSON_STEM.defaultBlockState(), Blocks.NETHER_WART_BLOCK.defaultBlockState());
            case "warped_forest" -> new TreeSpec(10, 140, 150, 0,
                    Blocks.WARPED_STEM.defaultBlockState(), Blocks.WARPED_WART_BLOCK.defaultBlockState(),
                    Blocks.WARPED_STEM.defaultBlockState(), Blocks.WARPED_WART_BLOCK.defaultBlockState());
            case "frozen_ocean" -> new TreeSpec(12, 62, 52, 34,
                    Blocks.PACKED_ICE.defaultBlockState(), Blocks.SNOW_BLOCK.defaultBlockState(),
                    Blocks.BLUE_ICE.defaultBlockState(), Blocks.SNOW_BLOCK.defaultBlockState());
            case "deep_frozen_ocean" -> new TreeSpec(12, 74, 58, 42,
                    Blocks.PACKED_ICE.defaultBlockState(), Blocks.SNOW_BLOCK.defaultBlockState(),
                    Blocks.BLUE_ICE.defaultBlockState(), Blocks.SNOW_BLOCK.defaultBlockState());
            default -> null;
        };
    }

    private void emitBiomeTreeTable(boolean enableProceduralTrees) {
        List<Holder<Biome>> palette = compiledBiomes.biomePalette();
        int count = Math.max(1, palette.size());
        helpers.append("const uvec4 BIOME_TREE_CFG[").append(count).append("] = uvec4[](");
        if (palette.isEmpty()) {
            helpers.append("uvec4(0u)");
        } else {
            for (int i = 0; i < palette.size(); i++) {
                if (i > 0) helpers.append(", ");
                TreeSpec spec = null;
                if (enableProceduralTrees) {
                    String path = palette.get(i).unwrapKey()
                            .map(k -> k.identifier().getPath())
                            .orElse("");
                    spec = treeSpecForBiome(path);
                }
                if (spec == null) {
                    helpers.append("uvec4(0u)");
                } else {
                    int t1 = internBlock(spec.trunk1());
                    int l1 = internBlock(spec.leaf1());
                    int t2 = internBlock(spec.trunk2());
                    int l2 = internBlock(spec.leaf2());
                    int packedRates = (spec.cellDensity() & 0xFF)
                            | ((spec.coarseCoverage() & 0xFF) << 8)
                            | ((spec.altChance() & 0xFF) << 16);
                    int packedTrunks = (t1 & 0xFFFF) | ((t2 & 0xFFFF) << 16);
                    int packedLeaves = (l1 & 0xFFFF) | ((l2 & 0xFFFF) << 16);
                    helpers.append("uvec4(")
                            .append(spec.style()).append("u, ")
                            .append(Integer.toUnsignedString(packedRates)).append("u, ")
                            .append(Integer.toUnsignedString(packedTrunks)).append("u, ")
                            .append(Integer.toUnsignedString(packedLeaves)).append("u)");
                }
            }
        }
        helpers.append(");\n");
        helpers.append("uvec4 getBiomeTreeCfg(uint biomeId) {\n");
        helpers.append("    return BIOME_TREE_CFG[min(biomeId, ").append(count - 1).append("u)];\n");
        helpers.append("}\n");
    }

    private record FoliageSpec(
            int style,           // 1=grass/flowers, 2=bamboo_jungle, 3=fern/berry taiga, 4=desert/badlands dead bush, 5=nether roots
            int grassChance,     // 0..255
            int flowerChance,    // 0..255
            int tallChance,      // 0..255 (chance a grass hit becomes 2-high tall_grass/large_fern, or bamboo density)
            BlockState primary,
            BlockState tall,
            BlockState flower1,
            BlockState flower2
    ) {}

    private static BlockState matureBambooState(BambooLeaves leaves) {
        return Blocks.BAMBOO.defaultBlockState()
                .setValue(BambooStalkBlock.AGE, 1)
                .setValue(BambooStalkBlock.LEAVES, leaves)
                .setValue(BambooStalkBlock.STAGE, 0);
    }

    private static FoliageSpec foliageSpecForBiome(String path) {
        return switch (path) {
            case "bamboo_jungle" -> new FoliageSpec(2, 60, 12, 42,
                    matureBambooState(BambooLeaves.NONE), displayState(Blocks.TALL_GRASS),
                    Blocks.SHORT_GRASS.defaultBlockState(), Blocks.FERN.defaultBlockState());
            case "sunflower_plains" -> new FoliageSpec(1, 56, 36, 48,
                    Blocks.SHORT_GRASS.defaultBlockState(), displayState(Blocks.TALL_GRASS),
                    displayState(Blocks.SUNFLOWER), Blocks.DANDELION.defaultBlockState());
            case "flower_forest" -> new FoliageSpec(1, 44, 52, 32,
                    Blocks.SHORT_GRASS.defaultBlockState(), displayState(Blocks.TALL_GRASS),
                    Blocks.POPPY.defaultBlockState(), Blocks.CORNFLOWER.defaultBlockState());
            case "meadow" -> new FoliageSpec(1, 52, 46, 36,
                    Blocks.SHORT_GRASS.defaultBlockState(), displayState(Blocks.TALL_GRASS),
                    Blocks.CORNFLOWER.defaultBlockState(), Blocks.ALLIUM.defaultBlockState());
            case "plains" -> new FoliageSpec(1, 52, 10, 30,
                    Blocks.SHORT_GRASS.defaultBlockState(), displayState(Blocks.TALL_GRASS),
                    Blocks.DANDELION.defaultBlockState(), Blocks.POPPY.defaultBlockState());
            case "savanna", "savanna_plateau", "windswept_savanna" -> new FoliageSpec(1, 58, 4, 55,
                    Blocks.SHORT_GRASS.defaultBlockState(), displayState(Blocks.TALL_GRASS),
                    Blocks.DANDELION.defaultBlockState(), Blocks.POPPY.defaultBlockState());
            case "forest", "birch_forest", "old_growth_birch_forest", "dark_forest", "dappled_forest" -> new FoliageSpec(1, 40, 12, 24,
                    Blocks.SHORT_GRASS.defaultBlockState(), displayState(Blocks.TALL_GRASS),
                    Blocks.DANDELION.defaultBlockState(), Blocks.LILY_OF_THE_VALLEY.defaultBlockState());
            case "cherry_grove" -> new FoliageSpec(1, 32, 36, 16,
                    Blocks.SHORT_GRASS.defaultBlockState(), displayState(Blocks.TALL_GRASS),
                    Blocks.PINK_PETALS.defaultBlockState(), Blocks.PINK_PETALS.defaultBlockState());
            case "jungle", "sparse_jungle" -> new FoliageSpec(1, 62, 10, 42,
                    Blocks.FERN.defaultBlockState(), displayState(Blocks.LARGE_FERN),
                    Blocks.SHORT_GRASS.defaultBlockState(), Blocks.POPPY.defaultBlockState());
            case "taiga", "old_growth_pine_taiga", "old_growth_spruce_taiga", "windswept_forest" -> new FoliageSpec(3, 42, 12, 30,
                    Blocks.FERN.defaultBlockState(), displayState(Blocks.LARGE_FERN),
                    matureState(Blocks.SWEET_BERRY_BUSH), Blocks.SHORT_GRASS.defaultBlockState());
            case "swamp", "mangrove_swamp" -> new FoliageSpec(1, 38, 5, 22,
                    Blocks.SHORT_GRASS.defaultBlockState(), displayState(Blocks.TALL_GRASS),
                    Blocks.BLUE_ORCHID.defaultBlockState(), Blocks.SHORT_GRASS.defaultBlockState());
            case "windswept_hills", "windswept_gravelly_hills", "wooded_badlands", "river" -> new FoliageSpec(1, 24, 4, 16,
                    Blocks.SHORT_GRASS.defaultBlockState(), displayState(Blocks.TALL_GRASS),
                    Blocks.DANDELION.defaultBlockState(), Blocks.POPPY.defaultBlockState());
            case "desert", "badlands", "eroded_badlands" -> new FoliageSpec(4, 6, 0, 0,
                    Blocks.DEAD_BUSH.defaultBlockState(), Blocks.DEAD_BUSH.defaultBlockState(),
                    Blocks.DEAD_BUSH.defaultBlockState(), Blocks.DEAD_BUSH.defaultBlockState());
            case "crimson_forest" -> new FoliageSpec(5, 36, 12, 0,
                    Blocks.CRIMSON_ROOTS.defaultBlockState(), Blocks.CRIMSON_ROOTS.defaultBlockState(),
                    Blocks.CRIMSON_FUNGUS.defaultBlockState(), Blocks.CRIMSON_ROOTS.defaultBlockState());
            case "warped_forest" -> new FoliageSpec(5, 36, 12, 0,
                    Blocks.WARPED_ROOTS.defaultBlockState(), Blocks.WARPED_ROOTS.defaultBlockState(),
                    Blocks.WARPED_FUNGUS.defaultBlockState(), Blocks.WARPED_ROOTS.defaultBlockState());
            default -> null;
        };
    }

    private void emitBiomeFoliageTable(boolean enableProceduralTrees) {
        List<Holder<Biome>> palette = compiledBiomes.biomePalette();
        int count = Math.max(1, palette.size());
        int sugarCaneId = internBlock(Blocks.SUGAR_CANE.defaultBlockState());
        boolean hasBambooJungle = false;
        if (enableProceduralTrees) {
            for (Holder<Biome> holder : palette) {
                if ("bamboo_jungle".equals(holder.unwrapKey().map(k -> k.identifier().getPath()).orElse(""))) {
                    hasBambooJungle = true;
                    break;
                }
            }
        }
        int bambooStemId = hasBambooJungle ? internBlock(matureBambooState(BambooLeaves.NONE)) : BLOCK_ID_AIR;
        int bambooSmallId = hasBambooJungle ? internBlock(matureBambooState(BambooLeaves.SMALL)) : BLOCK_ID_AIR;
        int bambooLargeId = hasBambooJungle ? internBlock(matureBambooState(BambooLeaves.LARGE)) : BLOCK_ID_AIR;
        helpers.append("const uint BLOCK_SUGAR_CANE = ").append(sugarCaneId).append("u;\n");
        helpers.append("const uint BLOCK_BAMBOO_STEM = ").append(bambooStemId).append("u;\n");
        helpers.append("const uint BLOCK_BAMBOO_SMALL = ").append(bambooSmallId).append("u;\n");
        helpers.append("const uint BLOCK_BAMBOO_LARGE = ").append(bambooLargeId).append("u;\n");
        helpers.append("const uvec4 BIOME_FOLIAGE_CFG[").append(count).append("] = uvec4[](");
        if (palette.isEmpty()) {
            helpers.append("uvec4(0u)");
        } else {
            for (int i = 0; i < palette.size(); i++) {
                if (i > 0) helpers.append(", ");
                FoliageSpec spec = null;
                if (enableProceduralTrees) {
                    String path = palette.get(i).unwrapKey()
                            .map(k -> k.identifier().getPath())
                            .orElse("");
                    spec = foliageSpecForBiome(path);
                }
                if (spec == null) {
                    helpers.append("uvec4(0u)");
                } else {
                    int pId = internBlock(spec.primary());
                    int tId = internBlock(spec.tall());
                    int f1Id = internBlock(spec.flower1());
                    int f2Id = internBlock(spec.flower2());
                    int packedRates = (spec.grassChance() & 0xFF)
                            | ((spec.flowerChance() & 0xFF) << 8)
                            | ((spec.tallChance() & 0xFF) << 16);
                    int packedPrimary = (pId & 0xFFFF) | ((tId & 0xFFFF) << 16);
                    int packedFlowers = (f1Id & 0xFFFF) | ((f2Id & 0xFFFF) << 16);
                    helpers.append("uvec4(")
                            .append(spec.style()).append("u, ")
                            .append(Integer.toUnsignedString(packedRates)).append("u, ")
                            .append(Integer.toUnsignedString(packedPrimary)).append("u, ")
                            .append(Integer.toUnsignedString(packedFlowers)).append("u)");
                }
            }
        }
        helpers.append(");\n");
        helpers.append("uvec4 getBiomeFoliageCfg(uint biomeId) {\n");
        helpers.append("    return BIOME_FOLIAGE_CFG[min(biomeId, ").append(count - 1).append("u)];\n");
        helpers.append("}\n");
    }

    private record AquaticSpec(int seagrassChance, int tallChance, int kelpChance, int flags) {}

    private static AquaticSpec aquaticSpecForBiome(String path) {
        return switch (path) {
            case "warm_ocean" -> new AquaticSpec(165, 90, 0, 1); // seagrass + warm-ocean coral reefs
            case "lukewarm_ocean", "deep_lukewarm_ocean" -> new AquaticSpec(150, 90, 72, 0);
            case "ocean", "deep_ocean" -> new AquaticSpec(122, 76, 56, 0);
            case "cold_ocean", "deep_cold_ocean" -> new AquaticSpec(108, 64, 92, 0);
            case "frozen_ocean", "deep_frozen_ocean" -> new AquaticSpec(32, 24, 0, 0);
            case "river" -> new AquaticSpec(84, 38, 0, 0);
            case "swamp" -> new AquaticSpec(115, 52, 0, 2); // bit 1 = swamp lily pads
            case "mangrove_swamp" -> new AquaticSpec(115, 52, 0, 0);
            default -> null;
        };
    }

    private void emitBiomeAquaticTable(boolean enableAquatic) {
        List<Holder<Biome>> palette = compiledBiomes.biomePalette();
        int count = Math.max(1, palette.size());
        int seagrassId = enableAquatic ? internBlock(Blocks.SEAGRASS.defaultBlockState()) : BLOCK_ID_AIR;
        int tallSeagrassId = enableAquatic ? internBlock(displayState(Blocks.TALL_SEAGRASS)) : BLOCK_ID_AIR;
        int kelpId = enableAquatic ? internBlock(Blocks.KELP.defaultBlockState()) : BLOCK_ID_AIR;
        int kelpPlantId = enableAquatic ? internBlock(Blocks.KELP_PLANT.defaultBlockState()) : BLOCK_ID_AIR;
        int lilyPadId = enableAquatic ? internBlock(Blocks.LILY_PAD.defaultBlockState()) : BLOCK_ID_AIR;
        int[] coralIds = enableAquatic ? new int[]{
                internBlock(Blocks.TUBE_CORAL_BLOCK.defaultBlockState()),
                internBlock(Blocks.BRAIN_CORAL_BLOCK.defaultBlockState()),
                internBlock(Blocks.BUBBLE_CORAL_BLOCK.defaultBlockState()),
                internBlock(Blocks.FIRE_CORAL_BLOCK.defaultBlockState()),
                internBlock(Blocks.HORN_CORAL_BLOCK.defaultBlockState())
        } : new int[]{0, 0, 0, 0, 0};

        // Vanilla kelp_cold / kelp_warm use NoiseBasedCountPlacement(noise_factor=80.0) on Biome.BIOME_INFO_NOISE
        NoiseLayerTable.NoiseStackRef kelpNoiseRef = registerNoise(
                "biome_info_kelp80", Biome.BIOME_INFO_NOISE, 1.0 / 80.0, 0.0);
        helpers.append("float evalKelpDensityNoise(float lx, float lz) {\n");
        helpers.append("    return ").append(kelpNoiseRef.glslFuncName()).append("(")
                .append(kelpNoiseRef.firstOctaveIndex()).append(", ")
                .append(kelpNoiseRef.octaveCount()).append(", lx, 0.0, lz);\n");
        helpers.append("}\n");

        helpers.append("const uint BLOCK_SEAGRASS = ").append(seagrassId).append("u;\n");
        helpers.append("const uint BLOCK_TALL_SEAGRASS = ").append(tallSeagrassId).append("u;\n");
        helpers.append("const uint BLOCK_KELP = ").append(kelpId).append("u;\n");
        helpers.append("const uint BLOCK_KELP_PLANT = ").append(kelpPlantId).append("u;\n");
        helpers.append("const uint BLOCK_LILY_PAD = ").append(lilyPadId).append("u;\n");
        helpers.append("const uint BLOCK_CORALS[5] = uint[](")
                .append(coralIds[0]).append("u, ")
                .append(coralIds[1]).append("u, ")
                .append(coralIds[2]).append("u, ")
                .append(coralIds[3]).append("u, ")
                .append(coralIds[4]).append("u);\n");

        helpers.append("const uint BIOME_AQUATIC_CFG[").append(count).append("] = uint[](");
        if (palette.isEmpty()) {
            helpers.append("0u");
        } else {
            for (int i = 0; i < palette.size(); i++) {
                if (i > 0) helpers.append(", ");
                AquaticSpec spec = null;
                if (enableAquatic) {
                    String path = palette.get(i).unwrapKey()
                            .map(k -> k.identifier().getPath())
                            .orElse("");
                    spec = aquaticSpecForBiome(path);
                }
                if (spec == null) {
                    helpers.append("0u");
                } else {
                    int packed = (spec.seagrassChance() & 0xFF)
                            | ((spec.tallChance() & 0xFF) << 8)
                            | ((spec.kelpChance() & 0xFF) << 16)
                            | ((spec.flags() & 0xFF) << 24);
                    helpers.append(Integer.toUnsignedString(packed)).append("u");
                }
            }
        }
        helpers.append(");\n");
        helpers.append("uint getBiomeAquaticCfg(uint biomeId) {\n");
        helpers.append("    return BIOME_AQUATIC_CFG[min(biomeId, ").append(count - 1).append("u)];\n");
        helpers.append("}\n");
    }

    private static int classifySoilKind(BlockState state) {
        if (state.is(Blocks.GRASS_BLOCK) || state.is(Blocks.DIRT) || state.is(Blocks.COARSE_DIRT)
                || state.is(Blocks.PODZOL) || state.is(Blocks.ROOTED_DIRT) || state.is(Blocks.MUD)
                || state.is(Blocks.MOSS_BLOCK) || state.is(Blocks.PALE_MOSS_BLOCK) || state.is(Blocks.SNOW_BLOCK)) {
            return 1; // Overworld tree soil
        }
        if (state.is(Blocks.SAND) || state.is(Blocks.RED_SAND)) {
            return 2; // Desert sand (cactus)
        }
        if (state.is(Blocks.MYCELIUM)) {
            return 3; // Mushroom island mycelium
        }
        if (state.is(Blocks.CRIMSON_NYLIUM)) {
            return 4; // Nether crimson nylium
        }
        if (state.is(Blocks.WARPED_NYLIUM)) {
            return 5; // Nether warped nylium
        }
        if (state.is(Blocks.PACKED_ICE) || state.is(Blocks.ICE) || state.is(Blocks.BLUE_ICE)) {
            return 6; // Ice spikes / frozen surface
        }
        return 0;
    }

    private void emitBlockMetadataTables() {
        int count = Math.max(1, blockPalette.size());
        helpers.append("const uint BLOCK_LIGHT_EMISSION[").append(count).append("] = uint[](");
        for (int i = 0; i < blockPalette.size(); i++) {
            if (i > 0) helpers.append(", ");
            int emission = Math.max(0, Math.min(15, blockPalette.get(i).getLightEmission()));
            helpers.append(emission).append("u");
        }
        helpers.append(");\n");
        helpers.append("uint getBlockLightEmission(uint blk) {\n");
        helpers.append("    return BLOCK_LIGHT_EMISSION[min(blk, ").append(count - 1).append("u)];\n");
        helpers.append("}\n");

        helpers.append("const uint BLOCK_SOIL_KIND[").append(count).append("] = uint[](");
        for (int i = 0; i < blockPalette.size(); i++) {
            if (i > 0) helpers.append(", ");
            helpers.append(classifySoilKind(blockPalette.get(i))).append("u");
        }
        helpers.append(");\n");
        helpers.append("uint getSoilKind(uint blk) {\n");
        helpers.append("    return BLOCK_SOIL_KIND[min(blk, ").append(count - 1).append("u)];\n");
        helpers.append("}\n");

        helpers.append("const uint BLOCK_DISK_CLASS[").append(count).append("] = uint[](");
        for (int i = 0; i < blockPalette.size(); i++) {
            if (i > 0) helpers.append(", ");
            helpers.append(DeterministicFeatureCompiler.classifyDiskBlockClass(blockPalette.get(i))).append("u");
        }
        helpers.append(");\n");
        helpers.append("uint getBlockDiskClass(uint blk) {\n");
        helpers.append("    return BLOCK_DISK_CLASS[min(blk, ").append(count - 1).append("u)];\n");
        helpers.append("}\n");
    }

    private void emitBiomeTempHelper() {
        float[] temps = compiledBiomes.biomeBaseTemps();
        boolean[] hasPrecip = compiledBiomes.biomeHasPrecipitation();
        boolean[] frozenMod = compiledBiomes.biomeIsFrozenModifier();
        int count = Math.max(1, temps.length);

        NoiseLayerTable.NoiseStackRef tempNoiseRef = registerNoise(
                "biome_temp", NoiseReflector.getBiomeTemperatureNoise(), 1.0 / 8.0, 0.0);
        NoiseLayerTable.NoiseStackRef frozenTempRef = registerNoise(
                "biome_frozen_temp", Biome.FROZEN_TEMPERATURE_NOISE, 0.05, 0.0);
        NoiseLayerTable.NoiseStackRef biomeInfo02Ref = registerNoise(
                "biome_info_02", Biome.BIOME_INFO_NOISE, 0.2, 0.0);
        NoiseLayerTable.NoiseStackRef biomeInfo009Ref = registerNoise(
                "biome_info_009", Biome.BIOME_INFO_NOISE, 0.09, 0.0);

        helpers.append("const float BIOME_BASE_TEMP[").append(count).append("] = float[](");
        if (temps.length == 0) {
            helpers.append("0.5");
        } else {
            for (int i = 0; i < temps.length; i++) {
                if (i > 0) helpers.append(", ");
                helpers.append(DensityGlslCompiler.fmtFloat(temps[i]));
            }
        }
        helpers.append(");\n");

        helpers.append("const uint BIOME_CLIMATE_FLAGS[").append(count).append("] = uint[](");
        if (temps.length == 0) {
            helpers.append("0u");
        } else {
            for (int i = 0; i < temps.length; i++) {
                if (i > 0) helpers.append(", ");
                int flags = (hasPrecip[i] ? 1 : 0) | (frozenMod[i] ? 2 : 0);
                helpers.append(flags).append("u");
            }
        }
        helpers.append(");\n");

        // Exact Minecraft 26.4 Biome.getHeightAdjustedTemperature(BlockPos, seaLevel)
        helpers.append("float getHeightAdjustedTemperature(float lx, float lz, uint biomeId, int wy) {\n");
        helpers.append("    uint idx = min(biomeId, ").append(count - 1).append("u);\n");
        helpers.append("    float baseT = BIOME_BASE_TEMP[idx];\n");
        helpers.append("    uint cflags = BIOME_CLIMATE_FLAGS[idx];\n");
        helpers.append("    if ((cflags & 2u) != 0u) {\n");
        helpers.append("        float d0 = ").append(frozenTempRef.glslFuncName()).append("(").append(frozenTempRef.firstOctaveIndex()).append(", ")
                .append(frozenTempRef.octaveCount()).append(", lx, 0.0, lz) * 7.0;\n");
        helpers.append("        float d1 = ").append(biomeInfo02Ref.glslFuncName()).append("(").append(biomeInfo02Ref.firstOctaveIndex()).append(", ")
                .append(biomeInfo02Ref.octaveCount()).append(", lx, 0.0, lz);\n");
        helpers.append("        if (d0 + d1 < 0.3) {\n");
        helpers.append("            float d2 = ").append(biomeInfo009Ref.glslFuncName()).append("(").append(biomeInfo009Ref.firstOctaveIndex()).append(", ")
                .append(biomeInfo009Ref.octaveCount()).append(", lx, 0.0, lz);\n");
        helpers.append("            if (d2 < 0.8) {\n");
        helpers.append("                baseT = 0.2;\n");
        helpers.append("            }\n");
        helpers.append("        }\n");
        helpers.append("    }\n");
        helpers.append("    int snowBaseY = SEA_LEVEL + 17;\n");
        helpers.append("    if (wy > snowBaseY) {\n");
        helpers.append("        float tn = ").append(tempNoiseRef.glslFuncName()).append("(").append(tempNoiseRef.firstOctaveIndex()).append(", ")
                .append(tempNoiseRef.octaveCount()).append(", lx, 0.0, lz) * 8.0;\n");
        helpers.append("        return baseT - (tn + float(wy - snowBaseY)) * 0.05 / 40.0;\n");
        helpers.append("    }\n");
        helpers.append("    return baseT;\n");
        helpers.append("}\n");

        helpers.append("bool isColdEnoughToSnow(float lx, float lz, uint biomeId, int wy) {\n");
        helpers.append("    return getHeightAdjustedTemperature(lx, lz, biomeId, wy) < 0.15;\n");
        helpers.append("}\n");

        helpers.append("bool shouldSnowAt(float lx, float lz, uint biomeId, int wy) {\n");
        helpers.append("    uint idx = min(biomeId, ").append(count - 1).append("u);\n");
        helpers.append("    if ((BIOME_CLIMATE_FLAGS[idx] & 1u) == 0u) return false;\n");
        helpers.append("    return getHeightAdjustedTemperature(lx, lz, biomeId, wy) < 0.15;\n");
        helpers.append("}\n");
    }

    /**
     * Compiles exact vanilla MC 26.4 {@code SurfaceExtensions.extendFrozenOcean} noises
     * ({@code ICEBERG_SURFACE}, {@code ICEBERG_PILLAR}, {@code ICEBERG_PILLAR_ROOF}) so Frozen Oceans
     * generate real seed-exact broad flat-topped vanilla icebergs at every detail level.
     */
    private void emitFrozenOceanExtensionHelpers(boolean enableIcebergs) {
        boolean hasFrozenOcean = false;
        if (enableIcebergs) {
            for (Holder<Biome> holder : compiledBiomes.biomePalette()) {
                String path = holder.unwrapKey().map(k -> k.identifier().getPath()).orElse("");
                if ("frozen_ocean".equals(path) || "deep_frozen_ocean".equals(path)) {
                    hasFrozenOcean = true;
                    break;
                }
            }
        }
        if (!hasFrozenOcean) {
            helpers.append("const bool HAS_FROZEN_OCEAN_EXT = false;\n");
            helpers.append("const uint BLOCK_PACKED_ICE = 0u;\n");
            helpers.append("float evalIcebergSurface(float lx, float lz) { return 0.0; }\n");
            helpers.append("float evalIcebergPillar(float lx, float lz) { return 0.0; }\n");
            helpers.append("float evalIcebergPillarRoof(float lx, float lz) { return 0.0; }\n");
            return;
        }

        int packedIceId = internBlock(Blocks.PACKED_ICE.defaultBlockState());
        NoiseLayerTable.NoiseStackRef surfRef = registerNoise(
                "ext_berg_surface", randomState.getOrCreateNoise(Noises.ICEBERG_SURFACE), 1.0, 0.0);
        NoiseLayerTable.NoiseStackRef pillarRef = registerNoise(
                "ext_berg_pillar", randomState.getOrCreateNoise(Noises.ICEBERG_PILLAR), 1.28, 0.0);
        NoiseLayerTable.NoiseStackRef roofRef = registerNoise(
                "ext_berg_roof", randomState.getOrCreateNoise(Noises.ICEBERG_PILLAR_ROOF), 1.17, 0.0);

        helpers.append("const bool HAS_FROZEN_OCEAN_EXT = true;\n");
        helpers.append("const uint BLOCK_PACKED_ICE = ").append(packedIceId).append("u;\n");
        helpers.append("float evalIcebergSurface(float lx, float lz) {\n");
        helpers.append("    return ").append(surfRef.glslFuncName()).append("(").append(surfRef.firstOctaveIndex()).append(", ")
                .append(surfRef.octaveCount()).append(", lx, 0.0, lz);\n");
        helpers.append("}\n");
        helpers.append("float evalIcebergPillar(float lx, float lz) {\n");
        helpers.append("    return ").append(pillarRef.glslFuncName()).append("(").append(pillarRef.firstOctaveIndex()).append(", ")
                .append(pillarRef.octaveCount()).append(", lx, 0.0, lz);\n");
        helpers.append("}\n");
        helpers.append("float evalIcebergPillarRoof(float lx, float lz) {\n");
        helpers.append("    return ").append(roofRef.glslFuncName()).append("(").append(roofRef.firstOctaveIndex()).append(", ")
                .append(roofRef.octaveCount()).append(", lx, 0.0, lz);\n");
        helpers.append("}\n");
    }

    private static BlockState inferDefaultSolidBlock(MaterialRule rawRule) {
        if (rawRule == null) {
            return null;
        }
        MaterialRule rule = unwrapRule(rawRule);
        if (rule instanceof BlockRule br) {
            BlockState st = br.resultState();
            return (st != null && !st.isAir()) ? st : null;
        }
        if (rule instanceof SequenceRule sr) {
            List<MaterialRule> seq = sr.sequence();
            for (int i = seq.size() - 1; i >= 0; i--) {
                BlockState nested = inferDefaultSolidBlock(seq.get(i));
                if (nested != null && !nested.isAir()) {
                    return nested;
                }
            }
        }
        return null;
    }

    /**
     * Emits MaterialRule directly as clean early-return statements inside evalMaterialBlock.
     * Returns true if this rule unconditionally returns (dead-code eliminates trailing rules).
     */
    private boolean emitRuleStatements(MaterialRule rawRule, StringBuilder out, String indent) {
        MaterialRule rule = unwrapRule(rawRule);
        if (rule instanceof OreVeinRule) {
            return false;
        }
        if (rule instanceof BlockRule br) {
            int id = internBlock(br.resultState());
            out.append(indent).append("return ").append(id).append("u;\n");
            return true;
        }
        if (rule instanceof BandlandsRule) {
            out.append(indent).append("return evalClayBand(lx, lz, wy);\n");
            return true;
        }
        if (rule instanceof ConditionRule cr) {
            String condExpr = compileCondition(cr.ifTrue());
            if ("false".equals(condExpr)) {
                return false;
            }
            if ("true".equals(condExpr)) {
                return emitRuleStatements(cr.thenRun(), out, indent);
            }
            StringBuilder inner = new StringBuilder();
            emitRuleStatements(cr.thenRun(), inner, indent + "    ");
            if (inner.isEmpty()) {
                return false;
            }
            out.append(indent).append("if (").append(condExpr).append(") {\n");
            out.append(inner);
            out.append(indent).append("}\n");
            return false;
        }
        if (rule instanceof SequenceRule sr) {
            for (MaterialRule child : sr.sequence()) {
                if (emitRuleStatements(child, out, indent)) {
                    return true;
                }
            }
            return false;
        }
        return false;
    }

    private String compileCondition(MaterialCondition rawCond) {
        MaterialCondition cond = unwrapCondition(rawCond);

        if (cond instanceof NotCondition nc) {
            String inner = compileCondition(nc.target());
            if ("true".equals(inner)) return "false";
            if ("false".equals(inner)) return "true";
            return "(!" + inner + ")";
        } else if (cond instanceof BiomeCondition bc) {
            List<Integer> matchedIds = new ArrayList<>();
            List<Holder<Biome>> palette = compiledBiomes.biomePalette();
            for (int i = 0; i < palette.size(); i++) {
                if (bc.biomes().contains(palette.get(i))) {
                    matchedIds.add(i);
                }
            }
            if (matchedIds.isEmpty()) {
                return "false";
            }
            if (matchedIds.size() == palette.size()) {
                return "true";
            }
            if (matchedIds.size() == 1) {
                return "(biomeId == " + matchedIds.get(0) + "u)";
            }
            // Pack biome IDs < 128 into a 128-bit uvec4 bitmask (2 bitwise ALU ops instead of long || chains!)
            int[] mask = new int[4];
            List<Integer> overflowIds = null;
            boolean hasMaskBits = false;
            for (int id : matchedIds) {
                if (id < 128) {
                    mask[id >>> 5] |= (1 << (id & 31));
                    hasMaskBits = true;
                } else {
                    if (overflowIds == null) overflowIds = new ArrayList<>();
                    overflowIds.add(id);
                }
            }
            StringBuilder sb = new StringBuilder("(");
            boolean needOr = false;
            if (hasMaskBits) {
                sb.append("matchBiomeMask(biomeId, uvec4(")
                        .append(Integer.toUnsignedString(mask[0])).append("u, ")
                        .append(Integer.toUnsignedString(mask[1])).append("u, ")
                        .append(Integer.toUnsignedString(mask[2])).append("u, ")
                        .append(Integer.toUnsignedString(mask[3])).append("u))");
                needOr = true;
            }
            if (overflowIds != null) {
                for (int id : overflowIds) {
                    if (needOr) sb.append(" || ");
                    sb.append("biomeId == ").append(id).append("u");
                    needOr = true;
                }
            }
            sb.append(")");
            return sb.toString();
        } else if (cond instanceof YCondition yc) {
            int anchorY = yc.anchor().resolveY(verticalAnchors);
            String lhs = yc.addStoneDepth() ? "(wy + stoneDepthAbove)" : "wy";
            String rhs = yc.surfaceDepthMultiplier() == 0
                    ? Integer.toString(anchorY)
                    : "(" + anchorY + " + surfaceDepth * " + yc.surfaceDepthMultiplier() + ")";
            return "(" + lhs + " >= " + rhs + ")";
        } else if (cond instanceof StoneDepthCondition sdc) {
            String depthVar = (sdc.surfaceType() == CaveSurface.FLOOR) ? "stoneDepthAbove" : "stoneDepthBelow";
            StringBuilder rhs = new StringBuilder();
            rhs.append(1 + sdc.offset());
            if (sdc.addSurfaceDepth()) {
                rhs.append(" + surfaceDepth");
            }
            if (sdc.secondaryDepthRange() > 0) {
                rhs.append(" + int(((surfaceSecondary + 1.0) * 0.5) * ")
                        .append(DensityGlslCompiler.fmtFloat(sdc.secondaryDepthRange())).append(")");
            }
            return "(" + depthVar + " <= (" + rhs + "))";
        } else if (cond instanceof WaterCondition wc) {
            String lhs = wc.addStoneDepth() ? "(wy + stoneDepthAbove)" : "wy";
            String rhs = "(waterHeight + " + wc.offset()
                    + (wc.surfaceDepthMultiplier() != 0 ? " + surfaceDepth * " + wc.surfaceDepthMultiplier() : "")
                    + ")";
            return "(waterHeight == -2147483648 || " + lhs + " >= " + rhs + ")";
        } else if (cond instanceof VerticalGradientCondition vgc) {
            int trueY = vgc.trueAtAndBelow().resolveY(verticalAnchors);
            int falseY = vgc.falseAtAndAbove().resolveY(verticalAnchors);
            int salt = vgc.randomName().toString().hashCode();
            if (trueY == falseY) {
                return "(wy <= " + trueY + ")";
            }
            return "verticalGradient(wx, wy, wz, " + trueY + ", " + falseY + ", " + Integer.toUnsignedString(salt) + "u)";
        } else if (cond instanceof NoiseThresholdCondition ntc) {
            ResourceKey<NormalNoise> key = ntc.noise();
            if (!ntc.is3d() && Noises.SURFACE.equals(key)) {
                return "inRange(surfaceNoiseVal, " + DensityGlslCompiler.fmtFloat((float) ntc.minThreshold())
                        + ", " + DensityGlslCompiler.fmtFloat((float) ntc.maxThreshold()) + ")";
            }
            if (!ntc.is3d() && Noises.SURFACE_SECONDARY.equals(key)) {
                return "inRange(surfaceSecondary, " + DensityGlslCompiler.fmtFloat((float) ntc.minThreshold())
                        + ", " + DensityGlslCompiler.fmtFloat((float) ntc.maxThreshold()) + ")";
            }
            Noise noise = randomState.getOrCreateNoise(key);
            NoiseLayerTable.NoiseStackRef ref = registerNoise(
                    "mat_nt_" + key.identifier().getPath(),
                    noise,
                    1.0,
                    ntc.is3d() ? 1.0 : 0.0
            );
            String call = ntc.is3d()
                    ? ref.glslFuncName() + "(" + ref.firstOctaveIndex() + ", " + ref.octaveCount() + ", lx, float(wy), lz)"
                    : ref.glslFuncName() + "(" + ref.firstOctaveIndex() + ", " + ref.octaveCount() + ", lx, 0.0, lz)";
            return "inRange(" + call + ", " + DensityGlslCompiler.fmtFloat((float) ntc.minThreshold())
                    + ", " + DensityGlslCompiler.fmtFloat((float) ntc.maxThreshold()) + ")";
        } else if (cond instanceof AbovePreliminarySurfaceCondition) {
            // Exact MC 26.4 MaterialRuleContext.getMinSurfaceLevel(): floor(prelimSurface) + surfaceDepth - 8
            return "(wy >= (prelimSurface + surfaceDepth - 8))";
        } else if (cond instanceof SteepCondition) {
            return "isSteep";
        } else if (cond instanceof TemperatureCondition) {
            return "isColdEnoughToSnow(lx, lz, biomeId, wy)";
        } else if (cond instanceof HoleCondition) {
            return "(surfaceDepth <= 0)";
        }
        return "false";
    }

    private NoiseLayerTable.NoiseStackRef registerNoise(String hint, Noise noise, double xzScale, double yScale) {
        String key = hint + ":" + System.identityHashCode(noise) + ":" + xzScale + ":" + yScale;
        NoiseLayerTable.NoiseStackRef existing = noiseCache.get(key);
        if (existing != null) {
            return existing;
        }
        NoiseLayerTable.AxisMapping mapping = (yScale == 0.0)
                ? NoiseLayerTable.AxisMapping.XZ0
                : NoiseLayerTable.AxisMapping.XYZ;
        NoiseLayerTable.NoiseStackRef ref = noiseTable.registerNoise(noise, xzScale, yScale, mapping);
        noiseCache.put(key, ref);
        return ref;
    }

    private int internBlock(BlockState state) {
        Integer existing = blockToId.get(state);
        if (existing != null) {
            return existing;
        }
        int id = blockPalette.size();
        blockPalette.add(state);
        blockToId.put(state, id);
        return id;
    }

    private static MaterialRule unwrapRule(MaterialRule rule) {
        while (rule instanceof MaterialRule.HolderHolder hh) {
            rule = hh.holder().value();
        }
        return rule;
    }

    private static MaterialCondition unwrapCondition(MaterialCondition cond) {
        while (cond instanceof MaterialCondition.HolderHolder hh) {
            cond = hh.holder().value();
        }
        return cond;
    }
}
