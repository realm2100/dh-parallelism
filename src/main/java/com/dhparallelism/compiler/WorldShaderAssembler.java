package com.dhparallelism.compiler;

import com.dhparallelism.config.DhParallelismConfig;

import net.minecraft.core.HolderLookup;
import net.minecraft.world.level.biome.BiomeSource;
import net.minecraft.world.level.levelgen.NoiseGeneratorSettings;
import net.minecraft.world.level.levelgen.NoiseSettings;
import net.minecraft.world.level.levelgen.RandomState;
import net.minecraft.world.level.levelgen.structure.templatesystem.StructureTemplateManager;

/**
 * Assembles the complete GLSL 450 Vulkan compute shader for a Minecraft 26.4 dimension from its
 * live NoiseRouter, BiomeSource, and MaterialRule.
 */
public final class WorldShaderAssembler {
    /** Compute workgroup size (8x8 = 64 threads per workgroup). */
    public static final int WORKGROUP_SIZE = 8;
    /** Maximum independent LOD tiles batched in a single Vulkan compute dispatch. */
    public static final int MAX_BATCH_TILES = 16;
    /** Header ints for default LOD shader: 4 scalar ints + MAX_BATCH_TILES * 4 ivec4 tileMeta ints = 68 ints. */
    public static final int PARAMS_HEADER_INTS = 4 + MAX_BATCH_TILES * 4;

    public static int paramsHeaderInts(int maxBatchTiles) {
        return 4 + maxBatchTiles * 4;
    }

    public record CompiledDimensionShader(
            String glslSource,
            NoiseLayerTable noiseTable,
            BiomeTreeCompiler.CompiledBiomes biomes,
            MaterialRuleGlslCompiler.CompiledMaterials materials,
            RavineCarverPlanner.CompiledRavines ravines,
            int minY,
            int height,
            int seaLevel,
            boolean hasSkyLight,
            boolean hasCeiling,
            int maxRunsPerColumn,
            int maxBatchTiles,
            String coarseGlslSource,
            int coarseMaxRunsPerColumn
    ) {
        public CompiledDimensionShader(
                String glslSource,
                NoiseLayerTable noiseTable,
                BiomeTreeCompiler.CompiledBiomes biomes,
                MaterialRuleGlslCompiler.CompiledMaterials materials,
                RavineCarverPlanner.CompiledRavines ravines,
                int minY,
                int height,
                int seaLevel,
                boolean hasSkyLight,
                boolean hasCeiling,
                int maxRunsPerColumn,
                int maxBatchTiles
        ) {
            this(glslSource, noiseTable, biomes, materials, ravines,
                    minY, height, seaLevel, hasSkyLight, hasCeiling,
                    maxRunsPerColumn, maxBatchTiles, null, maxRunsPerColumn);
        }

        public boolean hasCoarseShader() {
            return coarseGlslSource != null && !coarseGlslSource.isEmpty();
        }

        public int[] coarseStructureAtlasData() {
            var lm = materials.landmarks();
            return lm != null ? lm.atlasData() : null;
        }

        public int coarseMaxStructurePieceInts() {
            return hasLandmarks() ? materials.landmarks().maxDispatchPieceInts() : 0;
        }
        public EndCityStructureCompiler.CompiledEndCities endCities() {
            return materials.endCities();
        }

        public boolean hasEndCities() {
            return materials.endCities() != null;
        }

        public LandmarkStructureCompiler.CompiledLandmarks landmarks() {
            return materials.landmarks();
        }

        public boolean hasLandmarks() {
            return materials.landmarks() != null;
        }

        public boolean hasRavines() {
            return ravines != null;
        }

        public int ravineDataBaseInts() {
            return hasLandmarks() ? materials.landmarks().maxDispatchPieceInts() : 0;
        }

        public int[] structureAtlasData() {
            var lm = materials.landmarks();
            if (lm != null) {
                return lm.atlasData();
            }
            return ravines != null ? new int[]{0} : null;
        }

        public int maxStructurePieceInts() {
            int lmInts = hasLandmarks() ? materials.landmarks().maxDispatchPieceInts() : 0;
            int ravInts = ravines != null ? RavineCarverPlanner.maxDispatchRavineInts(maxBatchTiles) : 0;
            return lmInts + ravInts;
        }

        public int paramsHeaderInts() {
            return WorldShaderAssembler.paramsHeaderInts(maxBatchTiles);
        }

        public int paramsBufferInts() {
            int octs = Math.max(1, noiseTable.getOctaveCount());
            return paramsHeaderInts() + maxBatchTiles * octs * 4;
        }
    }

    private WorldShaderAssembler() {}

    public static CompiledDimensionShader assemble(
            NoiseGeneratorSettings settings,
            RandomState randomState,
            BiomeSource biomeSource,
            boolean hasSkyLight,
            boolean hasCeiling,
            DhParallelismConfig config
    ) {
        return assemble(settings, randomState, biomeSource, hasSkyLight, hasCeiling, config, null);
    }

    public static CompiledDimensionShader assemble(
            NoiseGeneratorSettings settings,
            RandomState randomState,
            BiomeSource biomeSource,
            boolean hasSkyLight,
            boolean hasCeiling,
            DhParallelismConfig config,
            StructureTemplateManager templateManager
    ) {
        return assemble(settings, randomState, biomeSource, hasSkyLight, hasCeiling, config, null, templateManager);
    }

    public static CompiledDimensionShader assemble(
            NoiseGeneratorSettings settings,
            RandomState randomState,
            BiomeSource biomeSource,
            boolean hasSkyLight,
            boolean hasCeiling,
            DhParallelismConfig config,
            HolderLookup.Provider registryAccess,
            StructureTemplateManager templateManager
    ) {
        boolean anyStructEnabled = config.enableOverworldStructures
                || config.enableVillageStructures
                || config.enableNetherStructures
                || config.enableEndStructures;
        return assemble(
                settings,
                randomState,
                biomeSource,
                hasSkyLight,
                hasCeiling,
                DhParallelismConfig.VERTICAL_SAMPLE_STEP,
                DhParallelismConfig.MAX_RUNS_PER_COLUMN,
                MAX_BATCH_TILES,
                true,
                true,
                config.enableProceduralTrees,
                config.enableSnowAndIce,
                config.enableSurfaceFoliage,
                config.enableSurfaceLakes,
                config.enableSurfaceRavines,
                anyStructEnabled,
                registryAccess,
                templateManager,
                true,
                true
        );
    }

    public static CompiledDimensionShader assemble(
            NoiseGeneratorSettings settings,
            RandomState randomState,
            BiomeSource biomeSource,
            boolean hasSkyLight,
            boolean hasCeiling,
            int stepY,
            int maxRuns,
            int maxBatchTiles,
            boolean enableMaterialRules,
            boolean enableSeaLevelFluid,
            boolean enableProceduralTrees,
            boolean enableSnowAndIce,
            boolean enableSurfaceFoliage,
            boolean computeSteep,
            boolean isLodShader
    ) {
        return assemble(
                settings, randomState, biomeSource, hasSkyLight, hasCeiling,
                stepY, maxRuns, maxBatchTiles,
                enableMaterialRules, enableSeaLevelFluid, enableProceduralTrees,
                enableSnowAndIce, enableSurfaceFoliage, true, null, null,
                computeSteep, isLodShader
        );
    }

    public static CompiledDimensionShader assemble(
            NoiseGeneratorSettings settings,
            RandomState randomState,
            BiomeSource biomeSource,
            boolean hasSkyLight,
            boolean hasCeiling,
            int stepY,
            int maxRuns,
            int maxBatchTiles,
            boolean enableMaterialRules,
            boolean enableSeaLevelFluid,
            boolean enableProceduralTrees,
            boolean enableSnowAndIce,
            boolean enableSurfaceFoliage,
            boolean enableStructures,
            StructureTemplateManager templateManager,
            boolean computeSteep,
            boolean isLodShader
    ) {
        return assemble(
                settings, randomState, biomeSource, hasSkyLight, hasCeiling,
                stepY, maxRuns, maxBatchTiles,
                enableMaterialRules, enableSeaLevelFluid, enableProceduralTrees,
                enableSnowAndIce, enableSurfaceFoliage, enableStructures, null, templateManager,
                computeSteep, isLodShader
        );
    }

    public static CompiledDimensionShader assemble(
            NoiseGeneratorSettings settings,
            RandomState randomState,
            BiomeSource biomeSource,
            boolean hasSkyLight,
            boolean hasCeiling,
            int stepY,
            int maxRuns,
            int maxBatchTiles,
            boolean enableMaterialRules,
            boolean enableSeaLevelFluid,
            boolean enableProceduralTrees,
            boolean enableSnowAndIce,
            boolean enableSurfaceFoliage,
            boolean enableStructures,
            HolderLookup.Provider registryAccess,
            StructureTemplateManager templateManager,
            boolean computeSteep,
            boolean isLodShader
    ) {
        return assemble(
                settings, randomState, biomeSource, hasSkyLight, hasCeiling,
                stepY, maxRuns, maxBatchTiles,
                enableMaterialRules, enableSeaLevelFluid, enableProceduralTrees,
                enableSnowAndIce, enableSurfaceFoliage,
                isLodShader && (enableProceduralTrees || maxBatchTiles == MAX_BATCH_TILES),
                isLodShader && (enableProceduralTrees || maxBatchTiles == MAX_BATCH_TILES),
                enableStructures, registryAccess, templateManager,
                computeSteep, isLodShader
        );
    }

    public static CompiledDimensionShader assemble(
            NoiseGeneratorSettings settings,
            RandomState randomState,
            BiomeSource biomeSource,
            boolean hasSkyLight,
            boolean hasCeiling,
            int stepY,
            int maxRuns,
            int maxBatchTiles,
            boolean enableMaterialRules,
            boolean enableSeaLevelFluid,
            boolean enableProceduralTrees,
            boolean enableSnowAndIce,
            boolean enableSurfaceFoliage,
            boolean enableSurfaceLakes,
            boolean enableSurfaceRavines,
            boolean enableStructures,
            HolderLookup.Provider registryAccess,
            StructureTemplateManager templateManager,
            boolean computeSteep,
            boolean isLodShader
    ) {
        NoiseSettings ns = settings.noiseSettings();
        int minY = ns.minY();
        int noiseHeight = ns.height();
        int seaLevel = settings.seaLevel();

        NoiseLayerTable noiseTable = new NoiseLayerTable();
        BiomeTreeCompiler.CompiledBiomes biomes = BiomeTreeCompiler.compile(biomeSource);
        boolean isEndLod = isLodShader && biomes.mode() == BiomeTreeCompiler.Mode.THE_END;
        // End terrain noise spans 0..128 while End DimensionType spans 0..256 (End Cities & Ships reach Y=180..220!)
        int height = isEndLod ? Math.max(noiseHeight, 256) : noiseHeight;

        DensityGlslCompiler densityCompiler = new DensityGlslCompiler(randomState, noiseTable);
        DensityGlslCompiler.CompiledRouter router = densityCompiler.compile(settings.noiseRouter());
        boolean compileFeatures = isLodShader && (enableProceduralTrees || enableSurfaceFoliage || enableSurfaceLakes || (maxBatchTiles == MAX_BATCH_TILES));
        boolean compileLandmarks = isLodShader && enableStructures;
        boolean compileRavines = isLodShader && (enableSurfaceRavines || (maxBatchTiles == MAX_BATCH_TILES));
        MaterialRuleGlslCompiler.CompiledMaterials materials = MaterialRuleGlslCompiler.compile(
                settings, randomState, noiseTable, biomeSource, biomes,
                enableMaterialRules,
                compileFeatures,
                isLodShader && (enableSnowAndIce || (maxBatchTiles == MAX_BATCH_TILES)),
                registryAccess,
                templateManager,
                compileLandmarks);
        LandmarkStructureCompiler.CompiledLandmarks landmarks = materials.landmarks();
        RavineCarverPlanner.CompiledRavines ravines = RavineCarverPlanner.compile(
                settings, randomState, biomeSource, biomes, compileRavines);
        boolean hasLandmarks = landmarks != null;
        boolean hasRavines = ravines != null;
        boolean hasDetChorus = materials.deterministicFeatures().hasChorus();
        boolean hasDetLakes = materials.deterministicFeatures().hasLakes();
        boolean hasDetDeltas = materials.deterministicFeatures().hasDeltas();
        int effectiveMaxRuns = isEndLod
                ? Math.max(maxRuns, 48)
                : (hasLandmarks ? Math.max(maxRuns, 24) : maxRuns);

        String fineGlsl = assembleGlslSource(
                router, noiseTable, biomes, materials, landmarks, ravines, randomState.seed(),
                minY, noiseHeight, height, seaLevel, stepY, effectiveMaxRuns, maxBatchTiles,
                hasSkyLight, hasCeiling, enableSeaLevelFluid, enableProceduralTrees,
                enableSnowAndIce, enableSurfaceFoliage, enableSurfaceLakes, enableSurfaceRavines,
                enableStructures, computeSteep, isLodShader,
                true, hasLandmarks, hasRavines, hasDetChorus, hasDetLakes, hasDetDeltas, false
        );

        // Lightweight Coarse shader for Detail 3..20: strips cell-grid, deterministic fine features,
        // lakes, ravines, foliage, and steep-slope overhead (~0.3 KB shared memory vs ~10 KB, lower
        // VGPR pressure, 33-50% smaller output buffer) while keeping 100% Detail 3..20 visual parity.
        String coarseGlsl = null;
        int coarseMaxRuns = effectiveMaxRuns;
        if (isLodShader) {
            coarseMaxRuns = isEndLod
                    ? Math.max(maxRuns, 24)
                    : (hasLandmarks ? Math.max(maxRuns, 16) : Math.min(maxRuns, 12));
            coarseGlsl = assembleGlslSource(
                    router, noiseTable, biomes, materials, landmarks, null, randomState.seed(),
                    minY, noiseHeight, height, seaLevel, stepY, coarseMaxRuns, maxBatchTiles,
                    hasSkyLight, hasCeiling, enableSeaLevelFluid, enableProceduralTrees,
                    enableSnowAndIce, false, false, false,
                    enableStructures, false, true,
                    false, hasLandmarks, false, false, false, false, true
            );
        }

        return new CompiledDimensionShader(
                fineGlsl,
                noiseTable,
                biomes,
                materials,
                ravines,
                minY,
                height,
                seaLevel,
                hasSkyLight,
                hasCeiling,
                effectiveMaxRuns,
                maxBatchTiles,
                coarseGlsl,
                coarseMaxRuns
        );
    }

    private static String assembleGlslSource(
            DensityGlslCompiler.CompiledRouter router,
            NoiseLayerTable noiseTable,
            BiomeTreeCompiler.CompiledBiomes biomes,
            MaterialRuleGlslCompiler.CompiledMaterials materials,
            LandmarkStructureCompiler.CompiledLandmarks landmarks,
            RavineCarverPlanner.CompiledRavines ravines,
            long worldSeed,
            int minY,
            int noiseHeight,
            int height,
            int seaLevel,
            int stepY,
            int effectiveMaxRuns,
            int maxBatchTiles,
            boolean hasSkyLight,
            boolean hasCeiling,
            boolean enableSeaLevelFluid,
            boolean enableProceduralTrees,
            boolean enableSnowAndIce,
            boolean enableSurfaceFoliage,
            boolean enableSurfaceLakes,
            boolean enableSurfaceRavines,
            boolean enableStructures,
            boolean computeSteep,
            boolean isLodShader,
            boolean hasDetFeatures,
            boolean hasLandmarks,
            boolean hasRavines,
            boolean hasDetChorus,
            boolean hasDetLakes,
            boolean hasDetDeltas,
            boolean isCoarseOnly
    ) {
        boolean hasDynamicGeom = hasLandmarks || hasRavines;
        int intsPerCol = 1 + 2 * effectiveMaxRuns;

        StringBuilder sb = new StringBuilder(isCoarseOnly ? 16384 : 32768);
        sb.append("#version 450\n");
        sb.append("layout(local_size_x = ").append(WORKGROUP_SIZE)
                .append(", local_size_y = ").append(WORKGROUP_SIZE)
                .append(", local_size_z = 1) in;\n\n");

        // Constants
        sb.append("const int MIN_Y = ").append(minY).append(";\n");
        sb.append("const int NOISE_HEIGHT = ").append(noiseHeight).append(";\n");
        sb.append("const int WORLD_HEIGHT = ").append(height).append(";\n");
        sb.append("const int SEA_LEVEL = ").append(seaLevel).append(";\n");
        sb.append("const int SEA_LEVEL_REL = ").append(Math.max(0, Math.min(height, seaLevel - minY))).append(";\n");
        sb.append("const int STEP_Y = ").append(stepY).append(";\n");
        sb.append("const int MAX_RUNS = ").append(effectiveMaxRuns).append(";\n");
        sb.append("const int INTS_PER_COL = ").append(intsPerCol).append(";\n");
        sb.append("const bool HAS_SKYLIGHT = ").append(hasSkyLight).append(";\n");
        sb.append("const bool HAS_CEILING = ").append(hasCeiling).append(";\n");
        sb.append("const bool ENABLE_FLUID = ").append(enableSeaLevelFluid && !materials.fluidIsAir()).append(";\n");
        sb.append("const bool FLUID_IS_LAVA = ").append(materials.fluidIsLava()).append(";\n");
        sb.append("const bool IS_LOD_SHADER = ").append(isLodShader).append(";\n");
        sb.append("const bool ENABLE_TREES = ").append(enableProceduralTrees).append(";\n");
        sb.append("const bool ENABLE_SNOW_ICE = ").append(enableSnowAndIce).append(";\n");
        sb.append("const bool ENABLE_FOLIAGE = ").append(enableSurfaceFoliage).append(";\n");
        sb.append("const bool ENABLE_SURFACE_LAKES = ").append(enableSurfaceLakes).append(";\n");
        sb.append("const bool ENABLE_SURFACE_RAVINES = ").append(hasRavines && enableSurfaceRavines).append(";\n");
        sb.append("const bool HAS_RAVINES = ").append(hasRavines).append(";\n");
        sb.append("const bool HAS_END_CITIES = ").append(hasLandmarks).append(";\n");
        sb.append("const bool ENABLE_END_CITIES = ").append(hasLandmarks && enableStructures).append(";\n");
        sb.append("const bool COMPUTE_STEEP = ").append(computeSteep).append(";\n");
        boolean useCellGrid = !isCoarseOnly && router.hasCellGrid() && (noiseHeight % router.cellSizeY() == 0);
        int cellX = router.hasCellGrid() ? router.cellSizeX() : 4;
        int cellY = router.hasCellGrid() ? router.cellSizeY() : 8;
        int cellZ = router.hasCellGrid() ? router.cellSizeZ() : 4;
        int cellSlicesY = useCellGrid ? (noiseHeight / cellY + 1) : 1;
        int detLakeSlicesY = hasDetLakes ? (noiseHeight / cellY + 1) : 1;
        int cellAuxWordsY = (cellSlicesY + 1) / 2;
        boolean hasCellAux = useCellGrid && router.hasCellAux();
        boolean isEndBiomeMode = biomes.mode() == BiomeTreeCompiler.Mode.THE_END;
        int col2DBytes = (router.col2DFieldCount() + 6) * 4;
        // s_cellAux packs 2 Y slices per uint via packHalf2x16 -> 50% shared memory savings.
        // Keep the LOD shader shared-memory budget <= 10 KB so SM workgroup occupancy stays high
        // at Detail 0 (3x3 cell-grid, ~30 ms vs ~45 ms if raised to 5x5) and Overworld Detail 1
        // stays on the faster coarseTopDown + pRel+40 path (~54 ms vs ~90 ms with 5x5).
        int bytesPerCorner = col2DBytes + cellSlicesY * 4 + (hasCellAux ? cellAuxWordsY * 4 : 0);
        int extraSharedBytes = (hasDetFeatures && isLodShader ? 1968 : 0)
                + (hasDetChorus ? 1472 : 0)
                + (hasDetLakes ? (2 * col2DBytes + detLakeSlicesY * 4 + 400) : 0)
                + (hasRavines ? 144 : 0)
                + (hasLandmarks && !hasCellAux ? 68 : 0)
                + (isEndBiomeMode ? 40 : 0);
        int maxCorners1D = !useCellGrid ? 1
                : ((25 * bytesPerCorner + 512 + extraSharedBytes <= (isLodShader ? 10240 : 15360)) ? 5 : 3);
        int maxCornersXZ = maxCorners1D * maxCorners1D;
        int col2DBufSize = useCellGrid ? maxCornersXZ : 1;
        int coreBufSize = useCellGrid ? (maxCornersXZ * cellSlicesY) : 1;
        int auxBufSize = Math.max((useCellGrid && hasCellAux) ? (maxCornersXZ * cellAuxWordsY) : 1,
                hasLandmarks ? 17 : 1);

        sb.append("const bool USE_CELL_GRID = ").append(useCellGrid).append(";\n");
        sb.append("const int CELL_X = ").append(cellX).append(";\n");
        sb.append("const int CELL_Y = ").append(cellY).append(";\n");
        sb.append("const int CELL_Z = ").append(cellZ).append(";\n");
        sb.append("const int CELL_SLICES_Y = ").append(cellSlicesY).append(";\n");
        sb.append("const int DET_LAKE_SLICES_Y = ").append(detLakeSlicesY).append(";\n");
        sb.append("const int CELL_AUX_WORDS_Y = ").append(cellAuxWordsY).append(";\n");
        sb.append("const bool HAS_CELL_AUX = ").append(hasCellAux).append(";\n");
        sb.append("const bool IS_END_BIOME_MODE = ").append(isEndBiomeMode).append(";\n");
        sb.append("const int MAX_CORNERS_1D = ").append(maxCorners1D).append(";\n");
        sb.append("const int MAX_CORNERS_XZ = ").append(maxCornersXZ).append(";\n");
        sb.append("const uint BLOCK_AIR = ").append(MaterialRuleGlslCompiler.BLOCK_ID_AIR).append("u;\n");
        sb.append("const uint BLOCK_FLUID = ").append(MaterialRuleGlslCompiler.BLOCK_ID_FLUID).append("u;\n");
        sb.append("const uint BLOCK_ICE = ").append(materials.iceBlockId()).append("u;\n");
        sb.append("const uint BLOCK_SNOW = ").append(materials.snowLayerBlockId()).append("u;\n");
        sb.append("const uint BLOCK_SNOW_BLOCK = ").append(materials.snowBlockId()).append("u;\n");
        sb.append("const uint BLOCK_SPRUCE_LEAVES = ").append(materials.spruceLeavesBlockId()).append("u;\n\n");

        // Descriptor bindings
        sb.append("layout(std430, binding = 0) readonly buffer PermsBuffer {\n");
        sb.append("    int perms[];\n");
        sb.append("} permBuf;\n\n");

        sb.append("struct BiomeNode {\n");
        sb.append("    vec4 min0123;\n");
        sb.append("    vec4 min456_max0;\n");
        sb.append("    vec4 max1234;\n");
        sb.append("    vec2 max56;\n");
        sb.append("    int childStartOrBiome;\n");
        sb.append("    int childCount;\n");
        sb.append("};\n");
        sb.append("layout(std430, binding = 1) readonly buffer BiomeTreeBuffer {\n");
        sb.append("    BiomeNode nodes[];\n");
        sb.append("} biomeTree;\n\n");

        sb.append("layout(std430, binding = 2) readonly buffer ClayBandsBuffer {\n");
        sb.append("    uint ids[];\n");
        sb.append("} clayBands;\n\n");

        sb.append("layout(std430, binding = 3) readonly buffer DispatchParamsBuffer {\n");
        sb.append("    int gridWidth;\n");
        sb.append("    int tileCount;\n");
        sb.append("    int octaveCount;\n");
        sb.append("    int featureFlags;\n");
        sb.append("    ivec4 tileMeta[").append(maxBatchTiles).append("];\n");
        sb.append("    vec4 phases[];\n");
        sb.append("} params;\n\n");

        sb.append("layout(std430, binding = 4) writeonly buffer OutputRunsBuffer {\n");
        sb.append("    uint data[];\n");
        sb.append("} outBuf;\n\n");

        if (hasDynamicGeom) {
            sb.append("layout(std430, binding = 5) readonly buffer StructureAtlasBuffer {\n");
            sb.append("    uint data[];\n");
            sb.append("} structAtlas;\n\n");

            sb.append("layout(std430, binding = 6) readonly buffer StructurePiecesBuffer {\n");
            sb.append("    ivec4 data[];\n");
            sb.append("} structPieces;\n\n");
        }

        sb.append("shared int s_topY[").append(WORKGROUP_SIZE)
                .append("][").append(WORKGROUP_SIZE).append("];\n");
        sb.append("shared uint s_topMeta[").append(WORKGROUP_SIZE)
                .append("][").append(WORKGROUP_SIZE).append("];\n");
        sb.append("int g_tilePhaseBase = 0;\n");
        sb.append("int g_originX = 0;\n");
        sb.append("int g_originZ = 0;\n\n");

        // Math & Noise Primitives (exact Minecraft 26.4 math) + Portable 64-bit Xoroshiro128++ RNG
        appendNoiseAndMathPrimitives(sb, router, noiseTable);
        Glsl64BitLib.appendLibrary(sb, worldSeed);

        // Compiled DensityFunctions (2D + 3D)
        sb.append(router.helpersGlsl()).append("\n");
        sb.append(router.column2DStructGlsl()).append("\n");
        sb.append("shared Column2D s_cornerCol2D[").append(col2DBufSize).append("];\n");
        sb.append("shared float s_cellCore[").append(coreBufSize).append("];\n");
        sb.append("shared uint s_cellAux[").append(auxBufSize).append("];\n");
        if (isEndBiomeMode) {
            sb.append("shared uint s_endChunkBio[9];\n");
        }
        sb.append("""
                float readCellAux(int cornerAuxBase, int cy) {
                    vec2 pair = unpackHalf2x16(s_cellAux[cornerAuxBase + (cy >> 1)]);
                    return ((cy & 1) == 0) ? pair.x : pair.y;
                }
                """).append("\n");
        sb.append(router.evalColumn2DGlsl()).append("\n");

        // Biome classifier (emitted after evalColumn2D so TheEndBiomeSource can sample chunk-center erosion!)
        appendBiomeClassifier(sb, biomes);

        sb.append(router.evalCellCoreGlsl()).append("\n");
        if (hasCellAux || !isCoarseOnly) {
            sb.append(router.evalCellAuxGlsl()).append("\n");
        } else {
            sb.append("float evalCellAux3D(float lx, float y, float lz, int wx, int wy, int wz, Column2D c) { return 1.0; }\n\n");
        }
        sb.append(router.evalDepthGlsl()).append("\n");

        // Compiled MaterialRules
        sb.append(materials.helpersGlsl()).append("\n");
        sb.append(materials.evalSurfaceDepthGlsl()).append("\n");
        sb.append(materials.evalMaterialGlsl()).append("\n");

        if (hasLandmarks) {
            sb.append(LandmarkStructureCompiler.emitGlslHelpers(
                    landmarks.templateCount(), landmarks.fenceBaseIds())).append("\n");
        } else {
            sb.append("bool ecIsOccupiedAtWorld(int wx, int wy, int wz, int s, int c) { return false; }\n\n");
        }

        String ravinesGlsl = "";
        if (hasRavines) {
            int ravineBaseIvec4 = (hasLandmarks ? landmarks.maxDispatchPieceInts() : 0) >>> 2;
            ravinesGlsl = RavineCarverPlanner.emitGlslHelpers(ravineBaseIvec4, maxBatchTiles, ravines.lavaLevelRel());
        }

        // Main compute kernel
        appendMainKernel(sb, hasDetFeatures ? materials.deterministicFeatures().glslSource() : "", ravinesGlsl,
                hasDetFeatures, hasLandmarks, hasDetChorus, hasDetLakes, hasDetDeltas, hasRavines, isEndBiomeMode);

        return sb.toString();
    }

    private static void appendNoiseAndMathPrimitives(
            StringBuilder sb,
            DensityGlslCompiler.CompiledRouter router,
            NoiseLayerTable noiseTable
    ) {
        sb.append("""
                const vec3 PERLIN_GRAD[16] = vec3[16](
                    vec3( 1.0,  1.0,  0.0), vec3(-1.0,  1.0,  0.0), vec3( 1.0, -1.0,  0.0), vec3(-1.0, -1.0,  0.0),
                    vec3( 1.0,  0.0,  1.0), vec3(-1.0,  0.0,  1.0), vec3( 1.0,  0.0, -1.0), vec3(-1.0,  0.0, -1.0),
                    vec3( 0.0,  1.0,  1.0), vec3( 0.0, -1.0,  1.0), vec3( 0.0,  1.0, -1.0), vec3( 0.0, -1.0, -1.0),
                    vec3( 1.0,  1.0,  0.0), vec3( 0.0, -1.0,  1.0), vec3(-1.0,  1.0,  0.0), vec3( 0.0, -1.0, -1.0)
                );

                int imod(int a, int b) {
                    int q = a / b;
                    int r = a - q * b;
                    return r < 0 ? r + b : r;
                }

                int floorDiv(int a, int b) {
                    int q = a / b;
                    int r = a - q * b;
                    return r < 0 ? q - 1 : q;
                }

                uint hashU32(int x, int z, uint salt) {
                    uint h = uint(x) * 374761393u ^ uint(z) * 668265263u ^ salt;
                    h = (h ^ (h >> 13u)) * 1274126177u;
                    return h ^ (h >> 16u);
                }

                float dfSqueeze(float v) {
                    float c = clamp(v, -1.0, 1.0);
                    return c * 0.5 - (c * c * c) / 24.0;
                }

                float hermiteSpline(float v0, float v1, float m0, float m1, float t) {
                    float t2 = t * t;
                    float t3 = t2 * t;
                    float d = v1 - v0;
                    return mix(v0, v1, t) + t * (1.0 - t) * ((m0 - d) * (1.0 - t) + (d - m1) * t);
                }

                bool inRange(float v, float lo, float hi) {
                    return v >= lo && v <= hi;
                }

                float hash01(int x, int y, int z, uint salt) {
                    uint h = uint(x) * 374761393u ^ uint(y) * 668265263u ^ uint(z) * 2147483647u ^ salt;
                    h = (h ^ (h >> 13u)) * 1274126177u;
                    h = h ^ (h >> 16u);
                    return float(h & 0x00FFFFFFu) * (1.0 / 16777216.0);
                }

                bool verticalGradient(int x, int y, int z, int trueY, int falseY, uint salt) {
                    if (y <= trueY) return true;
                    if (y >= falseY) return false;
                    float prob = float(falseY - y) / float(falseY - trueY);
                    return hash01(x, y, z, salt) < prob;
                }

                int perm(int base, int idx) {
                    uint u = uint(idx) & 255u;
                    return int((uint(permBuf.perms[base + int(u >> 2u)]) >> ((u & 3u) << 3u)) & 255u);
                }

                float fade(float t) {
                    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
                }

                float gradDot(int hash, float x, float y, float z) {
                    vec3 g = PERLIN_GRAD[hash & 15];
                    return g.x * x + g.y * y + g.z * z;
                }

                float perlinSampleAndLerp(int base, int xi, int yi, int zi, float xf, float yf, float zf, float yfFade) {
                    int p0 = perm(base, xi);
                    int p1 = perm(base, xi + 1);
                    int p00 = perm(base, p0 + yi);
                    int p01 = perm(base, p0 + yi + 1);
                    int p10 = perm(base, p1 + yi);
                    int p11 = perm(base, p1 + yi + 1);

                    float g000 = gradDot(perm(base, p00 + zi),     xf,       yf,       zf);
                    float g100 = gradDot(perm(base, p10 + zi),     xf - 1.0, yf,       zf);
                    float g010 = gradDot(perm(base, p01 + zi),     xf,       yf - 1.0, zf);
                    float g110 = gradDot(perm(base, p11 + zi),     xf - 1.0, yf - 1.0, zf);
                    float g001 = gradDot(perm(base, p00 + zi + 1), xf,       yf,       zf - 1.0);
                    float g101 = gradDot(perm(base, p10 + zi + 1), xf - 1.0, yf,       zf - 1.0);
                    float g011 = gradDot(perm(base, p01 + zi + 1), xf,       yf - 1.0, zf - 1.0);
                    float g111 = gradDot(perm(base, p11 + zi + 1), xf - 1.0, yf - 1.0, zf - 1.0);

                    float u = fade(xf);
                    float v = fade(yfFade);
                    float w = fade(zf);

                    float x00 = mix(g000, g100, u);
                    float x10 = mix(g010, g110, u);
                    float x01 = mix(g001, g101, u);
                    float x11 = mix(g011, g111, u);
                    float y0 = mix(x00, x10, v);
                    float y1 = mix(x01, x11, v);
                    return mix(y0, y1, w);
                }

                float perlin3D(int base, float x, float y, float z) {
                    float fx = floor(x);
                    float fy = floor(y);
                    float fz = floor(z);
                    int xi = int(fx);
                    int yi = int(fy);
                    int zi = int(fz);
                    float xf = x - fx;
                    float yf = y - fy;
                    float zf = z - fz;
                    return perlinSampleAndLerp(base, xi, yi, zi, xf, yf, zf, yf);
                }

                float smearedPerlin3D(int base, float x, float y, float z, float rawY, float fudgeYScale) {
                    float fx = floor(x);
                    float fy = floor(y);
                    float fz = floor(z);
                    int xi = int(fx);
                    int yi = int(fy);
                    int zi = int(fz);
                    float xf = x - fx;
                    float yf = y - fy;
                    float zf = z - fz;
                    float effY = yf;
                    if (fudgeYScale != 0.0) {
                        float chosen = (rawY >= 0.0 && rawY < yf) ? rawY : yf;
                        float fudge = floor(chosen / fudgeYScale + 1.00000001e-7) * fudgeYScale;
                        effY = yf - fudge;
                    }
                    return perlinSampleAndLerp(base, xi, yi, zi, xf, effY, zf, yf);
                }

                float simplex2D(int base, float x, float y) {
                    const float F2 = 0.3660254037844386;
                    const float G2 = 0.21132486540518713;
                    float s = (x + y) * F2;
                    int i = int(floor(x + s));
                    int j = int(floor(y + s));
                    float t = float(i + j) * G2;
                    float x0 = x - (float(i) - t);
                    float y0 = y - (float(j) - t);
                    int i1 = x0 > y0 ? 1 : 0;
                    int j1 = x0 > y0 ? 0 : 1;
                    float x1 = x0 - float(i1) + G2;
                    float y1 = y0 - float(j1) + G2;
                    float x2 = x0 - 1.0 + 2.0 * G2;
                    float y2 = y0 - 1.0 + 2.0 * G2;
                    int gi0 = perm(base, i + perm(base, j)) % 12;
                    int gi1 = perm(base, i + i1 + perm(base, j + j1)) % 12;
                    int gi2 = perm(base, i + 1 + perm(base, j + 1)) % 12;
                    float n0 = 0.0, n1 = 0.0, n2 = 0.0;
                    float t0 = 0.5 - x0 * x0 - y0 * y0;
                    if (t0 >= 0.0) { t0 *= t0; n0 = t0 * t0 * gradDot(gi0, x0, y0, 0.0); }
                    float t1 = 0.5 - x1 * x1 - y1 * y1;
                    if (t1 >= 0.0) { t1 *= t1; n1 = t1 * t1 * gradDot(gi1, x1, y1, 0.0); }
                    float t2 = 0.5 - x2 * x2 - y2 * y2;
                    if (t2 >= 0.0) { t2 *= t2; n2 = t2 * t2 * gradDot(gi2, x2, y2, 0.0); }
                    return 70.0 * (n0 + n1 + n2);
                }

                float evalPerlinStack(int firstOct, int octCount, float lx, float y, float lz) {
                    float acc = 0.0;
                    int endOct = firstOct + octCount;
                    for (int i = firstOct; i < endOct; i++) {
                        int m = i * 8;
                        int permBase = permBuf.perms[m];
                        int axisMap = (permBuf.perms[m + 1] >> 4) & 0xF;
                        float freqXZ = intBitsToFloat(permBuf.perms[m + 2]);
                        float freqY  = intBitsToFloat(permBuf.perms[m + 3]);
                        float amp    = intBitsToFloat(permBuf.perms[m + 4]);
                        vec4 ph = params.phases[g_tilePhaseBase + i];

                        float px = lx * freqXZ + ph.x;
                        float py = (axisMap == 2) ? (y * freqXZ + ph.y) : ((axisMap == 1) ? ph.y : (y * freqY + ph.y));
                        float pz = (axisMap == 2) ? ph.z : (lz * freqXZ + ph.z);
                        acc += amp * perlin3D(permBase, px, py, pz);
                    }
                    return acc;
                }

                float evalSmearedStack(int firstOct, int octCount, float lx, float y, float lz) {
                    float acc = 0.0;
                    int endOct = firstOct + octCount;
                    for (int i = firstOct; i < endOct; i++) {
                        int m = i * 8;
                        int permBase = permBuf.perms[m];
                        int flags = permBuf.perms[m + 1];
                        int kind = flags & 0xF;
                        float freqXZ = intBitsToFloat(permBuf.perms[m + 2]);
                        float freqY  = intBitsToFloat(permBuf.perms[m + 3]);
                        float amp    = intBitsToFloat(permBuf.perms[m + 4]);
                        float fudgeY = (kind == 1) ? intBitsToFloat(permBuf.perms[m + 5]) : 0.0;
                        vec4 ph = params.phases[g_tilePhaseBase + i];

                        float px = lx * freqXZ + ph.x;
                        float py = y * freqY + ph.y;
                        float pz = lz * freqXZ + ph.z;
                        acc += amp * smearedPerlin3D(permBase, px, py, pz, y * freqY, fudgeY);
                    }
                    return acc;
                }

                float evalSimplexStack(int firstOct, int octCount, float lx, float y, float lz) {
                    float acc = 0.0;
                    int endOct = firstOct + octCount;
                    for (int i = firstOct; i < endOct; i++) {
                        int m = i * 8;
                        int permBase = permBuf.perms[m];
                        float freqXZ = intBitsToFloat(permBuf.perms[m + 2]);
                        float amp    = intBitsToFloat(permBuf.perms[m + 4]);
                        vec4 ph = params.phases[g_tilePhaseBase + i];
                        acc += amp * simplex2D(permBase, lx * freqXZ + ph.x, lz * freqXZ + ph.z);
                    }
                    return acc;
                }

                float evalBlended(
                    int minFirst, int minCnt,
                    int maxFirst, int maxCnt,
                    int mainFirst, int mainCnt,
                    float lx, float y, float lz
                ) {
                    float mainVal = clamp(evalSmearedStack(mainFirst, mainCnt, lx, y, lz) + 0.5, 0.0, 1.0);
                    float lo = (mainVal < 1.0) ? evalSmearedStack(minFirst, minCnt, lx, y, lz) : 0.0;
                    float hi = (mainVal > 0.0) ? evalSmearedStack(maxFirst, maxCnt, lx, y, lz) : 0.0;
                    return mix(lo, hi, mainVal);
                }
                """);

        if (noiseTable.splineDataSize() > 0) {
            sb.append("const int SPLINE_BASE = ").append(noiseTable.getSplineBaseOffset()).append(";\n");
            sb.append("""
                    float evalSpline(int rootRelOff, float p0, float p1, float p2, float p3) {
                        int stOff[8];
                        int stPhase[8];
                        int stSeg[8];
                        float stV0[8];
                        float stT[8];
                        float stD0[8];
                        float stD1[8];
                        int sp = 0;
                        stOff[0] = rootRelOff;
                        stPhase[0] = 0;
                        float retVal = 0.0;

                        while (sp >= 0) {
                            int phase = stPhase[sp];
                            int relOff = stOff[sp];
                            if (phase == 0) {
                                int base = SPLINE_BASE + relOff;
                                int coordIdx = permBuf.perms[base];
                                int n = permBuf.perms[base + 1];
                                float c = (coordIdx == 0) ? p0 : ((coordIdx == 1) ? p1 : ((coordIdx == 2) ? p2 : p3));

                                if (n == 1) {
                                    int childOff = permBuf.perms[base + 4];
                                    if (childOff < 0) {
                                        retVal = intBitsToFloat(permBuf.perms[base + 5]);
                                        sp--;
                                    } else {
                                        stOff[sp] = childOff;
                                        stPhase[sp] = 0;
                                    }
                                } else {
                                    float l0 = intBitsToFloat(permBuf.perms[base + 2]);
                                    if (c <= l0) {
                                        float d0 = intBitsToFloat(permBuf.perms[base + 3]);
                                        int childOff = permBuf.perms[base + 4];
                                        float slopeAdd = d0 * (c - l0);
                                        if (childOff < 0) {
                                            retVal = intBitsToFloat(permBuf.perms[base + 5]) + slopeAdd;
                                            sp--;
                                        } else if (d0 == 0.0) {
                                            stOff[sp] = childOff;
                                            stPhase[sp] = 0;
                                        } else {
                                            stPhase[sp] = 3;
                                            stV0[sp] = slopeAdd;
                                            sp++;
                                            stOff[sp] = childOff;
                                            stPhase[sp] = 0;
                                        }
                                    } else {
                                        int lastPt = base + 2 + (n - 1) * 4;
                                        float lLast = intBitsToFloat(permBuf.perms[lastPt]);
                                        if (c >= lLast) {
                                            float dLast = intBitsToFloat(permBuf.perms[lastPt + 1]);
                                            int childOff = permBuf.perms[lastPt + 2];
                                            float slopeAdd = dLast * (c - lLast);
                                            if (childOff < 0) {
                                                retVal = intBitsToFloat(permBuf.perms[lastPt + 3]) + slopeAdd;
                                                sp--;
                                            } else if (dLast == 0.0) {
                                                stOff[sp] = childOff;
                                                stPhase[sp] = 0;
                                            } else {
                                                stPhase[sp] = 3;
                                                stV0[sp] = slopeAdd;
                                                sp++;
                                                stOff[sp] = childOff;
                                                stPhase[sp] = 0;
                                            }
                                        } else {
                                            int seg = 0;
                                            for (int i = 0; i < n - 1; i++) {
                                                float li1 = intBitsToFloat(permBuf.perms[base + 2 + (i + 1) * 4]);
                                                if (c < li1) {
                                                    seg = i;
                                                    break;
                                                }
                                            }
                                            int pt0 = base + 2 + seg * 4;
                                            int pt1 = pt0 + 4;
                                            float loc0 = intBitsToFloat(permBuf.perms[pt0]);
                                            float loc1 = intBitsToFloat(permBuf.perms[pt1]);
                                            float dl = loc1 - loc0;
                                            float t = (c - loc0) / dl;
                                            float d0 = intBitsToFloat(permBuf.perms[pt0 + 1]) * dl;
                                            float d1 = intBitsToFloat(permBuf.perms[pt1 + 1]) * dl;
                                            int c0 = permBuf.perms[pt0 + 2];
                                            int c1 = permBuf.perms[pt1 + 2];
                                            if (c0 < 0 && c1 < 0) {
                                                float v0 = intBitsToFloat(permBuf.perms[pt0 + 3]);
                                                float v1 = intBitsToFloat(permBuf.perms[pt1 + 3]);
                                                retVal = hermiteSpline(v0, v1, d0, d1, t);
                                                sp--;
                                            } else if (c0 < 0) {
                                                stPhase[sp] = 2;
                                                stV0[sp] = intBitsToFloat(permBuf.perms[pt0 + 3]);
                                                stT[sp] = t;
                                                stD0[sp] = d0;
                                                stD1[sp] = d1;
                                                sp++;
                                                stOff[sp] = c1;
                                                stPhase[sp] = 0;
                                            } else {
                                                stPhase[sp] = 1;
                                                stSeg[sp] = seg;
                                                stT[sp] = t;
                                                stD0[sp] = d0;
                                                stD1[sp] = d1;
                                                sp++;
                                                stOff[sp] = c0;
                                                stPhase[sp] = 0;
                                            }
                                        }
                                    }
                                }
                            } else if (phase == 1) {
                                int pt1 = SPLINE_BASE + relOff + 2 + (stSeg[sp] + 1) * 4;
                                int c1 = permBuf.perms[pt1 + 2];
                                if (c1 < 0) {
                                    float v1 = intBitsToFloat(permBuf.perms[pt1 + 3]);
                                    retVal = hermiteSpline(retVal, v1, stD0[sp], stD1[sp], stT[sp]);
                                    sp--;
                                } else {
                                    stPhase[sp] = 2;
                                    stV0[sp] = retVal;
                                    sp++;
                                    stOff[sp] = c1;
                                    stPhase[sp] = 0;
                                }
                            } else if (phase == 2) {
                                retVal = hermiteSpline(stV0[sp], retVal, stD0[sp], stD1[sp], stT[sp]);
                                sp--;
                            } else {
                                retVal = retVal + stV0[sp];
                                sp--;
                            }
                        }
                        return retVal;
                    }
                    """);
        }

        if (router.hasEndIsland()) {
            int octIdx = router.endIslandOctaveIndex();
            int permBase = noiseTable.getPermTableMetaOffset() + noiseTable.getOctaves().get(octIdx).permBase();
            sb.append("float evalEndIsland(int wx, int wz) {\n");
            sb.append("    int x = wx / 8;\n");
            sb.append("    int z = wz / 8;\n");
            sb.append("    int hx = x / 2;\n");
            sb.append("    int hz = z / 2;\n");
            sb.append("    int rx = x - hx * 2;\n");
            sb.append("    int rz = z - hz * 2;\n");
            sb.append("    float h = -100.0;\n");
            sb.append("    int base = ").append(permBase).append(";\n");
            sb.append("    vec4 ph = params.phases[g_tilePhaseBase + ").append(octIdx).append("];\n");
            sb.append("    for (int dx = -12; dx <= 12; dx++) {\n");
            sb.append("        for (int dz = -12; dz <= 12; dz++) {\n");
            sb.append("            int cx = hx + dx;\n");
            sb.append("            int cz = hz + dz;\n");
            sb.append("            if (float(cx) * float(cx) + float(cz) * float(cz) > 4096.0 && simplex2D(base, float(cx) + ph.x, float(cz) + ph.y) < -0.9) {\n");
            sb.append("                float m = mod(abs(float(cx)) * 3439.0 + abs(float(cz)) * 147.0, 13.0) + 9.0;\n");
            sb.append("                float fx = float(rx - dx * 2);\n");
            sb.append("                float fz = float(rz - dz * 2);\n");
            sb.append("                float candidate = 100.0 - sqrt(fx * fx + fz * fz) * m;\n");
            sb.append("                candidate = clamp(candidate, -100.0, 80.0);\n");
            sb.append("                h = max(h, candidate);\n");
            sb.append("            }\n");
            sb.append("        }\n");
            sb.append("    }\n");
            sb.append("    return (h - 8.0) / 128.0;\n");
            sb.append("}\n\n");
        }
    }

    private static void appendBiomeClassifier(StringBuilder sb, BiomeTreeCompiler.CompiledBiomes biomes) {
        if (biomes.mode() == BiomeTreeCompiler.Mode.MULTI_NOISE_RTREE) {
            sb.append("""
                    float rtreeBoxDistSq(int nodeIdx, vec4 t0123, vec3 t456) {
                        vec4 lo0 = biomeTree.nodes[nodeIdx].min0123;
                        vec4 m456_hi0 = biomeTree.nodes[nodeIdx].min456_max0;
                        vec4 hi1234 = biomeTree.nodes[nodeIdx].max1234;
                        vec2 hi56 = biomeTree.nodes[nodeIdx].max56;
                        vec4 hi0 = vec4(m456_hi0.w, hi1234.xyz);
                        vec3 lo1 = m456_hi0.xyz;
                        vec3 hi1 = vec3(hi1234.w, hi56);
                        vec4 d0 = max(max(lo0 - t0123, t0123 - hi0), vec4(0.0));
                        vec3 d1 = max(max(lo1 - t456, t456 - hi1), vec3(0.0));
                        return dot(d0, d0) + dot(d1, d1);
                    }

                    uint classifyBiomeHint(int wx, int wy, int wz, float temp, float hum, float cont, float eros, float depth, float weird, inout int lastLeafNode) {
                        vec4 t0123 = vec4(temp, hum, cont, eros);
                        vec3 t456 = vec3(depth, weird, 0.0);
                        // Iterative parent-cursor DFS stack: supports arbitrary branching factor (MC 26.4 uses 19-ary R-Tree!)
                        // Depth 12 supports up to 19^12 leaves with zero stack overflow and minimal register pressure.
                        int nodeStack[12];
                        int cursorStack[12];
                        int sp = 0;
                        float bestDist = 1e30;
                        uint bestBiome = 0u;

                        if (lastLeafNode >= 0) {
                            float ld = rtreeBoxDistSq(lastLeafNode, t0123, t456);
                            bestDist = ld;
                            bestBiome = uint(biomeTree.nodes[lastLeafNode].childStartOrBiome);
                            if (bestDist == 0.0) {
                                return bestBiome;
                            }
                        }

                        int rootCount = biomeTree.nodes[0].childCount;
                        int rootStart = biomeTree.nodes[0].childStartOrBiome;
                        if (rootCount == 0) {
                            lastLeafNode = 0;
                            return uint(rootStart);
                        }
                        nodeStack[0] = 0;
                        cursorStack[0] = 0;
                        sp = 1;

                        while (sp > 0) {
                            int parent = nodeStack[sp - 1];
                            int ci = cursorStack[sp - 1];
                            int count = biomeTree.nodes[parent].childCount;
                            if (ci >= count) {
                                sp--;
                                continue;
                            }
                            cursorStack[sp - 1] = ci + 1;

                            int child = biomeTree.nodes[parent].childStartOrBiome + ci;
                            float d = rtreeBoxDistSq(child, t0123, t456);
                            if (d >= bestDist) {
                                continue;
                            }

                            int cCount = biomeTree.nodes[child].childCount;
                            int cStart = biomeTree.nodes[child].childStartOrBiome;
                            if (cCount == 0) {
                                bestDist = d;
                                bestBiome = uint(cStart);
                                lastLeafNode = child;
                                if (bestDist == 0.0) {
                                    return bestBiome;
                                }
                            } else if (sp < 12) {
                                nodeStack[sp] = child;
                                cursorStack[sp] = 0;
                                sp++;
                            }
                        }
                        return bestBiome;
                    }

                    uint classifyBiome(int wx, int wy, int wz, float temp, float hum, float cont, float eros, float depth, float weird) {
                        int dummyLeaf = -1;
                        return classifyBiomeHint(wx, wy, wz, temp, hum, cont, eros, depth, weird, dummyLeaf);
                    }
                    """);
        } else if (biomes.mode() == BiomeTreeCompiler.Mode.THE_END) {
            sb.append("""
                    uint classifyBiome(int wx, int wy, int wz, float temp, float hum, float cont, float eros, float depth, float weird) {
                        int sx = floorDiv(wx, 16);
                        int sz = floorDiv(wz, 16);
                        if (float(sx) * float(sx) + float(sz) * float(sz) <= 4096.0) {
                            return 0u; // the_end
                        }
                        // Exact vanilla TheEndBiomeSource.getNoiseBiome: sample erosion at chunk center (sx*16+8, sz*16+8)
                        int cx = (sx * 2 + 1) * 8;
                        int cz = (sz * 2 + 1) * 8;
                        float chunkEros = evalColumn2D(float(cx - g_originX), float(cz - g_originZ), cx, cz).erosion;
                        if (chunkEros > 0.25) return 1u;      // end_highlands
                        if (chunkEros >= -0.0625) return 2u;  // end_midlands
                        if (chunkEros < -0.21875) return 3u;  // small_end_islands
                        return 4u;                            // end_barrens
                    }
                    uint classifyBiomeHint(int wx, int wy, int wz, float temp, float hum, float cont, float eros, float depth, float weird, inout int lastLeafNode) {
                        return classifyBiome(wx, wy, wz, temp, hum, cont, eros, depth, weird);
                    }
                    """);
        } else {
            sb.append("""
                    uint classifyBiome(int wx, int wy, int wz, float temp, float hum, float cont, float eros, float depth, float weird) {
                        return 0u;
                    }
                    uint classifyBiomeHint(int wx, int wy, int wz, float temp, float hum, float cont, float eros, float depth, float weird, inout int lastLeafNode) {
                        return 0u;
                    }
                    """);
        }
        sb.append("\n");
    }

    private static void appendMainKernel(
            StringBuilder sb,
            String detFeaturesGlsl,
            String ravinesGlsl,
            boolean hasDetFeatures,
            boolean hasEndCities,
            boolean hasDetChorus,
            boolean hasDetLakes,
            boolean hasDetDeltas,
            boolean hasRavines,
            boolean isEndBiomeMode
    ) {
        sb.append("""
                const int MAX_SOLID_SPANS = 8;

                uint packWord0(int botRel, int topRel, uint skyLight, uint blockLight) {
                    return (uint(botRel) & 0xFFFu)
                         | ((uint(topRel) & 0xFFFu) << 12u)
                         | ((skyLight & 0xFu) << 24u)
                         | ((blockLight & 0xFu) << 28u);
                }

                uint packWord1(uint blockId, uint biomeId) {
                    return (blockId & 0xFFFFu) | ((biomeId & 0xFFFFu) << 16u);
                }

                struct RunWriter {
                    int outBase;
                    int count;
                    int lastBot;
                    int lastTop;
                    uint lastBlock;
                    uint lastBiome;
                    uint lastSky;
                    uint lastBlkLight;
                };

                void emitRun(inout RunWriter w, int botRel, int topRel, uint blockId, uint biomeId, uint skyLight, uint blkLight) {
                    if (topRel <= botRel) return;
                    if (w.count == 0) {
                        w.count = 1;
                        w.lastBot = botRel;
                        w.lastTop = topRel;
                        w.lastBlock = blockId;
                        w.lastBiome = biomeId;
                        w.lastSky = skyLight;
                        w.lastBlkLight = blkLight;
                        return;
                    }
                    if (w.count >= MAX_RUNS
                            || (w.lastBot == topRel && w.lastBlock == blockId && w.lastBiome == biomeId
                                && w.lastSky == skyLight && w.lastBlkLight == blkLight)) {
                        w.lastBot = botRel;
                        return;
                    }
                    int prevSlot = w.outBase + 1 + (w.count - 1) * 2;
                    outBuf.data[prevSlot] = packWord0(w.lastBot, w.lastTop, w.lastSky, w.lastBlkLight);
                    outBuf.data[prevSlot + 1] = packWord1(w.lastBlock, w.lastBiome);
                    w.count++;
                    w.lastBot = botRel;
                    w.lastTop = topRel;
                    w.lastBlock = blockId;
                    w.lastBiome = biomeId;
                    w.lastSky = skyLight;
                    w.lastBlkLight = blkLight;
                }

                void finishRuns(inout RunWriter w) {
                    if (w.count > 0) {
                        int lastSlot = w.outBase + 1 + (w.count - 1) * 2;
                        outBuf.data[lastSlot] = packWord0(w.lastBot, w.lastTop, w.lastSky, w.lastBlkLight);
                        outBuf.data[lastSlot + 1] = packWord1(w.lastBlock, w.lastBiome);
                    }
                    outBuf.data[w.outBase] = uint(w.count);
                }

                struct TreeColumn {
                    bool hit;
                    int trunkTopRel;
                    int leafBotRel;
                    int leafTopRel;
                    uint trunkBlk;
                    uint leafBlk;
                    bool shadesGround;
                    bool canHoldSnow;
                    int vineBotRel;
                    uint vineBlk;
                };

                bool isValidTreeSoil(uint style, uint soilKind) {
                    if ((style >= 1u && style <= 7u) || style == 13u) {
                        return (soilKind == 1u);
                    } else if (style == 8u) {
                        return (soilKind == 3u);
                    } else if (style == 9u) {
                        return (soilKind == 2u);
                    } else if (style == 10u) {
                        return (soilKind == 4u || soilKind == 5u);
                    } else if (style == 11u) {
                        return (soilKind == 1u || soilKind == 6u);
                    }
                    return false;
                }

                TreeColumn evalProceduralTree(
                        int wx, int wz, int wgOriginX, int wgOriginZ, int blockStep,
                        uint biomeId, uint soilKind, int sTop, int cursorRel,
                        int colMaxSlope, bool allowIceSpikes, bool isCeilingSpan
                ) {
                    TreeColumn res = TreeColumn(false, 0, 0, 0, 0u, 0u, false, false, 0, 0u);
                    int headroom = cursorRel - sTop;
                    uvec4 cfg = getBiomeTreeCfg(biomeId);
                    uint style = cfg.x;
                    if (style == 0u || style == 12u || headroom < 4 || (style == 11u && !allowIceSpikes)) {
                        return res;
                    }

                    uint cellDensity = cfg.y & 0xFFu;
                    uint coarseCoverage = (cfg.y >> 8u) & 0xFFu;
                    uint altChance = (cfg.y >> 16u) & 0xFFu;
                    uint seedSalt = (DET_WORLD_SEED.x * 1664525u) ^ (DET_WORLD_SEED.y * 1013904223u) ^ 0x517CC1B7u;

                    // Coarse LOD mode (detail >= 2, blockStep >= 4):
                    // Slope-filtered forest columns with REAL wood trunks beneath raised leafy crowns (never solid leaf pillars!)
                    if (blockStep >= 4) {
                        if (!isValidTreeSoil(style, soilKind) || coarseCoverage == 0u) {
                            return res;
                        }
                        // Suppress foliage smearing on sheer cliffs / steep mountain walls
                        int cliffThresh = max(8, blockStep * 2);
                        if (!isCeilingSpan && colMaxSlope >= cliffThresh) {
                            return res;
                        }
                        int gx = floorDiv(wx, blockStep);
                        int gz = floorDiv(wz, blockStep);
                        uint hc = hashU32(gx, gz, seedSalt ^ 0x2F6E2B1u);
                        // Moderate coarse canopy coverage slightly (~78%) so step>=4 forests show realistic
                        // silhouetted tree gaps instead of solid flat mesas when transitioning to step 1..2!
                        uint effCov = (coarseCoverage * 200u) >> 8u;
                        if ((hc & 0xFFu) >= effCov) {
                            return res;
                        }
                        bool useAlt = ((hc >> 8u) & 0xFFu) < altChance;
                        uint chosenTrunk = useAlt ? (cfg.z >> 16u) : (cfg.z & 0xFFFFu);
                        uint chosenLeaf = useAlt ? (cfg.w >> 16u) : (cfg.w & 0xFFFFu);

                        if (style == 11u) {
                            // Ice Spikes in coarse LODs: flush packed-ice patches + occasional slender tall spires
                            int spireH;
                            if (blockStep >= 8) {
                                spireH = (((hc >> 16u) & 7u) < 2u) ? (8 + int((hc >> 19u) % 14u)) : 1;
                            } else {
                                spireH = (((hc >> 16u) & 7u) == 0u) ? (18 + int((hc >> 19u) % 14u))
                                        : (((hc >> 16u) & 3u) == 0u ? (7 + int((hc >> 19u) % 8u)) : 1);
                            }
                            spireH = min(spireH, headroom);
                            if (spireH <= 0) {
                                return res;
                            }
                            res.hit = true;
                            res.trunkTopRel = sTop + spireH;
                            res.trunkBlk = chosenTrunk;
                            res.leafBlk = chosenLeaf;
                            return res;
                        }

                        if (style == 9u) {
                            // Desert cactus in coarse LODs
                            int cactusH = min(headroom, 2 + int((hc >> 16u) % 2u));
                            res.hit = true;
                            res.trunkTopRel = sTop + cactusH;
                            res.trunkBlk = chosenTrunk;
                            res.leafBlk = chosenTrunk;
                            return res;
                        }

                        int coarseH = (style == 3u) ? (12 + int((hc >> 16u) % 8u))
                                : (style == 13u) ? (8 + int((hc >> 16u) % 4u))
                                : (style == 2u || style == 4u || style == 10u) ? (6 + int((hc >> 16u) % 3u))
                                : (5 + int((hc >> 16u) % 3u));
                        // Trim height slightly on steep slopes so distant hillside trees look compact and natural
                        if (!isCeilingSpan && colMaxSlope >= max(4, blockStep)) {
                            coarseH = max(4, (coarseH * 3) / 4);
                        }
                        coarseH = min(coarseH, headroom);
                        if (coarseH < 3) {
                            return res;
                        }

                        int trunkH;
                        if (style == 2u) {
                            // Spruce foliage hangs low around a short visible trunk base
                            trunkH = max(1, coarseH / 4);
                        } else if (style == 3u || style == 13u) {
                            trunkH = max(3, (coarseH * 44) / 100);
                        } else {
                            trunkH = max(2, (coarseH * 38) / 100);
                        }
                        trunkH = min(trunkH, max(1, coarseH - 2));

                        res.hit = true;
                        res.trunkTopRel = sTop + trunkH;
                        res.leafBotRel = sTop + trunkH;
                        res.leafTopRel = sTop + coarseH;
                        res.trunkBlk = chosenTrunk;
                        res.leafBlk = chosenLeaf;
                        res.shadesGround = true;
                        res.canHoldSnow = ((style >= 1u && style <= 7u) || style == 13u);
                        return res;
                    }

                    // Fine LOD mode (detail 0 & 1, blockStep 1..2):
                    // 3x3 cell neighborhood gather with shared-memory trunk height anchoring (zero hillside smearing,
                    // zero flat-sliced cell edges, and grid-aligned trunks at Detail 1).
                    bool wideCell = (style == 3u || style == 4u || style == 5u || style == 6u || style == 7u || style == 8u || style == 11u);
                    int cellSize = (style == 3u) ? 10 : (wideCell ? 8 : 6);
                    int jitterSpan = max(1, cellSize - 2);
                    int maxReach = (style == 3u) ? 5 : ((style == 4u || style == 5u || style == 6u || style == 7u) ? 4 : 3);
                    int baseCx = floorDiv(wx, cellSize);
                    int baseCz = floorDiv(wz, cellSize);

                    int bestTrunkTop = 0;
                    uint bestTrunkBlk = 0u;
                    int bestLeafBot = WORLD_HEIGHT;
                    int bestLeafTop = 0;
                    uint bestLeafBlk = 0u;

                    for (int oz = -1; oz <= 1; oz++) {
                        for (int ox = -1; ox <= 1; ox++) {
                            int cx = baseCx + ox;
                            int cz = baseCz + oz;
                            uint h0 = hashU32(cx, cz, seedSalt);
                            if ((h0 & 0xFFu) >= cellDensity) {
                                continue;
                            }

                            int tx = cx * cellSize + 1 + int((h0 >> 8u) % uint(jitterSpan));
                            int tz = cz * cellSize + 1 + int((h0 >> 12u) % uint(jitterSpan));
                            // At Detail 1 (blockStep == 2), align trunks to even sampled coordinates so trunks never vanish
                            if (blockStep == 2) {
                                tx = tx & ~1;
                                tz = tz & ~1;
                            }

                            int dx = wx - tx;
                            int dz = wz - tz;
                            int adx = abs(dx);
                            int adz = abs(dz);
                            if (adx > maxReach || adz > maxReach) {
                                continue;
                            }

                            // Anchor entire tree vertically to the TRUNK column's ground height & validate the TRUNK's
                            // exact soil/slope/biome from shared memory (eliminates floating trunkless canopies near
                            // stone/calcite cliffs AND vertical leaf streaks across workgroup borders!).
                            int trunkGroundY = sTop;
                            if (!isCeilingSpan) {
                                int ltx = floorDiv(tx - wgOriginX, blockStep);
                                int ltz = floorDiv(tz - wgOriginZ, blockStep);
                                bool insideWg = (ltx >= 0 && ltx <= 7 && ltz >= 0 && ltz <= 7);
                                int clx = clamp(ltx, 0, 7);
                                int clz = clamp(ltz, 0, 7);
                                trunkGroundY = s_topY[clx][clz];
                                if (trunkGroundY <= 0) {
                                    continue;
                                }
                                if (ENABLE_FLUID && !FLUID_IS_LAVA && trunkGroundY < SEA_LEVEL_REL) {
                                    continue;
                                }
                                uint trunkMeta = s_topMeta[clx][clz];
                                uint trunkSoil = trunkMeta >> 24u;
                                int trunkSlope = int((trunkMeta >> 16u) & 0xFFu);
                                uint trunkBiome = trunkMeta & 0xFFFFu;
                                if (!isValidTreeSoil(style, trunkSoil)) {
                                    continue;
                                }
                                if (getBiomeTreeCfg(trunkBiome).x != style) {
                                    continue;
                                }
                                int maxTrunkSlope = (blockStep == 1) ? 3 : 4;
                                if (insideWg) {
                                    if (trunkSlope >= maxTrunkSlope) {
                                        continue;
                                    }
                                } else {
                                    // Neighboring workgroup trunk: reject steep/cliff borders so clamped heights never smear!
                                    int maxBorderSlope = (blockStep == 1) ? 2 : 3;
                                    if (trunkSlope >= maxBorderSlope || colMaxSlope >= maxTrunkSlope) {
                                        continue;
                                    }
                                    if (abs(trunkGroundY - sTop) > 2) {
                                        continue;
                                    }
                                }
                            } else if (!isValidTreeSoil(style, soilKind)) {
                                continue;
                            }

                            uint h1 = hashU32(cx, cz, seedSalt ^ 0x9E3779B9u);
                            int cheb = max(adx, adz);
                            int manh = adx + adz;
                            int dist2 = dx * dx + dz * dz;

                            bool useAlt = ((h0 >> 16u) & 0xFFu) < altChance;
                            uint trunkBlk = useAlt ? (cfg.z >> 16u) : (cfg.z & 0xFFFFu);
                            uint leafBlk = useAlt ? (cfg.w >> 16u) : (cfg.w & 0xFFFFu);

                            int trunkTop = 0;
                            int leafBot = 0;
                            int leafTop = 0;

                            if (style == 1u) {
                                // Oak / Birch / Poplar: classic rounded crown
                                int th = 4 + int(h1 % 3u);
                                if (dx == 0 && dz == 0) {
                                    trunkTop = th;
                                    leafBot = th;
                                    leafTop = th + 3;
                                } else if (cheb <= 1) {
                                    leafBot = th - 1;
                                    leafTop = (manh <= 1) ? (th + 3) : (th + 2);
                                } else if (cheb == 2 && manh <= 3) {
                                    leafBot = th - 1;
                                    leafTop = th + 1;
                                }
                            } else if (style == 2u) {
                                // Spruce / Pine: conical silhouette
                                int th = 6 + int(h1 % 5u);
                                if (dx == 0 && dz == 0) {
                                    trunkTop = th;
                                    leafBot = th;
                                    leafTop = th + 2;
                                } else if (manh == 1) {
                                    leafBot = 2;
                                    leafTop = th + 1;
                                } else if (cheb == 1) {
                                    leafBot = 2;
                                    leafTop = th - 1;
                                } else if (cheb == 2 && manh <= 3) {
                                    leafBot = 2;
                                    leafTop = max(4, th - 3);
                                }
                            } else if (style == 3u) {
                                // Giant 2x2 Old-Growth Spruce / Pine & Giant 2x2 Jungle (mixed with 1x1 trees)
                                bool giant2x2 = ((h1 & 3u) != 0u); // 75% giant 2x2, 25% regular 1x1
                                if (giant2x2) {
                                    int th = 16 + int((h1 >> 2u) % 11u); // 16..26 blocks tall!
                                    bool inTrunk2x2 = (dx >= 0 && dx <= 1 && dz >= 0 && dz <= 1);
                                    float rdx = float(dx) - 0.5;
                                    float rdz = float(dz) - 0.5;
                                    float r2 = rdx * rdx + rdz * rdz;
                                    if (leafBlk == BLOCK_SPRUCE_LEAVES) {
                                        if (inTrunk2x2) {
                                            trunkTop = th;
                                            leafBot = th;
                                            leafTop = th + ((dx == 0 && dz == 0) ? 4 : 3);
                                        } else if (r2 <= 2.6) {
                                            leafBot = max(5, th - 14);
                                            leafTop = th + 2;
                                        } else if (r2 <= 6.6) {
                                            leafBot = max(5, th - 13);
                                            leafTop = th - 1;
                                        } else if (r2 <= 12.6) {
                                            leafBot = max(5, th - 11);
                                            leafTop = max(leafBot + 2, th - 5);
                                        }
                                    } else {
                                        if (inTrunk2x2) {
                                            trunkTop = th;
                                            leafBot = th;
                                            leafTop = th + 3;
                                        } else if (r2 <= 6.6) {
                                            leafBot = th - 2;
                                            leafTop = th + 3;
                                        } else if (r2 <= 12.6) {
                                            leafBot = th - 2;
                                            leafTop = th + 2;
                                        } else if (r2 <= 16.6) {
                                            leafBot = th - 1;
                                            leafTop = th + 1;
                                        }
                                    }
                                } else {
                                    int th = 7 + int((h1 >> 2u) % 5u);
                                    if (dx == 0 && dz == 0) {
                                        trunkTop = th;
                                        leafBot = th;
                                        leafTop = th + 2;
                                    } else if (dist2 <= 2) {
                                        leafBot = (leafBlk == BLOCK_SPRUCE_LEAVES) ? 3 : (th - 2);
                                        leafTop = th + 1;
                                    } else if (dist2 <= 5) {
                                        leafBot = (leafBlk == BLOCK_SPRUCE_LEAVES) ? 3 : (th - 1);
                                        leafTop = max(leafBot + 1, th - 1);
                                    }
                                }
                            } else if (style == 4u) {
                                // Dark Oak / Pale Oak: authentic 2x2 trunk + thick broad continuous canopy
                                int th = 5 + int(h1 % 3u);
                                bool inTrunk2x2 = (dx >= 0 && dx <= 1 && dz >= 0 && dz <= 1);
                                float rdx = float(dx) - 0.5;
                                float rdz = float(dz) - 0.5;
                                float r2 = rdx * rdx + rdz * rdz;
                                if (inTrunk2x2) {
                                    trunkTop = th;
                                    leafBot = th;
                                    leafTop = th + 4;
                                } else if (r2 <= 3.0) {
                                    leafBot = th - 1;
                                    leafTop = th + 4;
                                } else if (r2 <= 7.0) {
                                    leafBot = th - 1;
                                    leafTop = th + 3;
                                } else if (r2 <= 11.5) {
                                    leafBot = th;
                                    leafTop = th + 2;
                                }
                            } else if (style == 13u) {
                                // Old-Growth Tall Birch (slender 1x1 tall birch trunk + rounded crown)
                                int th = 9 + int(h1 % 5u);
                                if (dx == 0 && dz == 0) {
                                    trunkTop = th;
                                    leafBot = th;
                                    leafTop = th + 3;
                                } else if (cheb <= 1) {
                                    leafBot = th - 1;
                                    leafTop = (manh <= 1) ? (th + 3) : (th + 2);
                                } else if (cheb == 2 && manh <= 3) {
                                    leafBot = th - 1;
                                    leafTop = th + 1;
                                }
                            } else if (style == 5u) {
                                // Acacia: flat wide umbrella canopy
                                int th = 4 + int(h1 % 3u);
                                if (dx == 0 && dz == 0) {
                                    trunkTop = th;
                                    leafBot = th;
                                    leafTop = th + 2;
                                } else if (dist2 <= 5) {
                                    leafBot = th;
                                    leafTop = th + 2;
                                } else if (dist2 <= 10) {
                                    leafBot = th;
                                    leafTop = th + 1;
                                }
                            } else if (style == 6u) {
                                // Cherry Blossom: billowing wide pink crown
                                int th = 5 + int(h1 % 3u);
                                if (dx == 0 && dz == 0) {
                                    trunkTop = th;
                                    leafBot = th;
                                    leafTop = th + 3;
                                } else if (dist2 <= 2) {
                                    leafBot = th - 1;
                                    leafTop = th + 3;
                                } else if (dist2 <= 6) {
                                    leafBot = th - 1;
                                    leafTop = th + 2;
                                } else if (dist2 <= 10) {
                                    leafBot = th - 2;
                                    leafTop = th + 1;
                                }
                            } else if (style == 7u) {
                                // Swamp / Mangrove: wide low leafy crown
                                int th = 4 + int(h1 % 3u);
                                if (dx == 0 && dz == 0) {
                                    trunkTop = th;
                                    leafBot = th;
                                    leafTop = th + 2;
                                } else if (dist2 <= 5) {
                                    leafBot = th - 1;
                                    leafTop = th + 2;
                                } else if (dist2 <= 9) {
                                    leafBot = th - 1;
                                    leafTop = th + 1;
                                }
                            } else if (style == 8u) {
                                // Giant Mushroom
                                int th = 4 + int(h1 % 3u);
                                if (dx == 0 && dz == 0) {
                                    trunkTop = th;
                                    leafBot = th;
                                    leafTop = th + 2;
                                } else if (dist2 <= 2) {
                                    leafBot = th;
                                    leafTop = th + 2;
                                } else if (dist2 <= 5) {
                                    leafBot = th;
                                    leafTop = th + 1;
                                }
                            } else if (style == 9u) {
                                // Desert Cactus (1x1 column)
                                if (dx == 0 && dz == 0) {
                                    trunkTop = 2 + int(h1 % 3u);
                                }
                            } else if (style == 10u) {
                                // Nether Huge Fungus (Crimson / Warped)
                                int th = 5 + int(h1 % 5u);
                                if (dx == 0 && dz == 0) {
                                    trunkTop = th;
                                    leafBot = th;
                                    leafTop = th + 2;
                                } else if (cheb <= 1) {
                                    leafBot = th - 2;
                                    leafTop = th + 2;
                                } else if (cheb == 2 && manh <= 3) {
                                    leafBot = th - 2;
                                    leafTop = th + 1;
                                }
                            } else if (style == 11u) {
                                // Vanilla-style Ice Spikes: slender tapered needles + rare 24-42 block spires + ground ice patch
                                bool tallSpire = ((h1 & 3u) == 0u);
                                int spireH = tallSpire ? (24 + int((h1 >> 2u) % 19u)) : (9 + int((h1 >> 2u) % 10u));
                                if (dx == 0 && dz == 0) {
                                    trunkTop = spireH;
                                } else if (manh == 1) {
                                    int sideH = tallSpire ? ((spireH * 45) / 100) : ((spireH * 40) / 100);
                                    int jitter = int((hashU32(wx, wz, seedSalt ^ 0x511CEu) & 3u)) - 1;
                                    trunkTop = max(1, sideH + jitter);
                                } else if (cheb == 1) {
                                    trunkTop = tallSpire ? max(1, spireH / 6) : ((h1 & 8u) != 0u ? 2 : 1);
                                } else if (tallSpire && dist2 <= 5) {
                                    trunkTop = 1;
                                }
                            }

                            int absTrunkTop = (trunkTop > 0) ? min(cursorRel, trunkGroundY + trunkTop) : 0;
                            int absLeafBot = (leafTop > leafBot) ? max(sTop, trunkGroundY + leafBot) : 0;
                            int absLeafTop = (leafTop > leafBot) ? min(cursorRel, trunkGroundY + leafTop) : 0;

                            if (absTrunkTop > sTop && absTrunkTop > bestTrunkTop) {
                                bestTrunkTop = absTrunkTop;
                                bestTrunkBlk = trunkBlk;
                            }
                            if (absLeafTop > absLeafBot) {
                                if (bestLeafTop == 0) {
                                    bestLeafBot = absLeafBot;
                                    bestLeafTop = absLeafTop;
                                    bestLeafBlk = leafBlk;
                                } else if (absLeafBot <= bestLeafTop && absLeafTop >= bestLeafBot) {
                                    // Overlapping canopies merge cleanly without bridging empty air gaps
                                    bestLeafBot = min(bestLeafBot, absLeafBot);
                                    if (absLeafTop >= bestLeafTop) {
                                        bestLeafTop = absLeafTop;
                                        bestLeafBlk = leafBlk;
                                    }
                                } else if (absLeafTop > bestLeafTop) {
                                    // Vertically separated higher canopy wins without bridging downward
                                    bestLeafBot = absLeafBot;
                                    bestLeafTop = absLeafTop;
                                    bestLeafBlk = leafBlk;
                                }
                            }
                        }
                    }

                    // Enforce strictly non-overlapping top-down RLE ranges
                    if (bestTrunkTop > sTop && bestLeafTop > bestLeafBot && bestLeafBot < bestTrunkTop) {
                        bestLeafBot = bestTrunkTop;
                    }
                    if (bestLeafTop <= bestLeafBot) {
                        bestLeafBot = 0;
                        bestLeafTop = 0;
                    }
                    if (bestTrunkTop <= sTop && bestLeafTop <= sTop) {
                        return res;
                    }

                    res.hit = true;
                    res.trunkTopRel = (bestTrunkTop > sTop) ? bestTrunkTop : 0;
                    res.leafBotRel = bestLeafBot;
                    res.leafTopRel = bestLeafTop;
                    res.trunkBlk = bestTrunkBlk;
                    res.leafBlk = bestLeafBlk;
                    res.shadesGround = (bestLeafTop > bestLeafBot);
                    res.canHoldSnow = ((style >= 1u && style <= 7u) || style == 13u) && (bestLeafTop > bestLeafBot);
                    return res;
                }

                struct IcebergCol {
                    bool hit;
                    int aboveH;
                    int keelD;
                    int snowCap;
                    uint iceBlk;
                    uint snowBlk;
                };

                float bergHashNoise2D(float x, float z, uint salt) {
                    int ix = int(floor(x));
                    int iz = int(floor(z));
                    float fx = x - float(ix);
                    float fz = z - float(iz);
                    fx = fx * fx * (3.0 - 2.0 * fx);
                    fz = fz * fz * (3.0 - 2.0 * fz);
                    float v00 = float(hashU32(ix, iz, salt) & 1023u) * (1.0 / 1023.0);
                    float v10 = float(hashU32(ix + 1, iz, salt) & 1023u) * (1.0 / 1023.0);
                    float v01 = float(hashU32(ix, iz + 1, salt) & 1023u) * (1.0 / 1023.0);
                    float v11 = float(hashU32(ix + 1, iz + 1, salt) & 1023u) * (1.0 / 1023.0);
                    return mix(mix(v00, v10, fx), mix(v01, v11, fx), fz);
                }

                /**
                 * Exact vanilla MC 26.4 {@code SurfaceExtensions.extendFrozenOcean} column evaluator.
                 * Generates the primary broad, flat-topped, seed-exact Frozen Ocean icebergs at ALL detail levels.
                 */
                IcebergCol evalSurfaceIceberg(float lx, float lz, int wx, int wz, uint skyBiome, int waterDepth, int airHeadroom) {
                    IcebergCol res = IcebergCol(false, 0, 0, 0, 0u, 0u);
                    if (!HAS_FROZEN_OCEAN_EXT || waterDepth < 1 || airHeadroom < 2) {
                        return res;
                    }
                    if (getBiomeTreeCfg(skyBiome).x != 12u) {
                        return res;
                    }

                    float surf = abs(evalIcebergSurface(lx, lz) * 8.25);
                    float pillar = evalIcebergPillar(lx, lz) * 15.0;
                    float d = min(surf, pillar);
                    if (d <= 1.8) {
                        return res;
                    }

                    float roof = abs(evalIcebergPillarRoof(lx, lz) * 1.5);
                    float h = min(d * d * 1.2, ceil(roof * 40.0) + 14.0);
                    if (getHeightAdjustedTemperature(lx, lz, skyBiome, SEA_LEVEL) > 0.1) {
                        h -= 2.0;
                    }
                    if (h <= 2.0) {
                        return res;
                    }

                    int aboveH = min(airHeadroom, int(h));
                    if (aboveH <= 0) {
                        return res;
                    }
                    int keelD = min(waterDepth, int(h) + 7);

                    // Exact vanilla snow cap: 2..5 snow blocks above seaLevel + 18 + rand(10)
                    uint rh = hashU32(wx, wz, 0x50CE4E1Bu);
                    int maxSnow = 2 + int(rh & 3u);
                    int snowStartAbove = 18 + int((rh >> 2u) % 10u);
                    int snowCap = (aboveH > snowStartAbove) ? min(maxSnow, aboveH - snowStartAbove) : 0;

                    res.hit = true;
                    res.aboveH = aboveH;
                    res.keelD = keelD;
                    res.snowCap = min(snowCap, max(0, aboveH - 1));
                    res.iceBlk = BLOCK_PACKED_ICE;
                    res.snowBlk = BLOCK_SNOW_BLOCK;
                    return res;
                }

                IcebergCol evalIceberg(int wx, int wz, int blockStep, uint biomeId, int waterDepth, int airHeadroom) {
                    IcebergCol res = IcebergCol(false, 0, 0, 0, 0u, 0u);
                    if (waterDepth < 3 || airHeadroom < 4) {
                        return res;
                    }
                    uvec4 cfg = getBiomeTreeCfg(biomeId);
                    if (cfg.x != 12u) {
                        return res;
                    }

                    uint cellDensity = cfg.y & 0xFFu;
                    uint coarseCoverage = (cfg.y >> 8u) & 0xFFu;
                    uint altChance = (cfg.y >> 16u) & 0xFFu;
                    uint seedSalt = (DET_WORLD_SEED.x * 2654435761u) ^ (DET_WORLD_SEED.y * 2246822519u) ^ 0x1CEBE46u;

                    // Coarse LOD mode (blockStep >= 8): broad craggy glacial silhouettes
                    if (blockStep >= 8) {
                        float macro = bergHashNoise2D(float(wx) * 0.022, float(wz) * 0.022, seedSalt ^ 0x71A2B3C4u);
                        float detail = bergHashNoise2D(float(wx) * 0.075, float(wz) * 0.075, seedSalt ^ 0x33A91C2Du);
                        float n = macro * 0.72 + detail * 0.28;
                        float thresh = 1.0 - float(coarseCoverage) * (0.42 / 255.0);
                        if (n < thresh) {
                            return res;
                        }
                        float t = clamp((n - thresh) / max(0.05, 1.0 - thresh), 0.0, 1.0);
                        int h = min(airHeadroom, 3 + int(round(pow(t, 0.85) * 24.0)));
                        uint hc = hashU32(floorDiv(wx, blockStep), floorDiv(wz, blockStep), seedSalt ^ 0x51A7u);
                        bool useBlue = ((hc & 0xFFu) < altChance) && (h < 12);
                        uint iceBlk = useBlue ? (cfg.z >> 16u) : (cfg.z & 0xFFFFu);
                        uint snowBlk = cfg.w & 0xFFFFu;
                        res.hit = true;
                        res.aboveH = h;
                        res.keelD = min(waterDepth, max(3, h / 2));
                        res.snowCap = (!useBlue && h >= 10 && detail > 0.56) ? 2 : 0;
                        res.iceBlk = iceBlk;
                        res.snowBlk = snowBlk;
                        return res;
                    }

                    // Fine/medium LOD mode (blockStep 1..4): 3x3 overlapping broad craggy vanilla-style icebergs
                    // Matching Mojang IcebergFeature scale (radius 9..18 blocks, height 10..34 blocks, fused glacial ridges)
                    const int BERG_CELL = 24;
                    int baseCx = floorDiv(wx, BERG_CELL);
                    int baseCz = floorDiv(wz, BERG_CELL);

                    // Shared multi-frequency crag noise gives authentic stepped/jagged voxel ridges & snow pockets
                    float cragMed = bergHashNoise2D(float(wx) * 0.14, float(wz) * 0.14, seedSalt ^ 0x41C64E6Du);
                    float cragFine = bergHashNoise2D(float(wx) * 0.34, float(wz) * 0.34, seedSalt ^ 0x6073u);
                    float crag = cragMed * 0.65 + cragFine * 0.35;

                    float bestH = 0.0;
                    float bestRNorm = 1.0;
                    bool bestBlue = false;
                    bool bestSteep = false;

                    for (int oz = -1; oz <= 1; oz++) {
                        for (int ox = -1; ox <= 1; ox++) {
                            int cx = baseCx + ox;
                            int cz = baseCz + oz;
                            uint h0 = hashU32(cx, cz, seedSalt);
                            if ((h0 & 0xFFu) >= cellDensity) {
                                continue;
                            }
                            uint h1 = hashU32(cx, cz, seedSalt ^ 0x9E3779B9u);

                            int tx = cx * BERG_CELL + 4 + int((h0 >> 8u) & 15u);
                            int tz = cz * BERG_CELL + 4 + int((h0 >> 12u) & 15u);
                            float fdx = float(wx - tx);
                            float fdz = float(wz - tz);
                            if (fdx * fdx + fdz * fdz > 484.0) { // quick 22-block bounding reject
                                continue;
                            }

                            // Elongated rotated elliptical footprint (matches IcebergFeature.signedDistanceEllipse)
                            float ang = float(h0 >> 24u) * (6.2831853 / 256.0);
                            float ca = cos(ang);
                            float sa = sin(ang);
                            float rx = fdx * ca - fdz * sa;
                            float rz = fdx * sa + fdz * ca;
                            float elong = 0.55 + float(h1 & 63u) * (0.65 / 63.0);
                            rx *= elong;

                            float dist = sqrt(rx * rx + rz * rz);
                            float theta = atan(rz, rx);
                            float phase = float((h1 >> 6u) & 63u) * 0.1;

                            // Broad vanilla radius (9..18 blocks) perturbed by craggy lobes
                            bool isBlue = ((h0 >> 16u) & 0xFFu) < altChance;
                            bool isSteep = !isBlue && (((h1 >> 22u) & 1u) != 0u);
                            float baseRad = isBlue
                                    ? (5.5 + float((h1 >> 12u) & 31u) * (5.5 / 31.0))
                                    : (9.5 + float((h1 >> 12u) & 31u) * (8.5 / 31.0));
                            float lobe = 0.84 + 0.22 * sin(theta * 3.0 + phase) + 0.14 * cos(theta * 5.0 - phase * 1.3)
                                    + (cragMed - 0.5) * 0.36;
                            float radius = baseRad * lobe;
                            if (dist >= radius) {
                                continue;
                            }

                            float rNorm = dist / radius;
                            // Match Mojang IcebergFeature: mix of steep sheer-walled glacial ridges and broad domed bergs
                            float peakH = isBlue
                                    ? (5.0 + float((h1 >> 17u) & 31u) * (9.0 / 31.0))
                                    : (11.0 + float((h1 >> 17u) & 31u) * (23.0 / 31.0));
                            float slopeProfile = isSteep
                                    ? clamp((1.0 - rNorm) * 2.15, 0.0, 1.0)
                                    : pow(max(0.0, 1.0 - rNorm), 0.82);
                            float cragMod = isSteep ? (0.76 + 0.44 * crag) : (0.68 + 0.62 * crag);
                            float h = peakH * slopeProfile * cragMod;
                            if (h > bestH) {
                                bestH = h;
                                bestRNorm = rNorm;
                                bestBlue = isBlue;
                                bestSteep = isSteep;
                            }
                        }
                    }

                    int aboveH = min(airHeadroom, int(round(bestH)));
                    if (aboveH <= 0) {
                        return res;
                    }

                    uint iceBlk = bestBlue ? (cfg.z >> 16u) : (cfg.z & 0xFFFFu);
                    uint snowBlk = cfg.w & 0xFFFFu;
                    // Vanilla-style irregular snow caps concentrated near upper ridges & steep plateaus
                    int snowCap = 0;
                    if (!bestBlue && aboveH >= 7
                            && ((bestSteep && bestRNorm < 0.72 && cragMed > 0.46)
                                || (!bestSteep && bestRNorm < 0.55 && cragMed > 0.54))) {
                        snowCap = min(3, max(1, int(cragFine * 3.0)));
                    }

                    res.hit = true;
                    res.aboveH = aboveH;
                    res.keelD = min(waterDepth, max(3, (aboveH * 2) / 3));
                    res.snowCap = min(snowCap, max(0, aboveH - 2));
                    res.iceBlk = iceBlk;
                    res.snowBlk = snowBlk;
                    return res;
                }
                """);
        if (hasDetFeatures && detFeaturesGlsl != null && !detFeaturesGlsl.isEmpty()) {
            sb.append(detFeaturesGlsl);
        }
        if (hasRavines && !ravinesGlsl.isEmpty()) {
            sb.append("\n").append(ravinesGlsl);
        }
        sb.append("""

                void main() {
                    int colX = int(gl_GlobalInvocationID.x);
                    int colZ = int(gl_GlobalInvocationID.y);
                    int tileIdx = int(gl_GlobalInvocationID.z);
                    if (tileIdx >= params.tileCount) {
                        return;
                    }

                    ivec4 tm = params.tileMeta[tileIdx];
                    g_originX = tm.x;
                    g_originZ = tm.y;
                    int blockStep = tm.z;
                    g_tilePhaseBase = tileIdx * params.octaveCount;

                    int lidX = int(gl_LocalInvocationID.x);
                    int lidY = int(gl_LocalInvocationID.y);
                    int localIdx = lidY * 8 + lidX;

                    // Workgroup-uniform check for exact shared-memory UpscaleFunction cell-grid trilinear interpolation
                    int wgOriginX = g_originX + int(gl_WorkGroupID.x) * 8 * blockStep;
                    int wgOriginZ = g_originZ + int(gl_WorkGroupID.y) * 8 * blockStep;
                    int baseCellX = floorDiv(wgOriginX, CELL_X) * CELL_X;
                    int baseCellZ = floorDiv(wgOriginZ, CELL_Z) * CELL_Z;
                    int maxCellX = floorDiv(wgOriginX + 7 * blockStep, CELL_X) * CELL_X + CELL_X;
                    int maxCellZ = floorDiv(wgOriginZ + 7 * blockStep, CELL_Z) * CELL_Z + CELL_Z;
                    int cornersX = (maxCellX - baseCellX) / CELL_X + 1;
                    int cornersZ = (maxCellZ - baseCellZ) / CELL_Z + 1;
                    bool useCellGrid = USE_CELL_GRID && (blockStep < CELL_X)
                            && (cornersX <= MAX_CORNERS_1D) && (cornersZ <= MAX_CORNERS_1D);

                    bool activeCol = (colX < params.gridWidth && colZ < params.gridWidth);

                    int localBlockX = colX * blockStep;
                    int localBlockZ = colZ * blockStep;
                    int wx = g_originX + localBlockX;
                    int wz = g_originZ + localBlockZ;
                    float lx = float(localBlockX);
                    float lz = float(localBlockZ);
                    bool wgHasLakes = false;
                    """);
        if (hasDetLakes) {
            sb.append("""
                    // 0. Deterministic surface lakes pre-roll (99.5% chunks exit in 1 PRNG draw -> ~zero cost!)
                    uint detLakeCntWg = 0u;
                    if (IS_LOD_SHADER && blockStep <= 4) {
                        bool enableLakesWg = (((params.featureFlags & 1) != 0) ? ((params.featureFlags & 64) != 0) : ENABLE_SURFACE_LAKES);
                        populateDeterministicLakesPre(wgOriginX, wgOriginZ, blockStep, localIdx, enableLakesWg);
                        barrier();
                        detLakeCntWg = min(s_detLakeCnt, DET_LAKE_CAP);
                        wgHasLakes = (detLakeCntWg > 0u);
                    }
                    """);
        }
        sb.append("""

                    // 1. SINGLE call site for evalColumn2D (avoids 3x driver OCG/SPIR-V inlining bloat!)
                    int totalCornersXZ = cornersX * cornersZ;
                    Column2D col2d;
                    """);
        if (hasDetLakes) {
            sb.append("""
                    Column2D lakeRimCol2d;
                    ivec2 lakeRimPos = ivec2(0);
                    int lakeRimLk = -1;
                    int totalLakePts = int(detLakeCntWg) * 9;
                    int pass2dEnd = (!useCellGrid && totalLakePts > 0 && localIdx < totalLakePts) ? 2 : 1;
                    for (int p2d = 0; p2d < pass2dEnd; p2d++) {
                        bool isLake2d = useCellGrid
                                ? (localIdx >= totalCornersXZ && localIdx < totalCornersXZ + totalLakePts)
                                : (p2d == 1);
                        bool do2d = useCellGrid
                                ? (localIdx < totalCornersXZ + totalLakePts)
                                : (p2d == 0 ? activeCol : true);
                        int q2x = wx;
                        int q2z = wz;
                        int lp = 0;
                        if (isLake2d) {
                            lp = useCellGrid ? (localIdx - totalCornersXZ) : localIdx;
                            int lk = lp / 9;
                            int sub = lp % 9;
                            ivec4 lmeta = s_detLakeMeta[lk];
                            if (sub == 0) {
                                q2x = lmeta.x;
                                q2z = lmeta.y;
                            } else {
                                ivec2 rp = detLakeRimSamplePos(lmeta.x, lmeta.y, lk * 7, lmeta.w, sub - 1);
                                q2x = rp.x;
                                q2z = rp.y;
                                lakeRimPos = rp;
                                lakeRimLk = lk;
                            }
                        } else if (useCellGrid && do2d) {
                            q2x = baseCellX + (localIdx % cornersX) * CELL_X;
                            q2z = baseCellZ + (localIdx / cornersX) * CELL_Z;
                        }
                        if (do2d) {
                            Column2D c2 = evalColumn2D(float(q2x - g_originX), float(q2z - g_originZ), q2x, q2z);
                            if (isLake2d) {
                                if ((lp % 9) == 0) {
                                    s_detLakeCol2D[lp / 9] = c2;
                                } else {
                                    lakeRimCol2d = c2;
                                }
                            } else if (useCellGrid) {
                                s_cornerCol2D[localIdx] = c2;
                            } else {
                                col2d = c2;
                            }
                        }
                    }
                    if (useCellGrid || detLakeCntWg > 0u) {
                        barrier();
                    }
                    """);
        } else {
            sb.append("""
                    bool do2d = useCellGrid ? (localIdx < totalCornersXZ) : activeCol;
                    int q2x = wx;
                    int q2z = wz;
                    if (useCellGrid && do2d) {
                        q2x = baseCellX + (localIdx % cornersX) * CELL_X;
                        q2z = baseCellZ + (localIdx / cornersX) * CELL_Z;
                    }
                    if (do2d) {
                        col2d = evalColumn2D(float(q2x - g_originX), float(q2z - g_originZ), q2x, q2z);
                        if (useCellGrid) {
                            s_cornerCol2D[localIdx] = col2d;
                        }
                    }
                    if (useCellGrid) {
                        barrier();
                    }
                    """);
        }
        sb.append("""

                    // 2. SINGLE call site for evalCellCore3D + evalCellAux3D (avoids 3x driver OCG inlining bloat!)
                    int spanBot[MAX_SOLID_SPANS];
                    int spanTop[MAX_SOLID_SPANS];
                    int spanCount = 0;

                    int totalSamples = totalCornersXZ * CELL_SLICES_Y;
                    // On coarse LODs (Detail 3..20, blockStep >= 8), align vertical density march to
                    // Mojang's native vertical noise cell size (CELL_Y=8 in Overworld/Nether, 4 in End)
                    // across BOTH Fine and Coarse shaders (preserving 100% Fine==Coarse bit parity while
                    // cutting 3D density evaluations by ~2x on D3..D20).
                    int effStepY = (IS_LOD_SHADER && blockStep >= 8 && CELL_Y > STEP_Y && (NOISE_HEIGHT % CELL_Y == 0))
                            ? CELL_Y : STEP_Y;
                    int coarseSteps = NOISE_HEIGHT / effStepY + 1;
                    bool coarseTopDown = IS_LOD_SHADER && !useCellGrid && HAS_SKYLIGHT && !HAS_CEILING;
                    int caveCutoffRel = max(0, SEA_LEVEL_REL - 4);
                    int loopLimit = useCellGrid
                            ? max(0, (totalSamples - localIdx + 63) / 64)
                            : (activeCol ? (coarseTopDown ? (coarseSteps + 6) : coarseSteps) : 0);
                    float prevD = -1.0;
                    bool coarseInSolid = false;
                    int coarseSpanStart = 0;
                    int tdStartRel = NOISE_HEIGHT;
                    if (coarseTopDown && activeCol) {
                        // Start marching above preliminary surface + 40-block margin (covers cliffs & hills;
                        // rare jagged peaks/overhangs solid at start self-correct cleanly from NOISE_HEIGHT!).
                        int pRel = int(floor(col2d.prelimSurface)) - MIN_Y;
                        int aligned = ((max(pRel + 40, SEA_LEVEL_REL + 24) + effStepY - 1) / effStepY) * effStepY;
                        tdStartRel = clamp(aligned, effStepY * 2, NOISE_HEIGHT);
                    }
                    int tdRelY = tdStartRel;
                    int tdPrevRelY = tdStartRel;
                    int tdStep = effStepY;
                    bool tdStarted = false;
                    bool tdInSolid = false;
                    int tdSpanTop = tdStartRel;
                    """);
        if (hasDetLakes) {
            sb.append("""
                    int corePhases = (detLakeCntWg > 0u) ? (2 + int(detLakeCntWg)) : 1;
                    for (int corePhase = 0; corePhase < corePhases; corePhase++) {
                        int lkPhase = corePhase - 1;
                        bool isLakeRimPhase = (detLakeCntWg > 0u) && (corePhase == 1 + int(detLakeCntWg));
                        int phaseLimit = (corePhase == 0)
                                ? loopLimit
                                : (isLakeRimPhase
                                    ? (lakeRimLk >= 0 ? 2 : 0)
                                    : ((localIdx < DET_LAKE_SLICES_Y) ? ((DET_LAKE_SLICES_Y - localIdx + 63) / 64) : 0));
                        if (corePhase > 0) {
                            barrier();
                        }
                        for (int iter = 0; iter < phaseLimit; iter++) {
                            int sWx;
                            int sWy;
                            int sWz;
                            Column2D sCol2d;
                            int cellSampleIdx = 0;
                            int relY = 0;

                            if (isLakeRimPhase) {
                                int oyRelRim = s_detLakeOriginY[lakeRimLk];
                                sWx = lakeRimPos.x;
                                sWz = lakeRimPos.y;
                                sWy = MIN_Y + clamp(oyRelRim - 1 - iter, 0, NOISE_HEIGHT);
                                sCol2d = lakeRimCol2d;
                            } else if (corePhase > 0) {
                                int lcy = localIdx + iter * 64;
                                ivec4 lmeta = s_detLakeMeta[lkPhase];
                                sWx = lmeta.x;
                                sWz = lmeta.y;
                                sWy = MIN_Y + lcy * CELL_Y;
                                sCol2d = s_detLakeCol2D[lkPhase];
                            } else if (useCellGrid) {
                                cellSampleIdx = localIdx + iter * 64;
                                int cy = cellSampleIdx % CELL_SLICES_Y;
                                int cIdx = cellSampleIdx / CELL_SLICES_Y;
                                sCol2d = s_cornerCol2D[cIdx];
                                int cellRelY = cy * CELL_Y;
                                // Skip provably open-sky slices far above prelimSurface and deep buried rock well
                                // below sea level & prelimSurface (Pass 2 seals dark underground caves anyway).
                                if (IS_LOD_SHADER && HAS_SKYLIGHT && !HAS_CEILING) {
                                    int cPrelimRel = int(floor(sCol2d.prelimSurface)) - MIN_Y;
                                    if (cellRelY > max(cPrelimRel + 88, SEA_LEVEL_REL + 32)) {
                                        s_cellCore[cellSampleIdx] = -1.0;
                                        continue;
                                    }
                                    if (cellRelY < min(cPrelimRel - 48, caveCutoffRel - 48)) {
                                        s_cellCore[cellSampleIdx] = 1.0;
                                        continue;
                                    }
                                }
                                int cx = cIdx % cornersX;
                                int cz = cIdx / cornersX;
                                sWx = baseCellX + cx * CELL_X;
                                sWz = baseCellZ + cz * CELL_Z;
                                sWy = MIN_Y + cellRelY;
                            } else if (coarseTopDown) {
                                relY = tdRelY;
                                sWx = wx;
                                sWz = wz;
                                sWy = MIN_Y + relY;
                                sCol2d = col2d;
                            } else {
                                relY = min(iter * effStepY, NOISE_HEIGHT);
                                sWx = wx;
                                sWz = wz;
                                sWy = MIN_Y + relY;
                                sCol2d = col2d;
                            }

                            float sLx = float(sWx - g_originX);
                            float sLz = float(sWz - g_originZ);
                            float coreVal = evalCellCore3D(sLx, float(sWy), sLz, sWx, sWy, sWz, sCol2d);

                            if (isLakeRimPhase) {
                                if (coreVal <= 0.0) {
                                    atomicOr(s_detLakeRimFail[lakeRimLk], 1u);
                                }
                            } else if (corePhase > 0) {
                                s_detLakeCore[localIdx + iter * 64] = coreVal;
                            } else if (useCellGrid) {
                                s_cellCore[cellSampleIdx] = coreVal;
                            } else if (coarseTopDown) {
                                bool nowSolid = (coreVal > 0.0);
                                if (!tdStarted) {
                                    if (nowSolid && relY < NOISE_HEIGHT) {
                                        // Rare extreme peak/overhang above prelimSurface + 80: restart cleanly from NOISE_HEIGHT!
                                        tdRelY = NOISE_HEIGHT;
                                        tdPrevRelY = NOISE_HEIGHT;
                                        tdSpanTop = NOISE_HEIGHT;
                                        tdInSolid = false;
                                        prevD = -1.0;
                                        continue;
                                    }
                                    tdStarted = true;
                                    tdInSolid = nowSolid;
                                    tdSpanTop = relY;
                                } else if (nowSolid != tdInSolid) {
                                    if (tdPrevRelY - relY > effStepY) {
                                        tdStep = effStepY;
                                        tdRelY = tdPrevRelY - effStepY;
                                        continue;
                                    }
                                    float denom = coreVal - prevD;
                                    float t = abs(denom) > 1e-6 ? clamp(coreVal / denom, 0.0, 1.0) : 0.5;
                                    int splitRel = clamp(relY + int(round(t * float(tdPrevRelY - relY))), 0, NOISE_HEIGHT);
                                    if (!tdInSolid) {
                                        tdInSolid = true;
                                        tdSpanTop = splitRel;
                                        if (relY <= caveCutoffRel) {
                                            if (tdSpanTop > 0 && spanCount < MAX_SOLID_SPANS) {
                                                spanBot[spanCount] = 0;
                                                spanTop[spanCount] = tdSpanTop;
                                                spanCount++;
                                            }
                                            tdInSolid = false;
                                            break;
                                        }
                                    } else {
                                        if (tdSpanTop > splitRel && spanCount < MAX_SOLID_SPANS) {
                                            spanBot[spanCount] = splitRel;
                                            spanTop[spanCount] = tdSpanTop;
                                            spanCount++;
                                        }
                                        tdInSolid = false;
                                    }
                                } else if (tdInSolid && relY <= caveCutoffRel) {
                                    if (tdSpanTop > 0 && spanCount < MAX_SOLID_SPANS) {
                                        spanBot[spanCount] = 0;
                                        spanTop[spanCount] = tdSpanTop;
                                        spanCount++;
                                    }
                                    tdInSolid = false;
                                    break;
                                }
                                if (relY <= 0) {
                                    if (tdInSolid && tdSpanTop > 0 && spanCount < MAX_SOLID_SPANS) {
                                        spanBot[spanCount] = 0;
                                        spanTop[spanCount] = tdSpanTop;
                                        spanCount++;
                                    }
                                    tdInSolid = false;
                                    break;
                                }
                                prevD = coreVal;
                                tdPrevRelY = relY;
                                tdStep = (!tdInSolid && coreVal < -0.45 && relY >= effStepY * 2) ? (effStepY * 2) : effStepY;
                                tdRelY = max(0, relY - tdStep);
                            } else {
                                float auxVal = 1.0;
                                if (!IS_LOD_SHADER && HAS_CELL_AUX && coreVal > 0.0) {
                                    auxVal = clamp(evalCellAux3D(sLx, float(sWy), sLz, sWx, sWy, sWz, sCol2d), -1.0, 1.0);
                                }
                                float d = (!IS_LOD_SHADER && HAS_CELL_AUX) ? min(coreVal, auxVal) : coreVal;
                                bool nowSolid = (d > 0.0);
                                if (iter == 0) {
                                    coarseInSolid = nowSolid;
                                    coarseSpanStart = 0;
                                } else if (nowSolid != coarseInSolid) {
                                    float denom = prevD - d;
                                    float t = abs(denom) > 1e-6 ? clamp(prevD / denom, 0.0, 1.0) : 0.5;
                                    int splitRel = clamp((relY - effStepY) + int(round(t * float(effStepY))), 0, NOISE_HEIGHT);
                                    if (coarseInSolid) {
                                        if (splitRel > coarseSpanStart) {
                                            if (spanCount < MAX_SOLID_SPANS) {
                                                spanBot[spanCount] = coarseSpanStart;
                                                spanTop[spanCount] = splitRel;
                                                spanCount++;
                                            } else {
                                                spanTop[MAX_SOLID_SPANS - 1] = splitRel;
                                            }
                                        }
                                    } else {
                                        coarseSpanStart = splitRel;
                                    }
                                    coarseInSolid = nowSolid;
                                }
                                prevD = d;
                            }
                        }
                        if (isLakeRimPhase) {
                            barrier();
                        } else if (corePhase > 0) {
                            barrier();
                            if (localIdx == 0) {
                                int foundTop = 0;
                                for (int cy = DET_LAKE_SLICES_Y - 2; cy >= 0; cy--) {
                                    float cLo = s_detLakeCore[cy];
                                    float cHi = s_detLakeCore[cy + 1];
                                    if (cLo > 0.0) {
                                        float denom = cLo - cHi;
                                        float t = (cHi <= 0.0 && abs(denom) > 1e-6) ? clamp(cLo / denom, 0.0, 1.0) : 1.0;
                                        foundTop = clamp(cy * CELL_Y + int(round(t * float(CELL_Y))), 0, NOISE_HEIGHT);
                                        break;
                                    }
                                }
                                s_detLakeOriginY[lkPhase] = foundTop;
                            }
                        }
                    }
                    """);
        } else {
            sb.append("""

                    for (int iter = 0; iter < loopLimit; iter++) {
                        int sWx;
                        int sWy;
                        int sWz;
                        Column2D sCol2d;
                        int cellSampleIdx = 0;
                        int relY = 0;

                        if (useCellGrid) {
                            cellSampleIdx = localIdx + iter * 64;
                            int cy = cellSampleIdx % CELL_SLICES_Y;
                            int cIdx = cellSampleIdx / CELL_SLICES_Y;
                            sCol2d = s_cornerCol2D[cIdx];
                            int cellRelY = cy * CELL_Y;
                            if (IS_LOD_SHADER && HAS_SKYLIGHT && !HAS_CEILING) {
                                int cPrelimRel = int(floor(sCol2d.prelimSurface)) - MIN_Y;
                                if (cellRelY > max(cPrelimRel + 88, SEA_LEVEL_REL + 32)) {
                                    s_cellCore[cellSampleIdx] = -1.0;
                                    continue;
                                }
                                if (cellRelY < min(cPrelimRel - 48, caveCutoffRel - 48)) {
                                    s_cellCore[cellSampleIdx] = 1.0;
                                    continue;
                                }
                            }
                            int cx = cIdx % cornersX;
                            int cz = cIdx / cornersX;
                            sWx = baseCellX + cx * CELL_X;
                            sWz = baseCellZ + cz * CELL_Z;
                            sWy = MIN_Y + cellRelY;
                        } else if (coarseTopDown) {
                            relY = tdRelY;
                            sWx = wx;
                            sWz = wz;
                            sWy = MIN_Y + relY;
                            sCol2d = col2d;
                        } else {
                            relY = min(iter * effStepY, NOISE_HEIGHT);
                            sWx = wx;
                            sWz = wz;
                            sWy = MIN_Y + relY;
                            sCol2d = col2d;
                        }

                        float sLx = float(sWx - g_originX);
                        float sLz = float(sWz - g_originZ);
                        float coreVal = evalCellCore3D(sLx, float(sWy), sLz, sWx, sWy, sWz, sCol2d);

                        if (useCellGrid) {
                            s_cellCore[cellSampleIdx] = coreVal;
                        } else if (coarseTopDown) {
                            bool nowSolid = (coreVal > 0.0);
                            if (!tdStarted) {
                                if (nowSolid && relY < NOISE_HEIGHT) {
                                    tdRelY = NOISE_HEIGHT;
                                    tdPrevRelY = NOISE_HEIGHT;
                                    tdSpanTop = NOISE_HEIGHT;
                                    tdInSolid = false;
                                    prevD = -1.0;
                                    continue;
                                }
                                tdStarted = true;
                                tdInSolid = nowSolid;
                                tdSpanTop = relY;
                            } else if (nowSolid != tdInSolid) {
                                if (tdPrevRelY - relY > effStepY) {
                                    // Stepped 2*effStepY across a surface boundary; refine the skipped midpoint!
                                    tdStep = effStepY;
                                    tdRelY = tdPrevRelY - effStepY;
                                    continue;
                                }
                                float denom = coreVal - prevD;
                                float t = abs(denom) > 1e-6 ? clamp(coreVal / denom, 0.0, 1.0) : 0.5;
                                int splitRel = clamp(relY + int(round(t * float(tdPrevRelY - relY))), 0, NOISE_HEIGHT);
                                if (!tdInSolid) {
                                    tdInSolid = true;
                                    tdSpanTop = splitRel;
                                    if (relY <= caveCutoffRel) {
                                        if (tdSpanTop > 0 && spanCount < MAX_SOLID_SPANS) {
                                            spanBot[spanCount] = 0;
                                            spanTop[spanCount] = tdSpanTop;
                                            spanCount++;
                                        }
                                        tdInSolid = false;
                                        break;
                                    }
                                } else {
                                    // Exited the underside of an overhang / floating island above sea level!
                                    if (tdSpanTop > splitRel && spanCount < MAX_SOLID_SPANS) {
                                        spanBot[spanCount] = splitRel;
                                        spanTop[spanCount] = tdSpanTop;
                                        spanCount++;
                                    }
                                    tdInSolid = false;
                                }
                            } else if (tdInSolid && relY <= caveCutoffRel) {
                                // Solid rock continuing below sea level -> seal deep underground caves cleanly!
                                if (tdSpanTop > 0 && spanCount < MAX_SOLID_SPANS) {
                                    spanBot[spanCount] = 0;
                                    spanTop[spanCount] = tdSpanTop;
                                    spanCount++;
                                }
                                tdInSolid = false;
                                break;
                            }
                            if (relY <= 0) {
                                if (tdInSolid && tdSpanTop > 0 && spanCount < MAX_SOLID_SPANS) {
                                    spanBot[spanCount] = 0;
                                    spanTop[spanCount] = tdSpanTop;
                                    spanCount++;
                                }
                                tdInSolid = false;
                                break;
                            }
                            prevD = coreVal;
                            tdPrevRelY = relY;
                            // Adaptive stride: 2*effStepY jumps through deep empty sky air, effStepY precision near terrain
                            tdStep = (!tdInSolid && coreVal < -0.45 && relY >= effStepY * 2) ? (effStepY * 2) : effStepY;
                            tdRelY = max(0, relY - tdStep);
                        } else {
                            float auxVal = 1.0;
                            if (!IS_LOD_SHADER && HAS_CELL_AUX && coreVal > 0.0) {
                                auxVal = clamp(evalCellAux3D(sLx, float(sWy), sLz, sWx, sWy, sWz, sCol2d), -1.0, 1.0);
                            }
                            float d = (!IS_LOD_SHADER && HAS_CELL_AUX) ? min(coreVal, auxVal) : coreVal;
                            bool nowSolid = (d > 0.0);
                            if (iter == 0) {
                                coarseInSolid = nowSolid;
                                coarseSpanStart = 0;
                            } else if (nowSolid != coarseInSolid) {
                                float denom = prevD - d;
                                float t = abs(denom) > 1e-6 ? clamp(prevD / denom, 0.0, 1.0) : 0.5;
                                int splitRel = clamp((relY - effStepY) + int(round(t * float(effStepY))), 0, NOISE_HEIGHT);
                                if (coarseInSolid) {
                                    if (splitRel > coarseSpanStart) {
                                        if (spanCount < MAX_SOLID_SPANS) {
                                            spanBot[spanCount] = coarseSpanStart;
                                            spanTop[spanCount] = splitRel;
                                            spanCount++;
                                        } else {
                                            spanTop[MAX_SOLID_SPANS - 1] = splitRel;
                                        }
                                    }
                                } else {
                                    coarseSpanStart = splitRel;
                                }
                                coarseInSolid = nowSolid;
                            }
                            prevD = d;
                        }
                    }
                    """);
        }
        sb.append("""

                    if (useCellGrid) {
                        barrier();
                        // Exact 27-neighbor surface-shell check: skip evalCellAux3D (noodle caves) in pure sky
                        // (~65% of slices) AND deep buried stone in sunlit Overworld (where Pass 2 seals dark caves)!
                        if (HAS_CELL_AUX) {
                            int totalAuxWords = totalCornersXZ * CELL_AUX_WORDS_Y;
                            int auxLoopLimit = max(0, (totalAuxWords - localIdx + 63) / 64);
                            bool surfaceShellOnly = IS_LOD_SHADER && HAS_SKYLIGHT && !HAS_CEILING;
                            for (int iter = 0; iter < auxLoopLimit; iter++) {
                                int wordIdx = localIdx + iter * 64;
                                int pairY = wordIdx % CELL_AUX_WORDS_Y;
                                int cIdx = wordIdx / CELL_AUX_WORDS_Y;
                                int cx = cIdx % cornersX;
                                int cz = cIdx / cornersX;
                                int xLo = max(0, cx - 1);
                                int xHi = min(cornersX - 1, cx + 1);
                                int zLo = max(0, cz - 1);
                                int zHi = min(cornersZ - 1, cz + 1);
                                int sWx = baseCellX + cx * CELL_X;
                                int sWz = baseCellZ + cz * CELL_Z;
                                float sLxAux = float(sWx - g_originX);
                                float sLzAux = float(sWz - g_originZ);
                                vec2 auxPair = vec2(0.08, 0.08);
                                for (int sub = 0; sub < 2; sub++) {
                                    int cy = pairY * 2 + sub;
                                    if (cy >= CELL_SLICES_Y) {
                                        break;
                                    }
                                    bool nearSolid = false;
                                    bool nearAir = false;
                                    int yLo = max(0, cy - 1);
                                    int yHi = min(CELL_SLICES_Y - 1, cy + 1);
                                    for (int nz = zLo; nz <= zHi; nz++) {
                                        for (int nx = xLo; nx <= xHi; nx++) {
                                            int nBase = (nz * cornersX + nx) * CELL_SLICES_Y;
                                            for (int ny = yLo; ny <= yHi; ny++) {
                                                if (s_cellCore[nBase + ny] > 0.0) {
                                                    nearSolid = true;
                                                } else {
                                                    nearAir = true;
                                                }
                                            }
                                        }
                                        if (nearSolid && (!surfaceShellOnly || nearAir)) {
                                            break;
                                        }
                                    }
                                    if (nearSolid && (!surfaceShellOnly || nearAir)) {
                                        int sWy = MIN_Y + cy * CELL_Y;
                                        // Clamp symmetrically to [-0.08, 0.08] (matching noodle_thickness magnitude)
                                        float av = clamp(evalCellAux3D(sLxAux, float(sWy), sLzAux,
                                                sWx, sWy, sWz, s_cornerCol2D[cIdx]), -0.08, 0.08);
                                        if (sub == 0) auxPair.x = av; else auxPair.y = av;
                                    }
                                }
                                s_cellAux[wordIdx] = packHalf2x16(auxPair);
                            }
                            barrier();
                        }
                    } else if (!coarseTopDown && activeCol && coarseInSolid && NOISE_HEIGHT > coarseSpanStart) {
                        if (spanCount < MAX_SOLID_SPANS) {
                            spanBot[spanCount] = coarseSpanStart;
                            spanTop[spanCount] = NOISE_HEIGHT;
                            spanCount++;
                        } else {
                            spanTop[MAX_SOLID_SPANS - 1] = NOISE_HEIGHT;
                        }
                    }

                    Column2D biomeCol2d = col2d;
                    if (activeCol && useCellGrid) {
                        int cx0 = (floorDiv(wx, CELL_X) * CELL_X - baseCellX) / CELL_X;
                        int cz0 = (floorDiv(wz, CELL_Z) * CELL_Z - baseCellZ) / CELL_Z;
                        int cx1 = min(cornersX - 1, cx0 + 1);
                        int cz1 = min(cornersZ - 1, cz0 + 1);
                        float fx = float(wx - (baseCellX + cx0 * CELL_X)) * (1.0 / float(CELL_X));
                        float fz = float(wz - (baseCellZ + cz0 * CELL_Z)) * (1.0 / float(CELL_Z));

                        int c00 = cz0 * cornersX + cx0;
                        int c10 = cz0 * cornersX + cx1;
                        int c01 = cz1 * cornersX + cx0;
                        int c11 = cz1 * cornersX + cx1;

                        // Exact quart-snapped climate/surface column (QuartPos.toBlock(qx, qz)) matches vanilla 100%!
                        col2d = s_cornerCol2D[c00];
                        biomeCol2d = col2d;

                        int b00 = c00 * CELL_SLICES_Y;
                        int b10 = c10 * CELL_SLICES_Y;
                        int b01 = c01 * CELL_SLICES_Y;
                        int b11 = c11 * CELL_SLICES_Y;
                        int b00Aux = c00 * CELL_AUX_WORDS_Y;
                        int b10Aux = c10 * CELL_AUX_WORDS_Y;
                        int b01Aux = c01 * CELL_AUX_WORDS_Y;
                        int b11Aux = c11 * CELL_AUX_WORDS_Y;

                        bool inSolid = false;
                        int curSpanStart = 0;
                        float corePrev = mix(mix(s_cellCore[b00], s_cellCore[b10], fx),
                                             mix(s_cellCore[b01], s_cellCore[b11], fx), fz);
                        float auxPrev = 0.08;
                        if (HAS_CELL_AUX) {
                            auxPrev = mix(mix(readCellAux(b00Aux, 0), readCellAux(b10Aux, 0), fx),
                                          mix(readCellAux(b01Aux, 0), readCellAux(b11Aux, 0), fx), fz);
                        }

                        for (int cy = 0; cy < CELL_SLICES_Y - 1; cy++) {
                            float coreNext = mix(mix(s_cellCore[b00 + cy + 1], s_cellCore[b10 + cy + 1], fx),
                                                 mix(s_cellCore[b01 + cy + 1], s_cellCore[b11 + cy + 1], fx), fz);
                            float auxNext = 0.08;
                            if (HAS_CELL_AUX) {
                                int cyN = cy + 1;
                                auxNext = mix(mix(readCellAux(b00Aux, cyN), readCellAux(b10Aux, cyN), fx),
                                              mix(readCellAux(b01Aux, cyN), readCellAux(b11Aux, cyN), fx), fz);
                            }

                            int cellBaseRel = cy * CELL_Y;
                            float dPrev = HAS_CELL_AUX ? min(corePrev, auxPrev) : corePrev;
                            float dNext = HAS_CELL_AUX ? min(coreNext, auxNext) : coreNext;
                            if (dPrev <= 0.0 && dNext <= 0.0) {
                                if (inSolid) {
                                    if (cellBaseRel > curSpanStart) {
                                        if (spanCount < MAX_SOLID_SPANS) {
                                            spanBot[spanCount] = curSpanStart;
                                            spanTop[spanCount] = cellBaseRel;
                                            spanCount++;
                                        } else {
                                            spanTop[MAX_SOLID_SPANS - 1] = cellBaseRel;
                                        }
                                    }
                                    inSolid = false;
                                }
                            } else if (dPrev > 0.0 && dNext > 0.0) {
                                if (!inSolid) {
                                    curSpanStart = cellBaseRel;
                                    inSolid = true;
                                }
                            } else {
                                for (int subY = 0; subY < CELL_Y; subY++) {
                                    int relY = cellBaseRel + subY;
                                    float fy = float(subY) * (1.0 / float(CELL_Y));
                                    float cVal = mix(corePrev, coreNext, fy);
                                    bool nowSolid = (cVal > 0.0) && (!HAS_CELL_AUX || (mix(auxPrev, auxNext, fy) > 0.0));
                                    if (nowSolid != inSolid) {
                                        if (inSolid) {
                                            if (relY > curSpanStart) {
                                                if (spanCount < MAX_SOLID_SPANS) {
                                                    spanBot[spanCount] = curSpanStart;
                                                    spanTop[spanCount] = relY;
                                                    spanCount++;
                                                } else {
                                                    spanTop[MAX_SOLID_SPANS - 1] = relY;
                                                }
                                            }
                                        } else {
                                            curSpanStart = relY;
                                        }
                                        inSolid = nowSolid;
                                    }
                                }
                            }
                            corePrev = coreNext;
                            auxPrev = auxNext;
                        }
                        if (inSolid && NOISE_HEIGHT > curSpanStart) {
                            if (spanCount < MAX_SOLID_SPANS) {
                                spanBot[spanCount] = curSpanStart;
                                spanTop[spanCount] = NOISE_HEIGHT;
                                spanCount++;
                            } else {
                                spanTop[MAX_SOLID_SPANS - 1] = NOISE_HEIGHT;
                            }
                        }
                    }

                    if (coarseTopDown && activeCol) {
                        if (tdInSolid && tdSpanTop > 0 && spanCount < MAX_SOLID_SPANS) {
                            spanBot[spanCount] = 0;
                            spanTop[spanCount] = tdSpanTop;
                            spanCount++;
                        }
                        // Reverse top-down spans into bottom-to-top order to match useCellGrid
                        for (int ri = 0; ri < spanCount / 2; ri++) {
                            int rj = spanCount - 1 - ri;
                            int tb = spanBot[ri]; spanBot[ri] = spanBot[rj]; spanBot[rj] = tb;
                            int tt = spanTop[ri]; spanTop[ri] = spanTop[rj]; spanTop[rj] = tt;
                        }
                    }

                    // In sunlit dimensions without a ceiling (Overworld), collapse ONLY deep underground cave
                    // cavities below sea level (SEA_LEVEL_REL - 4); preserve open-air overhangs, arches & floating islands!
                    if (IS_LOD_SHADER && HAS_SKYLIGHT && !HAS_CEILING && spanCount > 1) {
                        int mergedCount = 1;
                        for (int k = 1; k < spanCount; k++) {
                            if (spanBot[k] < caveCutoffRel) {
                                spanTop[mergedCount - 1] = spanTop[k];
                            } else {
                                spanBot[mergedCount] = spanBot[k];
                                spanTop[mergedCount] = spanTop[k];
                                mergedCount++;
                            }
                        }
                        spanCount = mergedCount;
                    }

                    bool colCarvedByRavine = false;
                    """);
        if (hasRavines) {
            sb.append("""
                    // 2b. Surface-breaking Ravine / Canyon carving pass (Detail 0..2; zero barriers/SSBO reads at Detail 3+!)
                    if (IS_LOD_SHADER && blockStep <= 4) {
                        bool enableRavinesWg = (((params.featureFlags & 1) != 0) ? ((params.featureFlags & 128) != 0) : ENABLE_SURFACE_RAVINES);
                        cullWorkgroupRavines(tileIdx, wgOriginX, wgOriginZ, blockStep, localIdx, enableRavinesWg);
                        barrier();
                        if (activeCol && s_wgRavineCnt > 0u) {
                            applyRavineCarving(wx, wz, spanCount, spanBot, spanTop, colCarvedByRavine);
                        }
                    }
                    """);
        }
        sb.append("""

                    // Share surface heights across the 8x8 workgroup (used for exact SteepCondition, cliff slope
                    // suppression on coarse LODs, and upright hillside trunk-height anchoring on fine LODs).
                    int myTop = (activeCol && spanCount > 0) ? spanTop[spanCount - 1] : 0;
                    s_topY[lidX][lidY] = myTop;
                    """);
        if (isEndBiomeMode) {
            sb.append("""
                    // Workgroup-cached 2D End chunk biomes (1..9 chunks per 8x8 WG when blockStep <= 4 -> ~200x fewer evalEndIsland calls!)
                    int endMinCx = floorDiv(wgOriginX, 16);
                    int endMinCz = floorDiv(wgOriginZ, 16);
                    int endSpanCx = floorDiv(wgOriginX + 7 * blockStep, 16) - endMinCx + 1;
                    int endSpanCz = floorDiv(wgOriginZ + 7 * blockStep, 16) - endMinCz + 1;
                    bool useEndChunkCache = (blockStep <= 4) && (endSpanCx * endSpanCz <= 9);
                    if (useEndChunkCache && localIdx < endSpanCx * endSpanCz) {
                        int ecx = endMinCx + (localIdx % endSpanCx);
                        int ecz = endMinCz + (localIdx / endSpanCx);
                        s_endChunkBio[localIdx] = classifyBiome(
                                ecx * 16 + 8, 0, ecz * 16 + 8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
                    }
                    """);
        }
        sb.append("""
                    barrier();

                    int colMaxSlope = 0;
                    int colMaxDrop = 6;
                    bool isInteriorWg = (lidX > 0 && lidX < 7 && lidY > 0 && lidY < 7);
                    bool isSteepCol = false;
                    int prelimSurface = 0;
                    int surfaceDepth = 0;
                    float surfaceNoiseVal = 0.0;
                    float surfaceSecondary = 0.0;
                    uint spanBiomes[MAX_SOLID_SPANS + 1];
                    const int MAX_TOTAL_SEGS = 32;
                    int allSegBot[32];
                    int allSegTop[32];
                    uint allSegBlk[32];
                    int spanSegStart[MAX_SOLID_SPANS];
                    int spanSegEnd[MAX_SOLID_SPANS];
                    int totalSegs = 0;
                    uint packedTopMeta = 0u;

                    if (activeCol) {
                        int hW = s_topY[max(0, lidX - 1)][lidY];
                        int hE = s_topY[min(7, lidX + 1)][lidY];
                        int hN = s_topY[lidX][max(0, lidY - 1)];
                        int hS = s_topY[lidX][min(7, lidY + 1)];
                        colMaxSlope = max(max(abs(myTop - hW), abs(myTop - hE)), max(abs(myTop - hN), abs(myTop - hS)));
                        int localDrop = max(max(myTop - hW, myTop - hE), max(myTop - hN, myTop - hS));
                        // On 8x8 workgroup borders, avoid forcing colMaxDrop = 6 -> 14 material evals on flat
                        // plains/ocean; use local neighbor drop + conservative 3-block floor (cliffs still get 14!).
                        colMaxDrop = isInteriorWg ? localDrop : max(localDrop, min(3, colMaxSlope + 1));
                        // Exact MC 26.4 SteepCondition: surfaceGradientX = hE - hW <= -4 (i.e. hW - hE >= 4)
                        // or surfaceGradientZ = hS - hN >= 4. Double one-sided difference on 8x8 WG edges
                        // and scale threshold by blockStep for Detail 0..2 so stony/calcite peaks stay consistent!
                        int steepGradX = (lidX > 0 && lidX < 7) ? (hW - hE)
                                : (lidX == 0 ? (myTop - hE) * 2 : (hW - myTop) * 2);
                        int steepGradZ = (lidY > 0 && lidY < 7) ? (hS - hN)
                                : (lidY == 0 ? (hS - myTop) * 2 : (myTop - hN) * 2);
                        int steepThresh = 4 * blockStep;
                        isSteepCol = COMPUTE_STEEP && (blockStep <= 4)
                                && (steepGradX >= steepThresh || steepGradZ >= steepThresh);

                        prelimSurface = int(floor(col2d.prelimSurface));
                        if (spanCount > 0) {
                            surfaceDepth = evalSurfaceDepth(lx, lz, wx, wz, surfaceNoiseVal);
                            surfaceSecondary = evalSurfaceSecondary(lx, lz);
                        }
                    }

                    // Base biome + per-span biomes (+ lake origin biomes when active, even for edge
                    // workgroups where localIdx < detLakeCntWg falls outside gridWidth) evaluated via a
                    // SINGLE classifyBiome call site at exact Minecraft quart coordinates.
                    """);
        if (isEndBiomeMode) {
            sb.append("""
                    if (activeCol) {
                        int qxBlk = floorDiv(wx, 4) * 4;
                        int qzBlk = floorDiv(wz, 4) * 4;
                        uint endColBio = useEndChunkCache
                                ? s_endChunkBio[(floorDiv(qzBlk, 16) - endMinCz) * endSpanCx + (floorDiv(qxBlk, 16) - endMinCx)]
                                : classifyBiome(qxBlk, 0, qzBlk, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
                        for (int bi = 0; bi <= spanCount; bi++) {
                            spanBiomes[bi] = endColBio;
                        }
                    }
                    """);
        } else if (hasDetLakes) {
            sb.append("""
                    {
                        int colBioCount = activeCol ? (spanCount + 1) : 0;
                        int extraLakeBio = (detLakeCntWg > 0u && localIdx < int(detLakeCntWg)) ? 1 : 0;
                        int totalBioIters = colBioCount + extraLakeBio;
                        if (totalBioIters > 0) {
                            int qxBlk = floorDiv(wx, 4) * 4;
                            int qzBlk = floorDiv(wz, 4) * 4;
                            float qlx = float(qxBlk - g_originX);
                            float qlz = float(qzBlk - g_originZ);
                            int refY = clamp(max(prelimSurface, SEA_LEVEL), MIN_Y, MIN_Y + WORLD_HEIGHT - 1);
                            int prevQSampleY = -2147483648;
                            uint prevBiome = 0u;
                            int lastLeafNode = -1;
                            for (int bi = 0; bi < totalBioIters; bi++) {
                                bool isLakeBio = (bi >= colBioCount);
                                int bQx = qxBlk;
                                int bQz = qzBlk;
                                float bQlx = qlx;
                                float bQlz = qlz;
                                Column2D bCol = biomeCol2d;
                                int sampleY;
                                if (isLakeBio) {
                                    ivec4 lmeta = s_detLakeMeta[localIdx];
                                    bQx = floorDiv(lmeta.x, 4) * 4;
                                    bQz = floorDiv(lmeta.y, 4) * 4;
                                    bQlx = float(bQx - g_originX);
                                    bQlz = float(bQz - g_originZ);
                                    bCol = s_detLakeCol2D[localIdx];
                                    sampleY = MIN_Y + s_detLakeOriginY[localIdx];
                                } else {
                                    sampleY = (bi == spanCount) ? refY : (MIN_Y + spanTop[bi] - 1);
                                }
                                int qSampleY = clamp(floorDiv(sampleY, 4) * 4, MIN_Y, MIN_Y + WORLD_HEIGHT - 4);
                                uint chosenBio;
                                if (!isLakeBio && qSampleY == prevQSampleY) {
                                    chosenBio = prevBiome;
                                } else {
                                    float sampleDepth = evalDepth3D(bQlx, float(qSampleY), bQlz, bQx, qSampleY, bQz, bCol);
                                    chosenBio = classifyBiomeHint(bQx, qSampleY, bQz, bCol.temperature, bCol.vegetation,
                                            bCol.continents, bCol.erosion, sampleDepth, bCol.ridges, lastLeafNode);
                                    if (!isLakeBio) {
                                        prevQSampleY = qSampleY;
                                        prevBiome = chosenBio;
                                    }
                                }
                                if (isLakeBio) {
                                    int oyRel = s_detLakeOriginY[localIdx];
                                    ivec4 lmeta = s_detLakeMeta[localIdx];
                                    bool biomeOk = ((getBiomeDetLakeMask(chosenBio) >> uint(lmeta.z)) & 1u) != 0u;
                                    bool elevOk = (oyRel > 4) && (!ENABLE_FLUID || FLUID_IS_LAVA || oyRel > SEA_LEVEL_REL);
                                    bool rimOk = (s_detLakeRimFail[localIdx] == 0u);
                                    s_detLakeValid[localIdx] = (biomeOk && elevOk && rimOk) ? 1u : 0u;
                                } else {
                                    spanBiomes[bi] = chosenBio;
                                }
                            }
                        }
                    }
                    """);
        } else {
            sb.append("""
                    if (activeCol) {
                        int qxBlk = floorDiv(wx, 4) * 4;
                        int qzBlk = floorDiv(wz, 4) * 4;
                        float qlx = float(qxBlk - g_originX);
                        float qlz = float(qzBlk - g_originZ);
                        int refY = clamp(max(prelimSurface, SEA_LEVEL), MIN_Y, MIN_Y + WORLD_HEIGHT - 1);
                        int prevQSampleY = -2147483648;
                        uint prevBiome = 0u;
                        int lastLeafNode = -1;
                        for (int bi = 0; bi <= spanCount; bi++) {
                            int sampleY = (bi == spanCount) ? refY : (MIN_Y + spanTop[bi] - 1);
                            int qSampleY = clamp(floorDiv(sampleY, 4) * 4, MIN_Y, MIN_Y + WORLD_HEIGHT - 4);
                            if (qSampleY == prevQSampleY) {
                                spanBiomes[bi] = prevBiome;
                            } else {
                                float sampleDepth = evalDepth3D(qlx, float(qSampleY), qlz, qxBlk, qSampleY, qzBlk, biomeCol2d);
                                prevBiome = classifyBiomeHint(qxBlk, qSampleY, qzBlk, biomeCol2d.temperature, biomeCol2d.vegetation,
                                        biomeCol2d.continents, biomeCol2d.erosion, sampleDepth, biomeCol2d.ridges, lastLeafNode);
                                prevQSampleY = qSampleY;
                                spanBiomes[bi] = prevBiome;
                            }
                        }
                    }
                    """);
        }
        sb.append("""

                    if (activeCol) {
                        // Pre-evaluate ALL solid span materials via ONE SINGLE evalMaterialBlock call site
                        // BEFORE barrier() (cuts driver SPIR-V inliner CFG size in half -> ~2-4x faster compile!).
                        for (int s = spanCount - 1; s >= 0; s--) {
                            spanSegStart[s] = totalSegs;
                            int sTop = spanTop[s];
                            int sBot = spanBot[s];
                            uint spanBiome = spanBiomes[s];
                            int waterH = (ENABLE_FLUID && !colCarvedByRavine && sTop < SEA_LEVEL_REL) ? SEA_LEVEL : -2147483648;
                            int spanH = sTop - sBot;

                            bool fastBuriedCap = IS_LOD_SHADER && HAS_SKYLIGHT && !HAS_CEILING
                                    && (spanCount == 1) && (sBot == 0) && !wgHasLakes;
                            int maxCapForSpan = (s == spanCount - 1) ? ((colMaxDrop >= 6) ? 14 : 6) : 4;
                            int minLakeCap = (wgHasLakes && s == spanCount - 1) ? 4 : 1;
                            int minFastCap = isInteriorWg ? 1 : 3;
                            int capDepth = fastBuriedCap
                                    ? min(spanH, clamp(colMaxDrop + 1, minFastCap, maxCapForSpan))
                                    : min(spanH, max(minLakeCap, maxCapForSpan));
                            // Reserve at least 1 segment slot for each remaining lower span (0..s-1)
                            // so no span ever overflows into an adjacent span or leaves a vertical gap.
                            // Uses scalar cursor variables (zero local arrays) to keep register pressure low.
                            int maxSegsForSpan = MAX_TOTAL_SEGS - s;
                            int remTop = sTop;
                            int capRemaining = capDepth;
                            while (remTop > sBot) {
                                if (totalSegs >= maxSegsForSpan) {
                                    if (totalSegs > spanSegStart[s]) {
                                        allSegBot[totalSegs - 1] = sBot;
                                    }
                                    break;
                                }
                                int segTop = remTop;
                                int segBot;
                                int sampleRel;
                                if (capRemaining > 0) {
                                    segBot = remTop - 1;
                                    sampleRel = segBot;
                                    capRemaining--;
                                } else if (fastBuriedCap && colMaxDrop < capDepth) {
                                    segBot = sBot;
                                    sampleRel = -1;
                                } else {
                                    int zeroRel = clamp(-MIN_Y, sBot, remTop);
                                    int botSingleTop = min(remTop, sBot + 1);
                                    if (sBot > 0 && remTop > botSingleTop) {
                                        // Floating overhang/slab: keep sBot as its own 1-block underside
                                        // segment so CaveSurface.CEILING rules (stoneBelow == 1) evaluate cleanly.
                                        if (remTop > zeroRel && zeroRel > botSingleTop) {
                                            segBot = zeroRel;
                                            sampleRel = (remTop + zeroRel) / 2;
                                        } else {
                                            segBot = botSingleTop;
                                            sampleRel = (remTop + botSingleTop) / 2;
                                        }
                                    } else if (remTop > zeroRel) {
                                        segBot = zeroRel;
                                        sampleRel = (remTop + zeroRel) / 2;
                                    } else if (remTop > botSingleTop) {
                                        segBot = botSingleTop;
                                        sampleRel = (remTop + botSingleTop) / 2;
                                    } else {
                                        segBot = sBot;
                                        sampleRel = sBot;
                                    }
                                }
                                uint blkVal;
                                if (sampleRel < 0) {
                                    blkVal = 2u; // BLOCK_ID_FALLBACK_SOLID (buried stone, never exposed)
                                } else {
                                    int wy = MIN_Y + sampleRel;
                                    int stoneAbove = sTop - sampleRel;
                                    int stoneBelow = (sampleRel - sBot) + 1;
                                    blkVal = evalMaterialBlock(
                                            lx, lz, wx, wy, wz,
                                            spanBiome, stoneAbove, stoneBelow,
                                            waterH, surfaceDepth, surfaceNoiseVal, surfaceSecondary, prelimSurface, isSteepCol);
                                }
                                int finalBot = (totalSegs + 1 >= maxSegsForSpan) ? sBot : segBot;
                                allSegBot[totalSegs] = finalBot;
                                allSegTop[totalSegs] = segTop;
                                allSegBlk[totalSegs] = blkVal;
                                totalSegs++;
                                remTop = finalBot;
                            }
                            spanSegEnd[s] = totalSegs;
                        }

                        if (spanCount > 0 && spanSegEnd[spanCount - 1] > spanSegStart[spanCount - 1]) {
                            int topS = spanCount - 1;
                            uint tSoil = getSoilKind(allSegBlk[spanSegStart[topS]]);
                            packedTopMeta = (tSoil << 24u) | (uint(min(colMaxSlope, 255)) << 16u) | (spanBiomes[topS] & 0xFFFFu);
                        }
                    }

                    bool enableTreesWg = IS_LOD_SHADER && (((params.featureFlags & 1) != 0) ? ((params.featureFlags & 2) != 0) : ENABLE_TREES);
                    bool enableIceWg = IS_LOD_SHADER && (((params.featureFlags & 1) != 0) ? ((params.featureFlags & 8) != 0) : ENABLE_TREES);
                    bool enableEndCitiesWg = HAS_END_CITIES && (((params.featureFlags & 1) != 0) ? ((params.featureFlags & 32) != 0) : ENABLE_END_CITIES);
                    int tilePieceStart = tm.w & 0xFFFF;
                    int tilePieceCount = (tm.w >> 16) & 0xFFFF;
                    """);
        if (hasDetFeatures) {
            sb.append("""

                    // Workgroup-uniform fast path: skip all fine-LOD shared-memory & barrier work on Detail 3+!
                    if (IS_LOD_SHADER && blockStep <= 4) {
                        s_topMeta[lidX][lidY] = packedTopMeta;
                        if (localIdx == 0) {
                            s_wgBergMask = 0u;
                            s_wgDiskMask = 0u;
                            s_wgSpikeMask = 0u;
                            s_wgTreeMask = 0u;
                            s_detBergCnt = 0u;
                            s_detDiskCnt = 0u;
                            s_detSpikeCnt = 0u;
                            s_detTreeCnt = 0u;
                        }
                    """);
            if (hasDetChorus) {
                sb.append("""
                        if (localIdx == 0) {
                            s_wgChorusMask = 0u;
                        }
                        for (int ci = localIdx; ci < 100; ci += 64) {
                            s_chorusPlantMask[ci] = 0u;
                            s_chorusFlowerMask[ci] = 0u;
                            s_chorusColBaseY[ci] = -1;
                        }
                    """);
            }
            sb.append("""
                        barrier();

                        // Gather workgroup-wide biome feature masks (zero RNG work in biomes without those features!)
                        if (activeCol) {
                            uint wgSkyB = spanBiomes[spanCount];
                            uint wgTopB = (spanCount > 0) ? spanBiomes[spanCount - 1] : wgSkyB;
                            uint bMask = getBiomeDetBergMask(wgSkyB);
                            uint dMask = getBiomeDetDiskMask(wgTopB);
                            if (bMask != 0u) atomicOr(s_wgBergMask, bMask);
                            if (dMask != 0u) atomicOr(s_wgDiskMask, dMask);
                    """);
            if (hasDetChorus) {
                sb.append("""
                            uint cMask = getBiomeDetChorusMask(wgTopB) | getBiomeDetChorusMask(wgSkyB);
                            if (cMask != 0u) atomicOr(s_wgChorusMask, cMask);
                    """);
            }
            sb.append("""
                            if (blockStep <= 2) {
                                uint sMask = getBiomeDetSpikeMask(wgTopB);
                                uint tMask = getBiomeDetTreeMask(wgTopB);
                                if (sMask != 0u) atomicOr(s_wgSpikeMask, sMask);
                                if (tMask != 0u) atomicOr(s_wgTreeMask, tMask);
                            }
                        }
                        barrier();

                        populateDeterministicFeatures(wgOriginX, wgOriginZ, blockStep, localIdx, enableTreesWg, enableIceWg);
                    """);
            if (hasDetChorus) {
                sb.append("""
                        if (blockStep == 1 && s_wgChorusMask == 0u && localIdx < 8) {
                            // Probe 5-block halo (exact max chorus reach = 4 + 1 connection halo) so overhanging
                            // branches from END_HIGHLANDS -> END_MIDLANDS/void are never clipped at 8x8 WG edges.
                            const int CHORUS_PROBE_DX[8] = int[](-5, 4, 12, -5, 12, -5, 4, 12);
                            const int CHORUS_PROBE_DZ[8] = int[](-5, -5, -5, 4, 4, 12, 12, 12);
                            int px = wgOriginX + CHORUS_PROBE_DX[localIdx];
                            int pz = wgOriginZ + CHORUS_PROBE_DZ[localIdx];
                            uint pb;
                            if (IS_END_BIOME_MODE) {
                                pb = classifyBiome(px, MIN_Y + 60, pz, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
                            } else {
                                Column2D pc = evalColumn2D(float(px - g_originX), float(pz - g_originZ), px, pz);
                                pb = classifyBiome(px, MIN_Y + 60, pz, pc.temperature, pc.vegetation, pc.continents, pc.erosion, 0.0, pc.ridges);
                            }
                            uint pcMask = getBiomeDetChorusMask(pb);
                            if (pcMask != 0u) atomicOr(s_wgChorusMask, pcMask);
                        }
                        barrier();
                        populateDeterministicChorus(wgOriginX, wgOriginZ, g_originX, g_originZ,
                                blockStep, localIdx, enableTreesWg, tilePieceStart, tilePieceCount, enableEndCitiesWg);
                    """);
            }
            sb.append("""
                        barrier();
                    }
                    """);
        } else {
            sb.append("""
                    s_topMeta[lidX][lidY] = packedTopMeta;
                    barrier();
                    """);
        }
        sb.append("""
                    """);
        if (hasEndCities) {
            sb.append("""
                    // Cooperative workgroup AABB culling reusing dead s_cellAux[0..16] (0 extra shared bytes!)
                    if (enableEndCitiesWg && tilePieceCount > 0) {
                        ecCullWorkgroupPieces(wgOriginX, wgOriginZ, blockStep, tilePieceStart, tilePieceCount, localIdx);
                    }
                    """);
        }
        sb.append("""

                    if (!activeCol) {
                        return;
                    }

                    // 3. Top-down RLE emission (coalesced colZ * gridWidth + colX layout for adjacent warp lanes!)
                    int colLinearIdx = (tileIdx * params.gridWidth + colZ) * params.gridWidth + colX;
                    RunWriter writer;
                    writer.outBase = colLinearIdx * INTS_PER_COL;
                    writer.count = 0;
                    writer.lastBot = WORLD_HEIGHT;
                    writer.lastTop = WORLD_HEIGHT;
                    writer.lastBlock = 0u;
                    writer.lastBiome = 0u;
                    writer.lastSky = 0u;
                    writer.lastBlkLight = 0u;
                    uint skyBiome = spanBiomes[spanCount];
                    """);
        if (hasDetFeatures) {
            sb.append("""

                    // Apply deterministic vanilla DiskFeature patches once to the top-most span so
                    // both the structure/lake compositor and the standard span emitter share one call site.
                    if (IS_LOD_SHADER && spanCount > 0 && blockStep <= 4 && s_detDiskCnt > 0u) {
                        int topSpanIdx = spanCount - 1;
                        bool topColUnderwater = ENABLE_FLUID && !FLUID_IS_LAVA && !colCarvedByRavine
                                && (spanTop[topSpanIdx] < SEA_LEVEL_REL);
                        applyDetDisks(wx, wz, spanBiomes[topSpanIdx], spanTop[topSpanIdx], topColUnderwater,
                                spanSegStart[topSpanIdx], spanSegEnd[topSpanIdx], allSegBot, allSegTop, allSegBlk);
                    }
                    """);
        }
        sb.append("""
                    """);

        if (hasEndCities || hasDetChorus || hasDetLakes) {
            sb.append("""

                    // 3a. Exact Landmarks, Deterministic Surface Lakes & Chorus Fruit top-down column compositor
                    {
                        int ecHitCount = 0;
                        int ecMinY = WORLD_HEIGHT;
                        int ecMaxY = 0;
                    """);
            if (hasEndCities) {
                sb.append("""
                        EndCityColPiece ecHitPieces[EC_MAX_COL_PIECES];
                        int terrainTopPre = (spanCount > 0) ? spanTop[spanCount - 1] : 0;
                        if (enableEndCitiesWg && tilePieceCount > 0 && s_cellAux[16] != 0u) {
                            ecHitCount = ecGatherColumnPieces(wx, wz, blockStep, terrainTopPre, tilePieceStart, tilePieceCount,
                                    ecHitPieces, ecMinY, ecMaxY);
                        }
                    """);
            }
            if (hasDetChorus) {
                sb.append("""
                        int chorusCenterIdx = (lidY + 1) * 10 + (lidX + 1);
                        uint cPlantM = (IS_LOD_SHADER && blockStep <= 4) ? s_chorusPlantMask[chorusCenterIdx] : 0u;
                        uint cFlowerM = (IS_LOD_SHADER && blockStep <= 4) ? s_chorusFlowerMask[chorusCenterIdx] : 0u;
                        int cBaseY = (IS_LOD_SHADER && blockStep <= 4) ? s_chorusColBaseY[chorusCenterIdx] : 0;
                        bool hasDetChorusCol = (cPlantM != 0u || cFlowerM != 0u);
                        bool topTerrainIsChorusSoil = (spanCount > 0 && spanSegEnd[spanCount - 1] > spanSegStart[spanCount - 1]
                                && allSegBlk[spanSegStart[spanCount - 1]] == BLOCK_CHORUS_SOIL);
                    """);
            } else {
                sb.append("""
                        uint cPlantM = 0u;
                        uint cFlowerM = 0u;
                        int cBaseY = 0;
                        bool hasDetChorusCol = false;
                    """);
            }
            if (hasDetLakes) {
                sb.append("""
                        uint lakeInMask = 0u;
                        uint lakeRimMask = 0u;
                        int lakeBaseRelY = 0;
                        uint lakeFluidBlk = 0u;
                        uint lakeBarrierBlk = 0u;
                        bool lakeIsLava = false;
                        int lakeTerrainTop = (spanCount > 0) ? spanTop[spanCount - 1] : 0;
                        bool hasDetLakeCol = (detLakeCntWg > 0u) && evalDetLakeColumn(
                                wx, wz, lakeTerrainTop,
                                lakeInMask, lakeRimMask, lakeBaseRelY,
                                lakeFluidBlk, lakeBarrierBlk, lakeIsLava);
                    """);
            } else {
                sb.append("""
                        uint lakeInMask = 0u;
                        uint lakeRimMask = 0u;
                        int lakeBaseRelY = 0;
                        uint lakeFluidBlk = 0u;
                        uint lakeBarrierBlk = 0u;
                        bool lakeIsLava = false;
                        bool hasDetLakeCol = false;
                    """);
            }
            if (hasDetChorus) {
                sb.append("""
                        // Fast path for pure Chorus columns (no End City & no Lake): emit only the tight
                        // vertical bit-range [minBit..maxBit] above terrainTop instead of scanning the entire
                        // End Stone island block-by-block through the 3a compositor!
                        if (hasDetChorusCol && ecHitCount == 0 && !hasDetLakeCol && !HAS_SKYLIGHT && !ENABLE_FLUID) {
                            int terrainTop = (spanCount > 0) ? spanTop[spanCount - 1] : 0;
                            uint colBiome = (spanCount > 0) ? spanBiomes[spanCount - 1] : skyBiome;
                            uint anyChorusM = cPlantM | cFlowerM;
                            int hiBit = findMSB(anyChorusM);
                            int loBit = findLSB(anyChorusM);
                            int cTopRel = min(WORLD_HEIGHT, cBaseY + hiBit + 1);
                            int cBotRel = max(terrainTop, cBaseY + loBit);
                            int curC = WORLD_HEIGHT;
                            if (cTopRel > cBotRel) {
                                if (curC > cTopRel) {
                                    emitRun(writer, cTopRel, curC, BLOCK_AIR, skyBiome, 0u, 0u);
                                    curC = cTopRel;
                                }
                                for (int relY = cTopRel - 1; relY >= cBotRel; relY--) {
                                    int cb = relY - cBaseY;
                                    uint cm = 1u << uint(cb);
                                    uint cBlk = BLOCK_AIR;
                                    if ((cFlowerM & cm) != 0u) {
                                        cBlk = BLOCK_CHORUS_FLOWER;
                                    } else if ((cPlantM & cm) != 0u) {
                                        if (blockStep == 1) {
                                            uint conn = 0u;
                                            if (chorusHasAt(lidX, lidY - 1, relY)) conn |= 1u;
                                            if (chorusHasAt(lidX + 1, lidY, relY)) conn |= 2u;
                                            if (chorusHasAt(lidX, lidY + 1, relY)) conn |= 4u;
                                            if (chorusHasAt(lidX - 1, lidY, relY)) conn |= 8u;
                                            if (chorusHasAt(lidX, lidY, relY + 1)) conn |= 16u;
                                            if (chorusHasAt(lidX, lidY, relY - 1) || (relY == terrainTop && topTerrainIsChorusSoil)) {
                                                conn |= 32u;
                                            }
                                            cBlk = BLOCK_CHORUS_PLANT_STATES[conn];
                                        } else {
                                            cBlk = BLOCK_CHORUS_PLANT;
                                        }
                                    }
                                    emitRun(writer, relY, relY + 1, cBlk, (cBlk == BLOCK_AIR) ? skyBiome : colBiome, 0u, 0u);
                                }
                                curC = cBotRel;
                            }
                            if (curC > terrainTop) {
                                emitRun(writer, terrainTop, curC, BLOCK_AIR, skyBiome, 0u, 0u);
                                curC = terrainTop;
                            }
                            for (int s = spanCount - 1; s >= 0; s--) {
                                int sTop = spanTop[s];
                                int sBot = spanBot[s];
                                if (curC > sTop) {
                                    emitRun(writer, sTop, curC, BLOCK_AIR, skyBiome, 0u, 0u);
                                }
                                uint sb = spanBiomes[s];
                                int segBegin = spanSegStart[s];
                                int segEnd = spanSegEnd[s];
                                for (int k = segBegin; k < segEnd; k++) {
                                    uint blk = allSegBlk[k];
                                    emitRun(writer, allSegBot[k], allSegTop[k], blk, sb, 0u, getBlockLightEmission(blk));
                                }
                                curC = sBot;
                            }
                            if (curC > 0) {
                                emitRun(writer, 0, curC, BLOCK_AIR, skyBiome, 0u, 0u);
                            }
                            finishRuns(writer);
                            return;
                        }
                    """);
            }
            sb.append("""
                        if (ecHitCount > 0 || hasDetChorusCol || hasDetLakeCol) {
                            int terrainTop = (spanCount > 0) ? spanTop[spanCount - 1] : 0;
                            int terrainBot = (spanCount > 0) ? spanBot[0] : WORLD_HEIGHT;
                            int chorusTop = hasDetChorusCol ? min(WORLD_HEIGHT, cBaseY + 32) : 0;
                            int chorusBot = hasDetChorusCol ? max(0, cBaseY) : WORLD_HEIGHT;
                            int lakeTop = hasDetLakeCol ? min(WORLD_HEIGHT, lakeBaseRelY + 8) : 0;
                            int lakeBot = hasDetLakeCol ? max(0, lakeBaseRelY) : WORLD_HEIGHT;
                            int fluidCapTop = (ENABLE_FLUID && !colCarvedByRavine) ? SEA_LEVEL_REL : 0;
                            int activeTop = min(WORLD_HEIGHT, max(max(max(max(terrainTop, ecMaxY), chorusTop), lakeTop), fluidCapTop));
                            int activeBot = max(0, min(min(min(terrainBot, ecMinY), chorusBot), lakeBot));
                            uint colBiome = (spanCount > 0) ? spanBiomes[spanCount - 1] : skyBiome;
                            bool enableSnowCol = ((params.featureFlags & 1) != 0) ? ((params.featureFlags & 4) != 0) : ENABLE_SNOW_ICE;
                            bool freezeSeaIceCol = !FLUID_IS_LAVA && ENABLE_FLUID && !colCarvedByRavine
                                    && enableSnowCol && HAS_SKYLIGHT
                                    && activeTop >= SEA_LEVEL_REL && activeBot < SEA_LEVEL_REL
                                    && isColdEnoughToSnow(lx, lz, skyBiome, SEA_LEVEL);
                            bool snowRoofCol = enableSnowCol && HAS_SKYLIGHT
                                    && shouldSnowAt(lx, lz, colBiome, MIN_Y + max(terrainTop, ecMaxY));

                            if (activeTop < WORLD_HEIGHT) {
                                emitRun(writer, activeTop, WORLD_HEIGHT, BLOCK_AIR, skyBiome, HAS_SKYLIGHT ? 15u : 0u, 0u);
                            }

                            bool ecSeenSolid = false;
                            int ecLightDistAbove = 99;
                            uint ecLastEmitL = 0u;
                            bool runOpen = false;
                            int runTop = activeTop;
                            uint runBlk = BLOCK_AIR;
                            uint runBiome = skyBiome;
                            uint runSky = 0u;
                            uint runBlkL = 0u;

                            for (int relY = activeTop - 1; relY >= activeBot; relY--) {
                                uint blk = (ENABLE_FLUID && !colCarvedByRavine && relY < SEA_LEVEL_REL) ? BLOCK_FLUID : BLOCK_AIR;
                                uint yBiome = skyBiome;
                                for (int s = spanCount - 1; s >= 0; s--) {
                                    if (relY >= spanBot[s] && relY < spanTop[s]) {
                                        yBiome = spanBiomes[s];
                                        int sbeg = spanSegStart[s];
                                        int send = spanSegEnd[s];
                                        for (int k = sbeg; k < send; k++) {
                                            if (relY >= allSegBot[k] && relY < allSegTop[k]) {
                                                blk = allSegBlk[k];
                                                break;
                                            }
                                        }
                                        break;
                                    }
                                }
                                if (yBiome == skyBiome && spanCount > 0 && relY < terrainTop) {
                                    yBiome = colBiome;
                                }
                                if (freezeSeaIceCol && !ecSeenSolid && relY == SEA_LEVEL_REL - 1 && blk == BLOCK_FLUID) {
                                    blk = BLOCK_ICE;
                                }
                                bool isLakeRim = false;
                                bool lakeTouchedHere = false;
                                if (hasDetLakeCol && relY >= lakeBaseRelY && relY < lakeBaseRelY + 8) {
                                    int ly = relY - lakeBaseRelY;
                                    if (((lakeInMask >> uint(ly)) & 1u) != 0u) {
                                        lakeTouchedHere = true;
                                        if (ly >= 4) {
                                            blk = BLOCK_AIR;
                                        } else if (relY < terrainTop) {
                                            blk = lakeFluidBlk;
                                        }
                                    } else if (lakeBarrierBlk != 0u && ((lakeRimMask >> uint(ly)) & 1u) != 0u) {
                                        if (blk != BLOCK_AIR && blk != BLOCK_FLUID && blk != lakeFluidBlk
                                                && (ly < 4 || ((hashU32(wx, wz, uint(relY) ^ 0x1A4E570Eu) & 1u) != 0u))) {
                                            blk = lakeBarrierBlk;
                                            isLakeRim = true;
                                        }
                                    }
                                }
                    """);
            if (hasEndCities) {
                sb.append("""
                                if (ecHitCount > 0) {
                                    blk = ecEvalAtRelY(relY, blk, ecHitCount, ecHitPieces);
                                }
                    """);
            }
            if (hasDetChorus) {
                sb.append("""
                                if (hasDetChorusCol && blk == BLOCK_AIR && relY >= terrainTop
                                        && !(ecHitCount > 0 && relY >= ecMinY && relY < ecMaxY)) {
                                    int cb = relY - cBaseY;
                                    if (cb >= 0 && cb < 32) {
                                        uint cm = 1u << uint(cb);
                                        if ((cFlowerM & cm) != 0u) {
                                            blk = BLOCK_CHORUS_FLOWER;
                                        } else if ((cPlantM & cm) != 0u) {
                                            if (blockStep == 1) {
                                                uint conn = 0u;
                                                if (chorusHasAt(lidX, lidY - 1, relY)) conn |= 1u;  // NORTH
                                                if (chorusHasAt(lidX + 1, lidY, relY)) conn |= 2u;  // EAST
                                                if (chorusHasAt(lidX, lidY + 1, relY)) conn |= 4u;  // SOUTH
                                                if (chorusHasAt(lidX - 1, lidY, relY)) conn |= 8u;  // WEST
                                                if (chorusHasAt(lidX, lidY, relY + 1)) conn |= 16u; // UP
                                                if (chorusHasAt(lidX, lidY, relY - 1) || (relY == terrainTop && topTerrainIsChorusSoil)) {
                                                    conn |= 32u; // DOWN
                                                }
                                                blk = BLOCK_CHORUS_PLANT_STATES[conn];
                                            } else {
                                                blk = BLOCK_CHORUS_PLANT;
                                            }
                                        }
                                    }
                                }
                    """);
            }
            sb.append("""
                                bool isAir = (blk == BLOCK_AIR);
                                bool isWater = (!FLUID_IS_LAVA && blk == BLOCK_FLUID);
                                bool isLava = (FLUID_IS_LAVA && blk == BLOCK_FLUID)
                                        || (hasDetLakeCol && lakeIsLava && blk == lakeFluidBlk);
                                uint skyL = 0u;
                                bool exposedBefore = !ecSeenSolid;
                                if (HAS_SKYLIGHT) {
                                    if (!ecSeenSolid) {
                                        if (isWater || isAir) {
                                            skyL = 15u;
                                        } else {
                                            skyL = (ENABLE_FLUID && !FLUID_IS_LAVA && !colCarvedByRavine && relY < SEA_LEVEL_REL)
                                                    ? uint(max(0, 15 - (SEA_LEVEL_REL - relY)))
                                                    : 15u;
                                            ecSeenSolid = true;
                                        }
                                    } else {
                                        if (isAir) {
                                            skyL = HAS_CEILING ? 0u : 12u;
                                        } else if (isWater) {
                                            skyL = HAS_CEILING ? 0u : 12u;
                                        } else if (ecHitCount > 0 && !HAS_CEILING && relY >= terrainTop) {
                                            // Above-ground structure walls/posts beneath roof eaves or lamp caps receive indirect daylight
                                            skyL = 13u;
                                        } else {
                                            skyL = 0u;
                                        }
                                    }
                                } else if (!isAir && !isWater && !isLava) {
                                    ecSeenSolid = true;
                                }
                                uint ownEmit = isLava ? 15u : getBlockLightEmission(blk);
                                if (ownEmit > 0u) {
                                    ecLightDistAbove = 0;
                                    ecLastEmitL = ownEmit;
                                } else if (ecLightDistAbove < 99) {
                                    ecLightDistAbove++;
                                }
                                uint propBlkL = (ecLightDistAbove <= 3 && int(ecLastEmitL) > ecLightDistAbove * 2)
                                        ? uint(int(ecLastEmitL) - ecLightDistAbove * 2)
                                        : 0u;
                                uint blkL = max(ownEmit, propBlkL);
                                if (isLakeRim && lakeIsLava && exposedBefore) {
                                    blkL = max(blkL, 14u);
                                }
                                // Place snow layer directly above the first sky-exposed solid roof/ground in
                                // snowy biomes (eliminates snowless cutouts around villages, outposts & lake rims!)
                                if (exposedBefore && ecSeenSolid && snowRoofCol
                                        && !isWater && !isLava && !lakeTouchedHere
                                        && blk != BLOCK_SNOW_BLOCK && blk != BLOCK_SNOW && blk != BLOCK_ICE
                                        && getBlockLightEmission(blk) == 0u
                                        && runOpen && runBlk == BLOCK_AIR && runTop > relY + 1) {
                                    if (runTop > relY + 2) {
                                        emitRun(writer, relY + 2, runTop, runBlk, runBiome, runSky, runBlkL);
                                    }
                                    emitRun(writer, relY + 1, relY + 2, BLOCK_SNOW, yBiome, 15u, 0u);
                                    runTop = relY + 1;
                                    runBlk = blk;
                                    runBiome = yBiome;
                                    runSky = skyL;
                                    runBlkL = blkL;
                                } else if (!runOpen) {
                                    runOpen = true;
                                    runTop = relY + 1;
                                    runBlk = blk;
                                    runBiome = yBiome;
                                    runSky = skyL;
                                    runBlkL = blkL;
                                } else if (blk != runBlk || yBiome != runBiome || skyL != runSky || blkL != runBlkL) {
                                    emitRun(writer, relY + 1, runTop, runBlk, runBiome, runSky, runBlkL);
                                    runTop = relY + 1;
                                    runBlk = blk;
                                    runBiome = yBiome;
                                    runSky = skyL;
                                    runBlkL = blkL;
                                }
                            }
                            if (runOpen) {
                                emitRun(writer, activeBot, runTop, runBlk, runBiome, runSky, runBlkL);
                            }
                            if (activeBot > 0) {
                                uint botSky = HAS_SKYLIGHT ? (!ecSeenSolid ? 15u : (HAS_CEILING ? 0u : 10u)) : 0u;
                                if (ENABLE_FLUID && !colCarvedByRavine && 0 < SEA_LEVEL_REL) {
                                    int fTop = min(activeBot, SEA_LEVEL_REL);
                                    if (activeBot > fTop) {
                                        emitRun(writer, fTop, activeBot, BLOCK_AIR, skyBiome, botSky, 0u);
                                    }
                                    uint fSky = (!FLUID_IS_LAVA && HAS_SKYLIGHT) ? botSky : 0u;
                                    uint fBlkL = FLUID_IS_LAVA ? 15u : 0u;
                                    emitRun(writer, 0, fTop, BLOCK_FLUID, skyBiome, fSky, fBlkL);
                                } else {
                                    emitRun(writer, 0, activeBot, BLOCK_AIR, skyBiome, botSky, 0u);
                                }
                            }
                            finishRuns(writer);
                            return;
                        }
                    }
                    """);
        }
        sb.append("""

                    int cursorRel = WORLD_HEIGHT;
                    bool seenSolid = false;

                    for (int s = spanCount - 1; s >= 0; s--) {
                        int sTop = spanTop[s];
                        int sBot = spanBot[s];
                        uint spanBiome = spanBiomes[s];
                        int segBegin = spanSegStart[s];
                        int segEnd = spanSegEnd[s];
                    """);
        if (hasDetDeltas) {
            sb.append("""
                        // Apply deterministic Basalt Deltas lava/magma puddles (DeltaFeature, Detail 0..2)
                        {
                            bool enableLakesNow = ((params.featureFlags & 1) != 0) ? ((params.featureFlags & 64) != 0) : ENABLE_SURFACE_LAKES;
                            if (IS_LOD_SHADER && enableLakesNow && blockStep <= 4 && (!seenSolid || HAS_CEILING)) {
                                applyDetDeltas(wx, wz, spanBiome, sTop, colMaxSlope, segBegin, segEnd, allSegBot, allSegTop, allSegBlk);
                            }
                        }
                    """);
        }
        sb.append("""

                        uint topBlk = (segEnd > segBegin) ? allSegBlk[segBegin] : 0u;
                        uint soilKind = getSoilKind(topBlk);
                        uint topSolidSky = 0u;
                        uint topSolidBlk = 0u;
                        bool enableTreesNow = ((params.featureFlags & 1) != 0) ? ((params.featureFlags & 2) != 0) : ENABLE_TREES;
                        bool enableSnowNow = ((params.featureFlags & 1) != 0) ? ((params.featureFlags & 4) != 0) : ENABLE_SNOW_ICE;
                        bool enableIceFeatNow = ((params.featureFlags & 1) != 0) ? ((params.featureFlags & 8) != 0) : ENABLE_TREES;
                        bool enableFoliageNow = IS_LOD_SHADER && (((params.featureFlags & 1) != 0) ? ((params.featureFlags & 16) != 0) : ENABLE_FOLIAGE);

                        // Emit air, sea-level fluid/ice, snow layer, and deterministic/procedural features top-down above sTop
                        if (cursorRel > sTop) {
                            // Open air beneath overhangs/floating islands gets shaded sky light (10u), NEVER 0u,
                            // so Pass 2 never fills open-air undersides with stone!
                            uint airSky = HAS_SKYLIGHT ? (!seenSolid ? 15u : (HAS_CEILING ? 0u : 10u)) : 0u;
                            if (ENABLE_FLUID && !colCarvedByRavine && sTop < SEA_LEVEL_REL) {
                                int fluidTop = min(cursorRel, SEA_LEVEL_REL);
                                int waterDepth = max(0, fluidTop - sTop);
                                bool allowBerg = !FLUID_IS_LAVA && enableIceFeatNow && HAS_SKYLIGHT && !seenSolid
                                        && fluidTop == SEA_LEVEL_REL && cursorRel > fluidTop;
                                IcebergCol berg = IcebergCol(false, 0, 0, 0, 0u, 0u);
                                if (allowBerg) {
                                    if (HAS_FROZEN_OCEAN_EXT) {
                                        // 1. Primary vanilla SurfaceExtensions.extendFrozenOcean icebergs (exact at all detail levels!)
                                        berg = evalSurfaceIceberg(lx, lz, wx, wz, skyBiome, waterDepth, cursorRel - fluidTop);
                    """);
        if (hasDetFeatures) {
            sb.append("""
                                        // 2. Secondary deterministic vanilla IcebergFeature (packed & blue ice) on Rings 0..2
                                        if (blockStep <= 4 && getBiomeDetBergMask(skyBiome) != 0u) {
                                            IcebergCol featBerg = evalDetIceberg(wx, wz, skyBiome, waterDepth, cursorRel - fluidTop);
                                            if (featBerg.hit) {
                                                if (!berg.hit || featBerg.aboveH > berg.aboveH) {
                                                    int mergedKeel = berg.hit ? max(berg.keelD, featBerg.keelD) : featBerg.keelD;
                                                    berg = featBerg;
                                                    berg.keelD = mergedKeel;
                                                } else {
                                                    berg.keelD = max(berg.keelD, featBerg.keelD);
                                                }
                                            }
                                        }
                                    } else if (blockStep <= 4 && getBiomeDetBergMask(skyBiome) != 0u) {
                                        berg = evalDetIceberg(wx, wz, skyBiome, waterDepth, cursorRel - fluidTop);
                    """);
        }
        sb.append("""
                                    } else {
                                        berg = evalIceberg(wx, wz, blockStep, skyBiome, waterDepth, cursorRel - fluidTop);
                                    }
                                }
                                if (berg.hit) {
                                    int bergTopRel = fluidTop + berg.aboveH;
                                    int bergBotRel = max(sTop, fluidTop - berg.keelD);
                                    int snowBotRel = bergTopRel - berg.snowCap;
                                    if (cursorRel > bergTopRel) {
                                        emitRun(writer, bergTopRel, cursorRel, BLOCK_AIR, skyBiome, airSky, 0u);
                                    }
                                    if (berg.snowCap > 0) {
                                        emitRun(writer, snowBotRel, bergTopRel, berg.snowBlk, skyBiome, 15u, 0u);
                                    }
                                    if (snowBotRel > bergBotRel) {
                                        emitRun(writer, bergBotRel, snowBotRel, berg.iceBlk, skyBiome, 15u, 0u);
                                    }
                                    if (bergBotRel > sTop) {
                                        uint subSky = uint(max(0, 12 - berg.keelD));
                                        emitRun(writer, sTop, bergBotRel, BLOCK_FLUID, skyBiome, subSky, 0u);
                                    }
                                    topSolidSky = uint(max(0, 10 - waterDepth));
                                    topSolidBlk = 0u;
                                } else {
                                    // Swamp Oaks (maxWater=2), Mangroves (maxWater=5), and overhanging shoreline canopies
                                    TreeColumn waterTc = TreeColumn(false, 0, 0, 0, 0u, 0u, false, false, 0, 0u);
                    """);
        if (hasDetFeatures) {
            sb.append("""
                                    if (!FLUID_IS_LAVA && !seenSolid && enableTreesNow && blockStep <= 2
                                            && fluidTop == SEA_LEVEL_REL && (cursorRel - fluidTop >= 4)
                                            && waterDepth <= 5 && getBiomeDetTreeMask(spanBiome) != 0u) {
                                        waterTc = evalDetTree(wx, wz, wgOriginX, wgOriginZ, blockStep,
                                                spanBiome, soilKind, sTop, cursorRel, colMaxSlope);
                                    }
                    """);
        }
        sb.append("""
                                    bool frozeSurface = !FLUID_IS_LAVA && enableSnowNow && HAS_SKYLIGHT && !seenSolid
                                            && fluidTop == SEA_LEVEL_REL && fluidTop > sTop
                                            && !waterTc.hit
                                            && isColdEnoughToSnow(lx, lz, skyBiome, SEA_LEVEL);
                                    int wTrunkTop = waterTc.hit ? min(cursorRel, max(sTop, waterTc.trunkTopRel)) : sTop;
                                    bool hasWaterTrunk = waterTc.hit && (wTrunkTop > sTop);

                                    if (waterTc.hit) {
                                        bool wHasLeaves = (waterTc.leafTopRel > waterTc.leafBotRel) && (waterTc.leafTopRel > fluidTop);
                                        int wLeafTop = wHasLeaves ? min(cursorRel, waterTc.leafTopRel) : fluidTop;
                                        int wLeafBot = wHasLeaves ? max(fluidTop, waterTc.leafBotRel) : fluidTop;
                                        wHasLeaves = (wLeafTop > wLeafBot);
                                        int wAboveTrunkTop = max(fluidTop, wTrunkTop);
                                        int wFeatTop = max(wAboveTrunkTop, wHasLeaves ? wLeafTop : fluidTop);
                                        if (cursorRel > wFeatTop) {
                                            emitRun(writer, wFeatTop, cursorRel, BLOCK_AIR, skyBiome, airSky, 0u);
                                        }
                                        int wCur = wFeatTop;
                                        if (wHasLeaves) {
                                            if (wAboveTrunkTop > wLeafTop) {
                                                emitRun(writer, wLeafTop, wAboveTrunkTop, waterTc.trunkBlk, spanBiome,
                                                        HAS_SKYLIGHT ? 15u : 0u, getBlockLightEmission(waterTc.trunkBlk));
                                                wCur = wLeafTop;
                                            }
                                            emitRun(writer, wLeafBot, wCur, waterTc.leafBlk, spanBiome,
                                                    HAS_SKYLIGHT ? 15u : 0u, getBlockLightEmission(waterTc.leafBlk));
                                            wCur = wLeafBot;
                                        }
                                        if (waterTc.vineBlk != 0u && waterTc.vineBotRel < wCur && !hasWaterTrunk) {
                                            int wVineBot = max(fluidTop, waterTc.vineBotRel);
                                            if (wCur > wVineBot) {
                                                emitRun(writer, wVineBot, wCur, waterTc.vineBlk, spanBiome,
                                                        HAS_SKYLIGHT ? 12u : 0u, 0u);
                                                wCur = wVineBot;
                                            }
                                        }
                                        if (wAboveTrunkTop > fluidTop && wCur > fluidTop) {
                                            int wt = min(wCur, wAboveTrunkTop);
                                            if (wCur > wt) {
                                                emitRun(writer, wt, wCur, BLOCK_AIR, spanBiome, HAS_SKYLIGHT ? 11u : 0u, 0u);
                                            }
                                            emitRun(writer, fluidTop, wt, waterTc.trunkBlk, spanBiome,
                                                    HAS_SKYLIGHT ? (waterTc.shadesGround ? 11u : 15u) : 0u,
                                                    getBlockLightEmission(waterTc.trunkBlk));
                                            wCur = fluidTop;
                                        }
                                        if (wCur > fluidTop) {
                                            emitRun(writer, fluidTop, wCur, BLOCK_AIR, spanBiome, HAS_SKYLIGHT ? 10u : 0u, 0u);
                                        }
                                    } else {
                    """);
        if (hasDetFeatures) {
            sb.append("""
                                        // Sparse swamp lily pads floating on calm shallow swamp water (Detail 0..1)
                                        bool placeLily = false;
                                        if (!FLUID_IS_LAVA && !frozeSurface && !seenSolid && HAS_SKYLIGHT
                                                && fluidTop == SEA_LEVEL_REL && cursorRel > fluidTop
                                                && blockStep <= 2 && enableFoliageNow && waterDepth <= 4
                                                && BLOCK_LILY_PAD != 0u
                                                && ((getBiomeAquaticCfg(spanBiome) >> 24u) & 2u) != 0u) {
                                            uint lpSalt = (DET_WORLD_SEED.x * 2654435761u) ^ (DET_WORLD_SEED.y * 2246822519u) ^ 0x11179AD5u;
                                            uint lpPatch = hashU32(floorDiv(wx, 8), floorDiv(wz, 8), lpSalt ^ 0x5A17u);
                                            uint lpCell = hashU32(wx, wz, lpSalt ^ 0xC311u);
                                            uint lpThresh = ((lpPatch & 3u) == 0u) ? 24u : 8u;
                                            placeLily = ((lpCell & 0xFFu) < lpThresh);
                                        }
                                        if (placeLily) {
                                            if (cursorRel > fluidTop + 1) {
                                                emitRun(writer, fluidTop + 1, cursorRel, BLOCK_AIR, skyBiome, airSky, 0u);
                                            }
                                            emitRun(writer, fluidTop, fluidTop + 1, BLOCK_LILY_PAD, spanBiome, 15u, 0u);
                                        } else if (cursorRel > fluidTop) {
                                            emitRun(writer, fluidTop, cursorRel, BLOCK_AIR, skyBiome, airSky, 0u);
                                        }
                    """);
        } else {
            sb.append("""
                                        if (cursorRel > fluidTop) {
                                            emitRun(writer, fluidTop, cursorRel, BLOCK_AIR, skyBiome, airSky, 0u);
                                        }
                    """);
        }
        sb.append("""
                                    }
                                    int waterUpperTop = fluidTop;
                                    uint waterSky = (!FLUID_IS_LAVA && HAS_SKYLIGHT) ? (!seenSolid ? (waterTc.shadesGround ? 11u : 15u) : (HAS_CEILING ? 0u : 10u)) : 0u;
                                    uint waterBlk = FLUID_IS_LAVA ? 15u : 0u;
                                    if (hasWaterTrunk) {
                                        int subTrunkTop = min(fluidTop, wTrunkTop);
                                        if (fluidTop > subTrunkTop) {
                                            emitRun(writer, subTrunkTop, fluidTop, BLOCK_FLUID, skyBiome, waterSky, waterBlk);
                                        }
                                        emitRun(writer, sTop, subTrunkTop, waterTc.trunkBlk, spanBiome,
                                                HAS_SKYLIGHT ? uint(max(0, 11 - waterDepth)) : 0u,
                                                getBlockLightEmission(waterTc.trunkBlk));
                                        topSolidSky = HAS_SKYLIGHT ? uint(max(0, 10 - waterDepth)) : 0u;
                                        topSolidBlk = 0u;
                                    } else {
                                        if (frozeSurface) {
                                            emitRun(writer, fluidTop - 1, fluidTop, BLOCK_ICE, skyBiome, 15u, 0u);
                                            waterUpperTop = fluidTop - 1;
                                            waterSky = 14u;
                                        }
                    """);
        if (hasDetFeatures) {
            sb.append("""

                                        // Underwater seagrass, tall seagrass, kelp forests & warm-ocean coral mounds (Detail 0..2)
                                        // Emits natural seabed vegetation so DH tints seabeds identically to real ocean chunks!
                                        uint aqBlk = 0u;
                                        uint aqTipBlk = 0u;
                                        int aqH = 0;
                                        int availAqH = waterUpperTop - sTop - 1; // keep >= 1 block of water above vegetation
                                        if (!FLUID_IS_LAVA && enableFoliageNow && HAS_SKYLIGHT && !seenSolid
                                                && blockStep <= 4 && availAqH >= 1) {
                                            uint aqCfg = getBiomeAquaticCfg(spanBiome);
                                            if (aqCfg != 0u) {
                                                uint sgChance = aqCfg & 0xFFu;
                                                uint tallChance = (aqCfg >> 8u) & 0xFFu;
                                                uint kelpChance = (aqCfg >> 16u) & 0xFFu;
                                                uint aqFlags = (aqCfg >> 24u) & 0xFFu;
                                                uint aqSalt = (DET_WORLD_SEED.x * 2654435761u) ^ (DET_WORLD_SEED.y * 2246822519u) ^ 0x5EA64A55u;
                                                uint reefH = hashU32(floorDiv(wx, 12), floorDiv(wz, 12), aqSalt ^ 0xC04A1u);
                                                uint patchH = hashU32(floorDiv(wx, 8), floorDiv(wz, 8), aqSalt ^ 0xCE19u);
                                                uint cellH = hashU32(wx, wz, aqSalt ^ 0x3A91u);

                                                // 1. Warm Ocean coral mounds (solid colorful coral blocks)
                                                if ((aqFlags & 1u) != 0u && availAqH >= 3 && (reefH & 7u) == 0u) {
                                                    uint coralRoll = cellH & 0xFFu;
                                                    if (coralRoll < 96u) {
                                                        uint colorIdx = ((reefH >> 4u) + ((cellH >> 16u) & 1u)) % 5u;
                                                        aqBlk = BLOCK_CORALS[colorIdx];
                                                        aqH = min(availAqH, 1 + int((cellH >> 8u) % 3u));
                                                    }
                                                }
                                                // 2. Vanilla kelp_cold / kelp_warm: NoiseBasedCountPlacement(BIOME_INFO_NOISE / 80.0),
                                                //    exact 1..10 block height (0..9 kelp_plant + 1 kelp tip, clamped to waterDepth - 1)
                                                if (aqH == 0 && kelpChance > 0u && BLOCK_KELP != 0u) {
                                                    float kn = evalKelpDensityNoise(lx, lz);
                                                    if (kn > 0.0) {
                                                        uint effKelp = min(220u, uint(round(kn * float(kelpChance) * 2.4)));
                                                        if ((cellH & 0xFFu) < effKelp) {
                                                            int rawKelpH = 1 + int((cellH >> 8u) % 10u); // exact vanilla uniform(0..9) + 1
                                                            aqH = min(availAqH, rawKelpH);
                                                            aqBlk = (aqH > 1 && BLOCK_KELP_PLANT != 0u) ? BLOCK_KELP_PLANT : BLOCK_KELP;
                                                            aqTipBlk = (aqH > 1 && BLOCK_KELP_PLANT != 0u) ? BLOCK_KELP : 0u;
                                                        }
                                                    }
                                                }
                                                // 3. Seagrass & Tall Seagrass meadows (gives DH rich green seabed tint!)
                                                if (aqH == 0 && sgChance > 0u && BLOCK_SEAGRASS != 0u) {
                                                    bool sgCluster = ((patchH & 3u) != 3u);
                                                    uint effSg = sgCluster ? sgChance : (sgChance >> 2u);
                                                    if (((cellH >> 8u) & 0xFFu) < effSg) {
                                                        bool makeTall = (availAqH >= 2) && (BLOCK_TALL_SEAGRASS != 0u)
                                                                && (((cellH >> 16u) & 0xFFu) < tallChance);
                                                        aqBlk = makeTall ? BLOCK_TALL_SEAGRASS : BLOCK_SEAGRASS;
                                                        aqH = makeTall ? 2 : 1;
                                                    }
                                                }
                                            }
                                        }

                                        if (aqH > 0 && aqBlk != 0u) {
                                            int aqTop = sTop + aqH;
                                            if (waterUpperTop > aqTop) {
                                                emitRun(writer, aqTop, waterUpperTop, BLOCK_FLUID, skyBiome, waterSky, waterBlk);
                                            }
                                            uint aqSky = uint(max(0, 15 - (fluidTop - aqTop)));
                                            if (aqTipBlk != 0u && aqH > 1) {
                                                emitRun(writer, aqTop - 1, aqTop, aqTipBlk, spanBiome, aqSky, 0u);
                                                uint stalkSky = uint(max(0, int(aqSky) - 1));
                                                emitRun(writer, sTop, aqTop - 1, aqBlk, spanBiome, stalkSky, 0u);
                                            } else {
                                                emitRun(writer, sTop, aqTop, aqBlk, spanBiome, aqSky, 0u);
                                            }
                                        } else if (waterUpperTop > sTop) {
                                            emitRun(writer, sTop, waterUpperTop, BLOCK_FLUID, skyBiome, waterSky, waterBlk);
                                        }
                    """);
        } else {
            sb.append("""
                                        if (waterUpperTop > sTop) {
                                            emitRun(writer, sTop, waterUpperTop, BLOCK_FLUID, skyBiome, waterSky, waterBlk);
                                        }
                    """);
        }
        sb.append("""
                                        topSolidSky = (!FLUID_IS_LAVA && HAS_SKYLIGHT)
                                                ? uint(max(0, (!seenSolid ? 15 : (HAS_CEILING ? 0 : 10)) - waterDepth)) : 0u;
                                        topSolidBlk = FLUID_IS_LAVA ? 15u : 0u;
                                    }
                                }
                            } else {
                                bool allowTree = (enableTreesNow || enableIceFeatNow) && (!seenSolid || HAS_CEILING) && (cursorRel - sTop >= 4);
                                bool isCeilingSpan = HAS_CEILING || seenSolid;
                                TreeColumn tc = TreeColumn(false, 0, 0, 0, 0u, 0u, false, false, 0, 0u);
                                if (allowTree) {
                    """);
        if (hasDetFeatures) {
            sb.append("""
                                    if (!isCeilingSpan && blockStep <= 2 && enableIceFeatNow && getBiomeDetSpikeMask(spanBiome) != 0u) {
                                        tc = evalDetSpike(wx, wz, wgOriginX, wgOriginZ, blockStep,
                                                spanBiome, soilKind, sTop, cursorRel);
                                    } else if (!isCeilingSpan && blockStep <= 2 && enableTreesNow && getBiomeDetTreeMask(spanBiome) != 0u) {
                                        tc = evalDetTree(wx, wz, wgOriginX, wgOriginZ, blockStep,
                                                spanBiome, soilKind, sTop, cursorRel, colMaxSlope);
                                    } else {
                                        tc = evalProceduralTree(wx, wz, wgOriginX, wgOriginZ, blockStep,
                                                spanBiome, soilKind, sTop, cursorRel, colMaxSlope, enableIceFeatNow, isCeilingSpan);
                                        if (tc.hit && !enableTreesNow && (getBiomeTreeCfg(spanBiome).x != 11u)) {
                                            tc.hit = false;
                                        }
                                    }
                    """);
        } else {
            sb.append("""
                                    tc = evalProceduralTree(wx, wz, wgOriginX, wgOriginZ, blockStep,
                                            spanBiome, soilKind, sTop, cursorRel, colMaxSlope, enableIceFeatNow, isCeilingSpan);
                                    if (tc.hit && !enableTreesNow && (getBiomeTreeCfg(spanBiome).x != 11u)) {
                                        tc.hit = false;
                                    }
                    """);
        }
        sb.append("""
                                }
                                if (tc.hit) {
                                    bool hasLeaves = (tc.leafTopRel > tc.leafBotRel) && (tc.leafTopRel > sTop);
                                    int clampedLeafTop = hasLeaves ? min(cursorRel, tc.leafTopRel) : sTop;
                                    int clampedLeafBot = hasLeaves ? max(sTop, tc.leafBotRel) : sTop;
                                    hasLeaves = (clampedLeafTop > clampedLeafBot);
                                    int clampedTrunkTop = min(cursorRel, max(sTop, tc.trunkTopRel));

                                    int featTopRel = max(clampedTrunkTop, hasLeaves ? clampedLeafTop : sTop);
                                    bool snowOnTree = enableSnowNow && HAS_SKYLIGHT && !seenSolid
                                            && tc.canHoldSnow && (featTopRel < cursorRel)
                                            && shouldSnowAt(lx, lz, spanBiome, MIN_Y + featTopRel);
                                    int topEmitRel = snowOnTree ? (featTopRel + 1) : featTopRel;

                                    if (cursorRel > topEmitRel) {
                                        emitRun(writer, topEmitRel, cursorRel, BLOCK_AIR, skyBiome, airSky, 0u);
                                    }
                                    if (snowOnTree) {
                                        emitRun(writer, featTopRel, topEmitRel, BLOCK_SNOW, spanBiome, 15u, 0u);
                                    }
                                    // Emit trunk/leaves/under-air strictly top-down with zero overlap or gap
                                    int treeCursor = featTopRel;
                                    if (hasLeaves) {
                                        if (clampedTrunkTop > clampedLeafTop) {
                                            uint topTrunkSky = (HAS_SKYLIGHT && !seenSolid) ? 15u : 0u;
                                            emitRun(writer, clampedLeafTop, clampedTrunkTop,
                                                    tc.trunkBlk, spanBiome, topTrunkSky, getBlockLightEmission(tc.trunkBlk));
                                            treeCursor = clampedLeafTop;
                                        }
                                        uint leafSky = (HAS_SKYLIGHT && !seenSolid) ? 15u : 0u;
                                        emitRun(writer, clampedLeafBot, treeCursor,
                                                tc.leafBlk, spanBiome, leafSky, getBlockLightEmission(tc.leafBlk));
                                        treeCursor = clampedLeafBot;
                                    }
                                    if (tc.vineBlk != 0u && tc.vineBotRel < treeCursor && !(clampedTrunkTop > sTop)) {
                                        int vineBot = max(sTop, tc.vineBotRel);
                                        if (treeCursor > vineBot) {
                                            uint vineSky = (HAS_SKYLIGHT && !seenSolid) ? 12u : 0u;
                                            emitRun(writer, vineBot, treeCursor, tc.vineBlk, spanBiome, vineSky, 0u);
                                            treeCursor = vineBot;
                                        }
                                    }
                                    if (clampedTrunkTop > sTop && treeCursor > sTop) {
                                        int trunkTop = min(treeCursor, clampedTrunkTop);
                                        if (treeCursor > trunkTop) {
                                            uint gapSky = (HAS_SKYLIGHT && !seenSolid) ? 11u : 0u;
                                            emitRun(writer, trunkTop, treeCursor,
                                                    BLOCK_AIR, spanBiome, gapSky, 0u);
                                        }
                                        uint trunkSky = (HAS_SKYLIGHT && !seenSolid)
                                                ? (tc.shadesGround ? 11u : 15u) : 0u;
                                        emitRun(writer, sTop, trunkTop,
                                                tc.trunkBlk, spanBiome, trunkSky, getBlockLightEmission(tc.trunkBlk));
                                        treeCursor = sTop;
                                    }
                                    if (treeCursor > sTop) {
                                        uint underSky = (HAS_SKYLIGHT && !seenSolid) ? 10u : 0u;
                                        emitRun(writer, sTop, treeCursor, BLOCK_AIR, spanBiome, underSky, 0u);
                                    }
                                    topSolidSky = (HAS_SKYLIGHT && !seenSolid)
                                            ? (tc.shadesGround ? 10u : 15u) : 0u;
                                } else {
                                    bool snowOnGround = enableSnowNow && HAS_SKYLIGHT && !seenSolid
                                            && (sTop < cursorRel)
                                            && shouldSnowAt(lx, lz, spanBiome, MIN_Y + sTop)
                                            && (topBlk != BLOCK_SNOW_BLOCK) && (topBlk != BLOCK_SNOW)
                                            && (topBlk != BLOCK_ICE);
                                    if (snowOnGround) {
                                        if (cursorRel > sTop + 1) {
                                            emitRun(writer, sTop + 1, cursorRel, BLOCK_AIR, skyBiome, airSky, 0u);
                                        }
                                        emitRun(writer, sTop, sTop + 1, BLOCK_SNOW, spanBiome, 15u, 0u);
                                    } else {
                    """);
        if (hasDetFeatures) {
            sb.append("""
                                        // Procedural surface foliage (bamboo stalks, grass, ferns, flowers, berry bushes, riverbank reeds)
                                        uint folBlk = 0u;
                                        int folH = 0;
                                        bool isBambooFol = false;
                                        int availH = cursorRel - sTop;
                                        if (enableFoliageNow && availH >= 1 && (!seenSolid || HAS_CEILING) && colMaxSlope <= 3) {
                                            uvec4 fcfg = getBiomeFoliageCfg(spanBiome);
                                            uint fStyle = fcfg.x;
                                            uint seedSaltF = (DET_WORLD_SEED.x * 2654435761u) ^ (DET_WORLD_SEED.y * 2246822519u) ^ 0x6C8E9CF5u;
                                            // Detail 0 only: DH 3.5.0 only draws block models at Detail 0; emitting bamboo at Detail 1+
                                            // renders colliding bamboo blocks as giant 2x2 solid green pillars.
                                            if (fStyle == 2u && blockStep == 1 && soilKind == 1u && availH >= 5 && BLOCK_BAMBOO_STEM != 0u) {
                                                uint patchH = hashU32(floorDiv(wx, 8), floorDiv(wz, 8), seedSaltF ^ 0xB4B00u);
                                                uint cellH = hashU32(wx, wz, seedSaltF ^ 0x13579u);
                                                uint bThresh = ((patchH & 3u) != 0u) ? ((fcfg.y >> 16u) & 0xFFu) : 10u;
                                                if ((cellH & 0xFFu) < bThresh) {
                                                    folBlk = BLOCK_BAMBOO_STEM;
                                                    folH = min(availH, 5 + int((cellH >> 8u) % 11u));
                                                    isBambooFol = true;
                                                }
                                            }
                                            if (folH == 0 && blockStep == 1) {
                                                // Occasional riverbank sugar cane at water level
                                                if (ENABLE_FLUID && !FLUID_IS_LAVA && sTop >= SEA_LEVEL_REL && sTop <= SEA_LEVEL_REL + 1
                                                        && (soilKind == 1u || soilKind == 2u) && availH >= 3 && colMaxSlope <= 1) {
                                                    uint canePatch = hashU32(floorDiv(wx, 4), floorDiv(wz, 4), seedSaltF ^ 0xCA4E1u);
                                                    uint caneCell = hashU32(wx, wz, seedSaltF ^ 0xCA4E2u);
                                                    if ((canePatch & 7u) == 0u && (caneCell & 15u) == 0u) {
                                                        folBlk = BLOCK_SUGAR_CANE;
                                                        folH = min(availH, 2 + int((caneCell >> 8u) & 1u));
                                                    }
                                                }
                                                if (folH == 0 && fStyle != 0u) {
                                                    bool soilOk = (fStyle == 4u) ? (soilKind == 2u)
                                                                : (fStyle == 5u) ? (soilKind == 4u || soilKind == 5u)
                                                                : (soilKind == 1u);
                                                    if (soilOk) {
                                                        uint pHash = hashU32(floorDiv(wx, 4), floorDiv(wz, 4), seedSaltF ^ 0xF011Au);
                                                        uint cHash = hashU32(wx, wz, seedSaltF ^ 0x7A93Du);
                                                        uint r = cHash & 0xFFu;
                                                        uint fChance = (fcfg.y >> 8u) & 0xFFu;
                                                        uint gChance = fcfg.y & 0xFFu;
                                                        // Cluster modulation for natural meadows & flower patches
                                                        bool flowerCluster = ((pHash & 3u) == 0u);
                                                        bool grassCluster = ((pHash & 3u) != 3u);
                                                        uint effFlower = flowerCluster ? fChance : (fChance >> 2u);
                                                        uint effGrass = grassCluster ? gChance : (gChance >> 2u);
                                                        if (r < effFlower) {
                                                            folBlk = (((cHash >> 8u) & 1u) == 0u) ? (fcfg.w & 0xFFFFu) : (fcfg.w >> 16u);
                                                            folH = 1;
                                                        } else if (r < effFlower + effGrass) {
                                                            uint tChance = (fcfg.y >> 16u) & 0xFFu;
                                                            bool makeTall = (fStyle == 1u || fStyle == 3u) && availH >= 2 && (((cHash >> 16u) & 0xFFu) < tChance);
                                                            if (fStyle == 2u) {
                                                                folBlk = (fcfg.w & 0xFFFFu); // short_grass in bamboo jungle
                                                                folH = 1;
                                                            } else {
                                                                folBlk = makeTall ? (fcfg.z >> 16u) : (fcfg.z & 0xFFFFu);
                                                                folH = makeTall ? 2 : 1;
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        if (folH > 0 && folBlk != 0u) {
                                            int folTop = sTop + folH;
                                            if (cursorRel > folTop) {
                                                emitRun(writer, folTop, cursorRel, BLOCK_AIR, skyBiome, airSky, 0u);
                                            }
                                            uint folSky = HAS_SKYLIGHT ? (!seenSolid ? 15u : (HAS_CEILING ? 0u : 10u)) : 0u;
                                            if (isBambooFol && folH >= 4 && BLOCK_BAMBOO_LARGE != 0u && BLOCK_BAMBOO_SMALL != 0u) {
                                                // Vanilla BambooFeature leaf layout: top 2 LARGE, next 1 SMALL, lower stalk NONE (all AGE=1)
                                                emitRun(writer, folTop - 2, folTop, BLOCK_BAMBOO_LARGE, spanBiome, folSky, 0u);
                                                emitRun(writer, folTop - 3, folTop - 2, BLOCK_BAMBOO_SMALL, spanBiome, folSky, 0u);
                                                emitRun(writer, sTop, folTop - 3, BLOCK_BAMBOO_STEM, spanBiome, folSky, 0u);
                                            } else {
                                                emitRun(writer, sTop, folTop, folBlk, spanBiome, folSky, getBlockLightEmission(folBlk));
                                            }
                                        } else {
                                            emitRun(writer, sTop, cursorRel, BLOCK_AIR, skyBiome, airSky, 0u);
                                        }
                    """);
        } else {
            sb.append("""
                                        emitRun(writer, sTop, cursorRel, BLOCK_AIR, skyBiome, airSky, 0u);
                    """);
        }
        sb.append("""
                                    }
                                    topSolidSky = HAS_SKYLIGHT ? (!seenSolid ? 15u : (HAS_CEILING ? 0u : 10u)) : 0u;
                                }
                                if (FLUID_IS_LAVA && sTop >= SEA_LEVEL_REL && sTop <= SEA_LEVEL_REL + 14) {
                                    topSolidBlk = uint(14 - (sTop - SEA_LEVEL_REL));
                                }
                            }
                        }

                        for (int k = segBegin; k < segEnd; k++) {
                            uint blk = allSegBlk[k];
                            uint skyL = (k == segBegin) ? topSolidSky : 0u;
                            uint blkL = max((k == segBegin) ? topSolidBlk : 0u, getBlockLightEmission(blk));
                            emitRun(writer, allSegBot[k], allSegTop[k], blk, spanBiome, skyL, blkL);
                        }

                        cursorRel = sBot;
                        seenSolid = true;
                    }

                    // Emit remaining air/fluid down to relY = 0 (e.g. ocean beneath floating island, or End void)
                    if (cursorRel > 0) {
                        bool enableSnowBottom = ((params.featureFlags & 1) != 0) ? ((params.featureFlags & 4) != 0) : ENABLE_SNOW_ICE;
                        uint airSky = HAS_SKYLIGHT ? (!seenSolid ? 15u : (HAS_CEILING ? 0u : 10u)) : 0u;
                        if (ENABLE_FLUID && !colCarvedByRavine && 0 < SEA_LEVEL_REL) {
                            int fluidTop = min(cursorRel, SEA_LEVEL_REL);
                            if (cursorRel > fluidTop) {
                                emitRun(writer, fluidTop, cursorRel, BLOCK_AIR, skyBiome, airSky, 0u);
                            }
                            if (!FLUID_IS_LAVA && enableSnowBottom && HAS_SKYLIGHT && !seenSolid
                                    && fluidTop == SEA_LEVEL_REL && fluidTop > 0
                                    && isColdEnoughToSnow(lx, lz, skyBiome, SEA_LEVEL)) {
                                emitRun(writer, fluidTop - 1, fluidTop, BLOCK_ICE, skyBiome, 15u, 0u);
                                if (fluidTop - 1 > 0) {
                                    emitRun(writer, 0, fluidTop - 1, BLOCK_FLUID, skyBiome, 14u, 0u);
                                }
                            } else {
                                uint fluidSky = (!FLUID_IS_LAVA && HAS_SKYLIGHT) ? (!seenSolid ? 15u : (HAS_CEILING ? 0u : 10u)) : 0u;
                                uint fluidBlk = FLUID_IS_LAVA ? 15u : 0u;
                                emitRun(writer, 0, fluidTop, BLOCK_FLUID, skyBiome, fluidSky, fluidBlk);
                            }
                        } else {
                            emitRun(writer, 0, cursorRel, BLOCK_AIR, skyBiome, airSky, 0u);
                        }
                    }

                    finishRuns(writer);
                }
                """);
    }
}
