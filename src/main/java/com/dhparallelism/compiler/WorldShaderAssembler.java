package com.dhparallelism.compiler;

import com.dhparallelism.config.DhParallelismConfig;

import net.minecraft.world.level.biome.BiomeSource;
import net.minecraft.world.level.levelgen.NoiseGeneratorSettings;
import net.minecraft.world.level.levelgen.NoiseSettings;
import net.minecraft.world.level.levelgen.RandomState;

/**
 * Assembles the complete GLSL 450 Vulkan compute shader for a Minecraft 26.4 dimension from its
 * live NoiseRouter, BiomeSource, and MaterialRule.
 */
public final class WorldShaderAssembler {
    /** Compute workgroup size (8x8 = 64 threads per workgroup). */
    public static final int WORKGROUP_SIZE = 8;
    /** Maximum independent LOD tiles batched in a single Vulkan compute dispatch. */
    public static final int MAX_BATCH_TILES = 16;
    /** Maximum 16x16 chunks batched in a single StepTerrain Vulkan compute dispatch. */
    public static final int MAX_TERRAIN_CHUNKS = 36;
    /** Maximum 16x16 chunks batched in a single StepBiomes Vulkan compute dispatch. */
    public static final int MAX_BIOME_CHUNKS = 64;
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
            int minY,
            int height,
            int seaLevel,
            boolean hasSkyLight,
            boolean hasCeiling,
            int maxRunsPerColumn,
            int maxBatchTiles
    ) {
        public int paramsHeaderInts() {
            return WorldShaderAssembler.paramsHeaderInts(maxBatchTiles);
        }

        public int paramsBufferInts() {
            int octs = Math.max(1, noiseTable.getOctaveCount());
            return paramsHeaderInts() + maxBatchTiles * octs * 4;
        }
    }

    public record CompiledBiomeChunkShader(
            String glslSource,
            NoiseLayerTable noiseTable,
            BiomeTreeCompiler.CompiledBiomes biomes,
            int minY,
            int height,
            int quartHeight,
            int maxBatchChunks
    ) {
        public int paramsHeaderInts() {
            return WorldShaderAssembler.paramsHeaderInts(maxBatchChunks);
        }

        public int paramsBufferInts() {
            int octs = Math.max(1, noiseTable.getOctaveCount());
            return paramsHeaderInts() + maxBatchChunks * octs * 4;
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
        return assemble(
                settings,
                randomState,
                biomeSource,
                hasSkyLight,
                hasCeiling,
                config.verticalSampleStep,
                config.maxRunsPerColumn,
                MAX_BATCH_TILES,
                config.enableMaterialRules,
                config.enableSeaLevelFluid,
                config.enableProceduralTrees,
                config.enableSnowAndIce,
                config.enableSurfaceFoliage,
                true,
                true
        );
    }

    public static CompiledDimensionShader assembleChunkTerrainShader(
            NoiseGeneratorSettings settings,
            RandomState randomState,
            BiomeSource biomeSource,
            boolean hasSkyLight,
            boolean hasCeiling,
            DhParallelismConfig config
    ) {
        // High-precision terrain shader (STEP_Y=2 with linear zero-crossing refinement -> <0.5 block accuracy, 2x faster!),
        // no fake trees/snow/ice/foliage and no LOD cave-sealing (unmodified vanilla StepFeatures adds real ones!)
        return assemble(
                settings,
                randomState,
                biomeSource,
                hasSkyLight,
                hasCeiling,
                2,
                24,
                MAX_TERRAIN_CHUNKS,
                config.enableMaterialRules,
                config.enableSeaLevelFluid,
                false,
                false,
                false,
                true,
                false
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
        NoiseSettings ns = settings.noiseSettings();
        int minY = ns.minY();
        int height = ns.height();
        int seaLevel = settings.seaLevel();

        NoiseLayerTable noiseTable = new NoiseLayerTable();
        BiomeTreeCompiler.CompiledBiomes biomes = BiomeTreeCompiler.compile(biomeSource);
        DensityGlslCompiler densityCompiler = new DensityGlslCompiler(randomState, noiseTable);
        DensityGlslCompiler.CompiledRouter router = densityCompiler.compile(settings.noiseRouter());
        boolean compileFeatures = isLodShader && (enableProceduralTrees || enableSurfaceFoliage || (maxBatchTiles == MAX_BATCH_TILES));
        MaterialRuleGlslCompiler.CompiledMaterials materials = MaterialRuleGlslCompiler.compile(
                settings, randomState, noiseTable, biomeSource, biomes,
                enableMaterialRules,
                compileFeatures,
                isLodShader && (enableSnowAndIce || (maxBatchTiles == MAX_BATCH_TILES)));

        int intsPerCol = 1 + 2 * maxRuns;

        StringBuilder sb = new StringBuilder(32768);
        sb.append("#version 450\n");
        sb.append("layout(local_size_x = ").append(WORKGROUP_SIZE)
                .append(", local_size_y = ").append(WORKGROUP_SIZE)
                .append(", local_size_z = 1) in;\n\n");

        // Constants
        sb.append("const int MIN_Y = ").append(minY).append(";\n");
        sb.append("const int WORLD_HEIGHT = ").append(height).append(";\n");
        sb.append("const int SEA_LEVEL = ").append(seaLevel).append(";\n");
        sb.append("const int SEA_LEVEL_REL = ").append(Math.max(0, Math.min(height, seaLevel - minY))).append(";\n");
        sb.append("const int STEP_Y = ").append(stepY).append(";\n");
        sb.append("const int MAX_RUNS = ").append(maxRuns).append(";\n");
        sb.append("const int INTS_PER_COL = ").append(intsPerCol).append(";\n");
        sb.append("const bool HAS_SKYLIGHT = ").append(hasSkyLight).append(";\n");
        sb.append("const bool HAS_CEILING = ").append(hasCeiling).append(";\n");
        sb.append("const bool ENABLE_FLUID = ").append(enableSeaLevelFluid && !materials.fluidIsAir()).append(";\n");
        sb.append("const bool FLUID_IS_LAVA = ").append(materials.fluidIsLava()).append(";\n");
        sb.append("const bool IS_LOD_SHADER = ").append(isLodShader).append(";\n");
        sb.append("const bool ENABLE_TREES = ").append(enableProceduralTrees).append(";\n");
        sb.append("const bool ENABLE_SNOW_ICE = ").append(enableSnowAndIce).append(";\n");
        sb.append("const bool ENABLE_FOLIAGE = ").append(enableSurfaceFoliage).append(";\n");
        sb.append("const bool COMPUTE_STEEP = ").append(computeSteep).append(";\n");
        boolean useCellGrid = router.hasCellGrid() && (height % router.cellSizeY() == 0);
        int cellX = useCellGrid ? router.cellSizeX() : 4;
        int cellY = useCellGrid ? router.cellSizeY() : 8;
        int cellZ = useCellGrid ? router.cellSizeZ() : 4;
        int cellSlicesY = useCellGrid ? (height / cellY + 1) : 1;
        boolean hasCellAux = useCellGrid && router.hasCellAux();
        int col2DBytes = (router.col2DFieldCount() + 6) * 4;
        int bytesPerCorner = col2DBytes + cellSlicesY * (hasCellAux ? 8 : 4);
        int maxCorners1D = (25 * bytesPerCorner + 512 <= (isLodShader ? 13312 : 15360)) ? 5 : 3;
        int maxCornersXZ = maxCorners1D * maxCorners1D;
        int col2DBufSize = useCellGrid ? maxCornersXZ : 1;
        int coreBufSize = useCellGrid ? (maxCornersXZ * cellSlicesY) : 1;
        int auxBufSize = (useCellGrid && hasCellAux) ? (maxCornersXZ * cellSlicesY) : 1;

        sb.append("const bool USE_CELL_GRID = ").append(useCellGrid).append(";\n");
        sb.append("const int CELL_X = ").append(cellX).append(";\n");
        sb.append("const int CELL_Y = ").append(cellY).append(";\n");
        sb.append("const int CELL_Z = ").append(cellZ).append(";\n");
        sb.append("const int CELL_SLICES_Y = ").append(cellSlicesY).append(";\n");
        sb.append("const bool HAS_CELL_AUX = ").append(hasCellAux).append(";\n");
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

        sb.append("shared int s_topY[").append(WORKGROUP_SIZE)
                .append("][").append(WORKGROUP_SIZE).append("];\n");
        sb.append("shared uint s_topMeta[").append(WORKGROUP_SIZE)
                .append("][").append(WORKGROUP_SIZE).append("];\n");
        sb.append("int g_tilePhaseBase = 0;\n");
        sb.append("int g_originX = 0;\n");
        sb.append("int g_originZ = 0;\n\n");

        // Math & Noise Primitives (exact Minecraft 26.4 math) + Portable 64-bit Xoroshiro128++ RNG
        appendNoiseAndMathPrimitives(sb, router, noiseTable);
        Glsl64BitLib.appendLibrary(sb, randomState.seed());

        // Biome classifier
        appendBiomeClassifier(sb, biomes);

        // Compiled DensityFunctions (2D + 3D)
        sb.append(router.helpersGlsl()).append("\n");
        sb.append(router.column2DStructGlsl()).append("\n");
        sb.append("shared Column2D s_cornerCol2D[").append(col2DBufSize).append("];\n");
        sb.append("shared float s_cellCore[").append(coreBufSize).append("];\n");
        sb.append("shared float s_cellAux[").append(auxBufSize).append("];\n\n");
        sb.append(router.evalColumn2DGlsl()).append("\n");
        sb.append(router.evalCellCoreGlsl()).append("\n");
        sb.append(router.evalCellAuxGlsl()).append("\n");
        sb.append(router.evalDepthGlsl()).append("\n");

        // Compiled MaterialRules
        sb.append(materials.helpersGlsl()).append("\n");
        sb.append(materials.evalSurfaceDepthGlsl()).append("\n");
        sb.append(materials.evalMaterialGlsl()).append("\n");

        // Main compute kernel (includes deterministic vanilla Xoroshiro128++ features)
        appendMainKernel(sb, materials.deterministicFeatures().glslSource());

        return new CompiledDimensionShader(
                sb.toString(),
                noiseTable,
                biomes,
                materials,
                minY,
                height,
                seaLevel,
                hasSkyLight,
                hasCeiling,
                maxRuns,
                maxBatchTiles
        );
    }

    /**
     * Assembles a lightweight Vulkan compute shader that evaluates Minecraft 26.4's exact 3D
     * NoiseBiomeChunk quart grid (4 x quartHeight x 4) for up to MAX_BIOME_CHUNKS chunks in a
     * single dispatch, accelerating Distant Horizons' StepBiomes with 100% vanilla parity.
     */
    public static CompiledBiomeChunkShader assembleBiomeChunkShader(
            NoiseGeneratorSettings settings,
            RandomState randomState,
            BiomeSource biomeSource
    ) {
        NoiseSettings ns = settings.noiseSettings();
        int minY = ns.minY();
        int height = ns.height();
        int quartHeight = Math.max(1, height >> 2);

        NoiseLayerTable noiseTable = new NoiseLayerTable();
        BiomeTreeCompiler.CompiledBiomes biomes = BiomeTreeCompiler.compile(biomeSource);
        DensityGlslCompiler densityCompiler = new DensityGlslCompiler(randomState, noiseTable);
        DensityGlslCompiler.CompiledRouter router = densityCompiler.compile(settings.noiseRouter());

        StringBuilder sb = new StringBuilder(16384);
        sb.append("#version 450\n");
        sb.append("layout(local_size_x = 4, local_size_y = 4, local_size_z = 1) in;\n\n");
        sb.append("const int MIN_Y = ").append(minY).append(";\n");
        sb.append("const int QUART_HEIGHT = ").append(quartHeight).append(";\n\n");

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
        sb.append("    int pad0;\n");
        sb.append("    ivec4 tileMeta[").append(MAX_BIOME_CHUNKS).append("];\n");
        sb.append("    vec4 phases[];\n");
        sb.append("} params;\n\n");

        sb.append("layout(std430, binding = 4) writeonly buffer OutputBiomesBuffer {\n");
        sb.append("    uint data[];\n");
        sb.append("} outBuf;\n\n");

        sb.append("int g_tilePhaseBase = 0;\n");
        sb.append("int g_originX = 0;\n");
        sb.append("int g_originZ = 0;\n\n");

        appendNoiseAndMathPrimitives(sb, router, noiseTable);
        appendBiomeClassifier(sb, biomes);
        sb.append(router.helpersGlsl()).append("\n");
        sb.append(router.column2DStructGlsl()).append("\n");
        sb.append(router.evalColumn2DGlsl()).append("\n");
        sb.append(router.evalDepthGlsl()).append("\n");

        sb.append("""
                void main() {
                    int qx = int(gl_GlobalInvocationID.x);
                    int qz = int(gl_GlobalInvocationID.y);
                    int chunkIdx = int(gl_GlobalInvocationID.z);
                    if (qx >= 4 || qz >= 4 || chunkIdx >= params.tileCount) {
                        return;
                    }
                    ivec4 tm = params.tileMeta[chunkIdx];
                    g_originX = tm.x;
                    g_originZ = tm.y;
                    g_tilePhaseBase = chunkIdx * params.octaveCount;

                    int localBlockX = qx * 4;
                    int localBlockZ = qz * 4;
                    int wx = g_originX + localBlockX;
                    int wz = g_originZ + localBlockZ;
                    float lx = float(localBlockX);
                    float lz = float(localBlockZ);

                    Column2D col2d = evalColumn2D(lx, lz, wx, wz);
                    int outBase = (chunkIdx * 16 + qx * 4 + qz) * QUART_HEIGHT;
                    for (int qy = 0; qy < QUART_HEIGHT; qy++) {
                        int wy = MIN_Y + qy * 4;
                        float d3d = evalDepth3D(lx, float(wy), lz, wx, wy, wz, col2d);
                        outBuf.data[outBase + qy] = classifyBiome(
                                wx, wy, wz,
                                col2d.temperature, col2d.vegetation,
                                col2d.continents, col2d.erosion, d3d, col2d.ridges);
                    }
                }
                """);

        return new CompiledBiomeChunkShader(
                sb.toString(),
                noiseTable,
                biomes,
                minY,
                height,
                quartHeight,
                MAX_BIOME_CHUNKS
        );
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
                    int r = a % b;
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
            sb.append("    int rx = x % 2;\n");
            sb.append("    int rz = z % 2;\n");
            sb.append("    float h = 100.0 - sqrt(float(x * x + z * z)) * 8.0;\n");
            sb.append("    h = clamp(h, -100.0, 80.0);\n");
            sb.append("    int base = ").append(permBase).append(";\n");
            sb.append("    vec4 ph = params.phases[g_tilePhaseBase + ").append(octIdx).append("];\n");
            sb.append("    for (int dx = -12; dx <= 12; dx++) {\n");
            sb.append("        for (int dz = -12; dz <= 12; dz++) {\n");
            sb.append("            int cx = hx + dx;\n");
            sb.append("            int cz = hz + dz;\n");
            sb.append("            if (cx * cx + cz * cz > 4096 && simplex2D(base, float(cx) + ph.x, float(cz) + ph.y) < -0.9) {\n");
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

                    uint classifyBiome(int wx, int wy, int wz, float temp, float hum, float cont, float eros, float depth, float weird) {
                        vec4 t0123 = vec4(temp, hum, cont, eros);
                        vec3 t456 = vec3(depth, weird, 0.0);
                        // Iterative parent-cursor DFS stack: supports arbitrary branching factor (MC 26.4 uses 19-ary R-Tree!)
                        // Depth 12 supports up to 19^12 leaves with zero stack overflow and minimal register pressure.
                        int nodeStack[12];
                        int cursorStack[12];
                        int sp = 0;
                        float bestDist = 1e30;
                        uint bestBiome = 0u;

                        int rootCount = biomeTree.nodes[0].childCount;
                        int rootStart = biomeTree.nodes[0].childStartOrBiome;
                        if (rootCount == 0) {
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
                    """);
        } else if (biomes.mode() == BiomeTreeCompiler.Mode.THE_END) {
            sb.append("""
                    uint classifyBiome(int wx, int wy, int wz, float temp, float hum, float cont, float eros, float depth, float weird) {
                        int sx = wx >> 4;
                        int sz = wz >> 4;
                        if (sx * sx + sz * sz <= 4096) {
                            return 0u; // the_end
                        }
                        if (eros > 0.25) return 1u;      // end_highlands
                        if (eros >= -0.0625) return 2u;  // end_midlands
                        if (eros < -0.21875) return 3u;  // small_end_islands
                        return 4u;                       // end_barrens
                    }
                    """);
        } else {
            sb.append("""
                    uint classifyBiome(int wx, int wy, int wz, float temp, float hum, float cont, float eros, float depth, float weird) {
                        return 0u;
                    }
                    """);
        }
        sb.append("\n");
    }

    private static void appendMainKernel(StringBuilder sb, String detFeaturesGlsl) {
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
                    if (w.count > 0 && (w.count >= MAX_RUNS
                            || (w.lastBot == topRel && w.lastBlock == blockId && w.lastBiome == biomeId
                                && w.lastSky == skyLight && w.lastBlkLight == blkLight))) {
                        w.lastBot = botRel;
                        outBuf.data[w.outBase + 1 + (w.count - 1) * 2] = packWord0(w.lastBot, w.lastTop, w.lastSky, w.lastBlkLight);
                        return;
                    }
                    int slot = w.outBase + 1 + w.count * 2;
                    outBuf.data[slot] = packWord0(botRel, topRel, skyLight, blkLight);
                    outBuf.data[slot + 1] = packWord1(blockId, biomeId);
                    w.count++;
                    w.lastBot = botRel;
                    w.lastTop = topRel;
                    w.lastBlock = blockId;
                    w.lastBiome = biomeId;
                    w.lastSky = skyLight;
                    w.lastBlkLight = blkLight;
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
                    TreeColumn res = TreeColumn(false, 0, 0, 0, 0u, 0u, false, false);
                    int headroom = cursorRel - sTop;
                    uvec4 cfg = getBiomeTreeCfg(biomeId);
                    uint style = cfg.x;
                    if (style == 0u || style == 12u || headroom < 4 || (style == 11u && !allowIceSpikes)) {
                        return res;
                    }

                    uint cellDensity = cfg.y & 0xFFu;
                    uint coarseCoverage = (cfg.y >> 8u) & 0xFFu;
                    uint altChance = (cfg.y >> 16u) & 0xFFu;
                    uint seedSalt = (uint(permBuf.perms[0]) * 1664525u) ^ (uint(permBuf.perms[1]) * 1013904223u) ^ 0x517CC1B7u;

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
                                } else {
                                    bestLeafBot = min(bestLeafBot, absLeafBot);
                                    if (absLeafTop >= bestLeafTop) {
                                        bestLeafTop = absLeafTop;
                                        bestLeafBlk = leafBlk;
                                    }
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
                    uint seedSalt = (uint(permBuf.perms[0]) * 2654435761u) ^ (uint(permBuf.perms[1]) * 2246822519u) ^ 0x1CEBE46u;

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
        sb.append(detFeaturesGlsl);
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

                    // 1. SINGLE call site for evalColumn2D (avoids 3x driver OCG/SPIR-V inlining bloat!)
                    int totalCornersXZ = cornersX * cornersZ;
                    bool do2d = useCellGrid ? (localIdx < totalCornersXZ) : activeCol;
                    int q2x = wx;
                    int q2z = wz;
                    if (useCellGrid && do2d) {
                        q2x = baseCellX + (localIdx % cornersX) * CELL_X;
                        q2z = baseCellZ + (localIdx / cornersX) * CELL_Z;
                    }
                    Column2D col2d;
                    if (do2d) {
                        col2d = evalColumn2D(float(q2x - g_originX), float(q2z - g_originZ), q2x, q2z);
                        if (useCellGrid) {
                            s_cornerCol2D[localIdx] = col2d;
                        }
                    }
                    if (useCellGrid) {
                        barrier();
                    }

                    // 2. SINGLE call site for evalCellCore3D + evalCellAux3D (avoids 3x driver OCG inlining bloat!)
                    int spanBot[MAX_SOLID_SPANS];
                    int spanTop[MAX_SOLID_SPANS];
                    int spanCount = 0;

                    int totalSamples = totalCornersXZ * CELL_SLICES_Y;
                    int coarseSteps = WORLD_HEIGHT / STEP_Y + 1;
                    bool coarseTopDown = IS_LOD_SHADER && !useCellGrid && HAS_SKYLIGHT && !HAS_CEILING;
                    int caveCutoffRel = max(0, SEA_LEVEL_REL - 4);
                    int loopLimit = useCellGrid ? max(0, (totalSamples - localIdx + 63) / 64) : (activeCol ? (coarseSteps + 4) : 0);
                    float prevD = -1.0;
                    bool coarseInSolid = false;
                    int coarseSpanStart = 0;
                    int tdRelY = WORLD_HEIGHT;
                    int tdPrevRelY = WORLD_HEIGHT;
                    int tdStep = STEP_Y;
                    bool tdInSolid = false;
                    int tdSpanTop = WORLD_HEIGHT;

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
                            int cx = cIdx % cornersX;
                            int cz = cIdx / cornersX;
                            sWx = baseCellX + cx * CELL_X;
                            sWz = baseCellZ + cz * CELL_Z;
                            sWy = MIN_Y + cy * CELL_Y;
                            sCol2d = s_cornerCol2D[cIdx];
                        } else if (coarseTopDown) {
                            relY = tdRelY;
                            sWx = wx;
                            sWz = wz;
                            sWy = MIN_Y + relY;
                            sCol2d = col2d;
                        } else {
                            relY = min(iter * STEP_Y, WORLD_HEIGHT);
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
                            if (iter == 0) {
                                tdInSolid = nowSolid;
                                tdSpanTop = WORLD_HEIGHT;
                            } else if (nowSolid != tdInSolid) {
                                if (tdPrevRelY - relY > STEP_Y) {
                                    // Stepped 16 blocks across a surface boundary; refine the skipped 8-block midpoint!
                                    tdStep = STEP_Y;
                                    tdRelY = tdPrevRelY - STEP_Y;
                                    continue;
                                }
                                float denom = coreVal - prevD;
                                float t = abs(denom) > 1e-6 ? clamp(coreVal / denom, 0.0, 1.0) : 0.5;
                                int splitRel = clamp(relY + int(round(t * float(tdPrevRelY - relY))), 0, WORLD_HEIGHT);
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
                            // Adaptive stride: 16-block jumps through deep empty sky air, 8-block precision near terrain
                            tdStep = (!tdInSolid && coreVal < -0.45 && relY >= STEP_Y * 2) ? (STEP_Y * 2) : STEP_Y;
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
                                int splitRel = clamp((relY - STEP_Y) + int(round(t * float(STEP_Y))), 0, WORLD_HEIGHT);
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

                    if (useCellGrid) {
                        barrier();
                        // Exact 27-neighbor surface-shell check: skip evalCellAux3D (noodle caves) in pure sky
                        // (~65% of slices) AND deep buried stone in sunlit Overworld (where Pass 2 seals dark caves)!
                        if (HAS_CELL_AUX) {
                            bool surfaceShellOnly = IS_LOD_SHADER && HAS_SKYLIGHT && !HAS_CEILING;
                            for (int iter = 0; iter < loopLimit; iter++) {
                                int cellSampleIdx = localIdx + iter * 64;
                                int cy = cellSampleIdx % CELL_SLICES_Y;
                                int cIdx = cellSampleIdx / CELL_SLICES_Y;
                                int cx = cIdx % cornersX;
                                int cz = cIdx / cornersX;
                                bool nearSolid = false;
                                bool nearAir = false;
                                int xLo = max(0, cx - 1);
                                int xHi = min(cornersX - 1, cx + 1);
                                int zLo = max(0, cz - 1);
                                int zHi = min(cornersZ - 1, cz + 1);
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
                                float auxVal = 1.0;
                                if (nearSolid && (!surfaceShellOnly || nearAir)) {
                                    int sWx = baseCellX + cx * CELL_X;
                                    int sWz = baseCellZ + cz * CELL_Z;
                                    int sWy = MIN_Y + cy * CELL_Y;
                                    auxVal = clamp(evalCellAux3D(float(sWx - g_originX), float(sWy), float(sWz - g_originZ),
                                            sWx, sWy, sWz, s_cornerCol2D[cIdx]), -1.0, 1.0);
                                }
                                s_cellAux[cellSampleIdx] = auxVal;
                            }
                            barrier();
                        }
                    } else if (!coarseTopDown && activeCol && coarseInSolid && WORLD_HEIGHT > coarseSpanStart) {
                        if (spanCount < MAX_SOLID_SPANS) {
                            spanBot[spanCount] = coarseSpanStart;
                            spanTop[spanCount] = WORLD_HEIGHT;
                            spanCount++;
                        } else {
                            spanTop[MAX_SOLID_SPANS - 1] = WORLD_HEIGHT;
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

                        bool inSolid = false;
                        int curSpanStart = 0;
                        float corePrev = mix(mix(s_cellCore[b00], s_cellCore[b10], fx),
                                             mix(s_cellCore[b01], s_cellCore[b11], fx), fz);
                        float auxPrev = 1.0;
                        if (HAS_CELL_AUX) {
                            auxPrev = mix(mix(s_cellAux[b00], s_cellAux[b10], fx),
                                          mix(s_cellAux[b01], s_cellAux[b11], fx), fz);
                        }

                        for (int cy = 0; cy < CELL_SLICES_Y - 1; cy++) {
                            float coreNext = mix(mix(s_cellCore[b00 + cy + 1], s_cellCore[b10 + cy + 1], fx),
                                                 mix(s_cellCore[b01 + cy + 1], s_cellCore[b11 + cy + 1], fx), fz);
                            float auxNext = 1.0;
                            if (HAS_CELL_AUX) {
                                auxNext = mix(mix(s_cellAux[b00 + cy + 1], s_cellAux[b10 + cy + 1], fx),
                                              mix(s_cellAux[b01 + cy + 1], s_cellAux[b11 + cy + 1], fx), fz);
                            }

                            int cellBaseRel = cy * CELL_Y;
                            if (corePrev <= 0.0 && coreNext <= 0.0) {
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
                            } else if (corePrev > 0.0 && coreNext > 0.0 && (!HAS_CELL_AUX || (auxPrev > 0.0 && auxNext > 0.0))) {
                                if (!inSolid) {
                                    curSpanStart = cellBaseRel;
                                    inSolid = true;
                                }
                            } else {
                                for (int subY = 0; subY < CELL_Y; subY++) {
                                    int relY = cellBaseRel + subY;
                                    float fy = float(subY) * (1.0 / float(CELL_Y));
                                    bool nowSolid = (mix(corePrev, coreNext, fy) > 0.0);
                                    if (nowSolid && HAS_CELL_AUX) {
                                        nowSolid = (mix(auxPrev, auxNext, fy) > 0.0);
                                    }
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
                        if (inSolid && WORLD_HEIGHT > curSpanStart) {
                            if (spanCount < MAX_SOLID_SPANS) {
                                spanBot[spanCount] = curSpanStart;
                                spanTop[spanCount] = WORLD_HEIGHT;
                                spanCount++;
                            } else {
                                spanTop[MAX_SOLID_SPANS - 1] = WORLD_HEIGHT;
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

                    // Share surface heights across the 8x8 workgroup (used for exact SteepCondition, cliff slope
                    // suppression on coarse LODs, and upright hillside trunk-height anchoring on fine LODs).
                    int myTop = (activeCol && spanCount > 0) ? spanTop[spanCount - 1] : 0;
                    s_topY[lidX][lidY] = myTop;
                    barrier();

                    int colMaxSlope = 0;
                    int colMaxDrop = 6;
                    bool isInteriorWg = (lidX > 0 && lidX < 7 && lidY > 0 && lidY < 7);
                    bool isSteepCol = false;
                    int prelimSurface = 0;
                    int surfaceDepth = 0;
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
                        if (isInteriorWg) {
                            colMaxDrop = max(max(myTop - hW, myTop - hE), max(myTop - hN, myTop - hS));
                        }
                        isSteepCol = COMPUTE_STEEP && (blockStep == 1) && (colMaxSlope >= 4);

                        prelimSurface = int(floor(col2d.prelimSurface));
                        if (spanCount > 0) {
                            surfaceDepth = evalSurfaceDepth(lx, lz, wx, wz);
                            surfaceSecondary = evalSurfaceSecondary(lx, lz);
                        }

                        // Base biome + per-span biomes evaluated via a SINGLE classifyBiome call site
                        // at exact Minecraft quart coordinates (QuartPos.toBlock(qx, qy, qz)), skipping
                        // duplicate evaluations when consecutive samples land on the same quart Y.
                        int qxBlk = floorDiv(wx, 4) * 4;
                        int qzBlk = floorDiv(wz, 4) * 4;
                        float qlx = float(qxBlk - g_originX);
                        float qlz = float(qzBlk - g_originZ);
                        int refY = clamp(max(prelimSurface, SEA_LEVEL), MIN_Y, MIN_Y + WORLD_HEIGHT - 1);
                        int prevQSampleY = -2147483648;
                        uint prevBiome = 0u;
                        for (int bi = 0; bi <= spanCount; bi++) {
                            int sampleY = (bi == spanCount) ? refY : (MIN_Y + spanTop[bi] - 1);
                            int qSampleY = clamp(floorDiv(sampleY, 4) * 4, MIN_Y, MIN_Y + WORLD_HEIGHT - 4);
                            if (qSampleY == prevQSampleY) {
                                spanBiomes[bi] = prevBiome;
                            } else {
                                float sampleDepth = evalDepth3D(qlx, float(qSampleY), qlz, qxBlk, qSampleY, qzBlk, biomeCol2d);
                                prevBiome = classifyBiome(qxBlk, qSampleY, qzBlk, biomeCol2d.temperature, biomeCol2d.vegetation,
                                        biomeCol2d.continents, biomeCol2d.erosion, sampleDepth, biomeCol2d.ridges);
                                prevQSampleY = qSampleY;
                                spanBiomes[bi] = prevBiome;
                            }
                        }

                        // Pre-evaluate ALL solid span materials via ONE SINGLE evalMaterialBlock call site
                        // BEFORE barrier() (cuts driver SPIR-V inliner CFG size in half -> ~2-4x faster compile!).
                        for (int s = spanCount - 1; s >= 0; s--) {
                            spanSegStart[s] = totalSegs;
                            int sTop = spanTop[s];
                            int sBot = spanBot[s];
                            uint spanBiome = spanBiomes[s];
                            int waterH = (ENABLE_FLUID && sTop < SEA_LEVEL_REL) ? SEA_LEVEL : -2147483648;
                            int spanH = sTop - sBot;

                            bool fastBuriedCap = IS_LOD_SHADER && HAS_SKYLIGHT && !HAS_CEILING && isInteriorWg && (spanCount == 1);
                            int maxCapForSpan = (s == spanCount - 1) ? 6 : 2;
                            int capDepth = fastBuriedCap ? min(spanH, clamp(colMaxDrop + 1, 1, 6)) : min(spanH, maxCapForSpan);
                            int capBottomRel = sTop - capDepth;

                            int locBot[9];
                            int locTop[9];
                            int locSampleRel[9];
                            int locCnt = 0;
                            for (int d = 0; d < capDepth; d++) {
                                int yRel = sTop - 1 - d;
                                locBot[locCnt] = yRel;
                                locTop[locCnt] = yRel + 1;
                                locSampleRel[locCnt] = yRel;
                                locCnt++;
                            }
                            if (capBottomRel > sBot) {
                                if (fastBuriedCap && colMaxDrop < capDepth) {
                                    locBot[locCnt] = sBot;
                                    locTop[locCnt] = capBottomRel;
                                    locSampleRel[locCnt] = -1;
                                    locCnt++;
                                } else {
                                    int remTop = capBottomRel;
                                    int zeroRel = clamp(-MIN_Y, sBot, remTop);
                                    if (remTop > zeroRel) {
                                        locBot[locCnt] = zeroRel;
                                        locTop[locCnt] = remTop;
                                        locSampleRel[locCnt] = (remTop + zeroRel) / 2;
                                        locCnt++;
                                        remTop = zeroRel;
                                    }
                                    int bedrockTop = min(remTop, sBot + 1);
                                    if (remTop > bedrockTop) {
                                        locBot[locCnt] = bedrockTop;
                                        locTop[locCnt] = remTop;
                                        locSampleRel[locCnt] = (remTop + bedrockTop) / 2;
                                        locCnt++;
                                        remTop = bedrockTop;
                                    }
                                    if (remTop > sBot) {
                                        locBot[locCnt] = sBot;
                                        locTop[locCnt] = remTop;
                                        locSampleRel[locCnt] = sBot;
                                        locCnt++;
                                    }
                                }
                            }

                            // Reserve at least 1 segment slot for each remaining lower span (0..s-1)
                            // so no span ever overflows into an adjacent span or leaves a vertical gap.
                            int maxSegsForSpan = MAX_TOTAL_SEGS - s;
                            for (int k = 0; k < locCnt; k++) {
                                if (totalSegs >= maxSegsForSpan) {
                                    if (totalSegs > spanSegStart[s]) {
                                        allSegBot[totalSegs - 1] = sBot;
                                    }
                                    break;
                                }
                                int sampleRel = locSampleRel[k];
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
                                            waterH, surfaceDepth, surfaceSecondary, prelimSurface, isSteepCol);
                                }
                                allSegBot[totalSegs] = (totalSegs + 1 >= maxSegsForSpan) ? sBot : locBot[k];
                                allSegTop[totalSegs] = locTop[k];
                                allSegBlk[totalSegs] = blkVal;
                                totalSegs++;
                                if (allSegBot[totalSegs - 1] <= sBot) {
                                    break;
                                }
                            }
                            spanSegEnd[s] = totalSegs;
                        }

                        if (spanCount > 0 && spanSegEnd[spanCount - 1] > spanSegStart[spanCount - 1]) {
                            int topS = spanCount - 1;
                            uint tSoil = getSoilKind(allSegBlk[spanSegStart[topS]]);
                            packedTopMeta = (tSoil << 24u) | (uint(min(colMaxSlope, 255)) << 16u) | (spanBiomes[topS] & 0xFFFFu);
                        }
                    }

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
                    barrier();

                    // Gather workgroup-wide biome feature masks (zero RNG work in biomes without those features!)
                    if (IS_LOD_SHADER && activeCol && blockStep <= 4) {
                        uint wgSkyB = spanBiomes[spanCount];
                        uint wgTopB = (spanCount > 0) ? spanBiomes[spanCount - 1] : wgSkyB;
                        uint bMask = getBiomeDetBergMask(wgSkyB);
                        uint dMask = getBiomeDetDiskMask(wgTopB);
                        if (bMask != 0u) atomicOr(s_wgBergMask, bMask);
                        if (dMask != 0u) atomicOr(s_wgDiskMask, dMask);
                        if (blockStep <= 2) {
                            uint sMask = getBiomeDetSpikeMask(wgTopB);
                            uint tMask = getBiomeDetTreeMask(wgTopB);
                            if (sMask != 0u) atomicOr(s_wgSpikeMask, sMask);
                            if (tMask != 0u) atomicOr(s_wgTreeMask, tMask);
                        }
                    }
                    barrier();

                    bool enableTreesWg = IS_LOD_SHADER && (((params.featureFlags & 1) != 0) ? ((params.featureFlags & 2) != 0) : ENABLE_TREES);
                    bool enableIceWg = IS_LOD_SHADER && (((params.featureFlags & 1) != 0) ? ((params.featureFlags & 8) != 0) : ENABLE_TREES);
                    if (IS_LOD_SHADER && blockStep <= 4) {
                        populateDeterministicFeatures(wgOriginX, wgOriginZ, blockStep, localIdx, enableTreesWg, enableIceWg);
                    }
                    barrier();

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

                    int cursorRel = WORLD_HEIGHT;
                    bool seenSolid = false;

                    for (int s = spanCount - 1; s >= 0; s--) {
                        int sTop = spanTop[s];
                        int sBot = spanBot[s];
                        uint spanBiome = spanBiomes[s];
                        int segBegin = spanSegStart[s];
                        int segEnd = spanSegEnd[s];

                        // Apply deterministic vanilla DiskFeature patches (sand/gravel/clay seabeds, ice_patch, disk_grass)
                        if (IS_LOD_SHADER && !seenSolid && blockStep <= 4 && s_detDiskCnt > 0u) {
                            bool colUnderwater = ENABLE_FLUID && !FLUID_IS_LAVA && (sTop < SEA_LEVEL_REL);
                            applyDetDisks(wx, wz, spanBiome, sTop, colUnderwater,
                                    segBegin, segEnd, allSegBot, allSegTop, allSegBlk);
                        }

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
                            if (ENABLE_FLUID && sTop < SEA_LEVEL_REL) {
                                int fluidTop = min(cursorRel, SEA_LEVEL_REL);
                                int waterDepth = max(0, fluidTop - sTop);
                                bool allowBerg = !FLUID_IS_LAVA && enableIceFeatNow && HAS_SKYLIGHT && !seenSolid
                                        && fluidTop == SEA_LEVEL_REL && cursorRel > fluidTop;
                                IcebergCol berg = IcebergCol(false, 0, 0, 0, 0u, 0u);
                                if (allowBerg) {
                                    if (HAS_FROZEN_OCEAN_EXT) {
                                        // 1. Primary vanilla SurfaceExtensions.extendFrozenOcean icebergs (exact at all detail levels!)
                                        berg = evalSurfaceIceberg(lx, lz, wx, wz, skyBiome, waterDepth, cursorRel - fluidTop);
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
                                    if (cursorRel > fluidTop) {
                                        emitRun(writer, fluidTop, cursorRel, BLOCK_AIR, skyBiome, airSky, 0u);
                                    }
                                    bool frozeSurface = !FLUID_IS_LAVA && enableSnowNow && HAS_SKYLIGHT && !seenSolid
                                            && fluidTop == SEA_LEVEL_REL && fluidTop > sTop
                                            && isColdEnoughToSnow(lx, lz, skyBiome, SEA_LEVEL);
                                    int waterUpperTop = fluidTop;
                                    uint waterSky = (!FLUID_IS_LAVA && HAS_SKYLIGHT) ? (!seenSolid ? 15u : (HAS_CEILING ? 0u : 10u)) : 0u;
                                    uint waterBlk = FLUID_IS_LAVA ? 15u : 0u;
                                    if (frozeSurface) {
                                        emitRun(writer, fluidTop - 1, fluidTop, BLOCK_ICE, skyBiome, 15u, 0u);
                                        waterUpperTop = fluidTop - 1;
                                        waterSky = 14u;
                                    }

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
                                            uint aqSalt = (uint(permBuf.perms[0]) * 2654435761u) ^ 0x5EA64A55u;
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
                                    topSolidSky = (!FLUID_IS_LAVA && HAS_SKYLIGHT)
                                            ? uint(max(0, (!seenSolid ? 15 : (HAS_CEILING ? 0 : 10)) - waterDepth)) : 0u;
                                    topSolidBlk = FLUID_IS_LAVA ? 15u : 0u;
                                }
                            } else {
                                bool allowTree = (enableTreesNow || enableIceFeatNow) && (!seenSolid || HAS_CEILING) && (cursorRel - sTop >= 4);
                                bool isCeilingSpan = HAS_CEILING || seenSolid;
                                TreeColumn tc = TreeColumn(false, 0, 0, 0, 0u, 0u, false, false);
                                if (allowTree) {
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
                                            && (topBlk != BLOCK_ICE) && (soilKind != 2u);
                                    if (snowOnGround) {
                                        if (cursorRel > sTop + 1) {
                                            emitRun(writer, sTop + 1, cursorRel, BLOCK_AIR, skyBiome, airSky, 0u);
                                        }
                                        emitRun(writer, sTop, sTop + 1, BLOCK_SNOW, spanBiome, 15u, 0u);
                                    } else {
                                        // Procedural surface foliage (bamboo stalks, grass, ferns, flowers, berry bushes, riverbank reeds)
                                        uint folBlk = 0u;
                                        int folH = 0;
                                        int availH = cursorRel - sTop;
                                        if (enableFoliageNow && availH >= 1 && (!seenSolid || HAS_CEILING) && colMaxSlope <= 3) {
                                            uvec4 fcfg = getBiomeFoliageCfg(spanBiome);
                                            uint fStyle = fcfg.x;
                                            uint seedSaltF = (uint(permBuf.perms[0]) * 2654435761u) ^ 0x6C8E9CF5u;
                                            if (fStyle == 2u && blockStep <= 2 && soilKind == 1u && availH >= 4) {
                                                // Bamboo jungle stalks (natural dense patches visible in Rings 0 & 1!)
                                                int bx = floorDiv(wx, blockStep);
                                                int bz = floorDiv(wz, blockStep);
                                                uint patchH = hashU32(floorDiv(wx, 8), floorDiv(wz, 8), seedSaltF ^ 0xB4B00u);
                                                uint cellH = hashU32(bx, bz, seedSaltF ^ 0x13579u);
                                                uint bThresh = ((patchH & 3u) != 0u) ? ((fcfg.y >> 16u) & 0xFFu) : 14u;
                                                if ((cellH & 0xFFu) < bThresh) {
                                                    folBlk = fcfg.z & 0xFFFFu; // minecraft:bamboo
                                                    folH = min(availH, 6 + int((cellH >> 8u) % 8u));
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
                                            emitRun(writer, sTop, folTop, folBlk, spanBiome, folSky, getBlockLightEmission(folBlk));
                                        } else {
                                            emitRun(writer, sTop, cursorRel, BLOCK_AIR, skyBiome, airSky, 0u);
                                        }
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
                        if (ENABLE_FLUID && 0 < SEA_LEVEL_REL) {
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

                    outBuf.data[writer.outBase] = uint(writer.count);
                }
                """);
    }
}
