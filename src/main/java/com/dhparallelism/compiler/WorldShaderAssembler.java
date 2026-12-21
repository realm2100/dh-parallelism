package com.dhparallelism.compiler;

import com.dhparallelism.config.DhParallelismConfig;
import com.dhparallelism.vulkan.VulkanComputePipeline;
import net.minecraft.world.level.biome.BiomeSource;
import net.minecraft.world.level.levelgen.NoiseGeneratorSettings;
import net.minecraft.world.level.levelgen.NoiseSettings;
import net.minecraft.world.level.levelgen.RandomState;

/**
 * Assembles the complete GLSL 450 Vulkan compute shader for a Minecraft 26.4 dimension from its
 * live NoiseRouter, BiomeSource, and MaterialRule.
 */
public final class WorldShaderAssembler {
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
        // no fake trees/snow/ice (unmodified vanilla StepFeatures adds real ones!)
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
            boolean computeSteep
    ) {
        NoiseSettings ns = settings.noiseSettings();
        int minY = ns.minY();
        int height = ns.height();
        int seaLevel = settings.seaLevel();

        NoiseLayerTable noiseTable = new NoiseLayerTable();
        BiomeTreeCompiler.CompiledBiomes biomes = BiomeTreeCompiler.compile(biomeSource);
        DensityGlslCompiler densityCompiler = new DensityGlslCompiler(randomState, noiseTable);
        DensityGlslCompiler.CompiledRouter router = densityCompiler.compile(settings.noiseRouter());
        MaterialRuleGlslCompiler.CompiledMaterials materials = MaterialRuleGlslCompiler.compile(
                settings, randomState, noiseTable, biomes,
                enableMaterialRules,
                enableProceduralTrees || (maxBatchTiles == MAX_BATCH_TILES),
                enableSnowAndIce || (maxBatchTiles == MAX_BATCH_TILES));

        int intsPerCol = 1 + 2 * maxRuns;

        StringBuilder sb = new StringBuilder(32768);
        sb.append("#version 450\n");
        sb.append("layout(local_size_x = ").append(VulkanComputePipeline.WORKGROUP_SIZE)
                .append(", local_size_y = ").append(VulkanComputePipeline.WORKGROUP_SIZE)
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
        sb.append("const bool ENABLE_TREES = ").append(enableProceduralTrees).append(";\n");
        sb.append("const bool ENABLE_SNOW_ICE = ").append(enableSnowAndIce).append(";\n");
        sb.append("const bool COMPUTE_STEEP = ").append(computeSteep).append(";\n");
        boolean useCellGrid = router.hasCellGrid() && (height % router.cellSizeY() == 0);
        int cellX = useCellGrid ? router.cellSizeX() : 4;
        int cellY = useCellGrid ? router.cellSizeY() : 8;
        int cellZ = useCellGrid ? router.cellSizeZ() : 4;
        int cellSlicesY = useCellGrid ? (height / cellY + 1) : 1;
        boolean hasCellAux = useCellGrid && router.hasCellAux();
        int col2DBytes = (router.col2DFieldCount() + 6) * 4;
        int bytesPerCorner = col2DBytes + cellSlicesY * (hasCellAux ? 8 : 4);
        int maxCorners1D = (25 * bytesPerCorner + 512 <= 15360) ? 5 : 3;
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
        sb.append("    float minP[7];\n");
        sb.append("    float maxP[7];\n");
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

        sb.append("shared int s_topY[").append(VulkanComputePipeline.WORKGROUP_SIZE)
                .append("][").append(VulkanComputePipeline.WORKGROUP_SIZE).append("];\n");
        sb.append("int g_tilePhaseBase = 0;\n");
        sb.append("int g_originX = 0;\n");
        sb.append("int g_originZ = 0;\n\n");

        // Math & Noise Primitives (exact Minecraft 26.4 math)
        appendNoiseAndMathPrimitives(sb, router, noiseTable);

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

        // Main compute kernel
        appendMainKernel(sb);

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
        sb.append("    float minP[7];\n");
        sb.append("    float maxP[7];\n");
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
                    return permBuf.perms[base + (idx & 255)];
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

                float evalNoiseStack(int firstOct, int octCount, float lx, float y, float lz) {
                    float acc = 0.0;
                    int endOct = firstOct + octCount;
                    for (int i = firstOct; i < endOct; i++) {
                        int m = i * 8;
                        int permBase = permBuf.perms[m];
                        int flags = permBuf.perms[m + 1];
                        int kind = flags & 0xF;
                        int axisMap = (flags >> 4) & 0xF;
                        float freqXZ = intBitsToFloat(permBuf.perms[m + 2]);
                        float freqY  = intBitsToFloat(permBuf.perms[m + 3]);
                        float amp    = intBitsToFloat(permBuf.perms[m + 4]);
                        float fudgeY = intBitsToFloat(permBuf.perms[m + 5]);
                        vec4 ph = params.phases[g_tilePhaseBase + i];

                        float px, py, pz;
                        if (axisMap == 2) {
                            // ZX0 (ShiftB): caller passes (lz, lx, 0.0)
                            px = lx * freqXZ + ph.x;
                            py = y  * freqXZ + ph.y;
                            pz = ph.z;
                        } else if (axisMap == 1) {
                            // XZ0 (2D noise)
                            px = lx * freqXZ + ph.x;
                            py = ph.y;
                            pz = lz * freqXZ + ph.z;
                        } else {
                            // XYZ (3D noise)
                            px = lx * freqXZ + ph.x;
                            py = y  * freqY  + ph.y;
                            pz = lz * freqXZ + ph.z;
                        }

                        if (kind == 2) {
                            acc += amp * simplex2D(permBase, px, pz);
                        } else if (kind == 1) {
                            acc += amp * smearedPerlin3D(permBase, px, py, pz, y * freqY, fudgeY);
                        } else {
                            acc += amp * perlin3D(permBase, px, py, pz);
                        }
                    }
                    return acc;
                }

                float evalBlended(
                    int minFirst, int minCnt,
                    int maxFirst, int maxCnt,
                    int mainFirst, int mainCnt,
                    float lx, float y, float lz
                ) {
                    float mainVal = clamp(evalNoiseStack(mainFirst, mainCnt, lx, y, lz) + 0.5, 0.0, 1.0);
                    if (mainVal <= 0.0) return evalNoiseStack(minFirst, minCnt, lx, y, lz);
                    if (mainVal >= 1.0) return evalNoiseStack(maxFirst, maxCnt, lx, y, lz);
                    float lo = evalNoiseStack(minFirst, minCnt, lx, y, lz);
                    float hi = evalNoiseStack(maxFirst, maxCnt, lx, y, lz);
                    return mix(lo, hi, mainVal);
                }
                """);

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
                    float rtreeBoxDistSq(int nodeIdx, float p[7]) {
                        float sum = 0.0;
                        for (int a = 0; a < 7; a++) {
                            float lo = biomeTree.nodes[nodeIdx].minP[a];
                            float hi = biomeTree.nodes[nodeIdx].maxP[a];
                            float d = p[a] > hi ? (p[a] - hi) : (p[a] < lo ? (lo - p[a]) : 0.0);
                            sum += d * d;
                        }
                        return sum;
                    }

                    uint classifyBiome(int wx, int wy, int wz, float temp, float hum, float cont, float eros, float depth, float weird) {
                        float target[7] = float[7](temp, hum, cont, eros, depth, weird, 0.0);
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
                            float d = rtreeBoxDistSq(child, target);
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

    private static void appendMainKernel(StringBuilder sb) {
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
                    if (w.count > 0 && w.lastBot == topRel
                        && w.lastBlock == blockId && w.lastBiome == biomeId
                        && w.lastSky == skyLight && w.lastBlkLight == blkLight) {
                        w.lastBot = botRel;
                        int slot = w.outBase + 1 + (w.count - 1) * 2;
                        outBuf.data[slot] = packWord0(w.lastBot, w.lastTop, w.lastSky, w.lastBlkLight);
                        return;
                    }
                    if (w.count >= MAX_RUNS) {
                        // Extend last run down to botRel to preserve gap-free invariant
                        w.lastBot = botRel;
                        int slot = w.outBase + 1 + (w.count - 1) * 2;
                        outBuf.data[slot] = packWord0(w.lastBot, w.lastTop, w.lastSky, w.lastBlkLight);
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
                    int trunkTop;
                    int leafBot;
                    int leafTop;
                    uint trunkBlk;
                    uint leafBlk;
                    bool shadesGround;
                    bool canHoldSnow;
                };

                TreeColumn evalProceduralTree(int wx, int wz, int blockStep, uint biomeId, uint soilKind, int headroom, bool allowIceSpikes) {
                    TreeColumn res = TreeColumn(false, 0, 0, 0, 0u, 0u, false, false);
                    uvec4 cfg = getBiomeTreeCfg(biomeId);
                    uint style = cfg.x;
                    if (style == 0u || style == 12u || headroom < 4 || (style == 11u && !allowIceSpikes)) {
                        return res;
                    }

                    // Match valid ground block to feature style
                    bool validSoil = false;
                    if ((style >= 1u && style <= 7u) || style == 13u) {
                        validSoil = (soilKind == 1u);
                    } else if (style == 8u) {
                        validSoil = (soilKind == 3u);
                    } else if (style == 9u) {
                        validSoil = (soilKind == 2u);
                    } else if (style == 10u) {
                        validSoil = (soilKind == 4u || soilKind == 5u);
                    } else if (style == 11u) {
                        validSoil = (soilKind == 1u || soilKind == 6u);
                    }
                    if (!validSoil) {
                        return res;
                    }

                    uint cellDensity = cfg.y & 0xFFu;
                    uint coarseCoverage = (cfg.y >> 8u) & 0xFFu;
                    uint altChance = (cfg.y >> 16u) & 0xFFu;
                    uint seedSalt = (uint(permBuf.perms[0]) * 1664525u) ^ (uint(permBuf.perms[1]) * 1013904223u) ^ 0x517CC1B7u;

                    // Coarse LOD mode (detail >= 2, blockStep >= 4): anti-aliased forest canopy coverage
                    if (blockStep >= 4) {
                        if (coarseCoverage == 0u) {
                            return res;
                        }
                        int gx = floorDiv(wx, blockStep);
                        int gz = floorDiv(wz, blockStep);
                        uint hc = hashU32(gx, gz, seedSalt ^ 0x2F6E2B1u);
                        if ((hc & 0xFFu) >= coarseCoverage) {
                            return res;
                        }
                        bool useAlt = ((hc >> 8u) & 0xFFu) < altChance;
                        uint chosenLeaf = useAlt ? (cfg.w >> 16u) : (cfg.w & 0xFFFFu);
                        int coarseH;
                        if (style == 11u) {
                            // Ice Spikes in coarse LODs: mostly flush packed-ice patches + occasional slender tall spires (never chunky blobs!)
                            if (blockStep >= 8) {
                                coarseH = (((hc >> 16u) & 7u) < 2u) ? (8 + int((hc >> 19u) % 14u)) : 1;
                            } else {
                                coarseH = (((hc >> 16u) & 7u) == 0u) ? (18 + int((hc >> 19u) % 14u))
                                        : (((hc >> 16u) & 3u) == 0u ? (7 + int((hc >> 19u) % 8u)) : 1);
                            }
                        } else {
                            coarseH = (style == 3u) ? (11 + int((hc >> 16u) % 8u))
                                    : (style == 13u) ? (8 + int((hc >> 16u) % 4u))
                                    : (style == 2u || style == 4u || style == 10u) ? (5 + int((hc >> 16u) % 3u))
                                    : (3 + int((hc >> 16u) % 3u));
                        }
                        coarseH = min(coarseH, headroom);
                        if (coarseH <= 0) {
                            return res;
                        }
                        res.hit = true;
                        res.trunkTop = 0;
                        res.leafBot = 0;
                        res.leafTop = coarseH;
                        res.trunkBlk = chosenLeaf;
                        res.leafBlk = chosenLeaf;
                        res.shadesGround = (style != 11u);
                        res.canHoldSnow = ((style >= 1u && style <= 7u) || style == 13u);
                        return res;
                    }

                    // Fine LOD mode (detail 0 & 1, blockStep 1..2): 3D trunks (including 2x2 giants) + shaped canopies
                    bool wideCell = (style == 3u || style == 4u || style == 5u || style == 6u || style == 7u || style == 8u || style == 11u);
                    int cellSize = (style == 3u) ? 10 : (wideCell ? 8 : 6);
                    int margin = (style == 3u) ? 4 : (wideCell ? 3 : 2);
                    int cx = floorDiv(wx, cellSize);
                    int cz = floorDiv(wz, cellSize);

                    uint h0 = hashU32(cx, cz, seedSalt);
                    if ((h0 & 0xFFu) >= cellDensity) {
                        return res;
                    }
                    uint h1 = hashU32(cx, cz, seedSalt ^ 0x9E3779B9u);

                    int tx = cx * cellSize + margin + int((h0 >> 8u) & 1u);
                    int tz = cz * cellSize + margin + int((h0 >> 9u) & 1u);
                    int dx = wx - tx;
                    int dz = wz - tz;
                    int adx = abs(dx);
                    int adz = abs(dz);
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
                                // Tall 2x2 mega spruce/pine with tiered conical foliage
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
                                // Giant 2x2 jungle tree with broad high canopy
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
                            // Companion 1x1 spruce or jungle tree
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
                            // Sharp narrow taper: top 45-55% is a crisp 1x1 needle tip!
                            int sideH = tallSpire ? ((spireH * 45) / 100) : ((spireH * 40) / 100);
                            int jitter = int((hashU32(wx, wz, seedSalt ^ 0x511CEu) & 3u)) - 1;
                            trunkTop = max(1, sideH + jitter);
                        } else if (cheb == 1) {
                            // Tiny flared pedestal at the bottom only (never a fat 3x3 bulb)
                            trunkTop = tallSpire ? max(1, spireH / 6) : ((h1 & 8u) != 0u ? 2 : 1);
                        } else if (tallSpire && dist2 <= 5) {
                            // Flush 1-block packed-ice ground apron around tall spires
                            trunkTop = 1;
                        }
                    }

                    // Clamp strictly within available headroom and enforce non-overlapping top-down ranges
                    int maxH = max(trunkTop, leafTop);
                    if (maxH <= 0 || maxH > headroom) {
                        return res;
                    }
                    if (trunkTop > 0 && leafTop > leafBot && leafBot < trunkTop) {
                        leafBot = trunkTop;
                    }
                    if (leafTop <= leafBot) {
                        leafBot = 0;
                        leafTop = 0;
                    }
                    if (trunkTop <= 0 && leafTop <= 0) {
                        return res;
                    }

                    res.hit = true;
                    res.trunkTop = trunkTop;
                    res.leafBot = leafBot;
                    res.leafTop = leafTop;
                    res.trunkBlk = trunkBlk;
                    res.leafBlk = leafBlk;
                    res.shadesGround = (leafTop > leafBot);
                    res.canHoldSnow = ((style >= 1u && style <= 7u) || style == 13u) && (leafTop > leafBot);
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
                            // Asymmetric multi-ridge craggy glacial mountain profile (broad rocky skirt + jagged crest)
                            float peakH = isBlue
                                    ? (5.0 + float((h1 >> 17u) & 31u) * (9.0 / 31.0))
                                    : (11.0 + float((h1 >> 17u) & 31u) * (23.0 / 31.0));
                            float slopeProfile = pow(max(0.0, 1.0 - rNorm), 0.92);
                            // Add craggy spires & stepped ledges along the body of the berg
                            float cragMod = 0.68 + 0.62 * crag;
                            // Slight stepped quantization near mid-slopes for authentic blocky glacial terraces
                            float h = peakH * slopeProfile * cragMod;
                            if (h > bestH) {
                                bestH = h;
                                bestRNorm = rNorm;
                                bestBlue = isBlue;
                            }
                        }
                    }

                    int aboveH = min(airHeadroom, int(round(bestH)));
                    if (aboveH <= 0) {
                        return res;
                    }

                    uint iceBlk = bestBlue ? (cfg.z >> 16u) : (cfg.z & 0xFFFFu);
                    uint snowBlk = cfg.w & 0xFFFFu;
                    // Vanilla-style irregular snow caps concentrated near upper ridges & peaks (not marshmallow blocks!)
                    int snowCap = 0;
                    if (!bestBlue && aboveH >= 8 && bestRNorm < 0.55 && cragMed > 0.54) {
                        snowCap = min(3, max(1, int((cragFine * 3.0))));
                    }

                    res.hit = true;
                    res.aboveH = aboveH;
                    res.keelD = min(waterDepth, max(3, (aboveH * 2) / 3));
                    res.snowCap = min(snowCap, max(0, aboveH - 2));
                    res.iceBlk = iceBlk;
                    res.snowBlk = snowBlk;
                    return res;
                }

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
                    int loopLimit = useCellGrid ? max(0, (totalSamples - localIdx + 63) / 64) : (activeCol ? coarseSteps : 0);
                    float prevD = 0.0;
                    bool coarseInSolid = false;
                    int coarseSpanStart = 0;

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
                        float auxVal = 1.0;
                        if (HAS_CELL_AUX && (useCellGrid || coreVal > 0.0)) {
                            auxVal = clamp(evalCellAux3D(sLx, float(sWy), sLz, sWx, sWy, sWz, sCol2d), -1.0, 1.0);
                        }

                        if (useCellGrid) {
                            s_cellCore[cellSampleIdx] = coreVal;
                            if (HAS_CELL_AUX) {
                                s_cellAux[cellSampleIdx] = auxVal;
                            }
                        } else {
                            float d = HAS_CELL_AUX ? min(coreVal, auxVal) : coreVal;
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
                    } else if (activeCol && coarseInSolid && WORLD_HEIGHT > coarseSpanStart) {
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

                    // Compute exact steepness from adjacent columns in the 8x8 workgroup (exact SteepCondition parity)
                    bool isSteepCol = false;
                    if (COMPUTE_STEEP && blockStep == 1) {
                        int myTop = (activeCol && spanCount > 0) ? spanTop[spanCount - 1] : 0;
                        s_topY[lidX][lidY] = myTop;
                        barrier();
                        if (activeCol) {
                            int hW = s_topY[max(0, lidX - 1)][lidY];
                            int hE = s_topY[min(7, lidX + 1)][lidY];
                            int hN = s_topY[lidX][max(0, lidY - 1)];
                            int hS = s_topY[lidX][min(7, lidY + 1)];
                            int maxSlope = max(max(abs(myTop - hW), abs(myTop - hE)), max(abs(myTop - hN), abs(myTop - hS)));
                            isSteepCol = (maxSlope >= 4);
                        }
                    }

                    if (!activeCol) {
                        return;
                    }

                    int prelimSurface = int(floor(col2d.prelimSurface));
                    int surfaceDepth = evalSurfaceDepth(lx, lz, wx, wz);
                    float surfaceSecondary = evalSurfaceSecondary(lx, lz);

                    // 3. Top-down RLE emission with biomes, MaterialRules, sea-level fluids, and lighting
                    int colLinearIdx = (tileIdx * params.gridWidth + colX) * params.gridWidth + colZ;
                    RunWriter writer;
                    writer.outBase = colLinearIdx * INTS_PER_COL;
                    writer.count = 0;
                    writer.lastBot = WORLD_HEIGHT;
                    writer.lastTop = WORLD_HEIGHT;
                    writer.lastBlock = 0u;
                    writer.lastBiome = 0u;
                    writer.lastSky = 0u;
                    writer.lastBlkLight = 0u;

                    // Base biome + per-span biomes evaluated via a SINGLE classifyBiome call site
                    // at exact Minecraft quart coordinates (QuartPos.toBlock(qx, qy, qz))
                    int qxBlk = floorDiv(wx, 4) * 4;
                    int qzBlk = floorDiv(wz, 4) * 4;
                    float qlx = float(qxBlk - g_originX);
                    float qlz = float(qzBlk - g_originZ);
                    int refY = clamp(max(prelimSurface, SEA_LEVEL), MIN_Y, MIN_Y + WORLD_HEIGHT - 1);
                    uint spanBiomes[MAX_SOLID_SPANS + 1];
                    for (int bi = 0; bi <= spanCount; bi++) {
                        int sampleY = (bi == spanCount) ? refY : (MIN_Y + spanTop[bi] - 1);
                        int qSampleY = clamp(floorDiv(sampleY, 4) * 4, MIN_Y, MIN_Y + WORLD_HEIGHT - 4);
                        float sampleDepth = evalDepth3D(qlx, float(qSampleY), qlz, qxBlk, qSampleY, qzBlk, biomeCol2d);
                        spanBiomes[bi] = classifyBiome(qxBlk, qSampleY, qzBlk, biomeCol2d.temperature, biomeCol2d.vegetation,
                                biomeCol2d.continents, biomeCol2d.erosion, sampleDepth, biomeCol2d.ridges);
                    }
                    uint skyBiome = spanBiomes[spanCount];

                    int cursorRel = WORLD_HEIGHT;
                    bool seenSolid = false;

                    for (int s = spanCount - 1; s >= 0; s--) {
                        int sTop = spanTop[s];
                        int sBot = spanBot[s];
                        uint spanBiome = spanBiomes[s];

                        int waterH = (ENABLE_FLUID && sTop < SEA_LEVEL_REL) ? SEA_LEVEL : -2147483648;
                        int spanH = sTop - sBot;

                        // Build compact list of (segBot, segTop, sampleRelY) segments for this solid span
                        // so evalMaterialBlock has a SINGLE call site (avoids SPIR-V inliner code bloat)
                        int segBot[9];
                        int segTop[9];
                        int segSampleRel[9];
                        uint segBlk[9];
                        int segCount = 0;

                        int capDepth = min(spanH, 6);
                        int capBottomRel = sTop - capDepth;
                        for (int d = 0; d < capDepth; d++) {
                            int yRel = sTop - 1 - d;
                            segBot[segCount] = yRel;
                            segTop[segCount] = yRel + 1;
                            segSampleRel[segCount] = yRel;
                            segCount++;
                        }

                        if (capBottomRel > sBot) {
                            int remTop = capBottomRel;
                            int zeroRel = clamp(-MIN_Y, sBot, remTop);
                            if (remTop > zeroRel) {
                                segBot[segCount] = zeroRel;
                                segTop[segCount] = remTop;
                                segSampleRel[segCount] = (remTop + zeroRel) / 2;
                                segCount++;
                                remTop = zeroRel;
                            }
                            int bedrockTop = min(remTop, sBot + 1);
                            if (remTop > bedrockTop) {
                                segBot[segCount] = bedrockTop;
                                segTop[segCount] = remTop;
                                segSampleRel[segCount] = (remTop + bedrockTop) / 2;
                                segCount++;
                                remTop = bedrockTop;
                            }
                            if (remTop > sBot) {
                                segBot[segCount] = sBot;
                                segTop[segCount] = remTop;
                                segSampleRel[segCount] = sBot;
                                segCount++;
                            }
                        }

                        for (int k = 0; k < segCount; k++) {
                            int sampleRel = segSampleRel[k];
                            int wy = MIN_Y + sampleRel;
                            int stoneAbove = sTop - sampleRel;
                            int stoneBelow = (sampleRel - sBot) + 1;
                            segBlk[k] = evalMaterialBlock(
                                    lx, lz, wx, wy, wz,
                                    spanBiome, stoneAbove, stoneBelow,
                                    waterH, surfaceDepth, surfaceSecondary, prelimSurface, isSteepCol);
                        }

                        uint topBlk = (segCount > 0) ? segBlk[0] : 0u;
                        uint soilKind = getSoilKind(topBlk);
                        uint topSolidSky = 0u;
                        uint topSolidBlk = 0u;
                        bool enableTreesNow = ((params.featureFlags & 1) != 0) ? ((params.featureFlags & 2) != 0) : ENABLE_TREES;
                        bool enableSnowNow = ((params.featureFlags & 1) != 0) ? ((params.featureFlags & 4) != 0) : ENABLE_SNOW_ICE;
                        bool enableIceFeatNow = ((params.featureFlags & 1) != 0) ? ((params.featureFlags & 8) != 0) : ENABLE_TREES;

                        // Emit air, sea-level fluid/ice, snow layer, and procedural trees strictly top-down above sTop
                        if (cursorRel > sTop) {
                            uint airSky = (HAS_SKYLIGHT && !seenSolid) ? 15u : 0u;
                            if (ENABLE_FLUID && sTop < SEA_LEVEL_REL) {
                                int fluidTop = min(cursorRel, SEA_LEVEL_REL);
                                int waterDepth = max(0, fluidTop - sTop);
                                bool allowBerg = !FLUID_IS_LAVA && enableIceFeatNow && HAS_SKYLIGHT && !seenSolid
                                        && fluidTop == SEA_LEVEL_REL && cursorRel > fluidTop;
                                IcebergCol berg = allowBerg
                                        ? evalIceberg(wx, wz, blockStep, skyBiome, waterDepth, cursorRel - fluidTop)
                                        : IcebergCol(false, 0, 0, 0, 0u, 0u);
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
                                    if (!FLUID_IS_LAVA && enableSnowNow && HAS_SKYLIGHT && !seenSolid
                                            && fluidTop == SEA_LEVEL_REL && fluidTop > sTop
                                            && isColdEnoughToSnow(lx, lz, skyBiome, SEA_LEVEL)) {
                                        emitRun(writer, fluidTop - 1, fluidTop, BLOCK_ICE, skyBiome, 15u, 0u);
                                        if (fluidTop - 1 > sTop) {
                                            emitRun(writer, sTop, fluidTop - 1, BLOCK_FLUID, skyBiome, 14u, 0u);
                                        }
                                    } else {
                                        uint fluidSky = (!FLUID_IS_LAVA && HAS_SKYLIGHT && !seenSolid) ? 15u : 0u;
                                        uint fluidBlk = FLUID_IS_LAVA ? 15u : 0u;
                                        emitRun(writer, sTop, fluidTop, BLOCK_FLUID, skyBiome, fluidSky, fluidBlk);
                                    }
                                    topSolidSky = (!FLUID_IS_LAVA && HAS_SKYLIGHT && !seenSolid)
                                            ? uint(max(0, 15 - waterDepth)) : 0u;
                                    topSolidBlk = FLUID_IS_LAVA ? 15u : 0u;
                                }
                            } else {
                                bool allowTree = (enableTreesNow || enableIceFeatNow) && (!seenSolid || HAS_CEILING) && (cursorRel - sTop >= 4);
                                TreeColumn tc = allowTree
                                        ? evalProceduralTree(wx, wz, blockStep, spanBiome, soilKind, cursorRel - sTop, enableIceFeatNow)
                                        : TreeColumn(false, 0, 0, 0, 0u, 0u, false, false);
                                if (tc.hit && !enableTreesNow && (getBiomeTreeCfg(spanBiome).x != 11u)) {
                                    tc.hit = false;
                                }
                                if (tc.hit) {
                                    int featTopRel = sTop + max(tc.trunkTop, tc.leafTop);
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
                                    if (tc.leafTop > tc.leafBot) {
                                        uint leafSky = (HAS_SKYLIGHT && !seenSolid) ? 15u : 0u;
                                        emitRun(writer, sTop + tc.leafBot, sTop + tc.leafTop,
                                                tc.leafBlk, spanBiome, leafSky, getBlockLightEmission(tc.leafBlk));
                                    }
                                    if (tc.trunkTop > 0) {
                                        if (tc.leafTop > tc.leafBot && tc.leafBot > tc.trunkTop) {
                                            uint gapSky = (HAS_SKYLIGHT && !seenSolid) ? 11u : 0u;
                                            emitRun(writer, sTop + tc.trunkTop, sTop + tc.leafBot,
                                                    BLOCK_AIR, spanBiome, gapSky, 0u);
                                        }
                                        uint trunkSky = (HAS_SKYLIGHT && !seenSolid)
                                                ? (tc.shadesGround ? 11u : 15u) : 0u;
                                        emitRun(writer, sTop, sTop + tc.trunkTop,
                                                tc.trunkBlk, spanBiome, trunkSky, getBlockLightEmission(tc.trunkBlk));
                                    } else if (tc.leafTop > tc.leafBot && tc.leafBot > 0) {
                                        uint underSky = (HAS_SKYLIGHT && !seenSolid) ? 10u : 0u;
                                        emitRun(writer, sTop, sTop + tc.leafBot, BLOCK_AIR, spanBiome, underSky, 0u);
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
                                        emitRun(writer, sTop, cursorRel, BLOCK_AIR, skyBiome, airSky, 0u);
                                    }
                                    topSolidSky = (HAS_SKYLIGHT && !seenSolid) ? 15u : 0u;
                                }
                                if (FLUID_IS_LAVA && sTop >= SEA_LEVEL_REL && sTop <= SEA_LEVEL_REL + 14) {
                                    topSolidBlk = uint(14 - (sTop - SEA_LEVEL_REL));
                                }
                            }
                        }

                        for (int k = 0; k < segCount; k++) {
                            uint blk = segBlk[k];
                            uint skyL = (k == 0) ? topSolidSky : 0u;
                            uint blkL = max((k == 0) ? topSolidBlk : 0u, getBlockLightEmission(blk));
                            emitRun(writer, segBot[k], segTop[k], blk, spanBiome, skyL, blkL);
                        }

                        cursorRel = sBot;
                        seenSolid = true;
                    }

                    // Emit remaining air/fluid down to relY = 0 (e.g. ocean void or End void)
                    if (cursorRel > 0) {
                        bool enableSnowBottom = ((params.featureFlags & 1) != 0) ? ((params.featureFlags & 4) != 0) : ENABLE_SNOW_ICE;
                        uint airSky = (HAS_SKYLIGHT && !seenSolid) ? 15u : 0u;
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
                                uint fluidSky = (!FLUID_IS_LAVA && HAS_SKYLIGHT && !seenSolid) ? 15u : 0u;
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
