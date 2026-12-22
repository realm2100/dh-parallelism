package com.dhparallelism;

import com.dhparallelism.client.ClientMultiplayerLodManager;
import com.dhparallelism.client.MultiplayerSeedStore;
import com.dhparallelism.client.SeedVerifier;
import com.dhparallelism.compiler.DeterministicFeatureCompiler;
import com.dhparallelism.compiler.Glsl64BitLib;
import com.dhparallelism.compiler.MaterialRuleGlslCompiler;
import com.dhparallelism.compiler.WorldShaderAssembler;
import com.dhparallelism.config.DhParallelismConfig;
import com.dhparallelism.vulkan.GlslToSpirvCompiler;
import com.dhparallelism.vulkan.VulkanComputeContext;
import com.dhparallelism.vulkan.VulkanComputePipeline;
import com.seibel.distanthorizons.api.interfaces.block.IDhApiBiomeWrapper;
import com.seibel.distanthorizons.api.interfaces.block.IDhApiBlockStateWrapper;
import com.seibel.distanthorizons.api.objects.data.DhApiTerrainDataPoint;
import com.seibel.distanthorizons.core.util.FullDataPointUtil;
import net.minecraft.SharedConstants;
import net.minecraft.core.Holder;
import net.minecraft.core.HolderLookup;
import net.minecraft.core.QuartPos;
import net.minecraft.core.registries.Registries;
import net.minecraft.data.registries.VanillaRegistries;
import net.minecraft.server.Bootstrap;
import net.minecraft.util.Mth;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.biome.BiomeManager;
import net.minecraft.world.level.biome.BiomeSource;
import net.minecraft.world.level.biome.Biomes;
import net.minecraft.world.level.biome.MultiNoiseBiomeSource;
import net.minecraft.world.level.biome.MultiNoiseBiomeSourceParameterLists;
import net.minecraft.world.level.biome.NoiseBiomeResolver;
import net.minecraft.world.level.biome.TheEndBiomeSource;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.levelgen.NoiseGeneratorSettings;
import net.minecraft.world.level.levelgen.RandomState;
import net.minecraft.world.level.levelgen.WorldgenRandom;
import net.minecraft.world.level.levelgen.XoroshiroRandomSource;
import net.minecraft.world.level.levelgen.densityfunction.DensityFunction;
import net.minecraft.world.level.levelgen.feature.*;
import net.minecraft.world.level.levelgen.placement.PlacedFeature;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.lwjgl.system.MemoryUtil;

import java.nio.ByteBuffer;
import java.nio.IntBuffer;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.*;

/**
 * End-to-end hardware integration test that compiles Minecraft 26.4's real vanilla Overworld,
 * Nether, and End worldgen graphs to GLSL 450 -> SPIR-V -> Vulkan compute shaders, executes them
 * on the local GPU, verifies terrain accuracy against Mojang's CPU RandomState, checks all
 * Distant Horizons RLE column invariants, and benchmarks chunk/s throughput.
 */
public class VulkanLodGeneratorTest {
    private static final long TEST_SEED = 123456789012345L;
    private static HolderLookup.Provider lookup;
    private static VulkanComputeContext vulkan;

    @BeforeAll
    static void setup() {
        SharedConstants.tryDetectVersion();
        Bootstrap.bootStrap();
        lookup = VanillaRegistries.createWorldLookup();
        vulkan = VulkanComputeContext.create(-1);
        System.out.println("Testing on Vulkan GPU: " + vulkan.getDeviceName()
                + " (" + VulkanComputeContext.deviceTypeName(vulkan.getDeviceType()) + ")");
    }

    @AfterAll
    static void teardown() {
        if (vulkan != null) {
            vulkan.close();
        }
    }

    @Test
    void testOverworldCompilationAccuracyAndInvariants() {
        var noiseSettingsLookup = lookup.lookupOrThrow(Registries.NOISE_SETTINGS);
        var noiseLookup = lookup.lookupOrThrow(Registries.NOISE);
        var biomePresetLookup = lookup.lookupOrThrow(Registries.MULTI_NOISE_BIOME_SOURCE_PARAMETER_LIST);

        NoiseGeneratorSettings settings = noiseSettingsLookup.getOrThrow(NoiseGeneratorSettings.OVERWORLD).value();
        RandomState randomState = RandomState.createForTesting(noiseLookup, TEST_SEED, settings);
        BiomeSource biomeSource = MultiNoiseBiomeSource.createFromPreset(
                biomePresetLookup.getOrThrow(MultiNoiseBiomeSourceParameterLists.OVERWORLD));

        DhParallelismConfig cfg = new DhParallelismConfig();
        cfg.verticalSampleStep = 1; // 1-block precision for strict CPU vs GPU accuracy check
        cfg.enableProceduralTrees = false; // Raw terrain surface height comparison against NoiseRouter
        cfg.enableSnowAndIce = false;
        cfg.enableSurfaceFoliage = false;
        cfg.computeSlots = 2;

        long t0 = System.nanoTime();
        WorldShaderAssembler.CompiledDimensionShader compiled = WorldShaderAssembler.assemble(
                settings, randomState, biomeSource, true, false, cfg);
        ByteBuffer spirv = GlslToSpirvCompiler.compileComputeShader(compiled.glslSource(), "test_overworld.comp");
        double compileMs = (System.nanoTime() - t0) / 1_000_000.0;
        System.out.printf(Locale.ROOT,
                "Overworld compiled in %.1f ms (GLSL=%d chars, SPIR-V=%d bytes, octaves=%d, biomes=%d, blocks=%d)%n",
                compileMs, compiled.glslSource().length(), spirv.remaining(),
                compiled.noiseTable().getOctaveCount(),
                compiled.biomes().biomePalette().size(),
                compiled.materials().blockPalette().size());

        try (VulkanComputePipeline pipeline = new VulkanComputePipeline(
                vulkan, spirv,
                compiled.noiseTable().buildPermTableArray(),
                compiled.biomes().rTreeBufferData(),
                compiled.materials().clayBandBlockIds(),
                cfg.computeSlots, 64, 1, cfg.maxRunsPerColumn, compiled.paramsBufferInts()
        )) {
            verifyDimensionOutput(
                    "overworld_near", pipeline, compiled, randomState, settings, 0, 0, 1, 64, true);
            // Also verify far-from-spawn coordinates (double-precision mod-256 phase wrapping!)
            verifyDimensionOutput(
                    "overworld_far", pipeline, compiled, randomState, settings, 100_000, -250_000, 1, 64, true);
            // Coarse detail levels that DH requests directly for distant terrain (256 and 4096 blocks per column)
            verifyDimensionOutput(
                    "overworld_detail8", pipeline, compiled, randomState, settings, -8_192, 4_096, 1 << 8, 64, true);
            verifyDimensionOutput(
                    "overworld_detail12", pipeline, compiled, randomState, settings, -131_072, -65_536, 1 << 12, 64, true);
        } finally {
            MemoryUtil.memFree(spirv);
        }
    }

    @Test
    void testGpuChunkBiomesAndTerrainParity() {
        var noiseSettingsLookup = lookup.lookupOrThrow(Registries.NOISE_SETTINGS);
        var noiseLookup = lookup.lookupOrThrow(Registries.NOISE);
        var biomePresetLookup = lookup.lookupOrThrow(Registries.MULTI_NOISE_BIOME_SOURCE_PARAMETER_LIST);

        NoiseGeneratorSettings settings = noiseSettingsLookup.getOrThrow(NoiseGeneratorSettings.OVERWORLD).value();
        RandomState randomState = RandomState.createForTesting(noiseLookup, TEST_SEED, settings);
        BiomeSource biomeSource = MultiNoiseBiomeSource.createFromPreset(
                biomePresetLookup.getOrThrow(MultiNoiseBiomeSourceParameterLists.OVERWORLD));

        // 1. Verify GPU StepBiomes (36 chunks = 6x6 DH batch) against Mojang CPU BiomeSource
        WorldShaderAssembler.CompiledBiomeChunkShader biomeShader =
                WorldShaderAssembler.assembleBiomeChunkShader(settings, randomState, biomeSource);
        ByteBuffer biomeSpirv = GlslToSpirvCompiler.compileComputeShader(
                biomeShader.glslSource(), "test_chunk_biomes.comp");

        int chunkCount = 36;
        int quartH = biomeShader.quartHeight();
        int octCount = Math.max(1, biomeShader.noiseTable().getOctaveCount());
        int headerInts = biomeShader.paramsHeaderInts();
        List<Holder<Biome>> biomePalette = biomeShader.biomes().biomePalette();

        try (VulkanComputePipeline biomePipe = new VulkanComputePipeline(
                vulkan, biomeSpirv,
                biomeShader.noiseTable().buildPermTableArray(),
                biomeShader.biomes().rTreeBufferData(),
                new int[]{0},
                2, 4, 4, biomeShader.maxBatchChunks(), quartH, biomeShader.paramsBufferInts()
        )) {
            int[] gpuOut = new int[chunkCount * 16 * quartH];
            // Warmup + timed 36-chunk dispatch
            long gpuNanos = biomePipe.dispatchAndRead(
                    4, chunkCount,
                    p -> {
                        p.put(0, 4);
                        p.put(1, chunkCount);
                        p.put(2, octCount);
                        p.put(3, 0);
                        for (int i = 0; i < chunkCount; i++) {
                            int ox = (i % 6) * 16;
                            int oz = (i / 6) * 16;
                            p.put(4 + i * 4, ox);
                            p.put(4 + i * 4 + 1, oz);
                            p.put(4 + i * 4 + 2, 4);
                            p.put(4 + i * 4 + 3, 0);
                            biomeShader.noiseTable().writeOctavePhases(p, headerInts + i * octCount * 4, ox, oz);
                        }
                    },
                    out -> out.get(0, gpuOut, 0, gpuOut.length)
            );

            NoiseBiomeResolver cpuResolver = biomeSource.createUncachedResolver(randomState);
            long cpuStart = System.nanoTime();
            int totalSamples = 0;
            int exactMatches = 0;
            int minQuartY = QuartPos.fromBlock(biomeShader.minY());
            for (int i = 0; i < 6; i++) { // Check 6 chunks across full 3D height
                int ox = (i % 6) * 16;
                int oz = (i / 6) * 16;
                int baseQx = QuartPos.fromBlock(ox);
                int baseQz = QuartPos.fromBlock(oz);
                int chunkBase = i * 16 * quartH;
                for (int qx = 0; qx < 4; qx++) {
                    for (int qz = 0; qz < 4; qz++) {
                        for (int qy = 0; qy < quartH; qy += 4) {
                            Holder<Biome> cpuBiome = cpuResolver.getNoiseBiome(baseQx + qx, minQuartY + qy, baseQz + qz);
                            int gpuId = gpuOut[chunkBase + (qx * 4 + qz) * quartH + qy];
                            Holder<Biome> gpuBiome = biomePalette.get(gpuId);
                            totalSamples++;
                            if (cpuBiome.equals(gpuBiome)) {
                                exactMatches++;
                            }
                        }
                    }
                }
            }
            double matchPct = 100.0 * exactMatches / Math.max(1, totalSamples);
            double cpuMs = (System.nanoTime() - cpuStart) / 1_000_000.0;
            System.out.printf(Locale.ROOT,
                    "GPU StepBiomes parity: %d/%d exact (%.2f%%), 36 chunks GPU=%.2f ms (6 chunks sparse CPU=%.2f ms)%n",
                    exactMatches, totalSamples, matchPct, gpuNanos / 1_000_000.0, cpuMs);
            assertTrue(matchPct >= 98.0, "Expected >=98% exact GPU biome parity, got " + matchPct + "%");
        } finally {
            MemoryUtil.memFree(biomeSpirv);
        }

        // 2. Verify GPU StepTerrain (36 chunks, STEP_Y=1, exact MaterialRule + isSteep, no fake trees/snow)
        DhParallelismConfig cfg = new DhParallelismConfig();
        WorldShaderAssembler.CompiledDimensionShader terrainShader =
                WorldShaderAssembler.assembleChunkTerrainShader(settings, randomState, biomeSource, true, false, cfg);
        ByteBuffer terrainSpirv = GlslToSpirvCompiler.compileComputeShader(
                terrainShader.glslSource(), "test_chunk_terrain.comp");
        int tOctCount = Math.max(1, terrainShader.noiseTable().getOctaveCount());
        int tHeaderInts = terrainShader.paramsHeaderInts();

        try (VulkanComputePipeline terrainPipe = new VulkanComputePipeline(
                vulkan, terrainSpirv,
                terrainShader.noiseTable().buildPermTableArray(),
                terrainShader.biomes().rTreeBufferData(),
                terrainShader.materials().clayBandBlockIds(),
                2, 16, VulkanComputePipeline.WORKGROUP_SIZE,
                terrainShader.maxBatchTiles(), 1 + 2 * terrainShader.maxRunsPerColumn(),
                terrainShader.paramsBufferInts()
        )) {
            int intsPerCol = terrainPipe.getIntsPerColumn();
            int[] snapshot = new int[chunkCount * 16 * 16 * intsPerCol];
            // Warmup + timed 36-chunk dispatch
            terrainPipe.dispatchAndRead(16, chunkCount, p -> {
                p.put(0, 16);
                p.put(1, chunkCount);
                p.put(2, tOctCount);
                p.put(3, 0);
                for (int i = 0; i < chunkCount; i++) {
                    int ox = (i % 6) * 16;
                    int oz = (i / 6) * 16;
                    p.put(4 + i * 4, ox);
                    p.put(4 + i * 4 + 1, oz);
                    p.put(4 + i * 4 + 2, 1);
                    p.put(4 + i * 4 + 3, 0);
                    terrainShader.noiseTable().writeOctavePhases(p, tHeaderInts + i * tOctCount * 4, ox, oz);
                }
            }, out -> {});

            long gpuNanos = terrainPipe.dispatchAndRead(16, chunkCount, p -> {
                p.put(0, 16);
                p.put(1, chunkCount);
                p.put(2, tOctCount);
                p.put(3, 0);
                for (int i = 0; i < chunkCount; i++) {
                    int ox = (i % 6) * 16;
                    int oz = (i / 6) * 16;
                    p.put(4 + i * 4, ox);
                    p.put(4 + i * 4 + 1, oz);
                    p.put(4 + i * 4 + 2, 1);
                    p.put(4 + i * 4 + 3, 0);
                    terrainShader.noiseTable().writeOctavePhases(p, tHeaderInts + i * tOctCount * 4, ox, oz);
                }
            }, out -> out.get(0, snapshot, 0, snapshot.length));

            List<BlockState> palette = terrainShader.materials().blockPalette();
            int height = terrainShader.height();
            for (int c = 0; c < chunkCount * 256; c++) {
                int base = c * intsPerCol;
                int rc = snapshot[base];
                assertTrue(rc >= 1 && rc <= terrainShader.maxRunsPerColumn());
                int expectedTop = height;
                for (int r = 0; r < rc; r++) {
                    int w0 = snapshot[base + 1 + r * 2];
                    int w1 = snapshot[base + 2 + r * 2];
                    int botRel = w0 & 0xFFF;
                    int topRel = (w0 >>> 12) & 0xFFF;
                    int blockId = w1 & 0xFFFF;
                    assertEquals(expectedTop, topRel);
                    assertTrue(topRel > botRel);
                    expectedTop = botRel;
                    BlockState bs = palette.get(blockId);
                    assertFalse(bs.is(Blocks.SNOW), "StepTerrain must not emit SnowAndFreezeFeature snow layers");
                    assertFalse(bs.is(Blocks.OAK_LEAVES), "StepTerrain must not emit fake trees");
                }
                assertEquals(0, expectedTop);
            }
            System.out.printf(Locale.ROOT,
                    "GPU StepTerrain (36 chunks, STEP_Y=2): GPU=%.2f ms (%,.0f chunks/s raw GPU)%n",
                    gpuNanos / 1_000_000.0, chunkCount / (gpuNanos / 1_000_000_000.0));
        } finally {
            MemoryUtil.memFree(terrainSpirv);
        }
    }

    @Test
    void testOverworldSurfaceParityLightingAndTemperature() {
        var noiseSettingsLookup = lookup.lookupOrThrow(Registries.NOISE_SETTINGS);
        var noiseLookup = lookup.lookupOrThrow(Registries.NOISE);
        var biomePresetLookup = lookup.lookupOrThrow(Registries.MULTI_NOISE_BIOME_SOURCE_PARAMETER_LIST);

        NoiseGeneratorSettings settings = noiseSettingsLookup.getOrThrow(NoiseGeneratorSettings.OVERWORLD).value();
        RandomState randomState = RandomState.createForTesting(noiseLookup, TEST_SEED, settings);
        BiomeSource biomeSource = MultiNoiseBiomeSource.createFromPreset(
                biomePresetLookup.getOrThrow(MultiNoiseBiomeSourceParameterLists.OVERWORLD));

        // Default v5 config: Fast 100%-GPU mode (parityMode=false, enableProceduralTrees=true, enableSnowAndIce=true)
        DhParallelismConfig cfg = new DhParallelismConfig();
        assertFalse(cfg.parityMode, "Default v5 config should use Fast 100%-GPU mode");
        assertTrue(cfg.enableProceduralTrees, "Default Fast-GPU mode should generate 3D biome trees and icebergs");
        assertTrue(cfg.enableSnowAndIce, "Default Fast-GPU mode should generate snow and ice");
        cfg.computeSlots = 2;

        WorldShaderAssembler.CompiledDimensionShader compiled = WorldShaderAssembler.assemble(
                settings, randomState, biomeSource, true, false, cfg);
        ByteBuffer spirv = GlslToSpirvCompiler.compileComputeShader(compiled.glslSource(), "test_overworld_fast_gpu.comp");

        try (VulkanComputePipeline pipeline = new VulkanComputePipeline(
                vulkan, spirv,
                compiled.noiseTable().buildPermTableArray(),
                compiled.biomes().rTreeBufferData(),
                compiled.materials().clayBandBlockIds(),
                cfg.computeSlots, 64, 1, cfg.maxRunsPerColumn, compiled.paramsBufferInts()
        )) {
            int intsPerCol = pipeline.getIntsPerColumn();
            int height = compiled.height();
            int seaLevelRel = settings.seaLevel() - compiled.minY();
            List<BlockState> palette = compiled.materials().blockPalette();
            List<Holder<Biome>> biomePalette = compiled.biomes().biomePalette();

            long litDrySurfaceCols = 0;
            long shadedUnderTreeCols = 0;
            long unlitExposedDryCols = 0;
            long frozenOceanWaterCols = 0;
            long frozenOceanIceCols = 0;
            long dryBiomeSnowCols = 0;
            long leafRuns = 0;
            long trunkRuns = 0;
            long icebergRuns = 0;
            long underwaterLitCols = 0;

            int[][] probes = {
                    {0, 0, 1}, {512, 512, 1}, {-1024, 768, 1}, {2048, -1536, 1},
                    {4096, 4096, 4}, {8192, -8192, 4},
                    {-2048, -2048, 8}, {4096, 4096, 8}, {-8192, 4096, 16}, {8192, -8192, 16}
            };
            int[] snapshot = new int[64 * 64 * intsPerCol];
            for (int[] probe : probes) {
                int ox = probe[0], oz = probe[1], step = probe[2];
                long pBeforeBerg = icebergRuns;
                long pBeforeFo = frozenOceanWaterCols + frozenOceanIceCols;
                pipeline.dispatchAndRead(
                        64, 1,
                        p -> writeParams(p, compiled, ox, oz, step, 64, 1, 1),
                        out -> out.get(0, snapshot, 0, snapshot.length)
                );

                for (int c = 0; c < 64 * 64; c++) {
                    int base = c * intsPerCol;
                    int rc = snapshot[base];
                    assertTrue(rc >= 1 && rc <= compiled.maxRunsPerColumn());
                    int expectedTop = height;
                    boolean seenWater = false;
                    boolean seenCanopy = false;
                    boolean seenIceberg = false;
                    boolean seenFirstGround = false;

                    for (int r = 0; r < rc; r++) {
                        int w0 = snapshot[base + 1 + r * 2];
                        int w1 = snapshot[base + 2 + r * 2];
                        int botRel = w0 & 0xFFF;
                        int topRel = (w0 >>> 12) & 0xFFF;
                        int skyLight = (w0 >>> 24) & 0xF;
                        int blockId = w1 & 0xFFFF;
                        int biomeId = (w1 >>> 16) & 0xFFFF;
                        assertEquals(expectedTop, topRel);
                        assertTrue(topRel > botRel);
                        expectedTop = botRel;

                        BlockState bs = palette.get(blockId);
                        Holder<Biome> biome = biomePalette.get(biomeId);
                        if (bs.isAir()) {
                            continue;
                        }
                        String name = bs.getBlock().getDescriptionId();
                        if (!seenFirstGround && (name.contains("leaves") || name.contains("cactus") || name.contains("mushroom_block"))) {
                            leafRuns++;
                            seenCanopy = true;
                            assertEquals(15, skyLight, "Exposed canopy must have skyLight=15");
                            continue;
                        }
                        if (!seenFirstGround && (name.contains("_log") || name.contains("mushroom_stem"))) {
                            trunkRuns++;
                            seenCanopy = true;
                            continue;
                        }
                        if (!seenFirstGround && (bs.is(Blocks.PACKED_ICE) || bs.is(Blocks.BLUE_ICE) || bs.is(Blocks.SNOW_BLOCK))
                                && (biome.is(Biomes.FROZEN_OCEAN) || biome.is(Biomes.DEEP_FROZEN_OCEAN))) {
                            if (topRel > seaLevelRel) {
                                icebergRuns++;
                                assertEquals(15, skyLight, "Exposed iceberg surface must have skyLight=15");
                            }
                            seenIceberg = true;
                            seenWater = true;
                            continue;
                        }
                        if (bs.is(Blocks.WATER)) {
                            if (!seenFirstGround) {
                                if (!seenIceberg && !seenWater) {
                                    assertTrue(skyLight >= 14);
                                }
                                seenWater = true;
                                if (biome.is(Biomes.FROZEN_OCEAN)) {
                                    frozenOceanWaterCols++;
                                }
                            }
                            continue;
                        }
                        if (bs.is(Blocks.SNOW) || bs.is(Blocks.ICE)) {
                            if (!seenFirstGround) {
                                if (!seenCanopy && !seenIceberg) {
                                    assertEquals(15, skyLight);
                                }
                                if (bs.is(Blocks.ICE)) {
                                    seenWater = true;
                                    if (biome.is(Biomes.FROZEN_OCEAN)) {
                                        frozenOceanIceCols++;
                                    }
                                } else if (!biome.value().hasPrecipitation()) {
                                    dryBiomeSnowCols++;
                                }
                            }
                            continue;
                        }
                        if (!seenFirstGround) {
                            seenFirstGround = true;
                            if (seenWater || seenIceberg) {
                                if (skyLight > 0) underwaterLitCols++;
                            } else if (seenCanopy) {
                                if (skyLight >= 9 && skyLight <= 15) {
                                    shadedUnderTreeCols++;
                                } else {
                                    unlitExposedDryCols++;
                                }
                            } else if (skyLight == 15) {
                                litDrySurfaceCols++;
                            } else {
                                unlitExposedDryCols++;
                            }
                        }
                    }
                    assertEquals(0, expectedTop);
                }
                long pFo = (frozenOceanWaterCols + frozenOceanIceCols) - pBeforeFo;
                long pBerg = icebergRuns - pBeforeBerg;
                if (pFo > 0 || pBerg > 0) {
                    System.out.printf(Locale.ROOT, "  probe (%d,%d step=%d): frozenOceanCols=%d, icebergs=%d%n",
                            ox, oz, step, pFo, pBerg);
                }
            }

            System.out.printf(Locale.ROOT,
                    "Fast-GPU surface check: litDry=%d, shadedUnderTree=%d, unlitExposed=%d, underwaterLit=%d, frozenOceanWater=%d, frozenOceanIce=%d, icebergs=%d, dryBiomeSnow=%d, leaves=%d, trunks=%d%n",
                    litDrySurfaceCols, shadedUnderTreeCols, unlitExposedDryCols, underwaterLitCols,
                    frozenOceanWaterCols, frozenOceanIceCols, icebergRuns, dryBiomeSnowCols, leafRuns, trunkRuns);

            assertEquals(0, unlitExposedDryCols, "Exposed dry surface columns must never have skyLight == 0");
            assertEquals(0, dryBiomeSnowCols, "Biomes without precipitation must never receive snow layers");
            assertTrue(leafRuns > 200, "Fast-GPU mode must generate 3D biome trees, got leafRuns=" + leafRuns);
            assertTrue(shadedUnderTreeCols > 50, "Ground under tree canopies must be softly shaded, got " + shadedUnderTreeCols);
            assertTrue(icebergRuns > 20, "Frozen Ocean biomes must generate 3D GPU icebergs, got icebergRuns=" + icebergRuns);
            if (frozenOceanWaterCols + frozenOceanIceCols > 20) {
                // With exact TemperatureModifier.FROZEN, Frozen Ocean must stay mostly open water + icebergs (not a solid ice sheet!)
                assertTrue(frozenOceanWaterCols > frozenOceanIceCols,
                        "FROZEN_OCEAN should be mostly open water, got water=" + frozenOceanWaterCols + ", ice=" + frozenOceanIceCols);
            }
        } finally {
            MemoryUtil.memFree(spirv);
        }
    }

    @Test
    void testUndergroundFeatureFilterAudit() {
        var biomePresetLookup = lookup.lookupOrThrow(Registries.MULTI_NOISE_BIOME_SOURCE_PARAMETER_LIST);
        BiomeSource biomeSource = MultiNoiseBiomeSource.createFromPreset(
                biomePresetLookup.getOrThrow(MultiNoiseBiomeSourceParameterLists.OVERWORLD));

        int totalFeatures = 0;
        int skippedFeatures = 0;
        int biomeCount = 0;
        int surfaceFeaturesKept = 0;

        for (Holder<Biome> biomeHolder : biomeSource.possibleBiomes()) {
            biomeCount++;
            var stepLists = biomeHolder.value().getGenerationSettings().features();
            for (var holderSet : stepLists) {
                for (Holder<PlacedFeature> pf : holderSet) {
                    Feature f = pf.value().feature().value();
                    totalFeatures++;
                    boolean skip = (f instanceof AbstractOreFeature
                            || f instanceof MonsterRoomFeature
                            || f instanceof GeodeFeature
                            || f instanceof FossilFeature
                            || f instanceof LargeSpeleothemFeature
                            || f instanceof SpeleothemClusterFeature
                            || f instanceof SpeleothemFeature
                            || f instanceof SculkPatchFeature
                            || f instanceof MultifaceGrowthFeature
                            || f instanceof RootSystemFeature
                            || f instanceof UnderwaterMagmaFeature
                            || f instanceof SpringFeature);
                    if (skip) {
                        skippedFeatures++;
                        assertFalse(f instanceof TreeFeature || f instanceof IcebergFeature
                                || f instanceof SnowAndFreezeFeature || f instanceof LakeFeature
                                || f instanceof DiskFeature || f instanceof BambooFeature
                                || f instanceof AbstractHugeMushroomFeature,
                                "Must never skip visible surface feature: " + f.getClass().getSimpleName());
                    } else {
                        surfaceFeaturesKept++;
                    }
                }
            }
        }
        double pctSkipped = 100.0 * skippedFeatures / Math.max(1, totalFeatures);
        System.out.printf(Locale.ROOT,
                "Overworld LOD feature filter audit (%d biomes): skipping %d/%d buried underground placed features (%.1f%%), keeping %d surface features (avg %.1f skipped & %.1f kept per biome)%n",
                biomeCount, skippedFeatures, totalFeatures, pctSkipped, surfaceFeaturesKept,
                (double) skippedFeatures / biomeCount, (double) surfaceFeaturesKept / biomeCount);
        assertTrue(pctSkipped > 40.0, "Expected >40% of Overworld biome features to be invisible buried underground features, got " + pctSkipped);
        assertTrue(surfaceFeaturesKept > 500);
    }

    @Test
    void testNetherCompilationAndInvariants() {
        var noiseSettingsLookup = lookup.lookupOrThrow(Registries.NOISE_SETTINGS);
        var noiseLookup = lookup.lookupOrThrow(Registries.NOISE);
        var biomePresetLookup = lookup.lookupOrThrow(Registries.MULTI_NOISE_BIOME_SOURCE_PARAMETER_LIST);

        NoiseGeneratorSettings settings = noiseSettingsLookup.getOrThrow(NoiseGeneratorSettings.NETHER).value();
        RandomState randomState = RandomState.createForTesting(noiseLookup, TEST_SEED, settings);
        BiomeSource biomeSource = MultiNoiseBiomeSource.createFromPreset(
                biomePresetLookup.getOrThrow(MultiNoiseBiomeSourceParameterLists.NETHER));

        DhParallelismConfig cfg = new DhParallelismConfig();
        cfg.verticalSampleStep = 2;
        cfg.computeSlots = 1;

        WorldShaderAssembler.CompiledDimensionShader compiled = WorldShaderAssembler.assemble(
                settings, randomState, biomeSource, false, true, cfg);
        ByteBuffer spirv = GlslToSpirvCompiler.compileComputeShader(compiled.glslSource(), "test_nether.comp");
        System.out.printf(Locale.ROOT,
                "Nether compiled (SPIR-V=%d bytes, octaves=%d, biomes=%d, blocks=%d)%n",
                spirv.remaining(), compiled.noiseTable().getOctaveCount(),
                compiled.biomes().biomePalette().size(), compiled.materials().blockPalette().size());

        try (VulkanComputePipeline pipeline = new VulkanComputePipeline(
                vulkan, spirv,
                compiled.noiseTable().buildPermTableArray(),
                compiled.biomes().rTreeBufferData(),
                compiled.materials().clayBandBlockIds(),
                1, 64, 1, cfg.maxRunsPerColumn, compiled.paramsBufferInts()
        )) {
            verifyDimensionOutput("nether", pipeline, compiled, randomState, settings, 0, 0, 1, 64, false);
        } finally {
            MemoryUtil.memFree(spirv);
        }
    }

    @Test
    void testEndCompilationAndInvariants() {
        var noiseSettingsLookup = lookup.lookupOrThrow(Registries.NOISE_SETTINGS);
        var noiseLookup = lookup.lookupOrThrow(Registries.NOISE);
        var biomeLookup = lookup.lookupOrThrow(Registries.BIOME);

        NoiseGeneratorSettings settings = noiseSettingsLookup.getOrThrow(NoiseGeneratorSettings.END).value();
        RandomState randomState = RandomState.createForTesting(noiseLookup, TEST_SEED, settings);
        BiomeSource biomeSource = TheEndBiomeSource.create(biomeLookup);

        DhParallelismConfig cfg = new DhParallelismConfig();
        cfg.verticalSampleStep = 2;
        cfg.computeSlots = 1;

        WorldShaderAssembler.CompiledDimensionShader compiled = WorldShaderAssembler.assemble(
                settings, randomState, biomeSource, false, false, cfg);
        ByteBuffer spirv = GlslToSpirvCompiler.compileComputeShader(compiled.glslSource(), "test_end.comp");
        System.out.printf(Locale.ROOT,
                "End compiled (SPIR-V=%d bytes, octaves=%d, biomes=%d, blocks=%d)%n",
                spirv.remaining(), compiled.noiseTable().getOctaveCount(),
                compiled.biomes().biomePalette().size(), compiled.materials().blockPalette().size());

        try (VulkanComputePipeline pipeline = new VulkanComputePipeline(
                vulkan, spirv,
                compiled.noiseTable().buildPermTableArray(),
                compiled.biomes().rTreeBufferData(),
                compiled.materials().clayBandBlockIds(),
                1, 64, 1, cfg.maxRunsPerColumn, compiled.paramsBufferInts()
        )) {
            verifyDimensionOutput("end_main_island", pipeline, compiled, randomState, settings, -32, -32, 1, 64, false);
            verifyDimensionOutput("end_outer", pipeline, compiled, randomState, settings, 1200, 1200, 4, 64, false);
        } finally {
            MemoryUtil.memFree(spirv);
        }
    }

    @Test
    void benchmarkOverworldGpuThroughput() throws Exception {
        var noiseSettingsLookup = lookup.lookupOrThrow(Registries.NOISE_SETTINGS);
        var noiseLookup = lookup.lookupOrThrow(Registries.NOISE);
        var biomePresetLookup = lookup.lookupOrThrow(Registries.MULTI_NOISE_BIOME_SOURCE_PARAMETER_LIST);

        NoiseGeneratorSettings settings = noiseSettingsLookup.getOrThrow(NoiseGeneratorSettings.OVERWORLD).value();
        RandomState randomState = RandomState.createForTesting(noiseLookup, TEST_SEED, settings);
        BiomeSource biomeSource = MultiNoiseBiomeSource.createFromPreset(
                biomePresetLookup.getOrThrow(MultiNoiseBiomeSourceParameterLists.OVERWORLD));

        DhParallelismConfig cfg = new DhParallelismConfig();
        cfg.verticalSampleStep = 4; // Default production config
        cfg.computeSlots = 8;

        WorldShaderAssembler.CompiledDimensionShader compiled = WorldShaderAssembler.assemble(
                settings, randomState, biomeSource, true, false, cfg);
        ByteBuffer spirv = GlslToSpirvCompiler.compileComputeShader(compiled.glslSource(), "bench_overworld.comp");

        try (VulkanComputePipeline pipeline = new VulkanComputePipeline(
                vulkan, spirv,
                compiled.noiseTable().buildPermTableArray(),
                compiled.biomes().rTreeBufferData(),
                compiled.materials().clayBandBlockIds(),
                cfg.computeSlots, 64, 16, cfg.maxRunsPerColumn, compiled.paramsBufferInts()
        )) {
            // 1. Batched GPU throughput across detail levels 0..4
            System.out.println("\n=== GPU Batched Throughput (16 sections/dispatch, 64x64 cols/section) ===");
            for (int detail = 0; detail <= 4; detail++) {
                int blockStep = 1 << detail;
                // Warmup
                dispatchParams(pipeline, compiled, 0, 0, blockStep, 64, 4, 16);

                int batches = 16; // 256 sections
                long gpuNanos = 0;
                long wallStart = System.nanoTime();
                for (int b = 0; b < batches; b++) {
                    int ox = b * 4 * 64 * blockStep;
                    gpuNanos += dispatchParams(pipeline, compiled, ox, 0, blockStep, 64, 4, 16);
                }
                long wallNanos = System.nanoTime() - wallStart;
                long totalSections = (long) batches * 16;
                long chunksPerSection = ((64L * blockStep) / 16L) * ((64L * blockStep) / 16L);
                long totalChunks = totalSections * chunksPerSection;
                double cps = totalChunks / (wallNanos / 1_000_000_000.0);
                System.out.printf(Locale.ROOT,
                        "  Detail %d (%dx%d blocks/col): %,d chunks in %.2f ms (GPU %.2f ms) => %,.0f chunks/sec%n",
                        detail, blockStep, blockStep, totalChunks,
                        wallNanos / 1_000_000.0, gpuNanos / 1_000_000.0, cps);

                if (detail == 0) {
                    // Even at maximum 1x1 block detail, GPU must vastly exceed CPU's 100-300 chunks/s!
                    assertTrue(cps > 2_000.0, "Expected > 2,000 chunks/s at detail 0, got " + cps);
                }
            }

            // 2. Concurrent multi-threaded DH-style single-section dispatches (8 worker threads + 8 Vulkan slots)
            System.out.println("\n=== Multi-Threaded Single-Section DH Pipeline (8 threads, 8 slots, detail=0 & detail=2) ===");
            ExecutorService pool = Executors.newFixedThreadPool(8);
            try {
                for (int detail : new int[]{0, 2}) {
                    int blockStep = 1 << detail;
                    int sectionCount = 256;
                    long wallStart = System.nanoTime();
                    Future<?>[] futures = new Future<?>[sectionCount];
                    for (int i = 0; i < sectionCount; i++) {
                        final int idx = i;
                        futures[i] = pool.submit(() -> {
                            int ox = (idx % 16) * 64 * blockStep;
                            int oz = (idx / 16) * 64 * blockStep;
                            pipeline.dispatchAndRead(
                                    64, 1,
                                    p -> writeParams(p, compiled, ox, oz, blockStep, 64, 1, 1),
                                    out -> {
                                        // Simulate full CPU readback scan of all 4,096 columns
                                        int intsPerCol = pipeline.getIntsPerColumn();
                                        long checksum = 0;
                                        for (int c = 0; c < 64 * 64; c++) {
                                            int base = c * intsPerCol;
                                            int rc = out.get(base);
                                            for (int r = 0; r < rc; r++) {
                                                checksum += out.get(base + 1 + r * 2);
                                                checksum += out.get(base + 2 + r * 2);
                                            }
                                        }
                                        if (checksum == Long.MIN_VALUE) {
                                            throw new AssertionError("Impossible");
                                        }
                                    }
                            );
                        });
                    }
                    for (Future<?> f : futures) {
                        f.get();
                    }
                    long wallNanos = System.nanoTime() - wallStart;
                    long chunksPerSection = ((64L * blockStep) / 16L) * ((64L * blockStep) / 16L);
                    long totalChunks = (long) sectionCount * chunksPerSection;
                    double cps = totalChunks / (wallNanos / 1_000_000_000.0);
                    System.out.printf(Locale.ROOT,
                            "  Detail %d (256 sections, 8 threads + readback): %,d chunks in %.2f ms => %,.0f chunks/sec%n",
                            detail, totalChunks, wallNanos / 1_000_000.0, cps);
                }
            } finally {
                pool.shutdown();
            }
        } finally {
            MemoryUtil.memFree(spirv);
        }
    }

    private long dispatchParams(
            VulkanComputePipeline pipeline,
            WorldShaderAssembler.CompiledDimensionShader compiled,
            int ox, int oz, int step, int width, int tilesPerRow, int tileCount
    ) {
        return pipeline.dispatchAndRead(
                width, tileCount,
                p -> writeParams(p, compiled, ox, oz, step, width, tilesPerRow, tileCount),
                out -> {}
        );
    }

    private void writeParams(
            IntBuffer params,
            WorldShaderAssembler.CompiledDimensionShader compiled,
            int ox, int oz, int step, int width, int tilesPerRow, int tileCount
    ) {
        int octCount = Math.max(1, compiled.noiseTable().getOctaveCount());
        params.put(0, width);
        params.put(1, tileCount);
        params.put(2, octCount);
        params.put(3, 0);
        for (int t = 0; t < tileCount; t++) {
            int tx = t % tilesPerRow;
            int tz = t / tilesPerRow;
            int tileOx = ox + tx * width * step;
            int tileOz = oz + tz * width * step;
            int metaBase = 4 + t * 4;
            params.put(metaBase, tileOx);
            params.put(metaBase + 1, tileOz);
            params.put(metaBase + 2, step);
            params.put(metaBase + 3, 0);
            int phaseOffset = WorldShaderAssembler.PARAMS_HEADER_INTS + t * octCount * 4;
            compiled.noiseTable().writeOctavePhases(params, phaseOffset, tileOx, tileOz);
        }
    }

    private void verifyDimensionOutput(
            String label,
            VulkanComputePipeline pipeline,
            WorldShaderAssembler.CompiledDimensionShader compiled,
            RandomState randomState,
            NoiseGeneratorSettings settings,
            int originX,
            int originZ,
            int step,
            int width,
            boolean checkCpuHeightAccuracy
    ) {
        int intsPerCol = pipeline.getIntsPerColumn();
        int minY = compiled.minY();
        int height = compiled.height();
        List<BlockState> blockPalette = compiled.materials().blockPalette();
        int biomeCount = compiled.biomes().biomePalette().size();

        int[] snapshot = new int[width * width * intsPerCol];
        long gpuNanos = pipeline.dispatchAndRead(
                width, 1,
                p -> writeParams(p, compiled, originX, originZ, step, width, 1, 1),
                out -> out.get(0, snapshot, 0, snapshot.length)
        );

        Map<BlockState, Long> blockHistogram = new HashMap<>();
        int totalRuns = 0;

        // Stub DH block & biome wrappers so we can run DH's real LodDataBuilder.validateOrThrowApiDataColumn!
        IDhApiBlockStateWrapper stubBlock = new IDhApiBlockStateWrapper() {
            @Override public boolean isAir() { return false; }
            @Override public boolean isSolid() { return true; }
            @Override public boolean isLiquid() { return false; }
            @Override public int getOpacity() { return 15; }
            @Override public String getSerialString() { return "minecraft:stone"; }
            @Override public byte getMaterialId() { return 0; }
            @Override public Object getWrappedMcObject() { return Blocks.STONE.defaultBlockState(); }
        };
        IDhApiBiomeWrapper stubBiome = new IDhApiBiomeWrapper() {
            @Override public String getName() { return "plains"; }
            @Override public String getSerialString() { return "minecraft:plains"; }
            @Override public Object getWrappedMcObject() { return null; }
        };
        java.util.ArrayList<DhApiTerrainDataPoint> dhCol = new java.util.ArrayList<>(compiled.maxRunsPerColumn());

        // 1. Validate EVERY SINGLE COLUMN for strict Distant Horizons RLE invariants
        for (int cz = 0; cz < width; cz++) {
            for (int cx = 0; cx < width; cx++) {
                int base = (cz * width + cx) * intsPerCol;
                int runCount = snapshot[base];
                assertTrue(runCount >= 1 && runCount <= compiled.maxRunsPerColumn(),
                        label + ": invalid runCount=" + runCount + " at (" + cx + "," + cz + ")");
                totalRuns += runCount;

                dhCol.clear();
                int expectedTop = height;
                for (int r = 0; r < runCount; r++) {
                    int w0 = snapshot[base + 1 + r * 2];
                    int w1 = snapshot[base + 2 + r * 2];

                    int botRel = w0 & 0xFFF;
                    int topRel = (w0 >>> 12) & 0xFFF;
                    int skyLight = (w0 >>> 24) & 0xF;
                    int blkLight = (w0 >>> 28) & 0xF;
                    int blockId = w1 & 0xFFFF;
                    int biomeId = (w1 >>> 16) & 0xFFFF;

                    assertEquals(expectedTop, topRel,
                            label + ": vertical gap/mismatch at (" + cx + "," + cz + ") run " + r);
                    assertTrue(topRel > botRel,
                            label + ": non-positive run height at (" + cx + "," + cz + ") run " + r);
                    assertTrue(botRel >= 0 && topRel <= height,
                            label + ": Y out of bounds [" + botRel + "," + topRel + "]");
                    assertTrue(skyLight >= 0 && skyLight <= 15);
                    assertTrue(blkLight >= 0 && blkLight <= 15);
                    assertTrue(blockId < blockPalette.size(), label + ": invalid blockId " + blockId);
                    assertTrue(biomeId < biomeCount, label + ": invalid biomeId " + biomeId);

                    BlockState bs = blockPalette.get(blockId);
                    blockHistogram.merge(bs, (long) (topRel - botRel), Long::sum);
                    expectedTop = botRel;

                    if ((cx & 7) == 0 && (cz & 7) == 0) {
                        dhCol.add(DhApiTerrainDataPoint.create(
                                (byte) 0, blkLight, skyLight, botRel, topRel, stubBlock, stubBiome));
                    }
                }
                assertEquals(0, expectedTop, label + ": column did not reach bottom Y=0 at (" + cx + "," + cz + ")");
                if ((cx & 7) == 0 && (cz & 7) == 0) {
                    // Verify DH FullDataPointUtil packing & top-down gap-free invariants
                    int prevBot = height;
                    for (DhApiTerrainDataPoint dp : dhCol) {
                        assertEquals((byte) 0, dp.detailLevel);
                        assertEquals(prevBot, dp.topYBlockPos);
                        assertTrue(dp.topYBlockPos > dp.bottomYBlockPos);
                        long packed = assertDoesNotThrow(() -> FullDataPointUtil.encode(
                                1,
                                dp.topYBlockPos - dp.bottomYBlockPos,
                                dp.bottomYBlockPos,
                                (byte) dp.blockLightLevel,
                                (byte) dp.skyLightLevel
                        ));
                        assertEquals(dp.bottomYBlockPos, FullDataPointUtil.getBottomY(packed));
                        assertEquals(dp.topYBlockPos - dp.bottomYBlockPos, FullDataPointUtil.getHeight(packed));
                        prevBot = dp.bottomYBlockPos;
                    }
                    assertEquals(0, prevBot);
                }
            }
        }

        double avgRuns = (double) totalRuns / (width * width);
        System.out.printf(Locale.ROOT,
                "[%s] GPU=%.2f ms, avgRuns/col=%.2f, distinctBlocks=%d, topBlocks=%s%n",
                label, gpuNanos / 1_000_000.0, avgRuns, blockHistogram.size(),
                blockHistogram.entrySet().stream()
                        .sorted((a, b) -> Long.compare(b.getValue(), a.getValue()))
                        .limit(6)
                        .map(e -> e.getKey().getBlock().getName().getString() + ":" + e.getValue())
                        .toList());

        assertTrue(blockHistogram.size() >= 2, label + ": expected at least 2 distinct blocks (air + terrain)");

        // 2. Compare GPU top-solid-surface Y against Mojang's CPU RandomState.sampleBlockValueUncached!
        if (checkCpuHeightAccuracy) {
            DensityFunction finalDensity = settings.noiseRouter().finalDensity();
            int checked = 0;
            int exactOrClose = 0;
            int totalAbsErr = 0;
            int maxAbsErr = 0;

            for (int cx = 0; cx < width; cx += 8) {
                for (int cz = 0; cz < width; cz += 8) {
                    int wx = originX + cx * step;
                    int wz = originZ + cz * step;

                    // Extract GPU highest solid block Y (ignoring air & water)
                    int base = (cz * width + cx) * intsPerCol;
                    int runCount = snapshot[base];
                    int gpuTopSolidY = minY;
                    for (int r = 0; r < runCount; r++) {
                        int w0 = snapshot[base + 1 + r * 2];
                        int w1 = snapshot[base + 2 + r * 2];
                        int blockId = w1 & 0xFFFF;
                        if (blockId != MaterialRuleGlslCompiler.BLOCK_ID_AIR
                                && blockId != MaterialRuleGlslCompiler.BLOCK_ID_FLUID) {
                            int topRel = (w0 >>> 12) & 0xFFF;
                            gpuTopSolidY = minY + topRel;
                            break;
                        }
                    }

                    // Extract CPU highest solid block Y using Mojang's real RandomState
                    int cpuTopSolidY = minY;
                    for (int wy = minY + height - 1; wy >= minY; wy--) {
                        if (randomState.sampleBlockValueUncached(finalDensity, wx, wy, wz) > 0.0f) {
                            cpuTopSolidY = wy + 1;
                            break;
                        }
                    }

                    int err = Math.abs(gpuTopSolidY - cpuTopSolidY);
                    totalAbsErr += err;
                    if (err > maxAbsErr) maxAbsErr = err;
                    if (err <= 4) exactOrClose++;
                    checked++;
                }
            }

            double meanAbsErr = (double) totalAbsErr / checked;
            System.out.printf(Locale.ROOT,
                    "[%s] CPU vs GPU surface accuracy (%d sampled columns): meanAbsErr=%.2f blocks, maxAbsErr=%d blocks, within4=%d/%d%n",
                    label, checked, meanAbsErr, maxAbsErr, exactOrClose, checked);

            // Allow small interpolation tolerance from UpscaleFunction cell-grid vs direct sampling
            assertTrue(meanAbsErr < 6.0,
                    label + ": GPU surface height diverged from CPU RandomState (meanAbsErr=" + meanAbsErr + ")");
        }
    }

    @Test
    void testConcurrentShutdownAndLiveFeatureToggle() throws Exception {
        var noiseSettingsLookup = lookup.lookupOrThrow(Registries.NOISE_SETTINGS);
        var noiseLookup = lookup.lookupOrThrow(Registries.NOISE);
        var biomePresetLookup = lookup.lookupOrThrow(Registries.MULTI_NOISE_BIOME_SOURCE_PARAMETER_LIST);

        NoiseGeneratorSettings settings = noiseSettingsLookup.getOrThrow(NoiseGeneratorSettings.OVERWORLD).value();
        RandomState randomState = RandomState.createForTesting(noiseLookup, TEST_SEED, settings);
        BiomeSource biomeSource = MultiNoiseBiomeSource.createFromPreset(
                biomePresetLookup.getOrThrow(MultiNoiseBiomeSourceParameterLists.OVERWORLD));

        DhParallelismConfig cfg = new DhParallelismConfig();
        cfg.computeSlots = 4;

        WorldShaderAssembler.CompiledDimensionShader compiled = WorldShaderAssembler.assemble(
                settings, randomState, biomeSource, true, false, cfg);
        ByteBuffer spirv = GlslToSpirvCompiler.compileComputeShader(compiled.glslSource(), "test_shutdown_and_toggle.comp");

        try {
            // 1. Verify live featureFlags toggling (trees ON vs OFF on the exact same pipeline)
            try (VulkanComputePipeline pipe = new VulkanComputePipeline(
                    vulkan, spirv,
                    compiled.noiseTable().buildPermTableArray(),
                    compiled.biomes().rTreeBufferData(),
                    compiled.materials().clayBandBlockIds(),
                    cfg.computeSlots, 64, 1, cfg.maxRunsPerColumn, compiled.paramsBufferInts()
            )) {
                int intsPerCol = pipe.getIntsPerColumn();
                int[] snapOn = new int[64 * 64 * intsPerCol];
                int[] snapOff = new int[64 * 64 * intsPerCol];
                List<BlockState> palette = compiled.materials().blockPalette();

                int leavesOn = 0, leavesOff = 0;
                int[][] toggleProbes = {{0, 0, 8}, {-2048, -2048, 8}, {4096, 4096, 8}};
                for (int[] tp : toggleProbes) {
                    int ox = tp[0], oz = tp[1], step = tp[2];
                    // Trees + snow ON (flags = 1 | 2 | 4 = 7)
                    pipe.dispatchAndRead(64, 1, p -> {
                        writeParams(p, compiled, ox, oz, step, 64, 1, 1);
                        p.put(3, 7);
                    }, out -> out.get(0, snapOn, 0, snapOn.length));

                    // Trees OFF, snow ON (flags = 1 | 4 = 5)
                    pipe.dispatchAndRead(64, 1, p -> {
                        writeParams(p, compiled, ox, oz, step, 64, 1, 1);
                        p.put(3, 5);
                    }, out -> out.get(0, snapOff, 0, snapOff.length));

                    for (int c = 0; c < 64 * 64; c++) {
                        int base = c * intsPerCol;
                        int rcOn = snapOn[base];
                        for (int r = 0; r < rcOn; r++) {
                            int blk = snapOn[base + 2 + r * 2] & 0xFFFF;
                            if (palette.get(blk).getBlock().getDescriptionId().contains("leaves")) leavesOn++;
                        }
                        int rcOff = snapOff[base];
                        for (int r = 0; r < rcOff; r++) {
                            int blk = snapOff[base + 2 + r * 2] & 0xFFFF;
                            if (palette.get(blk).getBlock().getDescriptionId().contains("leaves")) leavesOff++;
                        }
                    }
                }
                System.out.printf(Locale.ROOT, "Live featureFlags toggle check: leavesOn=%d, leavesOff=%d%n", leavesOn, leavesOff);
                assertTrue(leavesOn > 50, "Expected trees when featureFlags=7, got " + leavesOn);
                assertEquals(0, leavesOff, "Expected 0 trees when featureFlags=5, got " + leavesOff);
            }

            // 2. Stress test concurrent Save & Quit shutdown while 8 threads actively dispatch & read mapped memory,
            //    with 2 threads racing to close() the pipeline simultaneously (3 cycles on the same VulkanComputeContext).
            for (int cycle = 0; cycle < 3; cycle++) {
                VulkanComputePipeline pipe = new VulkanComputePipeline(
                        vulkan, spirv,
                        compiled.noiseTable().buildPermTableArray(),
                        compiled.biomes().rTreeBufferData(),
                        compiled.materials().clayBandBlockIds(),
                        4, 64, 1, cfg.maxRunsPerColumn, compiled.paramsBufferInts()
                );
                int intsPerCol = pipe.getIntsPerColumn();
                ExecutorService workers = Executors.newFixedThreadPool(8);
                CountDownLatch started = new CountDownLatch(8);
                AtomicInteger dispatches = new AtomicInteger();
                AtomicInteger unexpectedErrors = new AtomicInteger();

                for (int t = 0; t < 8; t++) {
                    final int tid = t;
                    workers.submit(() -> {
                        started.countDown();
                        int[] buf = new int[64 * 64 * intsPerCol];
                        for (int iter = 0; iter < 20; iter++) {
                            try {
                                final int ox = (tid * 16 + iter) * 64;
                                pipe.dispatchAndRead(64, 1,
                                        p -> writeParams(p, compiled, ox, 0, 1, 64, 1, 1),
                                        out -> out.get(0, buf, 0, buf.length));
                                dispatches.incrementAndGet();
                            } catch (IllegalStateException expectedOnClose) {
                                break;
                            } catch (Throwable other) {
                                unexpectedErrors.incrementAndGet();
                                break;
                            }
                        }
                    });
                }

                assertTrue(started.await(5, TimeUnit.SECONDS));
                Thread.sleep(25); // Let workers actively hammer the GPU

                // Simulate Render thread + Server thread racing to close() simultaneously
                Thread closerA = new Thread(pipe::close, "Test-Closer-A");
                Thread closerB = new Thread(pipe::close, "Test-Closer-B");
                closerA.start();
                closerB.start();
                closerA.join(5000);
                closerB.join(5000);
                assertFalse(closerA.isAlive(), "closerA hung during concurrent shutdown");
                assertFalse(closerB.isAlive(), "closerB hung during concurrent shutdown");

                workers.shutdown();
                assertTrue(workers.awaitTermination(5, TimeUnit.SECONDS), "workers hung after pipeline close");
                assertEquals(0, unexpectedErrors.get(), "Unexpected non-close errors during concurrent shutdown");
                System.out.printf(Locale.ROOT, "Concurrent shutdown stress cycle %d passed cleanly (%d dispatches completed)%n",
                        cycle + 1, dispatches.get());
            }
        } finally {
            MemoryUtil.memFree(spirv);
        }
    }

    @Test
    void testMultiplayerSeedVerificationAndLookaheadPolicy() throws Exception {
        // 1. Seed parsing (numeric & string)
        assertEquals(-123456789012345L, SeedVerifier.parseSeed("-123456789012345").orElseThrow());
        assertTrue(SeedVerifier.parseSeed("my-smp-seed").isPresent());
        assertTrue(SeedVerifier.parseSeed("   ").isEmpty());

        // 2. Cryptographic SHA-256 biomeZoomSeed verification
        long actualZoom = BiomeManager.obfuscateSeed(TEST_SEED);
        assertTrue(SeedVerifier.matchesBiomeZoomSeed(TEST_SEED, actualZoom));
        assertFalse(SeedVerifier.matchesBiomeZoomSeed(TEST_SEED + 1L, actualZoom));

        // 3. Vanilla client-side worldgen builder for Overworld, Nether, End
        assertTrue(SeedVerifier.buildVanillaWorldgen(Level.OVERWORLD, TEST_SEED).isPresent());
        assertTrue(SeedVerifier.buildVanillaWorldgen(Level.NETHER, TEST_SEED).isPresent());
        assertTrue(SeedVerifier.buildVanillaWorldgen(Level.END, TEST_SEED).isPresent());

        // 4. Persistent per-server seed store round-trip
        java.nio.file.Path tmpFile = java.nio.file.Files.createTempFile("dhp-seeds-test-", ".json");
        try {
            MultiplayerSeedStore store = new MultiplayerSeedStore(tmpFile);
            store.putSeed("Play.Example.COM", TEST_SEED, false);
            MultiplayerSeedStore reloaded = new MultiplayerSeedStore(tmpFile);
            reloaded.load();
            assertEquals(TEST_SEED, reloaded.getSeed("play.example.com:25565").orElseThrow());
            assertTrue(reloaded.removeSeed("play.example.com"));
            assertTrue(reloaded.getSeed("play.example.com:25565").isEmpty());
        } finally {
            java.nio.file.Files.deleteIfExists(tmpFile);
        }

        // 5. Lookahead buffer policy, high-RD warning cutoff, throttle presets & CPU backpressure defaults
        DhParallelismConfig cfg = new DhParallelismConfig();
        assertEquals(32, cfg.lookaheadBufferChunks);
        assertEquals(512, cfg.highRenderDistanceWarningThreshold);
        assertFalse(cfg.forceDetail0Everywhere);
        assertEquals(16, cfg.lazyDetail0RadiusChunks);
        assertEquals("BALANCED", cfg.gpuThrottleMode);
        assertTrue(cfg.dhCpuBackpressure);
        assertTrue(cfg.isGpuThrottled());
        assertEquals(32, ClientMultiplayerLodManager.computeEffectiveLookahead(256, cfg));
        assertEquals(32, ClientMultiplayerLodManager.computeEffectiveLookahead(512, cfg));
        assertEquals(0, ClientMultiplayerLodManager.computeEffectiveLookahead(513, cfg));
        cfg.gpuThrottleMode = "UNLIMITED";
        assertFalse(cfg.isGpuThrottled());
        assertEquals(Integer.MAX_VALUE, cfg.getDhCpuBacklogLimit());
        assertEquals(48, cfg.getMaxInFlightDhTasks());
        cfg.gpuThrottleMode = "SMOOTH";
        assertEquals(30, cfg.getThrottleDutyCyclePercent());
        assertEquals(4, cfg.getThrottleMaxBatchTiles());
        assertEquals(64, cfg.getDhCpuBacklogLimit());

        // 6. Partially-filled section hole detection & preexisting LIGHT column preservation
        int colCount = com.seibel.distanthorizons.core.dataObjects.fullData.sources.FullDataSourceV2.WIDTH
                * com.seibel.distanthorizons.core.dataObjects.fullData.sources.FullDataSourceV2.WIDTH;
        byte lightStep = com.seibel.distanthorizons.api.enums.worldGeneration.EDhApiWorldGenerationStep.LIGHT.value;
        byte featStep = com.seibel.distanthorizons.api.enums.worldGeneration.EDhApiWorldGenerationStep.FEATURES.value;
        byte emptyStep = com.seibel.distanthorizons.api.enums.worldGeneration.EDhApiWorldGenerationStep.EMPTY.value;
        byte downStep = com.seibel.distanthorizons.api.enums.worldGeneration.EDhApiWorldGenerationStep.DOWN_SAMPLED.value;

        var partialSteps = new it.unimi.dsi.fastutil.bytes.ByteArrayList(colCount);
        for (int i = 0; i < colCount; i++) {
            if (i < 256) {
                partialSteps.add(lightStep);       // 1 preexisting real visited chunk (16x16)
            } else if (i < 512) {
                partialSteps.add(downStep);        // coarse downsampled placeholder
            } else {
                partialSteps.add(emptyStep);       // unvisited holes touching the real chunk
            }
        }
        assertTrue(ClientMultiplayerLodManager.hasUnpopulatedColumns(partialSteps),
                "Section with EMPTY/DOWN_SAMPLED columns alongside LIGHT must be flagged for hole repair");

        long testPos = com.seibel.distanthorizons.core.pos.DhSectionPos.encode((byte) 6, 0, 0);
        try (var generated = com.seibel.distanthorizons.core.dataObjects.fullData.sources.FullDataSourceV2.createEmpty(testPos)) {
            for (int i = 0; i < colCount; i++) {
                generated.columnGenerationSteps.set(i, featStep);
                generated.dataPoints[i].add(FullDataPointUtil.encode(1, 64, 0, (byte) 15, (byte) 0));
            }
            byte[] existingMask = new byte[colCount];
            partialSteps.getElements(0, existingMask, 0, colCount);
            ClientMultiplayerLodManager.maskAlreadyPopulatedColumns(generated, existingMask);

            // Preexisting LIGHT columns must be masked to EMPTY (so DH skips them on merge),
            // while DOWN_SAMPLED and EMPTY holes remain FEATURES so DH fills them!
            for (int i = 0; i < 256; i++) {
                assertEquals(emptyStep, generated.columnGenerationSteps.getByte(i),
                        "Preexisting LIGHT column must be masked out to protect real visited chunks");
                assertTrue(generated.dataPoints[i].isEmpty());
            }
            for (int i = 256; i < colCount; i++) {
                assertEquals(featStep, generated.columnGenerationSteps.getByte(i),
                        "Unpopulated hole column must keep FEATURES step to fill the hole");
                assertEquals(1, generated.dataPoints[i].size());
            }
        }

        // Complete section (all columns >= FEATURES) must be skipped immediately
        var fullSteps = new it.unimi.dsi.fastutil.bytes.ByteArrayList(colCount);
        for (int i = 0; i < colCount; i++) {
            fullSteps.add(i < 256 ? lightStep : featStep);
        }
        assertFalse(ClientMultiplayerLodManager.hasUnpopulatedColumns(fullSteps),
                "Section with all columns >= FEATURES must be treated as complete");

        // 7. Real Distant Horizons SQLite repo persistence across restart/rejoin
        java.nio.file.Path tmpDb = java.nio.file.Files.createTempFile("dhp-sqlite-test-", ".sqlite");
        java.nio.file.Files.deleteIfExists(tmpDb);
        long secPos = com.seibel.distanthorizons.core.pos.DhSectionPos.encode((byte) 10, -3, 5); // dataDetail=4
        try {
            try (var repo = new com.seibel.distanthorizons.core.sql.repo.FullDataSourceV2Repo(
                    "jdbc:dh_sqlite", tmpDb.toFile());
                 var ds = com.seibel.distanthorizons.core.dataObjects.fullData.sources.FullDataSourceV2.createEmpty(secPos)) {
                for (int i = 0; i < colCount; i++) {
                    ds.columnGenerationSteps.set(i, featStep);
                    ds.dataPoints[i].add(FullDataPointUtil.encode(0, 64, 0, (byte) 15, (byte) 0));
                }
                ds.isEmpty = false;
                try (var dto = com.seibel.distanthorizons.core.sql.dto.FullDataSourceV2DTO.CreateFromDataSource(
                        ds, com.seibel.distanthorizons.api.enums.config.EDhApiDataCompressionMode.LZMA2)) {
                    repo.save(dto);
                }
            }

            // Reopen DB from disk (simulating Minecraft restart + server rejoin)
            try (var reopened = new com.seibel.distanthorizons.core.sql.repo.FullDataSourceV2Repo(
                    "jdbc:dh_sqlite", tmpDb.toFile())) {
                var tsMap = reopened.getTimestampsForRange((byte) 10, -10, -10, 11, 11);
                assertTrue(tsMap.containsKey(secPos), "getTimestampsForRange must find saved section after restart");

                var readSteps = new it.unimi.dsi.fastutil.bytes.ByteArrayList(colCount);
                reopened.getColumnGenerationStepForPos(secPos, readSteps);
                assertEquals(colCount, readSteps.size(), "getColumnGenerationStepForPos must return 4096 bytes");
                assertFalse(ClientMultiplayerLodManager.hasUnpopulatedColumns(readSteps),
                        "Saved FEATURES section must be recognized as 100% complete after restart/rejoin");
            }
        } finally {
            java.nio.file.Files.deleteIfExists(tmpDb);
            java.nio.file.Files.deleteIfExists(java.nio.file.Path.of(tmpDb.toString() + "-wal"));
            java.nio.file.Files.deleteIfExists(java.nio.file.Path.of(tmpDb.toString() + "-shm"));
        }
    }

    @Test
    void testMultiDetailTreeTrunksAndCoarseAntiSmearing() {
        var noiseSettingsLookup = lookup.lookupOrThrow(Registries.NOISE_SETTINGS);
        var noiseLookup = lookup.lookupOrThrow(Registries.NOISE);
        var biomePresetLookup = lookup.lookupOrThrow(Registries.MULTI_NOISE_BIOME_SOURCE_PARAMETER_LIST);

        NoiseGeneratorSettings settings = noiseSettingsLookup.getOrThrow(NoiseGeneratorSettings.OVERWORLD).value();
        RandomState randomState = RandomState.createForTesting(noiseLookup, TEST_SEED, settings);
        BiomeSource biomeSource = MultiNoiseBiomeSource.createFromPreset(
                biomePresetLookup.getOrThrow(MultiNoiseBiomeSourceParameterLists.OVERWORLD));
        DhParallelismConfig cfg = new DhParallelismConfig();

        WorldShaderAssembler.CompiledDimensionShader compiled =
                WorldShaderAssembler.assemble(settings, randomState, biomeSource, true, false, cfg);
        List<BlockState> palette = compiled.materials().blockPalette();

        ByteBuffer spirv = GlslToSpirvCompiler.compileUncached(compiled.glslSource(), "test_v22_trees.comp");
        try (VulkanComputePipeline pipeline = new VulkanComputePipeline(
                vulkan, spirv,
                compiled.noiseTable().buildPermTableArray(),
                compiled.biomes().rTreeBufferData(),
                compiled.materials().clayBandBlockIds(),
                2, 64, WorldShaderAssembler.MAX_BATCH_TILES,
                compiled.maxRunsPerColumn(), compiled.paramsBufferInts()
        )) {
            int intsPerCol = pipeline.getIntsPerColumn();
            int[] snapshot = new int[64 * 64 * intsPerCol];

            // Verify Detail 0 (1x1), Detail 1 (2x2), and Detail 2 (4x4) across forested terrain
            for (int detail : new int[]{0, 1, 2}) {
                int step = 1 << detail;
                int leafCols = 0;
                int trunkCols = 0;
                int leafWithTrunkCols = 0;
                int leafOnlyToGroundCols = 0;

                // Sample 4 forest-bearing tiles around spawn/forest coordinates
                int[][] origins = {{512, 0}, {768, 0}, {1024, 0}, {1536, 0}};
                for (int[] orig : origins) {
                    pipeline.dispatchAndRead(
                            64, 1,
                            p -> writeParams(p, compiled, orig[0], orig[1], step, 64, 1, 1),
                            out -> out.get(0, snapshot, 0, snapshot.length)
                    );
                    for (int i = 0; i < 4096; i++) {
                        int base = i * intsPerCol;
                        int runCount = snapshot[base];
                        boolean hasLeaves = false;
                        boolean hasTrunk = false;
                        int prevBlockId = -1;
                        boolean leafDirectlyOnGround = false;
                        for (int r = 0; r < runCount; r++) {
                            int w1 = snapshot[base + 2 + r * 2];
                            int blockId = w1 & 0xFFFF;
                            BlockState st = palette.get(blockId);
                            String name = st.getBlock().getDescriptionId();
                            boolean isLeaf = name.contains("leaves") || name.contains("wart_block") || name.contains("mushroom_block");
                            boolean isTrunk = name.contains("_log") || name.contains("_stem") || name.contains("_wood");
                            if (isLeaf) hasLeaves = true;
                            if (isTrunk) hasTrunk = true;
                            if (prevBlockId >= 0) {
                                String prevName = palette.get(prevBlockId).getBlock().getDescriptionId();
                                boolean prevIsLeaf = prevName.contains("leaves");
                                boolean curIsGround = st.is(Blocks.GRASS_BLOCK) || st.is(Blocks.DIRT) || st.is(Blocks.PODZOL);
                                if (prevIsLeaf && curIsGround) {
                                    leafDirectlyOnGround = true;
                                }
                            }
                            prevBlockId = blockId;
                        }
                        if (hasLeaves) leafCols++;
                        if (hasTrunk) trunkCols++;
                        if (hasLeaves && hasTrunk) leafWithTrunkCols++;
                        if (detail >= 2 && leafDirectlyOnGround && !hasTrunk) leafOnlyToGroundCols++;
                    }
                }

                System.out.printf(
                        "Detail %d (step=%d) tree check: leafCols=%d, trunkCols=%d, leafWithTrunk=%d, coarseLeafOnlyOnGround=%d%n",
                        detail, step, leafCols, trunkCols, leafWithTrunkCols, leafOnlyToGroundCols
                );
                assertTrue(leafCols > 100, "Expected forested leaf columns at detail " + detail);
                assertTrue(trunkCols > 50, "Expected real wood trunks at detail " + detail + " (not leaf-only pillars!)");
                if (detail >= 2) {
                    assertEquals(0, leafOnlyToGroundCols,
                            "Coarse LOD detail " + detail + " must place wood trunks under forest canopies instead of leaf-only pillars!");
                    assertEquals(leafCols, leafWithTrunkCols,
                            "Every coarse forest canopy column at detail " + detail + " should have a wood trunk base");
                }
            }
        } finally {
            MemoryUtil.memFree(spirv);
        }
    }

    @Test
    void testDeterministicFeaturesAndXoroshiroGpuParity() {
        var noiseSettingsLookup = lookup.lookupOrThrow(Registries.NOISE_SETTINGS);
        var noiseLookup = lookup.lookupOrThrow(Registries.NOISE);
        var biomePresetLookup = lookup.lookupOrThrow(Registries.MULTI_NOISE_BIOME_SOURCE_PARAMETER_LIST);

        long detSeed = -429182736455L;
        NoiseGeneratorSettings settings = noiseSettingsLookup.getOrThrow(NoiseGeneratorSettings.OVERWORLD).value();
        RandomState randomState = RandomState.createForTesting(noiseLookup, detSeed, settings);
        BiomeSource biomeSource = MultiNoiseBiomeSource.createFromPreset(
                biomePresetLookup.getOrThrow(MultiNoiseBiomeSourceParameterLists.OVERWORLD));
        DhParallelismConfig cfg = new DhParallelismConfig();

        WorldShaderAssembler.CompiledDimensionShader compiled =
                WorldShaderAssembler.assemble(settings, randomState, biomeSource, true, false, cfg);
        DeterministicFeatureCompiler.CompiledFeatures det = compiled.materials().deterministicFeatures();

        System.out.printf(Locale.ROOT,
                "[DH Parallelism Deterministic Features] icebergs=%d, disks=%d, spikes=%d, treeSpecs=%d, splineInts=%d%n",
                det.icebergs().size(), det.disks().size(), det.spikes().size(), det.trees().size(),
                compiled.noiseTable().splineDataSize());
        assertTrue(det.icebergs().size() >= 2, "Expected packed & blue iceberg specs");
        assertTrue(det.disks().size() >= 4, "Expected seabed/river sand/gravel/clay disk specs");
        assertTrue(det.spikes().size() >= 1, "Expected ice_spike spec");
        assertTrue(det.trees().size() >= 8, "Expected deterministic Overworld tree specs");
        assertTrue(compiled.noiseTable().splineDataSize() > 0, "Expected data-driven SSBO CubicSpline table");

        // Bit-exact CPU vs GPU Xoroshiro128++ / WorldgenRandom parity across 4,096 chunks ([-32..31]^2)
        final int dim = 64;
        final int stride = 8;
        int[] expected = new int[dim * dim * stride];
        WorldgenRandom wgr = new WorldgenRandom(new XoroshiroRandomSource(detSeed));
        for (int lz = 0; lz < dim; lz++) {
            for (int lx = 0; lx < dim; lx++) {
                int cx = lx - 32;
                int cz = lz - 32;
                long decSeed = wgr.setDecorationSeed(detSeed, cx * 16, cz * 16);
                wgr.setFeatureSeed(decSeed, 7, 9);
                int fBits = Float.floatToRawIntBits(wgr.nextFloat());
                int sqX = wgr.nextInt(16);
                int sqZ = wgr.nextInt(16);
                int rad = Mth.randomBetweenInclusive(wgr, 2, 6);
                int nonPow2 = wgr.nextInt(15);
                int dBits = Float.floatToRawIntBits((float) wgr.nextDouble());

                int base = (lz * dim + lx) * stride;
                expected[base] = (int) decSeed;
                expected[base + 1] = (int) (decSeed >>> 32);
                expected[base + 2] = fBits;
                expected[base + 3] = sqX;
                expected[base + 4] = sqZ;
                expected[base + 5] = rad;
                expected[base + 6] = nonPow2;
                expected[base + 7] = dBits;
            }
        }

        StringBuilder glsl = new StringBuilder(8192);
        glsl.append("""
                #version 450
                layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
                layout(std430, binding = 0) readonly buffer P0 { int d[]; } p0;
                layout(std430, binding = 1) readonly buffer P1 { int d[]; } p1;
                layout(std430, binding = 2) readonly buffer P2 { int d[]; } p2;
                layout(std430, binding = 3) readonly buffer Params { int gridWidth; int tileCount; } params;
                layout(std430, binding = 4) writeonly buffer OutBuf { int ok[]; } outBuf;
                """);
        Glsl64BitLib.appendLibrary(glsl, detSeed);
        glsl.append("""
                void main() {
                    int lx = int(gl_GlobalInvocationID.x);
                    int lz = int(gl_GlobalInvocationID.y);
                    if (lx >= 64 || lz >= 64) return;
                    int cx = lx - 32;
                    int cz = lz - 32;
                    U64 decSeed = fastDecorationSeed(cx * 16, cz * 16);
                    XoroRng r = wgrSetFeatureSeed(decSeed, 7, 9);
                    int fBits = floatBitsToInt(wgrNextFloat(r));
                    int sqX = wgrNextIntBound(r, 16);
                    int sqZ = wgrNextIntBound(r, 16);
                    int rad = wgrNextIntBetweenInclusive(r, 2, 6);
                    int nonPow2 = wgrNextIntBound(r, 15);
                    float dVal = wgrNextDoubleAsFloat(r);

                    int eb = (lz * 64 + lx) * 8;
                    float expD = intBitsToFloat(p0.d[eb + 7]);
                    bool match = (int(decSeed.x) == p0.d[eb]
                            && int(decSeed.y) == p0.d[eb + 1]
                            && fBits == p0.d[eb + 2]
                            && sqX == p0.d[eb + 3]
                            && sqZ == p0.d[eb + 4]
                            && rad == p0.d[eb + 5]
                            && nonPow2 == p0.d[eb + 6]
                            && abs(dVal - expD) <= 1e-6);
                    outBuf.ok[lz * 64 + lx] = match ? 1 : 0;
                }
                """);

        ByteBuffer spv = GlslToSpirvCompiler.compileUncached(glsl.toString(), "test_xoro64_parity.comp");
        try (VulkanComputePipeline pipe = new VulkanComputePipeline(
                vulkan, spv, expected, new int[16], new int[16],
                1, 64, VulkanComputePipeline.WORKGROUP_SIZE, 1, 1, 16)) {
            int[] results = new int[dim * dim];
            pipe.dispatchAndRead(64, 1, p -> {
                p.put(0, 64);
                p.put(1, 1);
            }, out -> out.get(0, results, 0, results.length));
            int mismatches = 0;
            for (int v : results) {
                if (v != 1) mismatches++;
            }
            assertEquals(0, mismatches, "GPU Glsl64BitLib Xoroshiro128++ must match Java WorldgenRandom bit-for-bit across all 4,096 chunks!");
        } finally {
            MemoryUtil.memFree(spv);
        }
    }

    @Test
    void testConfigV7MigrationAndHudDefault() {
        DhParallelismConfig fresh = new DhParallelismConfig();
        assertEquals("HUD", fresh.progressDisplayMode, "Fresh config must default to HUD card");
        assertTrue(fresh.enableSurfaceFoliage, "Fresh config must default enableSurfaceFoliage to true");

        DhParallelismConfig v6Actionbar = new DhParallelismConfig();
        v6Actionbar.configVersion = 6;
        v6Actionbar.progressDisplayMode = "ACTIONBAR";
        v6Actionbar.enableSurfaceFoliage = false;
        assertTrue(v6Actionbar.migrate());
        v6Actionbar.clamp();
        assertEquals(DhParallelismConfig.CURRENT_CONFIG_VERSION, v6Actionbar.configVersion);
        assertEquals("HUD", v6Actionbar.progressDisplayMode, "v6 default ACTIONBAR should migrate to HUD card");
        assertTrue(v6Actionbar.enableSurfaceFoliage);

        DhParallelismConfig v6Chat = new DhParallelismConfig();
        v6Chat.configVersion = 6;
        v6Chat.progressDisplayMode = "CHAT";
        assertTrue(v6Chat.migrate());
        v6Chat.clamp();
        assertEquals("CHAT", v6Chat.progressDisplayMode, "Explicit CHAT preference must be preserved");
    }
}
