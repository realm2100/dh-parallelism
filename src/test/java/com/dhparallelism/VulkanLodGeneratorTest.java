package com.dhparallelism;

import com.dhparallelism.client.ClientMultiplayerLodManager;
import com.dhparallelism.client.MultiplayerSeedStore;
import com.dhparallelism.client.SeedVerifier;
import com.dhparallelism.compiler.DeterministicFeatureCompiler;
import com.dhparallelism.compiler.EndCityStructureCompiler;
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
import net.minecraft.world.level.block.BambooStalkBlock;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.PipeBlock;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.block.state.properties.BambooLeaves;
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

        long t0 = System.nanoTime();
        // 1-block vertical step for strict CPU vs GPU accuracy check (raw terrain without trees/structures)
        WorldShaderAssembler.CompiledDimensionShader compiled = WorldShaderAssembler.assemble(
                settings, randomState, biomeSource, true, false,
                1, DhParallelismConfig.MAX_RUNS_PER_COLUMN, WorldShaderAssembler.MAX_BATCH_TILES,
                true, true, false, false, false, false, false, false, null, null, true, true);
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
                compiled.structureAtlasData(),
                compiled.maxStructurePieceInts(),
                2, 64, 1, compiled.maxRunsPerColumn(), compiled.paramsBufferInts()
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
    void testOverworldSurfaceParityLightingAndTemperature() {
        var noiseSettingsLookup = lookup.lookupOrThrow(Registries.NOISE_SETTINGS);
        var noiseLookup = lookup.lookupOrThrow(Registries.NOISE);
        var biomePresetLookup = lookup.lookupOrThrow(Registries.MULTI_NOISE_BIOME_SOURCE_PARAMETER_LIST);

        NoiseGeneratorSettings settings = noiseSettingsLookup.getOrThrow(NoiseGeneratorSettings.OVERWORLD).value();
        RandomState randomState = RandomState.createForTesting(noiseLookup, TEST_SEED, settings);
        BiomeSource biomeSource = MultiNoiseBiomeSource.createFromPreset(
                biomePresetLookup.getOrThrow(MultiNoiseBiomeSourceParameterLists.OVERWORLD));

        // Default GPU config: 100%-GPU mode with 3D trees and snow/ice enabled
        DhParallelismConfig cfg = new DhParallelismConfig();
        assertTrue(cfg.enableProceduralTrees, "Default GPU mode should generate 3D biome trees and icebergs");
        assertTrue(cfg.enableSnowAndIce, "Default GPU mode should generate snow and ice");

        WorldShaderAssembler.CompiledDimensionShader compiled = WorldShaderAssembler.assemble(
                settings, randomState, biomeSource, true, false, cfg);
        ByteBuffer spirv = GlslToSpirvCompiler.compileComputeShader(compiled.glslSource(), "test_overworld_fast_gpu.comp");

        try (VulkanComputePipeline pipeline = new VulkanComputePipeline(
                vulkan, spirv,
                compiled.noiseTable().buildPermTableArray(),
                compiled.biomes().rTreeBufferData(),
                compiled.materials().clayBandBlockIds(),
                compiled.structureAtlasData(),
                compiled.maxStructurePieceInts(),
                2, 64, 1, compiled.maxRunsPerColumn(), compiled.paramsBufferInts()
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
                        if (!seenFirstGround && (name.contains("_log") || name.contains("mushroom_stem") || bs.is(Blocks.VINE))) {
                            if (!bs.is(Blocks.VINE)) {
                                trunkRuns++;
                            }
                            seenCanopy = true;
                            continue;
                        }
                        if (!seenFirstGround && bs.is(Blocks.LILY_PAD)) {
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
                                if (!seenIceberg && !seenWater && !seenCanopy) {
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
    void testNetherCompilationAndInvariants() {
        var noiseSettingsLookup = lookup.lookupOrThrow(Registries.NOISE_SETTINGS);
        var noiseLookup = lookup.lookupOrThrow(Registries.NOISE);
        var biomePresetLookup = lookup.lookupOrThrow(Registries.MULTI_NOISE_BIOME_SOURCE_PARAMETER_LIST);

        NoiseGeneratorSettings settings = noiseSettingsLookup.getOrThrow(NoiseGeneratorSettings.NETHER).value();
        RandomState randomState = RandomState.createForTesting(noiseLookup, TEST_SEED, settings);
        BiomeSource biomeSource = MultiNoiseBiomeSource.createFromPreset(
                biomePresetLookup.getOrThrow(MultiNoiseBiomeSourceParameterLists.NETHER));

        DhParallelismConfig cfg = new DhParallelismConfig();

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
                compiled.structureAtlasData(),
                compiled.maxStructurePieceInts(),
                1, 64, 1, compiled.maxRunsPerColumn(), compiled.paramsBufferInts()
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

        WorldShaderAssembler.CompiledDimensionShader compiled = WorldShaderAssembler.assemble(
                settings, randomState, biomeSource, false, false, cfg);
        ByteBuffer spirv = GlslToSpirvCompiler.compileComputeShader(compiled.glslSource(), "test_end.comp");
        System.out.printf(Locale.ROOT,
                "End compiled (SPIR-V=%d bytes, octaves=%d, biomes=%d, blocks=%d)%n",
                spirv.remaining(), compiled.noiseTable().getOctaveCount(),
                compiled.biomes().biomePalette().size(), compiled.materials().blockPalette().size());

        var endCities = compiled.endCities();
        assertNotNull(endCities, "End LOD shader must compile EndCityStructureCompiler atlas");
        assertTrue(compiled.materials().deterministicFeatures().hasChorus(),
                "End LOD shader must compile deterministic ChorusPlantFeature");

        try (VulkanComputePipeline pipeline = new VulkanComputePipeline(
                vulkan, spirv,
                compiled.noiseTable().buildPermTableArray(),
                compiled.biomes().rTreeBufferData(),
                compiled.materials().clayBandBlockIds(),
                endCities.atlasData(),
                endCities.maxDispatchPieceInts(),
                1, 64, 1, compiled.maxRunsPerColumn(), compiled.paramsBufferInts()
        )) {
            verifyDimensionOutput("end_main_island", pipeline, compiled, randomState, settings, -32, -32, 1, 64, false);
            verifyDimensionOutput("end_outer", pipeline, compiled, randomState, settings, 1200, 1200, 4, 64, false);
            // Verify strict CPU-vs-GPU End terrain & biome parity across main island rim, all 4 quadrants, and Detail 0..3
            verifyEndTerrainVsCpu("end_main_rim_d0", pipeline, compiled, randomState, settings, biomeSource, -80, -80, 1);
            verifyEndTerrainVsCpu("end_outer_pp_d0", pipeline, compiled, randomState, settings, biomeSource, 1200, 1200, 1);
            verifyEndTerrainVsCpu("end_outer_np_d0", pipeline, compiled, randomState, settings, biomeSource, -2048, 1536, 1);
            verifyEndTerrainVsCpu("end_outer_nn_d0", pipeline, compiled, randomState, settings, biomeSource, -2560, -2560, 1);
            verifyEndTerrainVsCpu("end_outer_pn_far_d0", pipeline, compiled, randomState, settings, biomeSource, 20000, -15000, 1);
            verifyEndTerrainVsCpu("end_outer_np_d1", pipeline, compiled, randomState, settings, biomeSource, -2048, 1536, 2);
            verifyEndTerrainVsCpu("end_outer_np_d2", pipeline, compiled, randomState, settings, biomeSource, -2048, 1536, 4);
            verifyEndTerrainVsCpu("end_outer_np_d3", pipeline, compiled, randomState, settings, biomeSource, -2048, 1536, 8);
        } finally {
            MemoryUtil.memFree(spirv);
        }
    }

    private void verifyEndTerrainVsCpu(
            String label,
            VulkanComputePipeline pipeline,
            WorldShaderAssembler.CompiledDimensionShader compiled,
            RandomState randomState,
            NoiseGeneratorSettings settings,
            BiomeSource biomeSource,
            int ox,
            int oz,
            int blockStep
    ) {
        int intsPerCol = pipeline.getIntsPerColumn();
        List<BlockState> blockPalette = compiled.materials().blockPalette();
        List<Holder<Biome>> biomePalette = compiled.biomes().biomePalette();
        int[] snap = new int[64 * 64 * intsPerCol];
        // Disable trees/chorus/end cities (featureFlags = 1) to test raw End terrain shape & biomes
        pipeline.dispatchAndRead(
                64, 1,
                (p, piecesBuf) -> {
                    writeParams(p, piecesBuf, compiled, ox, oz, blockStep, 64, 1, 1);
                    p.put(3, 1); // bit 0 set, trees/chorus/cities bits cleared
                },
                out -> out.get(0, snap, 0, snap.length)
        );

        var cpuGen = new net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator(biomeSource, Holder.direct(settings));
        var heightAcc = net.minecraft.world.level.LevelHeightAccessor.create(settings.noiseSettings().minY(), settings.noiseSettings().height());
        var cpuBiomes = biomeSource.createUncachedResolver(randomState);

        int samples = 0;
        int solidAgree = 0;
        int biomeAgree = 0;
        long totalAbsErr = 0;
        int maxErr = 0;
        int heightSamples = 0;

        for (int rz = 0; rz < 64; rz += 4) {
            for (int rx = 0; rx < 64; rx += 4) {
                int wx = ox + rx * blockStep;
                int wz = oz + rz * blockStep;
                int base = (rz * 64 + rx) * intsPerCol;
                int rc = snap[base];
                int gpuTop = -1;
                int gpuBiomeId = 0;
                for (int r = 0; r < rc; r++) {
                    int w0 = snap[base + 1 + r * 2];
                    int w1 = snap[base + 2 + r * 2];
                    int top = (w0 >>> 12) & 0xFFF;
                    int blkId = w1 & 0xFFFF;
                    gpuBiomeId = (w1 >>> 16) & 0xFFFF;
                    if (!blockPalette.get(blkId).isAir() && top - 1 > gpuTop) {
                        gpuTop = top - 1;
                    }
                }
                int cpuTop = cpuGen.getFirstOccupiedHeight(
                        wx, wz, net.minecraft.world.level.levelgen.Heightmap.Types.WORLD_SURFACE_WG, heightAcc, randomState);
                if (cpuTop < 0) cpuTop = -1;

                var cpuB = cpuBiomes.getNoiseBiome(QuartPos.fromBlock(wx), 15, QuartPos.fromBlock(wz));
                var gpuB = biomePalette.get(gpuBiomeId);
                samples++;
                boolean gpuSolid = gpuTop >= 0;
                boolean cpuSolid = cpuTop >= 0;
                if (gpuSolid == cpuSolid) solidAgree++;
                if (gpuB.equals(cpuB)) biomeAgree++;
                if (gpuSolid && cpuSolid) {
                    int err = Math.abs(gpuTop - cpuTop);
                    totalAbsErr += err;
                    maxErr = Math.max(maxErr, err);
                    heightSamples++;
                }
            }
        }
        double solidPct = 100.0 * solidAgree / samples;
        double biomePct = 100.0 * biomeAgree / samples;
        double meanErr = heightSamples > 0 ? (double) totalAbsErr / heightSamples : 0.0;
        System.out.printf(Locale.ROOT,
                "[%s] End CPU-vs-GPU (step=%d): solidAgree=%d/%d (%.1f%%), biomeAgree=%d/%d (%.1f%%), meanErr=%.2f, maxErr=%d (n=%d)%n",
                label, blockStep, solidAgree, samples, solidPct,
                biomeAgree, samples, biomePct,
                meanErr, maxErr, heightSamples);

        assertEquals(samples, biomeAgree, label + ": End biome mismatch against vanilla TheEndBiomeSource");
        assertTrue(solidPct >= 97.5, label + ": End solid/void agreement too low: " + solidPct + "%");
        assertTrue(meanErr <= 1.2, label + ": End mean height error too high: " + meanErr);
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

        WorldShaderAssembler.CompiledDimensionShader compiled = WorldShaderAssembler.assemble(
                settings, randomState, biomeSource, true, false, cfg);
        ByteBuffer spirv = GlslToSpirvCompiler.compileComputeShader(compiled.glslSource(), "bench_overworld.comp");

        try (VulkanComputePipeline pipeline = new VulkanComputePipeline(
                vulkan, spirv,
                compiled.noiseTable().buildPermTableArray(),
                compiled.biomes().rTreeBufferData(),
                compiled.materials().clayBandBlockIds(),
                compiled.structureAtlasData(),
                compiled.maxStructurePieceInts(),
                DhParallelismConfig.COMPUTE_SLOTS, 64, 16, compiled.maxRunsPerColumn(), compiled.paramsBufferInts()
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
        writeParams(params, null, compiled, ox, oz, step, width, tilesPerRow, tileCount);
    }

    private void writeParams(
            IntBuffer params,
            IntBuffer pieces,
            WorldShaderAssembler.CompiledDimensionShader compiled,
            int ox, int oz, int step, int width, int tilesPerRow, int tileCount
    ) {
        int octCount = Math.max(1, compiled.noiseTable().getOctaveCount());
        params.put(0, width);
        params.put(1, tileCount);
        params.put(2, octCount);
        params.put(3, 0);

        int[] oxArr = new int[tileCount];
        int[] ozArr = new int[tileCount];
        int[] stepArr = new int[tileCount];
        for (int t = 0; t < tileCount; t++) {
            int tx = t % tilesPerRow;
            int tz = t / tilesPerRow;
            oxArr[t] = ox + tx * width * step;
            ozArr[t] = oz + tz * width * step;
            stepArr[t] = step;
        }
        int[] tileMetaW = new int[tileCount];
        if (compiled.landmarks() != null && pieces != null) {
            compiled.landmarks().writeBatchPieces(
                    pieces, oxArr, ozArr, stepArr, width, tileCount,
                    com.dhparallelism.compiler.LandmarkStructureCompiler.MASK_ALL, tileMetaW);
        }
        for (int t = 0; t < tileCount; t++) {
            int metaBase = 4 + t * 4;
            params.put(metaBase, oxArr[t]);
            params.put(metaBase + 1, ozArr[t]);
            params.put(metaBase + 2, step);
            params.put(metaBase + 3, tileMetaW[t]);
            int phaseOffset = WorldShaderAssembler.PARAMS_HEADER_INTS + t * octCount * 4;
            compiled.noiseTable().writeOctavePhases(params, phaseOffset, oxArr[t], ozArr[t]);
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
                (p, pieces) -> writeParams(p, pieces, compiled, originX, originZ, step, width, 1, 1),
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
                    compiled.structureAtlasData(),
                    compiled.maxStructurePieceInts(),
                    4, 64, 1, compiled.maxRunsPerColumn(), compiled.paramsBufferInts()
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
                        compiled.structureAtlasData(),
                        compiled.maxStructurePieceInts(),
                        4, 64, 1, compiled.maxRunsPerColumn(), compiled.paramsBufferInts()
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

        // 3. Vanilla client-side worldgen builder for Overworld, Nether, End + client-synced heightmap/biome contract
        var owWorldgen = SeedVerifier.buildVanillaWorldgen(Level.OVERWORLD, TEST_SEED).orElseThrow();
        assertTrue(SeedVerifier.buildVanillaWorldgen(Level.NETHER, TEST_SEED).isPresent());
        assertTrue(SeedVerifier.buildVanillaWorldgen(Level.END, TEST_SEED).isPresent());
        assertTrue(net.minecraft.world.level.levelgen.Heightmap.Types.MOTION_BLOCKING_NO_LEAVES.sendToClient(),
                "SeedVerifier must use a client-synced heightmap");
        assertFalse(net.minecraft.world.level.levelgen.Heightmap.Types.OCEAN_FLOOR.sendToClient(),
                "OCEAN_FLOOR is not sent to multiplayer clients and must not be relied on");

        // Verify ChunkAccess.getBiome(wx, wy, wz) takes BLOCK coordinates matching NoiseBiomeResolver(qx, qy, qz)
        var verifierResolver = owWorldgen.biomeSource().createUncachedResolver(owWorldgen.randomState());
        var biomeReg = new net.minecraft.core.MappedRegistry<>(Registries.BIOME, com.mojang.serialization.Lifecycle.stable());
        lookup.lookupOrThrow(Registries.BIOME).listElements().forEach(h ->
                net.minecraft.core.Registry.register(biomeReg, h.key(), h.value()));
        biomeReg.freeze();
        var containerFactory = net.minecraft.world.level.chunk.PalettedContainerFactory.create(biomeReg);
        var sampleChunk = new net.minecraft.world.level.chunk.ProtoChunk(
                new net.minecraft.world.level.ChunkPos(7, -11),
                net.minecraft.world.level.chunk.UpgradeData.EMPTY,
                new net.minecraft.world.level.LevelHeightAccessor() {
                    @Override public int getHeight() { return 384; }
                    @Override public int getMinY() { return -64; }
                },
                containerFactory,
                null
        );
        sampleChunk.fillBiomes((bx, by, bz) -> biomeReg.getOrThrow(
                verifierResolver.getNoiseBiome(
                        QuartPos.fromBlock(bx), QuartPos.fromBlock(by), QuartPos.fromBlock(bz)
                ).unwrapKey().orElseThrow()));
        sampleChunk.setPersistedStatus(net.minecraft.world.level.chunk.status.ChunkStatus.FULL);
        for (int wy : new int[]{-40, 32, 72, 128}) {
            for (int l : new int[]{6, 10}) {
                int wx = (7 << 4) + l;
                int wz = (-11 << 4) + l;
                var actualKey = sampleChunk.getBiome(wx, wy, wz).unwrapKey().orElseThrow().identifier();
                var expectedKey = verifierResolver.getNoiseBiome(
                        QuartPos.fromBlock(wx), QuartPos.fromBlock(wy), QuartPos.fromBlock(wz)
                ).unwrapKey().orElseThrow().identifier();
                assertEquals(expectedKey, actualKey,
                        "ChunkAccess.getBiome(wx, wy, wz) must match NoiseBiomeResolver(qx, qy, qz) at (" + wx + "," + wy + "," + wz + ")");
            }
        }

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

        // 5. Throttle presets & detail-0 radius defaults
        DhParallelismConfig cfg = new DhParallelismConfig();
        assertEquals(16, cfg.lazyDetail0RadiusChunks);
        assertEquals("BALANCED", cfg.gpuThrottleMode);
        assertTrue(cfg.isGpuThrottled());
        cfg.gpuThrottleMode = "UNLIMITED";
        assertFalse(cfg.isGpuThrottled());
        cfg.gpuThrottleMode = "SMOOTH";
        assertEquals(30, cfg.getThrottleDutyCyclePercent());
        assertEquals(4, cfg.getThrottleMaxBatchTiles());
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
                compiled.structureAtlasData(),
                compiled.maxStructurePieceInts(),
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
    void testConfigHudDefaultAndMigration() {
        DhParallelismConfig fresh = new DhParallelismConfig();
        assertTrue(fresh.showProgressHud, "Fresh config must default showProgressHud to true");
        assertTrue(fresh.enableSurfaceFoliage, "Fresh config must default enableSurfaceFoliage to true");

        DhParallelismConfig v6 = new DhParallelismConfig();
        v6.configVersion = 6;
        v6.showProgressHud = false;
        v6.enableSurfaceFoliage = false;
        assertTrue(v6.migrate());
        v6.clamp();
        assertEquals(DhParallelismConfig.CURRENT_CONFIG_VERSION, v6.configVersion);
        assertTrue(v6.showProgressHud);
        assertTrue(v6.enableSurfaceFoliage);
    }

    @Test
    void testEndCitiesOnGpuExactVoxelsAndMips() {
        var noiseSettingsLookup = lookup.lookupOrThrow(Registries.NOISE_SETTINGS);
        var noiseLookup = lookup.lookupOrThrow(Registries.NOISE);
        var biomeLookup = lookup.lookupOrThrow(Registries.BIOME);

        NoiseGeneratorSettings settings = noiseSettingsLookup.getOrThrow(NoiseGeneratorSettings.END).value();
        RandomState randomState = RandomState.createForTesting(noiseLookup, TEST_SEED, settings);
        BiomeSource biomeSource = TheEndBiomeSource.create(biomeLookup);

        WorldShaderAssembler.CompiledDimensionShader compiled = WorldShaderAssembler.assemble(
                settings, randomState, biomeSource, false, false,
                1, DhParallelismConfig.MAX_RUNS_PER_COLUMN, WorldShaderAssembler.MAX_BATCH_TILES,
                true, true, true, true, true, true, true, true, null, null, true, true);
        var endCities = compiled.endCities();
        assertNotNull(endCities, "End Cities must compile for The End");
        assertEquals(256, compiled.height(), "End LOD shader height must be 256 so tall End Cities & Ships never clip");
        assertTrue(compiled.maxRunsPerColumn() >= 48, "End LOD shader must bump maxRunsPerColumn for hollow multi-story cities");

        // Find a real End City that includes BOTH a floating End Ship (templateId == 19) AND tall towers above Y=128
        List<EndCityStructureCompiler.PlacedPiece> shipCity = null;
        EndCityStructureCompiler.PlacedPiece shipPiece = null;
        int maxCityY = 0;
        for (int rz = 2; rz <= 20; rz++) {
            for (int rx = 2; rx <= 20; rx++) {
                List<EndCityStructureCompiler.PlacedPiece> pieces = endCities.getCityForRegion(rx, rz);
                EndCityStructureCompiler.PlacedPiece candidateShip = null;
                int cityTop = 0;
                for (var p : pieces) {
                    cityTop = Math.max(cityTop, p.boundingBox().maxY());
                    if (p.templateId() == 19) {
                        candidateShip = p;
                    }
                }
                if (candidateShip != null && (shipCity == null || cityTop > maxCityY)) {
                    shipCity = pieces;
                    shipPiece = candidateShip;
                    maxCityY = cityTop;
                    if (maxCityY >= 135) {
                        break;
                    }
                }
            }
            if (maxCityY >= 135) {
                break;
            }
        }
        assertNotNull(shipCity, "Should find a real vanilla End City with an End Ship for TEST_SEED");
        assertNotNull(shipPiece, "City must contain a floating End Ship piece");
        System.out.printf(Locale.ROOT,
                "Found End City with %d pieces (maxY=%d); root=%s, ship=%s (bbox=%s)%n",
                shipCity.size(), maxCityY, shipCity.get(0).origin(), shipPiece.origin(), shipPiece.boundingBox());

        ByteBuffer spirv = GlslToSpirvCompiler.compileComputeShader(compiled.glslSource(), "test_end_cities.comp");
        try (VulkanComputePipeline pipeline = new VulkanComputePipeline(
                vulkan, spirv,
                compiled.noiseTable().buildPermTableArray(),
                compiled.biomes().rTreeBufferData(),
                compiled.materials().clayBandBlockIds(),
                endCities.atlasData(),
                endCities.maxDispatchPieceInts(),
                1, 64, 1, compiled.maxRunsPerColumn(), compiled.paramsBufferInts()
        )) {
            int intsPerCol = pipeline.getIntsPerColumn();
            List<BlockState> blockPalette = compiled.materials().blockPalette();

            // 1. Detail 0 exact voxel-for-voxel verification over BOTH the main tower AND the floating End Ship!
            net.minecraft.core.BlockPos[] targets = {
                    shipCity.get(0).origin(),
                    new net.minecraft.core.BlockPos(
                            (shipPiece.boundingBox().minX() + shipPiece.boundingBox().maxX()) / 2,
                            shipPiece.origin().getY(),
                            (shipPiece.boundingBox().minZ() + shipPiece.boundingBox().maxZ()) / 2
                    )
            };
            String[] labels = {"end_city_tower_d0", "end_city_ship_d0"};

            long totalPurpur = 0;
            long totalEndRods = 0;
            long totalObsidian = 0;
            long totalAbove128 = 0;
            long exactCheckedVoxels = 0;
            long exactMatchedVoxels = 0;

            for (int ti = 0; ti < targets.length; ti++) {
                int ox = targets[ti].getX() - 32;
                int oz = targets[ti].getZ() - 32;

                // Validate strict DH RLE invariants first
                verifyDimensionOutput(labels[ti], pipeline, compiled, randomState, settings, ox, oz, 1, 64, false);

                // Read GPU output and verify every End City voxel directly against vanilla StructureTemplate placement!
                int[] snap = new int[64 * 64 * intsPerCol];
                pipeline.dispatchAndRead(
                        64, 1,
                        (p, piecesBuf) -> writeParams(p, piecesBuf, compiled, ox, oz, 1, 64, 1, 1),
                        out -> out.get(0, snap, 0, snap.length)
                );

                // Build expected End City sparse block grid directly from StructureTemplate + StructureTemplate.transform
                Map<Long, BlockState> expectedCityBlocks = new HashMap<>();
                for (var piece : shipCity) {
                    var bb = piece.boundingBox();
                    if (bb.maxX() < ox || bb.minX() >= ox + 64 || bb.maxZ() < oz || bb.minZ() >= oz + 64) {
                        continue;
                    }
                    var tpl = endCities.getTemplate(piece.templateId());
                    java.lang.reflect.Field f = net.minecraft.world.level.levelgen.structure.templatesystem.StructureTemplate.class.getDeclaredField("palettes");
                    f.setAccessible(true);
                    @SuppressWarnings("unchecked")
                    var palettes = (List<net.minecraft.world.level.levelgen.structure.templatesystem.StructureTemplate.Palette>) f.get(tpl);
                    for (var info : palettes.get(0).blocks()) {
                        BlockState st = info.state();
                        if (st.is(Blocks.STRUCTURE_BLOCK)) continue;
                        if (st.isAir() && !piece.overwrite()) continue;
                        var worldPos = piece.origin().offset(
                                net.minecraft.world.level.levelgen.structure.templatesystem.StructureTemplate.transform(
                                        info.pos(), net.minecraft.world.level.block.Mirror.NONE, piece.rotation(), net.minecraft.core.BlockPos.ZERO));
                        int wx = worldPos.getX();
                        int wy = worldPos.getY();
                        int wz = worldPos.getZ();
                        if (wx < ox || wx >= ox + 64 || wz < oz || wz >= oz + 64 || wy < 0 || wy >= 256) continue;
                        long key = (((long) (wx - ox)) << 16) | (((long) (wz - oz)) << 8) | (wy & 0xFFL);
                        expectedCityBlocks.put(key, st.isAir() ? Blocks.AIR.defaultBlockState() : st.getBlock().defaultBlockState());
                    }
                }

                // Unpack GPU columns and compare every expected End City voxel + verify END_ROD lighting!
                for (int relZ = 0; relZ < 64; relZ++) {
                    for (int relX = 0; relX < 64; relX++) {
                        int base = (relZ * 64 + relX) * intsPerCol;
                        int runCount = snap[base];
                        BlockState[] colBlocks = new BlockState[256];
                        int[] colBlkLight = new int[256];
                        for (int r = 0; r < runCount; r++) {
                            int w0 = snap[base + 1 + r * 2];
                            int w1 = snap[base + 2 + r * 2];
                            int bot = w0 & 0xFFF;
                            int top = (w0 >>> 12) & 0xFFF;
                            int blkL = (w0 >>> 28) & 0xF;
                            int blkId = w1 & 0xFFFF;
                            BlockState bs = blockPalette.get(blkId);
                            for (int y = bot; y < top && y < 256; y++) {
                                colBlocks[y] = bs;
                                colBlkLight[y] = blkL;
                                if (bs.is(Blocks.PURPUR_BLOCK) || bs.is(Blocks.PURPUR_PILLAR) || bs.is(Blocks.PURPUR_STAIRS)) {
                                    totalPurpur++;
                                } else if (bs.is(Blocks.END_ROD)) {
                                    totalEndRods++;
                                    assertEquals(14, blkL, "END_ROD must emit block light 14 on GPU");
                                } else if (bs.is(Blocks.OBSIDIAN)) {
                                    totalObsidian++;
                                }
                                if (y >= 128 && !bs.isAir()) {
                                    totalAbove128++;
                                }
                            }
                        }
                        for (int y = 0; y < 256; y++) {
                            long key = (((long) relX) << 16) | (((long) relZ) << 8) | (y & 0xFFL);
                            BlockState exp = expectedCityBlocks.get(key);
                            if (exp != null) {
                                exactCheckedVoxels++;
                                if (colBlocks[y] != null && colBlocks[y].is(exp.getBlock())) {
                                    exactMatchedVoxels++;
                                } else {
                                    System.out.printf(Locale.ROOT,
                                            "  Voxel diff at (%d,%d,%d): expected=%s, actual=%s%n",
                                            ox + relX, y, oz + relZ, exp, colBlocks[y]);
                                }
                            }
                        }
                    }
                }
            }

            double matchPct = 100.0 * exactMatchedVoxels / Math.max(1L, exactCheckedVoxels);
            System.out.printf(Locale.ROOT,
                    "End City GPU Detail-0 voxel parity: %d/%d (%.3f%%), purpur=%d, end_rods=%d, obsidian=%d, aboveY128=%d%n",
                    exactMatchedVoxels, exactCheckedVoxels, matchPct, totalPurpur, totalEndRods, totalObsidian, totalAbove128);
            assertTrue(exactCheckedVoxels > 5000, "Must test thousands of End City + Ship voxels");
            assertEquals(exactCheckedVoxels, exactMatchedVoxels,
                    "Detail-0 GPU End City + End Ship voxels must match vanilla StructureTemplate 100.00% block-for-block!");
            assertTrue(totalPurpur > 500, "Must emit Purpur blocks in End City");
            assertTrue(totalEndRods > 5, "Must emit End Rods with light 14 in End City");
            assertTrue(totalObsidian > 10, "Must emit End Ship obsidian hull blocks");
            if (maxCityY >= 128) {
                assertTrue(totalAbove128 > 0, "Tall End City / Ship blocks above Y=128 must NOT be clipped!");
            }

            // 2. Coarse LOD mipmap verification (Detail 1=2x2, Detail 2=4x4, Detail 4=16x16)
            for (int step : new int[]{2, 4, 16}) {
                int ox = shipCity.get(0).origin().getX() - 32 * step;
                int oz = shipCity.get(0).origin().getZ() - 32 * step;
                verifyDimensionOutput("end_city_step" + step, pipeline, compiled, randomState, settings, ox, oz, step, 64, false);
                int[] snap = new int[64 * 64 * intsPerCol];
                pipeline.dispatchAndRead(
                        64, 1,
                        (p, piecesBuf) -> writeParams(p, piecesBuf, compiled, ox, oz, step, 64, 1, 1),
                        out -> out.get(0, snap, 0, snap.length)
                );
                int cityCols = 0;
                for (int i = 0; i < 64 * 64; i++) {
                    int base = i * intsPerCol;
                    int rc = snap[base];
                    for (int r = 0; r < rc; r++) {
                        BlockState bs = blockPalette.get(snap[base + 2 + r * 2] & 0xFFFF);
                        if (bs.is(Blocks.PURPUR_BLOCK) || bs.is(Blocks.PURPUR_PILLAR) || bs.is(Blocks.END_STONE_BRICKS)) {
                            cityCols++;
                            break;
                        }
                    }
                }
                System.out.printf(Locale.ROOT, "End City coarse LOD step=%d: %d city columns visible%n", step, cityCols);
                assertTrue(cityCols >= 4, "End City mipmap must remain clearly visible at coarse blockStep=" + step);
            }
        } catch (ReflectiveOperationException e) {
            fail(e);
        } finally {
            MemoryUtil.memFree(spirv);
        }
    }

    @Test
    void testChorusFruitOnGpuBitExactParity() {
        var noiseSettingsLookup = lookup.lookupOrThrow(Registries.NOISE_SETTINGS);
        var noiseLookup = lookup.lookupOrThrow(Registries.NOISE);
        var biomeLookup = lookup.lookupOrThrow(Registries.BIOME);

        NoiseGeneratorSettings settings = noiseSettingsLookup.getOrThrow(NoiseGeneratorSettings.END).value();
        RandomState randomState = RandomState.createForTesting(noiseLookup, TEST_SEED, settings);
        BiomeSource biomeSource = TheEndBiomeSource.create(biomeLookup);

        WorldShaderAssembler.CompiledDimensionShader compiled = WorldShaderAssembler.assemble(
                settings, randomState, biomeSource, false, false,
                1, DhParallelismConfig.MAX_RUNS_PER_COLUMN, WorldShaderAssembler.MAX_BATCH_TILES,
                true, true, true, true, true, true, true, true, null, null, true, true);
        var det = compiled.materials().deterministicFeatures();
        assertTrue(det.hasChorus(), "End shader must compile deterministic ChorusPlantFeature");
        var chorusSpec = det.chorus().get(0);

        // Find an END_HIGHLANDS chunk (well outside main island) with a solid island
        NoiseBiomeResolver endResolver = biomeSource.createUncachedResolver(randomState);
        int targetChunkX = Integer.MIN_VALUE;
        int targetChunkZ = Integer.MIN_VALUE;
        outer:
        for (int cz = 70; cz < 110; cz++) {
            for (int cx = 70; cx < 110; cx++) {
                var b = endResolver.getNoiseBiome(QuartPos.fromBlock(cx * 16 + 8), 15, QuartPos.fromBlock(cz * 16 + 8));
                if (b.is(Biomes.END_HIGHLANDS)) {
                    // Check this chunk has >= 2 chorus rolls
                    WorldgenRandom wgr = new WorldgenRandom(new XoroshiroRandomSource(TEST_SEED));
                    long decSeed = wgr.setDecorationSeed(TEST_SEED, cx * 16, cz * 16);
                    wgr.setFeatureSeed(decSeed, chorusSpec.featureIdx(), chorusSpec.stepIdx());
                    int cnt = wgr.nextInt(chorusSpec.countMax() - chorusSpec.countMin() + 1) + chorusSpec.countMin();
                    if (cnt >= 2) {
                        targetChunkX = cx;
                        targetChunkZ = cz;
                        break outer;
                    }
                }
            }
        }
        assertNotEquals(Integer.MIN_VALUE, targetChunkX, "Must find an END_HIGHLANDS chunk with chorus plants");

        int ox = targetChunkX * 16 - 16;
        int oz = targetChunkZ * 16 - 16;

        ByteBuffer spirv = GlslToSpirvCompiler.compileComputeShader(compiled.glslSource(), "test_end_chorus.comp");
        var endCities = compiled.endCities();
        try (VulkanComputePipeline pipeline = new VulkanComputePipeline(
                vulkan, spirv,
                compiled.noiseTable().buildPermTableArray(),
                compiled.biomes().rTreeBufferData(),
                compiled.materials().clayBandBlockIds(),
                endCities.atlasData(),
                endCities.maxDispatchPieceInts(),
                1, 64, 1, compiled.maxRunsPerColumn(), compiled.paramsBufferInts()
        )) {
            verifyDimensionOutput("end_chorus_d0", pipeline, compiled, randomState, settings, ox, oz, 1, 64, false);
            verifyDimensionOutput("end_chorus_d1", pipeline, compiled, randomState, settings, ox, oz, 2, 64, false);
            verifyDimensionOutput("end_chorus_d2", pipeline, compiled, randomState, settings, ox, oz, 4, 64, false);

            int intsPerCol = pipeline.getIntsPerColumn();
            List<BlockState> blockPalette = compiled.materials().blockPalette();
            int[] snap = new int[64 * 64 * intsPerCol];
            pipeline.dispatchAndRead(
                    64, 1,
                    (p, piecesBuf) -> writeParams(p, piecesBuf, compiled, ox, oz, 1, 64, 1, 1),
                    out -> out.get(0, snap, 0, snap.length)
            );

            int chorusPlantBlocks = 0;
            int chorusFlowerBlocks = 0;
            int[][] surfaceY = new int[64][64];
            BlockState[][][] gpuGrid = new BlockState[64][256][64];

            for (int relZ = 0; relZ < 64; relZ++) {
                for (int relX = 0; relX < 64; relX++) {
                    int base = (relZ * 64 + relX) * intsPerCol;
                    int rc = snap[base];
                    int topEndStone = 0;
                    for (int r = 0; r < rc; r++) {
                        int w0 = snap[base + 1 + r * 2];
                        int w1 = snap[base + 2 + r * 2];
                        int bot = w0 & 0xFFF;
                        int top = (w0 >>> 12) & 0xFFF;
                        BlockState bs = blockPalette.get(w1 & 0xFFFF);
                        for (int y = bot; y < top && y < 256; y++) {
                            gpuGrid[relX][y][relZ] = bs;
                            if (bs.is(Blocks.END_STONE) && y + 1 > topEndStone) {
                                topEndStone = y + 1;
                            } else if (bs.is(Blocks.CHORUS_PLANT)) {
                                chorusPlantBlocks++;
                            } else if (bs.is(Blocks.CHORUS_FLOWER)) {
                                chorusFlowerBlocks++;
                            }
                        }
                    }
                    surfaceY[relX][relZ] = topEndStone;
                }
            }

            // Simulate exact vanilla ChorusFlowerBlock.generatePlant in Java for the center chunk (targetChunkX, targetChunkZ)
            // and verify GPU placed the EXACT same stems, branches, and flowers!
            WorldgenRandom wgr = new WorldgenRandom(new XoroshiroRandomSource(TEST_SEED));
            long decSeed = wgr.setDecorationSeed(TEST_SEED, targetChunkX * 16, targetChunkZ * 16);
            wgr.setFeatureSeed(decSeed, chorusSpec.featureIdx(), chorusSpec.stepIdx());
            int cnt = wgr.nextInt(chorusSpec.countMax() - chorusSpec.countMin() + 1) + chorusSpec.countMin();
            int rootsVerified = 0;
            int expectedVoxels = 0;
            int matchedVoxels = 0;

            for (int k = 0; k < cnt; k++) {
                int rx = targetChunkX * 16 + wgr.nextInt(16);
                int rz = targetChunkZ * 16 + wgr.nextInt(16);
                int lx = rx - ox;
                int lz = rz - oz;
                var b = endResolver.getNoiseBiome(QuartPos.fromBlock(rx), 15, QuartPos.fromBlock(rz));
                int ry = surfaceY[lx][lz];
                if (ry <= 0 || !b.is(Biomes.END_HIGHLANDS)) {
                    continue;
                }
                rootsVerified++;
                // Run exact vanilla ChorusFlowerBlock.generatePlant on a tiny local map
                Map<net.minecraft.core.BlockPos, BlockState> expected = new HashMap<>();
                simulateVanillaChorusPlant(expected, new net.minecraft.core.BlockPos(rx, ry, rz), wgr);
                for (var entry : expected.entrySet()) {
                    var pos = entry.getKey();
                    int gx = pos.getX() - ox;
                    int gy = pos.getY();
                    int gz = pos.getZ() - oz;
                    if (gx >= 0 && gx < 64 && gz >= 0 && gz < 64 && gy >= 0 && gy < 256) {
                        expectedVoxels++;
                        BlockState actual = gpuGrid[gx][gy][gz];
                        if (actual != null && actual.is(entry.getValue().getBlock())) {
                            matchedVoxels++;
                        }
                    }
                }
            }

            System.out.printf(Locale.ROOT,
                    "Chorus Fruit GPU Detail-0 parity: roots=%d, exact voxels=%d/%d (%.2f%%), total tile plant=%d, flower=%d%n",
                    rootsVerified, matchedVoxels, expectedVoxels,
                    100.0 * matchedVoxels / Math.max(1, expectedVoxels),
                    chorusPlantBlocks, chorusFlowerBlocks);
            assertTrue(chorusPlantBlocks > 15, "Must emit CHORUS_PLANT stems/branches on END_HIGHLANDS");
            assertTrue(chorusFlowerBlocks >= 2, "Must emit CHORUS_FLOWER tips on END_HIGHLANDS");
            assertTrue(rootsVerified >= 1, "At least one chorus root must spawn on solid END_HIGHLANDS");
            assertEquals(expectedVoxels, matchedVoxels,
                    "GPU Chorus Fruit plants (stems, branches & flowers) must match vanilla ChorusFlowerBlock.generatePlant bit-for-bit!");

            // Verify every interior CHORUS_PLANT voxel has exact 6-way PipeBlock connectivity
            // (so DH 3.5.0 Detail-0 block models connect cleanly instead of rendering floating nubs!)
            int connChecked = 0;
            int connMismatches = 0;
            int disconnectedNubs = 0;
            for (int gx = 1; gx < 63; gx++) {
                for (int gz = 1; gz < 63; gz++) {
                    for (int gy = 1; gy < 255; gy++) {
                        BlockState bs = gpuGrid[gx][gy][gz];
                        if (bs == null || !bs.is(Blocks.CHORUS_PLANT)) {
                            continue;
                        }
                        connChecked++;
                        boolean expN = isChorusBlock(gpuGrid[gx][gy][gz - 1]);
                        boolean expE = isChorusBlock(gpuGrid[gx + 1][gy][gz]);
                        boolean expS = isChorusBlock(gpuGrid[gx][gy][gz + 1]);
                        boolean expW = isChorusBlock(gpuGrid[gx - 1][gy][gz]);
                        boolean expU = isChorusBlock(gpuGrid[gx][gy + 1][gz]);
                        BlockState below = gpuGrid[gx][gy - 1][gz];
                        boolean expD = isChorusBlock(below) || (below != null && below.is(Blocks.END_STONE));
                        boolean actN = bs.getValue(PipeBlock.NORTH);
                        boolean actE = bs.getValue(PipeBlock.EAST);
                        boolean actS = bs.getValue(PipeBlock.SOUTH);
                        boolean actW = bs.getValue(PipeBlock.WEST);
                        boolean actU = bs.getValue(PipeBlock.UP);
                        boolean actD = bs.getValue(PipeBlock.DOWN);
                        if (!actN && !actE && !actS && !actW && !actU && !actD) {
                            disconnectedNubs++;
                        }
                        if (actN != expN || actE != expE || actS != expS || actW != expW || actU != expU || actD != expD) {
                            if (connMismatches < 10) {
                                System.out.printf(Locale.ROOT,
                                        "  CHORUS MISMATCH at (%d,%d,%d) below=%s exp=(N=%b,E=%b,S=%b,W=%b,U=%b,D=%b) act=(N=%b,E=%b,S=%b,W=%b,U=%b,D=%b)%n",
                                        gx, gy, gz, below, expN, expE, expS, expW, expU, expD, actN, actE, actS, actW, actU, actD);
                            }
                            connMismatches++;
                        }
                    }
                }
            }
            assertTrue(connChecked > 10, "Must check CHORUS_PLANT connectivity across interior voxels");
            assertEquals(0, disconnectedNubs, "Zero CHORUS_PLANT voxels should be disconnected default-state nubs");
            assertEquals(0, connMismatches, "Every CHORUS_PLANT voxel must match exact 6-way vanilla connectivity");

            // Verify Detail 1 (blockStep=2) and Detail 2 (blockStep=4) emit slim, visible chorus stalks & flowers
            // at exact root positions (so End Highlands chorus forests are visible without zooming in, while
            // staying slender rather than filling the island with solid blocks), and Detail 3+ emits zero.
            for (int step : new int[]{2, 4}) {
                int[] coarseSnap = new int[64 * 64 * intsPerCol];
                pipeline.dispatchAndRead(
                        64, 1,
                        (p, piecesBuf) -> writeParams(p, piecesBuf, compiled, ox, oz, step, 64, 1, 1),
                        out -> out.get(0, coarseSnap, 0, coarseSnap.length)
                );
                int coarsePlantCols = 0;
                int coarseFlowerCols = 0;
                int solidCols = 0;
                for (int i = 0; i < 64 * 64; i++) {
                    int base = i * intsPerCol;
                    int rc = coarseSnap[base];
                    boolean hasPlant = false;
                    boolean hasFlower = false;
                    boolean hasEndStone = false;
                    for (int r = 0; r < rc; r++) {
                        BlockState bs = blockPalette.get(coarseSnap[base + 2 + r * 2] & 0xFFFF);
                        if (bs.is(Blocks.CHORUS_PLANT)) {
                            hasPlant = true;
                        } else if (bs.is(Blocks.CHORUS_FLOWER)) {
                            hasFlower = true;
                        } else if (bs.is(Blocks.END_STONE)) {
                            hasEndStone = true;
                        }
                    }
                    if (hasEndStone) solidCols++;
                    if (hasPlant) coarsePlantCols++;
                    if (hasFlower) coarseFlowerCols++;
                }
                System.out.printf(Locale.ROOT,
                        "Chorus Fruit GPU Detail step=%d: plantCols=%d, flowerCols=%d, endStoneCols=%d%n",
                        step, coarsePlantCols, coarseFlowerCols, solidCols);
                assertTrue(coarsePlantCols > 0, "Detail step=" + step + " should emit visible chorus stalks on END_HIGHLANDS");
                assertTrue(coarseFlowerCols > 0, "Detail step=" + step + " should emit visible chorus flower caps on END_HIGHLANDS");
                assertTrue(coarsePlantCols < Math.max(20, solidCols / 2),
                        "Detail step=" + step + " chorus stalks must stay slender/sparse, not blanket the island");
            }
            // Detail 3 (blockStep=8) must stay clean (zero chorus blocks)
            {
                int[] d3Snap = new int[64 * 64 * intsPerCol];
                pipeline.dispatchAndRead(
                        64, 1,
                        (p, piecesBuf) -> writeParams(p, piecesBuf, compiled, ox, oz, 8, 64, 1, 1),
                        out -> out.get(0, d3Snap, 0, d3Snap.length)
                );
                int d3Chorus = 0;
                for (int i = 0; i < 64 * 64; i++) {
                    int base = i * intsPerCol;
                    int rc = d3Snap[base];
                    for (int r = 0; r < rc; r++) {
                        BlockState bs = blockPalette.get(d3Snap[base + 2 + r * 2] & 0xFFFF);
                        if (bs.is(Blocks.CHORUS_PLANT) || bs.is(Blocks.CHORUS_FLOWER)) {
                            d3Chorus++;
                        }
                    }
                }
                assertEquals(0, d3Chorus, "Detail 3 (blockStep=8) should omit fine chorus plants");
            }
        } finally {
            MemoryUtil.memFree(spirv);
        }
    }

    private static boolean isChorusBlock(BlockState bs) {
        return bs != null && (bs.is(Blocks.CHORUS_PLANT) || bs.is(Blocks.CHORUS_FLOWER));
    }

    @Test
    void testBambooJungleDetail0LeafyAndDetail1Clean() {
        var noiseSettingsLookup = lookup.lookupOrThrow(Registries.NOISE_SETTINGS);
        var noiseLookup = lookup.lookupOrThrow(Registries.NOISE);
        var paramListLookup = lookup.lookupOrThrow(Registries.MULTI_NOISE_BIOME_SOURCE_PARAMETER_LIST);

        NoiseGeneratorSettings settings = noiseSettingsLookup.getOrThrow(NoiseGeneratorSettings.OVERWORLD).value();
        RandomState randomState = RandomState.createForTesting(noiseLookup, TEST_SEED, settings);
        BiomeSource biomeSource = MultiNoiseBiomeSource.createFromPreset(
                paramListLookup.getOrThrow(MultiNoiseBiomeSourceParameterLists.OVERWORLD));
        NoiseBiomeResolver resolver = biomeSource.createUncachedResolver(randomState);

        int targetX = Integer.MIN_VALUE;
        int targetZ = Integer.MIN_VALUE;
        outer:
        for (int gz = -6000; gz <= 6000; gz += 64) {
            for (int gx = -6000; gx <= 6000; gx += 64) {
                var b = resolver.getNoiseBiome(QuartPos.fromBlock(gx + 32), 20, QuartPos.fromBlock(gz + 32));
                if (b.is(Biomes.BAMBOO_JUNGLE)) {
                    targetX = gx;
                    targetZ = gz;
                    break outer;
                }
            }
        }
        assertNotEquals(Integer.MIN_VALUE, targetX, "Must locate a BAMBOO_JUNGLE region in Overworld");

        WorldShaderAssembler.CompiledDimensionShader compiled = WorldShaderAssembler.assemble(
                settings, randomState, biomeSource, true, false,
                4, DhParallelismConfig.MAX_RUNS_PER_COLUMN, WorldShaderAssembler.MAX_BATCH_TILES,
                true, true, true, true, true, true, true, false,
                null, null, true, true
        );
        ByteBuffer spirv = GlslToSpirvCompiler.compileComputeShader(compiled.glslSource(), "test_bamboo_jungle.comp");
        try (VulkanComputePipeline pipeline = new VulkanComputePipeline(
                vulkan, spirv,
                compiled.noiseTable().buildPermTableArray(),
                compiled.biomes().rTreeBufferData(),
                compiled.materials().clayBandBlockIds(),
                null, 0,
                1, 64, 1, compiled.maxRunsPerColumn(), compiled.paramsBufferInts()
        )) {
            int intsPerCol = pipeline.getIntsPerColumn();
            List<BlockState> blockPalette = compiled.materials().blockPalette();
            int ox = targetX;
            int oz = targetZ;

            // Detail 0: verify mature leafy bamboo stalks (AGE=1 + NONE/SMALL/LARGE leaves, zero bare AGE=0 shoots)
            int[] d0Snap = new int[64 * 64 * intsPerCol];
            pipeline.dispatchAndRead(
                    64, 1,
                    (p, piecesBuf) -> writeParams(p, piecesBuf, compiled, ox, oz, 1, 64, 1, 1),
                    out -> out.get(0, d0Snap, 0, d0Snap.length)
            );
            int bambooStem = 0;
            int bambooSmall = 0;
            int bambooLarge = 0;
            int thinBabyBamboo = 0;
            for (int i = 0; i < 64 * 64; i++) {
                int base = i * intsPerCol;
                int rc = d0Snap[base];
                for (int r = 0; r < rc; r++) {
                    int w0 = d0Snap[base + 1 + r * 2];
                    int w1 = d0Snap[base + 2 + r * 2];
                    int runH = ((w0 >>> 12) & 0xFFF) - (w0 & 0xFFF);
                    BlockState bs = blockPalette.get(w1 & 0xFFFF);
                    if (bs.is(Blocks.BAMBOO)) {
                        if (bs.getValue(BambooStalkBlock.AGE) == 0) {
                            thinBabyBamboo += runH;
                        }
                        BambooLeaves leaves = bs.getValue(BambooStalkBlock.LEAVES);
                        if (leaves == BambooLeaves.NONE) bambooStem += runH;
                        else if (leaves == BambooLeaves.SMALL) bambooSmall += runH;
                        else if (leaves == BambooLeaves.LARGE) bambooLarge += runH;
                    }
                }
            }
            System.out.printf(Locale.ROOT,
                    "Bamboo Jungle Detail-0: stem=%d, smallLeaves=%d, largeLeaves=%d, thinBaby=%d%n",
                    bambooStem, bambooSmall, bambooLarge, thinBabyBamboo);
            assertTrue(bambooStem > 20, "Detail 0 BAMBOO_JUNGLE must emit mature bamboo stems");
            assertTrue(bambooSmall > 5, "Detail 0 BAMBOO_JUNGLE must emit SMALL bamboo leaves");
            assertTrue(bambooLarge > 10, "Detail 0 BAMBOO_JUNGLE must emit LARGE bamboo leaves");
            assertEquals(0, thinBabyBamboo, "Detail 0 BAMBOO_JUNGLE must not emit leafless AGE=0 baby shoots");

            // Detail 1 (blockStep=2): verify zero bamboo blocks emitted (no giant 2x2 solid green pillars!)
            int[] d1Snap = new int[64 * 64 * intsPerCol];
            pipeline.dispatchAndRead(
                    64, 1,
                    (p, piecesBuf) -> writeParams(p, piecesBuf, compiled, ox, oz, 2, 64, 1, 1),
                    out -> out.get(0, d1Snap, 0, d1Snap.length)
            );
            int d1Bamboo = 0;
            for (int i = 0; i < 64 * 64; i++) {
                int base = i * intsPerCol;
                int rc = d1Snap[base];
                for (int r = 0; r < rc; r++) {
                    BlockState bs = blockPalette.get(d1Snap[base + 2 + r * 2] & 0xFFFF);
                    if (bs.is(Blocks.BAMBOO)) {
                        d1Bamboo++;
                    }
                }
            }
            assertEquals(0, d1Bamboo, "Detail 1 (blockStep=2) must not emit giant 2x2 solid bamboo pillars");
        } finally {
            MemoryUtil.memFree(spirv);
        }
    }

    @Test
    void testEndCityLayoutMatchesVanillaExact() throws Exception {
        // Construct a real vanilla StructureTemplateManager backed by a temp dir + VanillaPackResources
        // and verify EndCityStructureCompiler.generatePiecesThreadSafe matches Mojang's EndCityPieces.startHouseTower
        // 100% piece-for-piece, origin-for-origin, rotation-for-rotation, bbox-for-bbox across 32 seeds!
        var templates = EndCityStructureCompiler.loadTemplates(null);
        assertNotNull(templates, "All 20 vanilla End City templates must load from classpath");

        java.nio.file.Path tmpDir = java.nio.file.Files.createTempDirectory("dhp_endcity_test");
        try {
            var levelStorage = net.minecraft.world.level.storage.LevelStorageSource.createDefault(tmpDir);
            try (var access = levelStorage.createAccess("test")) {
                try (var resourceManager = new net.minecraft.server.packs.resources.MultiPackResourceManager(
                        net.minecraft.server.packs.PackType.SERVER_DATA,
                        List.of())) {
                    var templateManager = new net.minecraft.world.level.levelgen.structure.templatesystem.StructureTemplateManager(
                            resourceManager, access, net.minecraft.util.datafix.DataFixers.getDataFixer(),
                            net.minecraft.core.registries.BuiltInRegistries.BLOCK);
                    String[] names = {
                            "base_floor", "base_roof", "second_floor_1", "second_floor_2", "second_roof",
                            "third_floor_1", "third_floor_2", "third_roof", "tower_base", "tower_floor",
                            "tower_piece", "tower_top", "fat_tower_base", "fat_tower_middle", "fat_tower_top",
                            "bridge_end", "bridge_piece", "bridge_steep_stairs", "bridge_gentle_stairs", "ship"
                    };
                    for (int ti = 0; ti < names.length; ti++) {
                        templateManager.store(net.minecraft.resources.Identifier.withDefaultNamespace("end_city/" + names[ti]), templates[ti]);
                    }

                    int totalCities = 32;
                    int totalPiecesChecked = 0;
                    int citiesWithShips = 0;
                    for (int i = 0; i < totalCities; i++) {
                        long s = TEST_SEED + i * 7919L;
                        var startPos = new net.minecraft.core.BlockPos(1000 + i * 32, 62, -1000 - i * 32);
                        var rot = net.minecraft.world.level.block.Rotation.values()[i & 3];

                        var rngVanilla = new WorldgenRandom(new net.minecraft.world.level.levelgen.LegacyRandomSource(0L));
                        rngVanilla.setLargeFeatureSeed(s, 60 + i, -60 - i);
                        List<net.minecraft.world.level.levelgen.structure.StructurePiece> vanillaPieces = new java.util.ArrayList<>();
                        net.minecraft.world.level.levelgen.structure.structures.EndCityPieces.startHouseTower(
                                templateManager, startPos, rot, vanillaPieces, rngVanilla);

                        var rngOurs = new WorldgenRandom(new net.minecraft.world.level.levelgen.LegacyRandomSource(0L));
                        rngOurs.setLargeFeatureSeed(s, 60 + i, -60 - i);
                        var ourPieces = EndCityStructureCompiler.generatePiecesThreadSafe(templates, startPos, rot, rngOurs);

                        assertEquals(vanillaPieces.size(), ourPieces.size(),
                                "Piece count mismatch for city #" + i + " (seed=" + s + ")");
                        boolean hasShip = false;
                        for (int p = 0; p < vanillaPieces.size(); p++) {
                            var vp = (net.minecraft.world.level.levelgen.structure.structures.EndCityPieces.EndCityPiece) vanillaPieces.get(p);
                            var op = ourPieces.get(p);
                            assertEquals(vp.templatePosition(), op.origin(),
                                    "Piece #" + p + " origin mismatch in city #" + i);
                            assertEquals(vp.placeSettings().getRotation(), op.rotation(),
                                    "Piece #" + p + " rotation mismatch in city #" + i);
                            assertEquals(vp.getBoundingBox(), op.boundingBox(),
                                    "Piece #" + p + " boundingBox mismatch in city #" + i);
                            if (op.templateId() == 19) {
                                hasShip = true;
                            }
                            totalPiecesChecked++;
                        }
                        if (hasShip) citiesWithShips++;
                    }
                    System.out.printf(Locale.ROOT,
                            "End City layout parity: 100.00%% exact across %d cities (%d pieces, %d ships)%n",
                            totalCities, totalPiecesChecked, citiesWithShips);
                    assertTrue(totalPiecesChecked > 500, "Must verify hundreds of End City pieces");
                    assertTrue(citiesWithShips > 5, "Must verify multiple End Ships");
                }
            }
        } finally {
            try (var walk = java.nio.file.Files.walk(tmpDir)) {
                walk.sorted(java.util.Comparator.reverseOrder()).forEach(p -> {
                    try { java.nio.file.Files.deleteIfExists(p); } catch (Exception ignored) {}
                });
            }
        }
    }

    @Test
    void testUltraCoarseDetailLevelsUpTo20() throws Exception {
        assertEquals(20, DhParallelismConfig.MAX_SUPPORTED_DETAIL_LEVEL);

        var noiseSettingsLookup = lookup.lookupOrThrow(Registries.NOISE_SETTINGS);
        var noiseLookup = lookup.lookupOrThrow(Registries.NOISE);
        var biomePresetLookup = lookup.lookupOrThrow(Registries.MULTI_NOISE_BIOME_SOURCE_PARAMETER_LIST);

        NoiseGeneratorSettings settings = noiseSettingsLookup.getOrThrow(NoiseGeneratorSettings.OVERWORLD).value();
        RandomState randomState = RandomState.createForTesting(noiseLookup, TEST_SEED, settings);
        BiomeSource biomeSource = MultiNoiseBiomeSource.createFromPreset(
                biomePresetLookup.getOrThrow(MultiNoiseBiomeSourceParameterLists.OVERWORLD));

        DhParallelismConfig cfg = new DhParallelismConfig();
        WorldShaderAssembler.CompiledDimensionShader compiled = WorldShaderAssembler.assemble(
                settings, randomState, biomeSource, true, false, cfg);
        ByteBuffer spirv = GlslToSpirvCompiler.compileComputeShader(compiled.glslSource(), "overworld_ultra_coarse.comp");

        try (VulkanComputePipeline pipe = new VulkanComputePipeline(
                vulkan, spirv,
                compiled.noiseTable().buildPermTableArray(),
                compiled.biomes().rTreeBufferData(),
                compiled.materials().clayBandBlockIds(),
                compiled.structureAtlasData(),
                compiled.maxStructurePieceInts(),
                2, 64, 1, compiled.maxRunsPerColumn(), compiled.paramsBufferInts()
        )) {
            // Detail 16 (blockStep = 65,536 -> 4,194,304-block section) & Detail 20 (blockStep = 1,048,576 -> 67M-block section)
            int[] testDetails = {16, 20};
            com.dhparallelism.stats.GenerationMetrics metrics = new com.dhparallelism.stats.GenerationMetrics();
            for (int d : testDetails) {
                int step = 1 << d;
                int origin = -(32 * step); // center around world origin (0, 0)
                verifyDimensionOutput(
                        "Overworld-Detail" + d,
                        pipe, compiled, randomState, settings,
                        origin, origin, step, 64, false);
                metrics.recordSection(64, d, 5_000_000L, 1_000_000L);
            }
            assertTrue(metrics.getTotalChunksEquivalent() > 0L,
                    "Detail 16/20 metrics chunk counter must not overflow long");
            assertEquals(2L, metrics.getTotalSections());
        } finally {
            org.lwjgl.system.MemoryUtil.memFree(spirv);
        }
    }

    private static void simulateVanillaChorusPlant(
            Map<net.minecraft.core.BlockPos, BlockState> world,
            net.minecraft.core.BlockPos root,
            net.minecraft.util.RandomSource rand
    ) {
        world.put(root, Blocks.CHORUS_PLANT.defaultBlockState());
        simulateVanillaChorusRecursive(world, root, rand, root, 8, 0);
    }

    private static void simulateVanillaChorusRecursive(
            Map<net.minecraft.core.BlockPos, BlockState> world,
            net.minecraft.core.BlockPos cur,
            net.minecraft.util.RandomSource rand,
            net.minecraft.core.BlockPos root,
            int maxDist,
            int depth
    ) {
        int h = rand.nextInt(4) + 1;
        if (depth == 0) h++;
        for (int i = 0; i < h; i++) {
            var p = cur.above(i + 1);
            if (!allHorizEmpty(world, p, null)) return;
            world.put(p, Blocks.CHORUS_PLANT.defaultBlockState());
        }
        boolean branched = false;
        if (depth < 4) {
            int bCnt = rand.nextInt(4);
            if (depth == 0) bCnt++;
            for (int j = 0; j < bCnt; j++) {
                var dir = net.minecraft.core.Direction.Plane.HORIZONTAL.getRandomDirection(rand);
                var np = cur.above(h).relative(dir);
                if (Math.abs(np.getX() - root.getX()) < maxDist && Math.abs(np.getZ() - root.getZ()) < maxDist
                        && !world.containsKey(np) && !world.containsKey(np.below())
                        && allHorizEmpty(world, np, dir.getOpposite())) {
                    branched = true;
                    world.put(np, Blocks.CHORUS_PLANT.defaultBlockState());
                    simulateVanillaChorusRecursive(world, np, rand, root, maxDist, depth + 1);
                }
            }
        }
        if (!branched) {
            world.put(cur.above(h), Blocks.CHORUS_FLOWER.defaultBlockState());
        }
    }

    @Test
    void testCoarsePipelineParityAndThroughput() {
        var noiseSettingsLookup = lookup.lookupOrThrow(Registries.NOISE_SETTINGS);
        var noiseLookup = lookup.lookupOrThrow(Registries.NOISE);
        var biomePresetLookup = lookup.lookupOrThrow(Registries.MULTI_NOISE_BIOME_SOURCE_PARAMETER_LIST);
        var biomeLookup = lookup.lookupOrThrow(Registries.BIOME);

        DhParallelismConfig cfg = new DhParallelismConfig();
        NoiseGeneratorSettings owSettings = noiseSettingsLookup.getOrThrow(NoiseGeneratorSettings.OVERWORLD).value();
        RandomState owRs = RandomState.createForTesting(noiseLookup, TEST_SEED, owSettings);
        BiomeSource owBs = MultiNoiseBiomeSource.createFromPreset(
                biomePresetLookup.getOrThrow(MultiNoiseBiomeSourceParameterLists.OVERWORLD));
        WorldShaderAssembler.CompiledDimensionShader ow = WorldShaderAssembler.assemble(
                owSettings, owRs, owBs, true, false, cfg);
        assertTrue(ow.hasCoarseShader(), "Overworld LOD shader must produce a lightweight Coarse shader");

        // Verify Nether & End coarse shaders also compile cleanly to SPIR-V
        NoiseGeneratorSettings netherSettings = noiseSettingsLookup.getOrThrow(NoiseGeneratorSettings.NETHER).value();
        RandomState netherRs = RandomState.createForTesting(noiseLookup, TEST_SEED, netherSettings);
        BiomeSource netherBs = MultiNoiseBiomeSource.createFromPreset(
                biomePresetLookup.getOrThrow(MultiNoiseBiomeSourceParameterLists.NETHER));
        WorldShaderAssembler.CompiledDimensionShader nether = WorldShaderAssembler.assemble(
                netherSettings, netherRs, netherBs, false, true, cfg);
        assertTrue(nether.hasCoarseShader());
        ByteBuffer netherCoarseSpv = GlslToSpirvCompiler.compileComputeShader(nether.coarseGlslSource(), "test_nether_coarse.comp");
        try {
            assertTrue(netherCoarseSpv.remaining() > 0);
        } finally {
            MemoryUtil.memFree(netherCoarseSpv);
        }

        NoiseGeneratorSettings endSettings = noiseSettingsLookup.getOrThrow(NoiseGeneratorSettings.END).value();
        RandomState endRs = RandomState.createForTesting(noiseLookup, TEST_SEED, endSettings);
        BiomeSource endBs = TheEndBiomeSource.create(biomeLookup);
        WorldShaderAssembler.CompiledDimensionShader end = WorldShaderAssembler.assemble(
                endSettings, endRs, endBs, false, false, cfg);
        assertTrue(end.hasCoarseShader());
        ByteBuffer endCoarseSpv = GlslToSpirvCompiler.compileComputeShader(end.coarseGlslSource(), "test_end_coarse.comp");
        try {
            assertTrue(endCoarseSpv.remaining() > 0);
        } finally {
            MemoryUtil.memFree(endCoarseSpv);
        }

        // Verify bit-for-bit parity between Fine and Coarse Overworld shaders at Detail 3 & 4, and benchmark Coarse!
        int[] perms = ow.noiseTable().buildPermTableArray();
        int[] btree = ow.biomes().rTreeBufferData();
        int[] clay = ow.materials().clayBandBlockIds();
        ByteBuffer fineSpv = GlslToSpirvCompiler.compileComputeShader(ow.glslSource(), "test_ow_fine_cmp.comp");
        ByteBuffer coarseSpv = GlslToSpirvCompiler.compileComputeShader(ow.coarseGlslSource(), "test_ow_coarse_cmp.comp");
        try (VulkanComputePipeline finePipe = new VulkanComputePipeline(
                     vulkan, fineSpv, perms, btree, clay,
                     ow.structureAtlasData(), ow.maxStructurePieceInts(),
                     2, 64, 16, ow.maxRunsPerColumn(), ow.paramsBufferInts());
             VulkanComputePipeline coarsePipe = new VulkanComputePipeline(
                     vulkan, coarseSpv, perms, btree, clay,
                     ow.coarseStructureAtlasData(), ow.coarseMaxStructurePieceInts(),
                     2, 64, 16, ow.coarseMaxRunsPerColumn(), ow.paramsBufferInts())) {

            for (int detail : new int[]{3, 4}) {
                int blockStep = 1 << detail;
                int fineInts = finePipe.getIntsPerColumn();
                int coarseInts = coarsePipe.getIntsPerColumn();
                int[] fineSnap = new int[4096 * fineInts];
                int[] coarseSnap = new int[4096 * coarseInts];

                finePipe.dispatchAndRead(64, 1,
                        p -> writeParams(p, ow, 0, 0, blockStep, 64, 1, 1),
                        out -> out.get(0, fineSnap, 0, fineSnap.length));
                coarsePipe.dispatchAndRead(64, 1,
                        p -> writeParams(p, ow, 0, 0, blockStep, 64, 1, 1),
                        out -> out.get(0, coarseSnap, 0, coarseSnap.length));

                int matchedCols = 0;
                for (int c = 0; c < 4096; c++) {
                    int fc = fineSnap[c * fineInts];
                    int cc = coarseSnap[c * coarseInts];
                    if (fc == cc) {
                        boolean same = true;
                        for (int r = 0; r < fc; r++) {
                            if (fineSnap[c * fineInts + 1 + r * 2] != coarseSnap[c * coarseInts + 1 + r * 2]
                                    || fineSnap[c * fineInts + 2 + r * 2] != coarseSnap[c * coarseInts + 2 + r * 2]) {
                                same = false;
                                break;
                            }
                        }
                        if (same) matchedCols++;
                    }
                }
                assertEquals(4096, matchedCols, "Coarse shader must match Fine shader bit-for-bit at Detail " + detail);
            }

            System.out.println("\n=== Dedicated Coarse Pipeline Throughput (16 sections/dispatch) ===");
            for (int detail : new int[]{3, 4, 16, 20}) {
                int blockStep = 1 << detail;
                dispatchParams(coarsePipe, ow, 0, 0, blockStep, 64, 4, 16);
                int batches = (detail <= 4) ? 16 : 1;
                long gpuNanos = 0L;
                for (int b = 0; b < batches; b++) {
                    int ox = b * 4 * 64 * blockStep;
                    gpuNanos += dispatchParams(coarsePipe, ow, ox, 0, blockStep, 64, 4, 16);
                }
                System.out.printf(Locale.ROOT, "  Coarse Detail %d (%d sections): GPU %.2f ms%n",
                        detail, batches * 16, gpuNanos / 1_000_000.0);
            }
        } finally {
            MemoryUtil.memFree(fineSpv);
            MemoryUtil.memFree(coarseSpv);
        }
    }

    private static boolean allHorizEmpty(
            Map<net.minecraft.core.BlockPos, BlockState> world,
            net.minecraft.core.BlockPos pos,
            net.minecraft.core.Direction exclude
    ) {
        for (var d : net.minecraft.core.Direction.Plane.HORIZONTAL) {
            if (d != exclude && world.containsKey(pos.relative(d))) {
                return false;
            }
        }
        return true;
    }
}
