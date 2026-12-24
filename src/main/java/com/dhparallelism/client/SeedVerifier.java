package com.dhparallelism.client;

import com.dhparallelism.DhParallelismMod;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Holder;
import net.minecraft.core.HolderLookup;
import net.minecraft.core.QuartPos;
import net.minecraft.core.registries.Registries;
import net.minecraft.data.registries.VanillaRegistries;
import net.minecraft.resources.Identifier;
import net.minecraft.resources.ResourceKey;
import net.minecraft.tags.BlockTags;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.biome.*;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.chunk.LevelChunk;
import net.minecraft.world.level.chunk.status.ChunkStatus;
import net.minecraft.world.level.levelgen.*;
import net.minecraft.world.level.levelgen.densityfunction.DensityFunction;

import java.util.ArrayList;
import java.util.List;
import java.util.Optional;
import java.util.OptionalLong;

/**
 * Client-side world seed verifier for multiplayer servers without Distant Horizons.
 * Compares the candidate seed's vanilla NoiseRouter terrain heights and BiomeSource biomes
 * against currently loaded ClientLevel chunks around the player, catching both wrong seeds
 * and servers running custom/non-vanilla worldgen (e.g., Terralith, Tectonic, custom maps).
 */
public final class SeedVerifier {
    private static volatile HolderLookup.Provider cachedVanillaLookup;

    private SeedVerifier() {}

    public record DimensionWorldgen(
            NoiseGeneratorSettings settings,
            RandomState randomState,
            BiomeSource biomeSource,
            boolean hasSkyLight,
            boolean hasCeiling
    ) {}

    public record VerificationResult(
            boolean enoughChunksLoaded,
            int biomeSamples,
            int biomeMatches,
            int heightSamples,
            double meanHeightDiff,
            boolean terrainMatched,
            String summary
    ) {
        public boolean isVerified() {
            return enoughChunksLoaded && terrainMatched;
        }
    }

    public static OptionalLong parseSeed(String rawInput) {
        if (rawInput == null || rawInput.isBlank()) {
            return OptionalLong.empty();
        }
        return WorldOptions.parseSeed(rawInput.trim());
    }

    public static HolderLookup.Provider getVanillaLookup() {
        HolderLookup.Provider existing = cachedVanillaLookup;
        if (existing != null) {
            return existing;
        }
        synchronized (SeedVerifier.class) {
            if (cachedVanillaLookup == null) {
                cachedVanillaLookup = VanillaRegistries.createWorldLookup();
            }
            return cachedVanillaLookup;
        }
    }

    public static Optional<DimensionWorldgen> buildVanillaWorldgen(ResourceKey<Level> dimension, long seed) {
        HolderLookup.Provider lookup = getVanillaLookup();
        var noiseSettingsLookup = lookup.lookupOrThrow(Registries.NOISE_SETTINGS);
        var noiseLookup = lookup.lookupOrThrow(Registries.NOISE);
        var biomePresetLookup = lookup.lookupOrThrow(Registries.MULTI_NOISE_BIOME_SOURCE_PARAMETER_LIST);
        var biomeLookup = lookup.lookupOrThrow(Registries.BIOME);

        if (Level.OVERWORLD.equals(dimension)) {
            NoiseGeneratorSettings settings = noiseSettingsLookup.getOrThrow(NoiseGeneratorSettings.OVERWORLD).value();
            RandomState randomState = RandomState.createForTesting(noiseLookup, seed, settings);
            BiomeSource biomeSource = MultiNoiseBiomeSource.createFromPreset(
                    biomePresetLookup.getOrThrow(MultiNoiseBiomeSourceParameterLists.OVERWORLD));
            return Optional.of(new DimensionWorldgen(settings, randomState, biomeSource, true, false));
        }
        if (Level.NETHER.equals(dimension)) {
            NoiseGeneratorSettings settings = noiseSettingsLookup.getOrThrow(NoiseGeneratorSettings.NETHER).value();
            RandomState randomState = RandomState.createForTesting(noiseLookup, seed, settings);
            BiomeSource biomeSource = MultiNoiseBiomeSource.createFromPreset(
                    biomePresetLookup.getOrThrow(MultiNoiseBiomeSourceParameterLists.NETHER));
            return Optional.of(new DimensionWorldgen(settings, randomState, biomeSource, false, true));
        }
        if (Level.END.equals(dimension)) {
            NoiseGeneratorSettings settings = noiseSettingsLookup.getOrThrow(NoiseGeneratorSettings.END).value();
            RandomState randomState = RandomState.createForTesting(noiseLookup, seed, settings);
            BiomeSource biomeSource = TheEndBiomeSource.create(biomeLookup);
            return Optional.of(new DimensionWorldgen(settings, randomState, biomeSource, false, false));
        }
        return Optional.empty();
    }

    public static boolean matchesBiomeZoomSeed(long candidateSeed, long actualBiomeZoomSeed) {
        return BiomeManager.obfuscateSeed(candidateSeed) == actualBiomeZoomSeed;
    }

    /** Lightweight immutable column sample captured on the client render thread in <0.1 ms. */
    public record ClientColumnSample(int wx, int sampleY, int wz, int surfaceY, Identifier biomeId) {}

    public static boolean isVanillaSupportedDimension(ResourceKey<Level> dimension) {
        return Level.OVERWORLD.equals(dimension) || Level.NETHER.equals(dimension) || Level.END.equals(dimension);
    }

    /**
     * Captures up to 96 column samples (2 per chunk across up to 48 loaded chunks) on the client
     * render thread without building vanilla registries or evaluating any noise functions.
     */
    public static List<ClientColumnSample> snapshotClientLevel(
            ClientLevel level,
            BlockPos centerPos,
            ResourceKey<Level> dimension
    ) {
        boolean hasCeiling = Level.NETHER.equals(dimension);
        boolean checkHeights = !hasCeiling;
        int minY = level.getMinY();
        int maxY = minY + level.getHeight() - 1;
        int centerCx = centerPos.getX() >> 4;
        int centerCz = centerPos.getZ() >> 4;

        List<ClientColumnSample> samples = new ArrayList<>(96);
        int maxChunks = 48;
        int scannedChunks = 0;
        outer:
        for (int r = 0; r <= 7; r++) {
            for (int dx = -r; dx <= r; dx++) {
                for (int dz = -r; dz <= r; dz++) {
                    if (Math.abs(dx) != r && Math.abs(dz) != r) {
                        continue;
                    }
                    LevelChunk chunk = level.getChunkSource().getChunk(centerCx + dx, centerCz + dz, ChunkStatus.FULL, false);
                    if (chunk == null || chunk.isEmpty()) {
                        continue;
                    }
                    scannedChunks++;

                    int baseX = (centerCx + dx) << 4;
                    int baseZ = (centerCz + dz) << 4;
                    for (int s = 0; s < 2; s++) {
                        int lx = (s == 0) ? 6 : 10;
                        int lz = (s == 0) ? 6 : 10;
                        int wx = baseX + lx;
                        int wz = baseZ + lz;
                        int surfaceY = checkHeights
                                ? findClientTerrainSurfaceY(chunk, baseX, baseZ, lx, lz, minY, maxY)
                                : 64;
                        int sampleY = hasCeiling
                                ? Math.max(minY + 4, Math.min(maxY - 4, 64))
                                : Math.max(minY + 4, Math.min(maxY - 4, surfaceY));
                        Holder<Biome> actualBiome = chunk.getBiome(wx, sampleY, wz);
                        Identifier biomeId = actualBiome.unwrapKey().map(ResourceKey::identifier).orElse(null);
                        samples.add(new ClientColumnSample(wx, sampleY, wz, surfaceY, biomeId));
                    }
                    if (scannedChunks >= maxChunks) {
                        break outer;
                    }
                }
            }
        }
        return samples;
    }

    /**
     * Thread-safe verification against a pre-captured {@link ClientColumnSample} list.
     * Safe to run entirely on a background worker thread so the render thread never stalls.
     */
    public static VerificationResult verifyAgainstSnapshot(
            List<ClientColumnSample> samples,
            long candidateSeed,
            DimensionWorldgen worldgen
    ) {
        NoiseBiomeResolver expectedBiomes = worldgen.biomeSource().createUncachedResolver(worldgen.randomState());
        DensityFunction finalDensity = worldgen.settings().noiseRouter().finalDensity();
        int minY = worldgen.settings().noiseSettings().minY();
        int maxY = minY + worldgen.settings().noiseSettings().height() - 1;
        boolean checkHeights = !worldgen.hasCeiling();

        int biomeSamples = 0;
        int biomeMatches = 0;
        int heightSamples = 0;
        double totalHeightDiff = 0.0;

        for (ClientColumnSample sample : samples) {
            int sampleY = Math.max(minY + 4, Math.min(maxY - 4, sample.sampleY()));
            int qx = QuartPos.fromBlock(sample.wx());
            int qy = QuartPos.fromBlock(sampleY);
            int qz = QuartPos.fromBlock(sample.wz());
            Holder<Biome> expectedBiome = expectedBiomes.getNoiseBiome(qx, qy, qz);
            Optional<ResourceKey<Biome>> expectedKey = expectedBiome.unwrapKey();
            if (sample.biomeId() != null && expectedKey.isPresent()) {
                biomeSamples++;
                if (sample.biomeId().equals(expectedKey.get().identifier())) {
                    biomeMatches++;
                }
            }

            if (checkHeights && sample.surfaceY() > minY + 4 && sample.surfaceY() < maxY - 4) {
                int predY = estimateSurfaceY(worldgen.randomState(), finalDensity, sample.wx(), sample.wz(), minY, maxY);
                heightSamples++;
                totalHeightDiff += Math.abs(predY - sample.surfaceY());
            }
        }

        if (biomeSamples < 8 && heightSamples < 8) {
            return new VerificationResult(
                    false, biomeSamples, biomeMatches, heightSamples, Double.NaN, false,
                    "Not enough chunks loaded around you yet to verify the seed; wait a moment and try again."
            );
        }

        double biomePct = biomeSamples > 0 ? (100.0 * biomeMatches / biomeSamples) : 100.0;
        double meanDiff = heightSamples > 0 ? (totalHeightDiff / heightSamples) : 0.0;

        // Require strong biome & terrain agreement while tolerating player builds in a verified biome
        boolean biomesOk = (biomeSamples < 8) || (biomePct >= 65.0);
        double maxAllowedHeightDiff = (biomePct >= 90.0 && biomeSamples >= 16) ? 30.0 : 16.0;
        boolean heightsOk = (!checkHeights) || (heightSamples < 8) || (meanDiff <= maxAllowedHeightDiff);
        boolean terrainMatched = biomesOk && heightsOk;

        String summary = String.format(
                "biomes=%d/%d (%.0f%%)%s",
                biomeMatches,
                biomeSamples,
                biomePct,
                (checkHeights && heightSamples > 0) ? String.format(", mean height diff=%.1f blocks", meanDiff) : ""
        );

        return new VerificationResult(
                true, biomeSamples, biomeMatches, heightSamples, meanDiff, terrainMatched, summary
        );
    }

    /**
     * Verifies {@code candidateSeed} against currently loaded chunks in {@link ClientLevel}
     * around {@code centerPos} by comparing both 3D biomes and NoiseRouter surface terrain heights.
     */
    public static VerificationResult verifyAgainstClientLevel(
            ClientLevel level,
            BlockPos centerPos,
            long candidateSeed,
            DimensionWorldgen worldgen
    ) {
        List<ClientColumnSample> samples = snapshotClientLevel(level, centerPos, level.dimension());
        return verifyAgainstSnapshot(samples, candidateSeed, worldgen);
    }

    private static int findClientTerrainSurfaceY(
            LevelChunk chunk,
            int baseX,
            int baseZ,
            int lx,
            int lz,
            int minY,
            int maxY
    ) {
        int startY = chunk.getHeight(Heightmap.Types.MOTION_BLOCKING_NO_LEAVES, lx, lz);
        if (startY <= minY) {
            startY = chunk.getHeight(Heightmap.Types.WORLD_SURFACE, lx, lz);
        }
        if (startY <= minY) {
            int highestFilled = chunk.getHighestFilledSectionIndex();
            if (highestFilled < 0) {
                return minY;
            }
            startY = Math.min(maxY, chunk.getSectionYFromSectionIndex(highestFilled) * 16 + 15);
        }
        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos(baseX + lx, 0, baseZ + lz);
        int top = Math.min(maxY, startY);
        for (int wy = top; wy >= minY; wy--) {
            pos.setY(wy);
            BlockState state = chunk.getBlockState(pos);
            if (state.isAir()
                    || !state.getFluidState().isEmpty()
                    || state.is(BlockTags.LEAVES)
                    || state.is(BlockTags.LOGS)
                    || state.is(BlockTags.SNOW)
                    || state.is(BlockTags.ICE)
                    || !state.isSolidRender()) {
                continue;
            }
            return wy + 1;
        }
        return minY;
    }

    private static int estimateSurfaceY(
            RandomState randomState,
            DensityFunction finalDensity,
            int wx,
            int wz,
            int minY,
            int maxY
    ) {
        for (int wy = maxY; wy >= minY; wy -= 4) {
            if (randomState.sampleBlockValueUncached(finalDensity, wx, wy, wz) > 0.0) {
                // Refine 1 block within the 4-block band
                for (int ry = Math.min(maxY, wy + 3); ry >= wy; ry--) {
                    if (randomState.sampleBlockValueUncached(finalDensity, wx, ry, wz) > 0.0) {
                        return ry + 1;
                    }
                }
                return wy + 1;
            }
        }
        return minY;
    }
}
