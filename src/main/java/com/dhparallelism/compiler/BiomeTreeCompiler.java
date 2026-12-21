package com.dhparallelism.compiler;

import net.minecraft.core.Holder;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.biome.BiomeSource;
import net.minecraft.world.level.biome.Climate;
import net.minecraft.world.level.biome.FixedBiomeSource;
import net.minecraft.world.level.biome.MultiNoiseBiomeSource;
import net.minecraft.world.level.biome.TheEndBiomeSource;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Compiles Minecraft's BiomeSource (MultiNoiseBiomeSource 6D Climate R-Tree, TheEndBiomeSource,
 * or FixedBiomeSource) into a flat GPU-friendly BVH/R-Tree SSBO plus a biome palette and metadata.
 */
public final class BiomeTreeCompiler {
    public enum Mode {
        MULTI_NOISE_RTREE,
        THE_END,
        FIXED
    }

    public record CompiledBiomes(
            Mode mode,
            List<Holder<Biome>> biomePalette,
            Map<Holder<Biome>, Integer> biomeToId,
            int[] rTreeBufferData,
            int rTreeNodeCount,
            float[] biomeBaseTemps,
            boolean[] biomeHasPrecipitation,
            boolean[] biomeIsFrozenModifier
    ) {
        public int getBiomeId(Holder<Biome> biome) {
            Integer id = biomeToId.get(biome);
            return id != null ? id : -1;
        }
    }

    /** 16 ints per R-Tree node: 7 min floats + 7 max floats + childStartOrBiomeId + childCount */
    public static final int INTS_PER_NODE = 16;

    private static final float INV_QUANT = 1.0f / 10000.0f;

    private BiomeTreeCompiler() {}

    public static CompiledBiomes compile(BiomeSource biomeSource) {
        List<Holder<Biome>> palette = new ArrayList<>();
        Map<Holder<Biome>, Integer> biomeToId = new HashMap<>();

        if (biomeSource instanceof MultiNoiseBiomeSource multiNoise) {
            Climate.ParameterList<Holder<Biome>> paramList = NoiseReflector.getMultiNoiseParameters(multiNoise);
            Object root = NoiseReflector.getRTreeRoot(paramList);

            List<int[]> flatNodes = new ArrayList<>();
            flatNodes.add(new int[INTS_PER_NODE]);
            fillSubNode(root, 0, flatNodes, palette, biomeToId);

            int[] buffer = new int[flatNodes.size() * INTS_PER_NODE];
            for (int i = 0; i < flatNodes.size(); i++) {
                System.arraycopy(flatNodes.get(i), 0, buffer, i * INTS_PER_NODE, INTS_PER_NODE);
            }
            return new CompiledBiomes(
                    Mode.MULTI_NOISE_RTREE,
                    palette,
                    biomeToId,
                    buffer,
                    flatNodes.size(),
                    extractBaseTemps(palette),
                    extractHasPrecipitation(palette),
                    extractFrozenModifiers(palette)
            );
        } else if (biomeSource instanceof TheEndBiomeSource endSource) {
            List<Holder<Biome>> endBiomes = NoiseReflector.getEndBiomes(endSource);
            for (Holder<Biome> b : endBiomes) {
                internBiome(b, palette, biomeToId);
            }
            return new CompiledBiomes(
                    Mode.THE_END,
                    palette,
                    biomeToId,
                    new int[INTS_PER_NODE],
                    0,
                    extractBaseTemps(palette),
                    extractHasPrecipitation(palette),
                    extractFrozenModifiers(palette)
            );
        } else if (biomeSource instanceof FixedBiomeSource fixed) {
            Holder<Biome> b = fixed.getNoiseBiome(0, 0, 0);
            internBiome(b, palette, biomeToId);
            return new CompiledBiomes(
                    Mode.FIXED,
                    palette,
                    biomeToId,
                    new int[INTS_PER_NODE],
                    0,
                    extractBaseTemps(palette),
                    extractHasPrecipitation(palette),
                    extractFrozenModifiers(palette)
            );
        } else {
            // Fallback: pick first possible biome as fixed biome so GPU can still generate terrain cleanly
            Holder<Biome> fallback = biomeSource.possibleBiomes().stream().findFirst()
                    .orElseThrow(() -> new UnsupportedOperationException(
                            "BiomeSource has no possible biomes: " + biomeSource.getClass().getName()));
            internBiome(fallback, palette, biomeToId);
            return new CompiledBiomes(
                    Mode.FIXED,
                    palette,
                    biomeToId,
                    new int[INTS_PER_NODE],
                    0,
                    extractBaseTemps(palette),
                    extractHasPrecipitation(palette),
                    extractFrozenModifiers(palette)
            );
        }
    }

    private static int internBiome(
            Holder<Biome> biome,
            List<Holder<Biome>> palette,
            Map<Holder<Biome>, Integer> biomeToId
    ) {
        Integer existing = biomeToId.get(biome);
        if (existing != null) {
            return existing;
        }
        int id = palette.size();
        palette.add(biome);
        biomeToId.put(biome, id);
        return id;
    }

    private static void fillSubNode(
            Object node,
            int targetIndex,
            List<int[]> outNodes,
            List<Holder<Biome>> palette,
            Map<Holder<Biome>, Integer> biomeToId
    ) {
        NoiseReflector.RTreeNodeView view = NoiseReflector.inspectRTreeNode(node);
        int[] packed = outNodes.get(targetIndex);
        Climate.Parameter[] space = view.space();
        for (int axis = 0; axis < 7; axis++) {
            float minVal = space[axis].min() * INV_QUANT;
            float maxVal = space[axis].max() * INV_QUANT;
            packed[axis] = Float.floatToRawIntBits(minVal);
            packed[7 + axis] = Float.floatToRawIntBits(maxVal);
        }

        if (view.isLeaf()) {
            int biomeId = internBiome(view.leafBiome(), palette, biomeToId);
            packed[14] = biomeId;
            packed[15] = 0;
        } else {
            Object[] children = view.children();
            int childStart = outNodes.size();
            for (int i = 0; i < children.length; i++) {
                outNodes.add(new int[INTS_PER_NODE]);
            }
            packed[14] = childStart;
            packed[15] = children.length;

            for (int i = 0; i < children.length; i++) {
                fillSubNode(children[i], childStart + i, outNodes, palette, biomeToId);
            }
        }
    }

    private static float[] extractBaseTemps(List<Holder<Biome>> palette) {
        float[] temps = new float[palette.size()];
        for (int i = 0; i < palette.size(); i++) {
            temps[i] = palette.get(i).value().getBaseTemperature();
        }
        return temps;
    }

    private static boolean[] extractHasPrecipitation(List<Holder<Biome>> palette) {
        boolean[] out = new boolean[palette.size()];
        for (int i = 0; i < palette.size(); i++) {
            out[i] = palette.get(i).value().hasPrecipitation();
        }
        return out;
    }

    private static boolean[] extractFrozenModifiers(List<Holder<Biome>> palette) {
        boolean[] out = new boolean[palette.size()];
        for (int i = 0; i < palette.size(); i++) {
            out[i] = NoiseReflector.isFrozenTemperatureModifier(palette.get(i).value());
        }
        return out;
    }
}
