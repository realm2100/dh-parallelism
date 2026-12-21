package com.dhparallelism.compiler;

import com.mojang.datafixers.util.Either;
import net.minecraft.core.Holder;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.biome.Climate;
import net.minecraft.world.level.biome.MultiNoiseBiomeSource;
import net.minecraft.world.level.biome.MultiNoiseBiomeSourceParameterList;
import net.minecraft.world.level.biome.TheEndBiomeSource;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.levelgen.RandomState;
import net.minecraft.world.level.levelgen.densityfunction.DensityFunction;
import net.minecraft.world.level.levelgen.densityfunction.DensityFunctionCompiler;
import net.minecraft.world.level.levelgen.material.MaterialSystem;
import net.minecraft.world.level.levelgen.synth.GradientNoise;
import net.minecraft.world.level.levelgen.synth.Noise;
import net.minecraft.world.level.levelgen.synth.NoiseStack;
import net.minecraft.world.level.levelgen.synth.SmearedPerlinNoise;

import java.lang.reflect.Field;
import java.util.List;

/**
 * Reflection bridge into Minecraft 26.4's unobfuscated worldgen internals to read exact
 * seeded noise permutation tables, offsets, climate R-tree nodes, and clay bands.
 */
public final class NoiseReflector {
    public record NoiseLayerView(Noise noise, double frequency, float amplitude) {}

    public record RTreeNodeView(
            Climate.Parameter[] space,
            boolean isLeaf,
            Holder<Biome> leafBiome,
            Object[] children
    ) {}

    private static final Class<?> NOISE_STACK_LAYER_CLASS = classForName("net.minecraft.world.level.levelgen.synth.NoiseStack$Layer");
    private static final Class<?> RTREE_CLASS = classForName("net.minecraft.world.level.biome.Climate$RTree");
    private static final Class<?> RTREE_NODE_CLASS = classForName("net.minecraft.world.level.biome.Climate$RTree$Node");
    private static final Class<?> RTREE_SUBTREE_CLASS = classForName("net.minecraft.world.level.biome.Climate$RTree$SubTree");
    private static final Class<?> RTREE_LEAF_CLASS = classForName("net.minecraft.world.level.biome.Climate$RTree$Leaf");

    private static final Field GRADIENT_PERMS = field(GradientNoise.class, "perms");
    private static final Field GRADIENT_OFFSET_X = field(GradientNoise.class, "offsetX");
    private static final Field GRADIENT_OFFSET_Y = field(GradientNoise.class, "offsetY");
    private static final Field GRADIENT_OFFSET_Z = field(GradientNoise.class, "offsetZ");
    private static final Field SMEARED_FUDGE_Y = field(SmearedPerlinNoise.class, "fudgeYScale");

    private static final Field NOISE_STACK_LAYERS = field(NoiseStack.class, "layers");
    private static final Field LAYER_NOISE = field(NOISE_STACK_LAYER_CLASS, "noise");
    private static final Field LAYER_FREQ = field(NOISE_STACK_LAYER_CLASS, "frequency");
    private static final Field LAYER_AMP = field(NOISE_STACK_LAYER_CLASS, "amplitude");

    private static final Field RANDOM_STATE_COMPILER = field(RandomState.class, "densityFunctionCompiler");
    private static final Field COMPILER_CONTEXT = findFieldByType(DensityFunctionCompiler.class, DensityFunction.CompileContext.class);

    private static final Field MULTI_NOISE_PARAMS = field(MultiNoiseBiomeSource.class, "parameters");
    private static final Field PARAM_LIST_INDEX = findFieldByType(Climate.ParameterList.class, RTREE_CLASS);
    private static final Field RTREE_ROOT = findFieldByType(RTREE_CLASS, RTREE_NODE_CLASS);
    private static final Field RTREE_NODE_SPACE = field(RTREE_NODE_CLASS, "parameterSpace");
    private static final Field RTREE_SUBTREE_CHILDREN = field(RTREE_SUBTREE_CLASS, "children");
    private static final Field RTREE_LEAF_VALUE = field(RTREE_LEAF_CLASS, "value");

    private static final Field END_BIOME_END = field(TheEndBiomeSource.class, "end");
    private static final Field END_BIOME_HIGHLANDS = field(TheEndBiomeSource.class, "highlands");
    private static final Field END_BIOME_MIDLANDS = field(TheEndBiomeSource.class, "midlands");
    private static final Field END_BIOME_ISLANDS = field(TheEndBiomeSource.class, "islands");
    private static final Field END_BIOME_BARRENS = field(TheEndBiomeSource.class, "barrens");

    private static final Field MATERIAL_CLAY_BANDS = field(MaterialSystem.class, "clayBands");
    private static final Field MATERIAL_CLAY_OFFSET_NOISE = field(MaterialSystem.class, "clayBandsOffsetNoise");
    private static final Field MATERIAL_SURFACE_NOISE = field(MaterialSystem.class, "surfaceNoise");
    private static final Field MATERIAL_SURFACE_SECONDARY_NOISE = field(MaterialSystem.class, "surfaceSecondaryNoise");

    private static final Class<?> BIOME_CLIMATE_CLASS = classForName("net.minecraft.world.level.biome.Biome$ClimateSettings");
    private static final Field BIOME_CLIMATE_SETTINGS = field(Biome.class, "climateSettings");
    private static final Field CLIMATE_TEMP_MODIFIER = field(BIOME_CLIMATE_CLASS, "temperatureModifier");
    private static final Field BIOME_TEMPERATURE_NOISE = field(Biome.class, "TEMPERATURE_NOISE");

    private NoiseReflector() {}

    private static Class<?> classForName(String name) {
        try {
            return Class.forName(name);
        } catch (ClassNotFoundException e) {
            throw new IllegalStateException("Expected Minecraft class not found: " + name, e);
        }
    }

    private static Field field(Class<?> owner, String name) {
        try {
            Field f = owner.getDeclaredField(name);
            f.setAccessible(true);
            return f;
        } catch (NoSuchFieldException e) {
            throw new IllegalStateException("Expected field " + owner.getName() + "." + name + " not found", e);
        }
    }

    private static Field findFieldByType(Class<?> owner, Class<?> targetType) {
        for (Field f : owner.getDeclaredFields()) {
            if (targetType.isAssignableFrom(f.getType())) {
                f.setAccessible(true);
                return f;
            }
        }
        throw new IllegalStateException("No field of type " + targetType.getName() + " found in " + owner.getName());
    }

    @SuppressWarnings("unchecked")
    private static <T> T get(Field field, Object instance) {
        try {
            return (T) field.get(instance);
        } catch (IllegalAccessException e) {
            throw new IllegalStateException("Failed to read " + field, e);
        }
    }

    public static byte[] getPerms(GradientNoise noise) {
        return get(GRADIENT_PERMS, noise);
    }

    public static double getOffsetX(GradientNoise noise) {
        try {
            return GRADIENT_OFFSET_X.getDouble(noise);
        } catch (IllegalAccessException e) {
            throw new IllegalStateException(e);
        }
    }

    public static double getOffsetY(GradientNoise noise) {
        try {
            return GRADIENT_OFFSET_Y.getDouble(noise);
        } catch (IllegalAccessException e) {
            throw new IllegalStateException(e);
        }
    }

    public static double getOffsetZ(GradientNoise noise) {
        try {
            return GRADIENT_OFFSET_Z.getDouble(noise);
        } catch (IllegalAccessException e) {
            throw new IllegalStateException(e);
        }
    }

    public static double getFudgeYScale(SmearedPerlinNoise noise) {
        try {
            return SMEARED_FUDGE_Y.getDouble(noise);
        } catch (IllegalAccessException e) {
            throw new IllegalStateException(e);
        }
    }

    public static NoiseLayerView[] getLayers(NoiseStack stack) {
        Object[] rawLayers = get(NOISE_STACK_LAYERS, stack);
        NoiseLayerView[] out = new NoiseLayerView[rawLayers.length];
        try {
            for (int i = 0; i < rawLayers.length; i++) {
                Object l = rawLayers[i];
                out[i] = new NoiseLayerView(
                        (Noise) LAYER_NOISE.get(l),
                        LAYER_FREQ.getDouble(l),
                        LAYER_AMP.getFloat(l)
                );
            }
        } catch (IllegalAccessException e) {
            throw new IllegalStateException(e);
        }
        return out;
    }

    public static DensityFunction.CompileContext getCompileContext(RandomState randomState) {
        DensityFunctionCompiler compiler = get(RANDOM_STATE_COMPILER, randomState);
        return get(COMPILER_CONTEXT, compiler);
    }

    @SuppressWarnings("unchecked")
    public static Climate.ParameterList<Holder<Biome>> getMultiNoiseParameters(MultiNoiseBiomeSource source) {
        Either<Climate.ParameterList<Holder<Biome>>, Holder<MultiNoiseBiomeSourceParameterList>> either =
                get(MULTI_NOISE_PARAMS, source);
        return either.map(list -> list, holder -> holder.value().parameters());
    }

    public static Object getRTreeRoot(Climate.ParameterList<Holder<Biome>> paramList) {
        Object rTree = get(PARAM_LIST_INDEX, paramList);
        return get(RTREE_ROOT, rTree);
    }

    @SuppressWarnings("unchecked")
    public static RTreeNodeView inspectRTreeNode(Object node) {
        Climate.Parameter[] space = get(RTREE_NODE_SPACE, node);
        if (RTREE_LEAF_CLASS.isInstance(node)) {
            Holder<Biome> biome = get(RTREE_LEAF_VALUE, node);
            return new RTreeNodeView(space, true, biome, null);
        } else if (RTREE_SUBTREE_CLASS.isInstance(node)) {
            Object[] children = get(RTREE_SUBTREE_CHILDREN, node);
            return new RTreeNodeView(space, false, null, children);
        }
        throw new IllegalStateException("Unknown Climate.RTree.Node subclass: " + node.getClass().getName());
    }

    public static List<Holder<Biome>> getEndBiomes(TheEndBiomeSource source) {
        return List.of(
                get(END_BIOME_END, source),
                get(END_BIOME_HIGHLANDS, source),
                get(END_BIOME_MIDLANDS, source),
                get(END_BIOME_ISLANDS, source),
                get(END_BIOME_BARRENS, source)
        );
    }

    public static BlockState[] getClayBands(MaterialSystem materialSystem) {
        return get(MATERIAL_CLAY_BANDS, materialSystem);
    }

    public static Noise getClayBandsOffsetNoise(MaterialSystem materialSystem) {
        return get(MATERIAL_CLAY_OFFSET_NOISE, materialSystem);
    }

    public static Noise getSurfaceNoise(MaterialSystem materialSystem) {
        return get(MATERIAL_SURFACE_NOISE, materialSystem);
    }

    public static Noise getSurfaceSecondaryNoise(MaterialSystem materialSystem) {
        return get(MATERIAL_SURFACE_SECONDARY_NOISE, materialSystem);
    }

    public static Noise getBiomeTemperatureNoise() {
        return get(BIOME_TEMPERATURE_NOISE, null);
    }

    public static boolean isFrozenTemperatureModifier(Biome biome) {
        Object climate = get(BIOME_CLIMATE_SETTINGS, biome);
        Object mod = get(CLIMATE_TEMP_MODIFIER, climate);
        return mod == Biome.TemperatureModifier.FROZEN;
    }
}
