package com.dhparallelism.compiler;

import net.minecraft.world.level.levelgen.synth.GradientNoise;
import net.minecraft.world.level.levelgen.synth.Noise;
import net.minecraft.world.level.levelgen.synth.NoiseStack;
import net.minecraft.world.level.levelgen.synth.PerlinNoise;
import net.minecraft.world.level.levelgen.synth.SimplexNoise;
import net.minecraft.world.level.levelgen.synth.SmearedPerlinNoise;

import java.nio.IntBuffer;
import java.util.ArrayList;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;

/**
 * Collects all seeded Minecraft 26.4 noise octaves (Perlin, SmearedPerlin, Simplex) referenced by a dimension,
 * flattens their 256-entry permutation tables into a single GPU int[] SSBO, and computes exact double-precision
 * wrapped phase offsets per dispatch so GPU FP32 noise evaluation stays accurate even at X/Z = 30,000,000.
 */
public final class NoiseLayerTable {
    public enum Kind {
        PERLIN,
        SMEARED_PERLIN,
        SIMPLEX
    }

    public enum AxisMapping {
        XYZ,
        XZ0,
        ZX0,
        END_ISLAND
    }

    public record OctaveEntry(
            int index,
            Kind kind,
            AxisMapping axisMapping,
            int permBase,
            double offsetX,
            double offsetY,
            double offsetZ,
            double freqXZ,
            double freqY,
            float amplitude,
            double fudgeYScale
    ) {}

    public record NoiseStackRef(int firstOctaveIndex, int octaveCount, boolean simplexOnly, boolean hasSmeared) {
        public String glslFuncName() {
            if (simplexOnly) return "evalSimplexStack";
            if (hasSmeared) return "evalSmearedStack";
            return "evalPerlinStack";
        }
    }

    private static final double ROUND_OFF = 33554432.0; // 2^25 (matches GradientNoise.ROUND_OFF)

    private final List<OctaveEntry> octaves = new ArrayList<>();
    private final List<Integer> permTable = new ArrayList<>();
    private final List<Integer> splineData = new ArrayList<>();
    private final Map<GradientNoise, Integer> permBaseCache = new IdentityHashMap<>();

    public NoiseStackRef registerNoise(Noise noise, double xzScale, double yScale) {
        return registerNoise(noise, xzScale, yScale, AxisMapping.XYZ);
    }

    public NoiseStackRef registerNoise(Noise noise, double xzScale, double yScale, AxisMapping axisMapping) {
        int start = octaves.size();
        collectRecursive(noise, xzScale, yScale, 1.0f, axisMapping);
        int count = octaves.size() - start;
        boolean simplexOnly = count > 0;
        boolean hasSmeared = false;
        for (int i = start; i < start + count; i++) {
            Kind k = octaves.get(i).kind();
            if (k != Kind.SIMPLEX) {
                simplexOnly = false;
            }
            if (k == Kind.SMEARED_PERLIN) {
                hasSmeared = true;
            }
        }
        return new NoiseStackRef(start, count, simplexOnly, hasSmeared);
    }

    public int registerSimplex(SimplexNoise simplex) {
        int permBase = internPermTable(simplex);
        int idx = octaves.size();
        octaves.add(new OctaveEntry(
                idx,
                Kind.SIMPLEX,
                AxisMapping.END_ISLAND,
                permBase,
                NoiseReflector.getOffsetX(simplex),
                NoiseReflector.getOffsetY(simplex),
                NoiseReflector.getOffsetZ(simplex),
                1.0,
                1.0,
                1.0f,
                0.0
        ));
        return idx;
    }

    private void collectRecursive(Noise noise, double freqXZ, double freqY, float amp, AxisMapping axisMapping) {
        if (noise instanceof NoiseStack stack) {
            for (NoiseReflector.NoiseLayerView layer : NoiseReflector.getLayers(stack)) {
                collectRecursive(
                        layer.noise(),
                        freqXZ * layer.frequency(),
                        freqY * layer.frequency(),
                        amp * layer.amplitude(),
                        axisMapping
                );
            }
        } else if (noise instanceof SmearedPerlinNoise smeared) {
            int permBase = internPermTable(smeared);
            int idx = octaves.size();
            octaves.add(new OctaveEntry(
                    idx,
                    Kind.SMEARED_PERLIN,
                    axisMapping,
                    permBase,
                    NoiseReflector.getOffsetX(smeared),
                    NoiseReflector.getOffsetY(smeared),
                    NoiseReflector.getOffsetZ(smeared),
                    freqXZ,
                    freqY,
                    amp,
                    NoiseReflector.getFudgeYScale(smeared)
            ));
        } else if (noise instanceof PerlinNoise perlin) {
            int permBase = internPermTable(perlin);
            int idx = octaves.size();
            octaves.add(new OctaveEntry(
                    idx,
                    Kind.PERLIN,
                    axisMapping,
                    permBase,
                    NoiseReflector.getOffsetX(perlin),
                    NoiseReflector.getOffsetY(perlin),
                    NoiseReflector.getOffsetZ(perlin),
                    freqXZ,
                    freqY,
                    amp,
                    0.0
            ));
        } else if (noise instanceof SimplexNoise simplex) {
            int permBase = internPermTable(simplex);
            int idx = octaves.size();
            octaves.add(new OctaveEntry(
                    idx,
                    Kind.SIMPLEX,
                    axisMapping,
                    permBase,
                    NoiseReflector.getOffsetX(simplex),
                    NoiseReflector.getOffsetY(simplex),
                    NoiseReflector.getOffsetZ(simplex),
                    freqXZ,
                    freqY,
                    amp,
                    0.0
            ));
        } else {
            throw new UnsupportedOperationException("Unsupported Noise implementation: " + noise.getClass().getName());
        }
    }

    private int internPermTable(GradientNoise noise) {
        Integer existing = permBaseCache.get(noise);
        if (existing != null) {
            return existing;
        }
        int base = permTable.size();
        byte[] perms = NoiseReflector.getPerms(noise);
        // Pack 4 permutation bytes per int (64 ints instead of 256 ints -> 4x smaller L1 cache footprint!)
        for (int i = 0; i < 64; i++) {
            int o = i << 2;
            int packed = (perms[o] & 0xFF)
                    | ((perms[o + 1] & 0xFF) << 8)
                    | ((perms[o + 2] & 0xFF) << 16)
                    | ((perms[o + 3] & 0xFF) << 24);
            permTable.add(packed);
        }
        permBaseCache.put(noise, base);
        return base;
    }

    public List<OctaveEntry> getOctaves() {
        return octaves;
    }

    public int getOctaveCount() {
        return octaves.size();
    }

    public static final int OCTAVE_META_INTS = 8;

    public int splineDataSize() {
        return splineData.size();
    }

    public int allocateSplineInts(int count) {
        int off = splineData.size();
        for (int i = 0; i < count; i++) {
            splineData.add(0);
        }
        return off;
    }

    public void setSplineInt(int index, int value) {
        splineData.set(index, value);
    }

    public int getSplineBaseOffset() {
        int metaInts = Math.max(1, octaves.size()) * OCTAVE_META_INTS;
        int permInts = Math.max(64, permTable.size());
        return metaInts + permInts;
    }

    public int[] buildPermTableArray() {
        int octCount = octaves.size();
        int metaInts = Math.max(1, octCount) * OCTAVE_META_INTS;
        int permInts = Math.max(64, permTable.size());
        int splineInts = splineData.size();
        int[] out = new int[metaInts + permInts + splineInts];

        for (int i = 0; i < octCount; i++) {
            OctaveEntry oct = octaves.get(i);
            int base = i * OCTAVE_META_INTS;
            int flags = oct.kind().ordinal() | (oct.axisMapping().ordinal() << 4);
            out[base] = metaInts + oct.permBase();
            out[base + 1] = flags;
            out[base + 2] = Float.floatToRawIntBits((float) oct.freqXZ());
            out[base + 3] = Float.floatToRawIntBits((float) oct.freqY());
            out[base + 4] = Float.floatToRawIntBits(oct.amplitude());
            out[base + 5] = Float.floatToRawIntBits((float) oct.fudgeYScale());
            out[base + 6] = 0;
            out[base + 7] = 0;
        }
        for (int i = 0; i < permTable.size(); i++) {
            out[metaInts + i] = permTable.get(i);
        }
        int splineBase = metaInts + permInts;
        for (int i = 0; i < splineInts; i++) {
            out[splineBase + i] = splineData.get(i);
        }
        return out;
    }

    public int getPermTableMetaOffset() {
        return Math.max(1, octaves.size()) * OCTAVE_META_INTS;
    }

    /**
     * Writes per-octave origin phase offsets (float offsetX, offsetY, offsetZ, pad) computed in double
     * precision modulo 256 for the given world origin (originBlockX, originBlockZ).
     * Because Perlin permutation indices are 256-periodic and GradientNoise.wrap wraps modulo 2^25
     * (a multiple of 256), reducing (wrap(origin * freq) + offset) mod 256 preserves exact Perlin values
     * while keeping GPU FP32 coordinates small even at millions of blocks from spawn.
     */
    private static final double SIMPLEX_F2 = 0.5 * (Math.sqrt(3.0) - 1.0);
    private static final double SIMPLEX_G2 = (3.0 - Math.sqrt(3.0)) / 6.0;

    public void writeOctavePhases(IntBuffer dst, int intOffset, int originBlockX, int originBlockZ) {
        int pos = intOffset;
        for (OctaveEntry oct : octaves) {
            double px;
            double py;
            double pz;
            if (oct.kind == Kind.SIMPLEX) {
                if (oct.axisMapping == AxisMapping.END_ISLAND) {
                    // EndIslandFunction passes world coords directly
                    px = oct.offsetX;
                    py = oct.offsetY;
                    pz = oct.offsetZ;
                } else {
                    // 2D SimplexNoise.get(x, z) adds offsetX to x and offsetY to z.
                    // Reduce (px, pz) by exact multiples of 256 on the skewed simplex lattice so
                    // GPU FP32 retains full sub-block precision even at X/Z = 30,000,000.
                    double rawX = originBlockX * oct.freqXZ + oct.offsetX;
                    double rawZ = originBlockZ * oct.freqXZ + oct.offsetY;
                    double s = (rawX + rawZ) * SIMPLEX_F2;
                    long cellI = (long) Math.floor(rawX + s);
                    long cellJ = (long) Math.floor(rawZ + s);
                    double di = Math.floorDiv(cellI, 256L) * 256.0;
                    double dj = Math.floorDiv(cellJ, 256L) * 256.0;
                    double t = (di + dj) * SIMPLEX_G2;
                    px = rawX - (di - t);
                    py = oct.offsetY;
                    pz = rawZ - (dj - t);
                }
            } else if (oct.axisMapping == AxisMapping.ZX0) {
                // ShiftB evaluates noise(z * 0.25, x * 0.25, 0)
                px = wrapMod256(wrapMojang(originBlockZ * oct.freqXZ) + oct.offsetX);
                py = wrapMod256(wrapMojang(originBlockX * oct.freqXZ) + oct.offsetY);
                pz = wrapMod256(oct.offsetZ);
            } else {
                px = wrapMod256(wrapMojang(originBlockX * oct.freqXZ) + oct.offsetX);
                py = wrapMod256(oct.offsetY);
                pz = wrapMod256(wrapMojang(originBlockZ * oct.freqXZ) + oct.offsetZ);
            }
            dst.put(pos++, Float.floatToRawIntBits((float) px));
            dst.put(pos++, Float.floatToRawIntBits((float) py));
            dst.put(pos++, Float.floatToRawIntBits((float) pz));
            dst.put(pos++, 0);
        }
    }

    private static double wrapMojang(double value) {
        return value - Math.floor(value / ROUND_OFF + 0.5) * ROUND_OFF;
    }

    private static double wrapMod256(double value) {
        double m = value % 256.0;
        return m < 0.0 ? m + 256.0 : m;
    }
}
