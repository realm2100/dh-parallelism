package com.dhparallelism.compiler;

import net.minecraft.world.level.levelgen.WorldgenRandom;
import net.minecraft.world.level.levelgen.XoroshiroRandomSource;

/**
 * Portable Vulkan 1.1 ({@code uvec2}) 64-bit integer arithmetic and bit-exact Minecraft 26.4
 * {@code Xoroshiro128PlusPlus} + {@code WorldgenRandom(XoroshiroRandomSource)} GLSL 450 library.
 *
 * <p>Requires ZERO GPU extensions (works identically on NVIDIA, AMD, Intel, and MoltenVK) while
 * matching Mojang's Java {@code WorldgenRandom(new XoroshiroRandomSource(...))} bit-for-bit.</p>
 */
public final class Glsl64BitLib {
    private Glsl64BitLib() {}

    /**
     * Appends portable {@code U64} ({@code uvec2}) primitives and exact Minecraft 26.4
     * {@code Xoroshiro128++} / {@code WorldgenRandom} decoration &amp; feature RNG functions.
     *
     * <p>Precomputes the two per-world-seed multipliers {@code DEC_SEED_A} and {@code DEC_SEED_B}
     * on the CPU so {@code fastDecorationSeed(minBlockX, minBlockZ)} runs in two 64-bit multiplies
     * on the GPU with zero {@code xoroFromSeed} overhead.</p>
     */
    public static void appendLibrary(StringBuilder sb, long worldSeed) {
        // Precompute exact WorldgenRandom(XoroshiroRandomSource).setDecorationSeed multipliers once on CPU
        WorldgenRandom wgr = new WorldgenRandom(new XoroshiroRandomSource(worldSeed));
        wgr.setSeed(worldSeed);
        long decA = wgr.nextLong() | 1L;
        long decB = wgr.nextLong() | 1L;

        sb.append("""
                // --- Portable 64-bit integer primitives (Vulkan 1.1 uvec2, zero extensions required) ---
                #define U64 uvec2
                U64 u64Make(uint lo, uint hi) {
                    return uvec2(lo, hi);
                }
                U64 u64FromInt(int v) {
                    return uvec2(uint(v), (v < 0) ? 0xFFFFFFFFu : 0u);
                }
                U64 u64FromUint(uint v) {
                    return uvec2(v, 0u);
                }
                uint u64Lo(U64 a) {
                    return a.x;
                }
                uint u64Hi(U64 a) {
                    return a.y;
                }
                U64 u64Add(U64 a, U64 b) {
                    uint carry;
                    uint lo = uaddCarry(a.x, b.x, carry);
                    return uvec2(lo, a.y + b.y + carry);
                }
                U64 u64Xor(U64 a, U64 b) {
                    return uvec2(a.x ^ b.x, a.y ^ b.y);
                }
                U64 u64Or(U64 a, U64 b) {
                    return uvec2(a.x | b.x, a.y | b.y);
                }
                U64 u64Shl(U64 a, uint n) {
                    if (n == 0u) return a;
                    if (n >= 32u) return uvec2(0u, a.x << (n - 32u));
                    return uvec2(a.x << n, (a.y << n) | (a.x >> (32u - n)));
                }
                U64 u64Shr(U64 a, uint n) {
                    if (n == 0u) return a;
                    if (n >= 32u) return uvec2(a.y >> (n - 32u), 0u);
                    return uvec2((a.x >> n) | (a.y << (32u - n)), a.y >> n);
                }
                U64 u64Rotl(U64 a, uint n) {
                    if (n == 0u) return a;
                    return u64Or(u64Shl(a, n), u64Shr(a, 64u - n));
                }
                U64 u64Mul(U64 a, U64 b) {
                    uint hi, lo;
                    umulExtended(a.x, b.x, hi, lo);
                    return uvec2(lo, hi + a.x * b.y + a.y * b.x);
                }
                bool u64IsZero(U64 a) {
                    return (a.x | a.y) == 0u;
                }

                // --- Exact Minecraft 26.4 Xoroshiro128PlusPlus & WorldgenRandom ---
                struct XoroRng {
                    U64 lo;
                    U64 hi;
                };

                U64 xoroNextLong(inout XoroRng r) {
                    U64 s0 = r.lo;
                    U64 s1 = r.hi;
                    U64 res = u64Add(u64Rotl(u64Add(s0, s1), 17u), s0);
                    s1 = u64Xor(s1, s0);
                    r.lo = u64Xor(u64Xor(u64Rotl(s0, 49u), s1), u64Shl(s1, 21u));
                    r.hi = u64Rotl(s1, 28u);
                    return res;
                }

                // Exact RandomSupport.mixStafford13(long)
                U64 xoroMixStafford13(U64 z) {
                    z = u64Mul(u64Xor(z, u64Shr(z, 30u)), u64Make(0x1CE4E5B9u, 0xBF58476Du));
                    z = u64Mul(u64Xor(z, u64Shr(z, 27u)), u64Make(0x133111EBu, 0x94D049BBu));
                    return u64Xor(z, u64Shr(z, 31u));
                }

                // Exact XoroshiroRandomSource.setSeed(long) via RandomSupport.upgradeSeedTo128bit(long)
                XoroRng xoroFromSeed(U64 seed) {
                    U64 s0 = u64Xor(seed, u64Make(0xF3BCC909u, 0x6A09E667u));
                    U64 s1 = u64Add(s0, u64Make(0x7F4A7C15u, 0x9E3779B9u));
                    U64 lo = xoroMixStafford13(s0);
                    U64 hi = xoroMixStafford13(s1);
                    if (u64IsZero(u64Or(lo, hi))) {
                        lo = u64Make(0x7F4A7C15u, 0x9E3779B9u);
                        hi = u64Make(0xF3BCC909u, 0x6A09E667u);
                    }
                    return XoroRng(lo, hi);
                }

                // Exact WorldgenRandom(XoroshiroRandomSource) — extends LegacyRandomSource (BitRandomSource):
                // next(bits) = (int)(xoro.nextLong() >>> (64 - bits))
                uint wgrNextBits(inout XoroRng r, uint bits) {
                    return u64Lo(u64Shr(xoroNextLong(r), 64u - bits));
                }

                int wgrNextIntBound(inout XoroRng r, int bound) {
                    if (bound <= 0) return 0;
                    if ((bound & (bound - 1)) == 0) {
                        U64 prod = u64Mul(u64FromInt(bound), u64FromUint(wgrNextBits(r, 31u)));
                        return int(u64Lo(u64Shr(prod, 31u)));
                    }
                    int bits;
                    int val;
                    do {
                        bits = int(wgrNextBits(r, 31u));
                        val = bits % bound;
                    } while (bits - val + (bound - 1) < 0);
                    return val;
                }

                bool wgrNextBoolean(inout XoroRng r) {
                    return wgrNextBits(r, 1u) != 0u;
                }

                float wgrNextFloat(inout XoroRng r) {
                    return float(wgrNextBits(r, 24u)) * 5.960464477539063e-8;
                }

                float wgrNextDoubleAsFloat(inout XoroRng r) {
                    uint a = wgrNextBits(r, 26u);
                    uint b = wgrNextBits(r, 27u);
                    return float(a) * (1.0 / 67108864.0) + float(b) * (1.0 / 9007199254740992.0);
                }

                int wgrNextIntBetweenInclusive(inout XoroRng r, int minIncl, int maxIncl) {
                    if (maxIncl <= minIncl) {
                        return minIncl;
                    }
                    return minIncl + wgrNextIntBound(r, maxIncl - minIncl + 1);
                }

                """);

        sb.append("const U64 DET_WORLD_SEED = ").append(fmtU64(worldSeed)).append(";\n");
        sb.append("const U64 DET_DEC_SEED_A = ").append(fmtU64(decA)).append(";\n");
        sb.append("const U64 DET_DEC_SEED_B = ").append(fmtU64(decB)).append(";\n");
        sb.append("""
                U64 fastDecorationSeed(int minBlockX, int minBlockZ) {
                    return u64Xor(u64Add(u64Mul(u64FromInt(minBlockX), DET_DEC_SEED_A),
                                         u64Mul(u64FromInt(minBlockZ), DET_DEC_SEED_B)),
                                  DET_WORLD_SEED);
                }

                XoroRng wgrSetFeatureSeed(U64 decSeed, int featureIdx, int stepIdx) {
                    U64 s = u64Add(u64Add(decSeed, u64FromInt(featureIdx)), u64FromInt(10000 * stepIdx));
                    return xoroFromSeed(s);
                }

                """);
    }

    /** Formats a Java {@code long} as a constant GLSL {@code uvec2(lo, hi)} expression. */
    public static String fmtU64(long value) {
        int lo = (int) value;
        int hi = (int) (value >>> 32);
        return "uvec2(" + Integer.toUnsignedString(lo) + "u, " + Integer.toUnsignedString(hi) + "u)";
    }
}
