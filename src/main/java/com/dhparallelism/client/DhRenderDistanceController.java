package com.dhparallelism.client;

import com.dhparallelism.DhParallelismMod;
import com.dhparallelism.config.DhParallelismConfig;
import com.seibel.distanthorizons.api.enums.rendering.EDhApiTerrainVertexFormat;
import com.seibel.distanthorizons.api.interfaces.render.renderDef.AbstractDhApiRenderDefinition;
import com.seibel.distanthorizons.core.config.Config;
import com.seibel.distanthorizons.core.config.types.ConfigEntry;
import com.seibel.distanthorizons.core.dataObjects.render.bufferBuilding.LodQuadBuilder;
import com.seibel.distanthorizons.core.dependencyInjection.ModAccessorInjector;
import com.seibel.distanthorizons.core.wrapperInterfaces.modAccessor.IIrisAccessor;
import com.seibel.distanthorizons.coreapi.DependencyInjection.OverrideInjector;
import net.minecraft.ChatFormatting;
import net.minecraft.client.Minecraft;
import net.minecraft.network.chat.Component;

import java.util.Locale;

/**
 * Manages Distant Horizons render distance synchronization, stepped slider presets up to the
 * full Minecraft world border, and runtime Iris / Detail-8 renderer protection.
 *
 * <p>With DH 3.5+'s native indexed vertex format, LOD sections coarsen logarithmically up to
 * data detail 20 (covering the entire ±30,000,000-block world border in ~1,482 sections).
 * When Iris shaders (or any legacy Detail-8 renderer) are active, DH caps LOD coarsening at
 * detail 8, causing section count and VRAM usage to grow quadratically past ~4,096 chunks.
 * This controller caps the config slider and temporarily clamps DH's render distance while
 * shaders are active, then restores the player's saved distance automatically once shaders
 * are disabled.
 */
public final class DhRenderDistanceController {
    public static final int MIN_RENDER_DISTANCE_CHUNKS = 32;
    public static final int IRIS_SAFE_RENDER_DISTANCE_CHUNKS = DhParallelismConfig.IRIS_SAFE_RENDER_DISTANCE_CHUNKS;
    public static final int MAX_RENDER_DISTANCE_CHUNKS = 1_875_000;

    private static final String API_OVERRIDE_USER = "DH Parallelism";

    /** Stepped logarithmic slider stops from 32 chunks up to the ±30M-block world border. */
    public static final int[] FULL_SLIDER_PRESETS = {
            32, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096,
            6144, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576, 1875000
    };

    /** Stepped slider stops safe while Iris shaders / Detail-8 renderer is active. */
    public static final int[] IRIS_SLIDER_PRESETS = {
            32, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096
    };

    private static volatile boolean irisClampActive = false;
    private static volatile boolean usedFallbackTrueSet = false;
    private static volatile int clampedFromChunks = -1;

    private DhRenderDistanceController() {
    }

    /** Returns true if Iris is loaded and a shader pack is currently active. */
    public static boolean isIrisShaderActive() {
        try {
            IIrisAccessor iris = ModAccessorInjector.INSTANCE.get(IIrisAccessor.class);
            return iris != null && iris.isShaderPackInUse();
        } catch (Throwable ignored) {
            return false;
        }
    }

    /**
     * Returns the maximum data detail level currently renderable by Distant Horizons' active
     * terrain vertex format (20 for native indexed format, 8 for Iris / legacy formats).
     */
    public static int getActiveMaxRenderableDetailLevel() {
        try {
            AbstractDhApiRenderDefinition renderDef = OverrideInjector.INSTANCE.get(AbstractDhApiRenderDefinition.class);
            if (renderDef != null) {
                EDhApiTerrainVertexFormat fmt = renderDef.getTerrainVertexFormat();
                if (fmt != null) {
                    int quadCap = LodQuadBuilder.getLowestRenderableDetailLevel(fmt);
                    int treeCap = (fmt == EDhApiTerrainVertexFormat.INDEXED_POS_TEXTURE_SIZE_COLORS_OFFSET_BLOCK_MATERIAL_META)
                            ? DhParallelismConfig.MAX_SUPPORTED_DETAIL_LEVEL
                            : 8;
                    return Math.min(quadCap, treeCap);
                }
            }
        } catch (Throwable ignored) {
        }
        return isIrisShaderActive() ? 8 : DhParallelismConfig.MAX_SUPPORTED_DETAIL_LEVEL;
    }

    /**
     * Returns true when Iris shaders or any non-indexed Detail-8-capped renderer is active,
     * meaning render distances above {@link #IRIS_SAFE_RENDER_DISTANCE_CHUNKS} would cause
     * quadratic section / VRAM growth.
     */
    public static boolean isDetail8Limited() {
        return isIrisShaderActive() || getActiveMaxRenderableDetailLevel() <= 8;
    }

    /** Returns the slider presets allowed for the current renderer state. */
    public static int[] getActivePresets() {
        return isDetail8Limited() ? IRIS_SLIDER_PRESETS : FULL_SLIDER_PRESETS;
    }

    /** Returns the effective DH render distance currently in use (including any API override). */
    public static int getEffectiveRenderDistanceChunks() {
        try {
            Integer val = Config.Client.Advanced.Graphics.Quality.lodChunkRenderDistanceRadius.get();
            return val != null ? Math.max(MIN_RENDER_DISTANCE_CHUNKS, val) : 256;
        } catch (Throwable ignored) {
            return 256;
        }
    }

    /** Returns DH's saved (non-API-overridden) render distance. */
    public static int getTrueRenderDistanceChunks() {
        try {
            Integer val = Config.Client.Advanced.Graphics.Quality.lodChunkRenderDistanceRadius.getTrueValue();
            return val != null ? Math.max(MIN_RENDER_DISTANCE_CHUNKS, val) : 256;
        } catch (Throwable ignored) {
            return getEffectiveRenderDistanceChunks();
        }
    }

    /**
     * Returns the player's unclamped render distance if a temporary Iris clamp is currently active,
     * or {@code -1} otherwise.
     */
    public static int getClampedFromChunks() {
        return irisClampActive ? clampedFromChunks : -1;
    }

    /**
     * Applies a user-selected render distance from the Parallelism config slider directly to
     * Distant Horizons, respecting the active Iris / Detail-8 safety ceiling.
     */
    public static int setUserRenderDistanceChunks(int requestedChunks) {
        int maxAllowed = isDetail8Limited() ? IRIS_SAFE_RENDER_DISTANCE_CHUNKS : MAX_RENDER_DISTANCE_CHUNKS;
        int clamped = Math.max(MIN_RENDER_DISTANCE_CHUNKS, Math.min(maxAllowed, requestedChunks));
        try {
            ConfigEntry<Integer> entry = Config.Client.Advanced.Graphics.Quality.lodChunkRenderDistanceRadius;
            // If the player explicitly picked a value inside the safe range, release any prior
            // temporary Iris clamp so their new choice takes effect permanently.
            if (irisClampActive && clamped < IRIS_SAFE_RENDER_DISTANCE_CHUNKS) {
                clearOurApiOverride(entry);
                irisClampActive = false;
                usedFallbackTrueSet = false;
                clampedFromChunks = -1;
            } else if (!isDetail8Limited() && irisClampActive) {
                clearOurApiOverride(entry);
                irisClampActive = false;
                usedFallbackTrueSet = false;
                clampedFromChunks = -1;
            }
            // When still Iris-clamped at exactly 4,096 (e.g. user opened config and clicked Done
            // without lowering below 4,096), preserve their saved true RD so turning shaders off
            // still restores it!
            if (irisClampActive && clamped == IRIS_SAFE_RENDER_DISTANCE_CHUNKS
                    && clampedFromChunks > IRIS_SAFE_RENDER_DISTANCE_CHUNKS) {
                return IRIS_SAFE_RENDER_DISTANCE_CHUNKS;
            }
            entry.set(clamped);
        } catch (Throwable t) {
            DhParallelismMod.LOGGER.warn("Failed to update Distant Horizons render distance to {}", clamped, t);
        }
        return clamped;
    }

    /**
     * Periodic client tick guard (called ~1x/sec):
     * <ul>
     *   <li>If Iris shaders (or a Detail-8 renderer) become active while DH render distance exceeds
     *       {@link #IRIS_SAFE_RENDER_DISTANCE_CHUNKS}, temporarily clamps DH to 4,096 chunks and
     *       prints a one-time warning in chat.</li>
     *   <li>Once shaders are disabled again, automatically restores the player's original render
     *       distance.</li>
     * </ul>
     */
    public static void enforceIrisGuardTick(Minecraft mc) {
        ConfigEntry<Integer> entry;
        try {
            entry = Config.Client.Advanced.Graphics.Quality.lodChunkRenderDistanceRadius;
        } catch (Throwable ignored) {
            return;
        }
        if (entry == null) {
            return;
        }

        boolean limited = isDetail8Limited();
        if (limited) {
            int effective = getEffectiveRenderDistanceChunks();
            if (effective > IRIS_SAFE_RENDER_DISTANCE_CHUNKS) {
                int original = Math.max(effective, getTrueRenderDistanceChunks());
                boolean applied = applyTemporaryClamp(entry, original);
                if (applied) {
                    DhParallelismMod.LOGGER.info(
                            "Temporarily clamped Distant Horizons render distance from {} to {} chunks while Iris shaders / Detail-8 renderer is active",
                            original, IRIS_SAFE_RENDER_DISTANCE_CHUNKS);
                    if (mc != null) {
                        Component msg = Component.translatable(
                                "dhparallelism.rd.iris_clamped",
                                formatChunksNumber(original),
                                formatChunksNumber(IRIS_SAFE_RENDER_DISTANCE_CHUNKS)
                        ).withStyle(ChatFormatting.YELLOW);
                        mc.execute(() -> {
                            if (mc.player != null) {
                                mc.player.sendSystemMessage(msg);
                            }
                        });
                    }
                }
            }
        } else if (irisClampActive) {
            int restoreTarget = clampedFromChunks;
            boolean usedFallback = usedFallbackTrueSet;
            irisClampActive = false;
            usedFallbackTrueSet = false;
            clampedFromChunks = -1;

            try {
                if (usedFallback) {
                    // Only restore if the user didn't manually change RD to something else
                    if (getTrueRenderDistanceChunks() == IRIS_SAFE_RENDER_DISTANCE_CHUNKS
                            && restoreTarget > IRIS_SAFE_RENDER_DISTANCE_CHUNKS) {
                        entry.set(restoreTarget);
                    }
                } else {
                    clearOurApiOverride(entry);
                }
                DhParallelismMod.LOGGER.info(
                        "Restored Distant Horizons render distance to {} chunks after Iris shaders / Detail-8 renderer disabled",
                        getEffectiveRenderDistanceChunks());
            } catch (Throwable t) {
                DhParallelismMod.LOGGER.warn("Failed to restore Distant Horizons render distance after shader disable", t);
            }
        }
    }

    private static boolean applyTemporaryClamp(ConfigEntry<Integer> entry, int originalChunks) {
        try {
            entry.setApiValue(IRIS_SAFE_RENDER_DISTANCE_CHUNKS, API_OVERRIDE_USER);
            if (getEffectiveRenderDistanceChunks() <= IRIS_SAFE_RENDER_DISTANCE_CHUNKS) {
                irisClampActive = true;
                usedFallbackTrueSet = false;
                clampedFromChunks = originalChunks;
                return true;
            }
            // Fallback when the player disabled DH's allowApiOverride setting
            clearOurApiOverride(entry);
            entry.set(IRIS_SAFE_RENDER_DISTANCE_CHUNKS);
            irisClampActive = true;
            usedFallbackTrueSet = true;
            clampedFromChunks = originalChunks;
            return true;
        } catch (Throwable t) {
            DhParallelismMod.LOGGER.warn("Failed to apply Iris render distance clamp", t);
            return false;
        }
    }

    private static void clearOurApiOverride(ConfigEntry<Integer> entry) {
        try {
            if (API_OVERRIDE_USER.equals(entry.getApiUser())) {
                entry.setApiValue(null, null);
            }
        } catch (Throwable ignored) {
        }
    }

    /** Finds the index in {@code presets} closest to {@code chunks} on a log scale. */
    public static int closestPresetIndex(int[] presets, int chunks) {
        if (presets.length <= 1 || chunks <= presets[0]) {
            return 0;
        }
        int last = presets.length - 1;
        if (chunks >= presets[last]) {
            return last;
        }
        double logTarget = Math.log(chunks);
        int bestIdx = 0;
        double bestDist = Double.POSITIVE_INFINITY;
        for (int i = 0; i < presets.length; i++) {
            double dist = Math.abs(Math.log(presets[i]) - logTarget);
            if (dist < bestDist) {
                bestDist = dist;
                bestIdx = i;
            }
        }
        return bestIdx;
    }

    /** Maps a normalized slider value {@code [0.0, 1.0]} to a discrete preset value. */
    public static int presetFromSliderValue(int[] presets, double sliderValue) {
        if (presets.length == 0) {
            return 256;
        }
        double clamped = Math.max(0.0, Math.min(1.0, sliderValue));
        int idx = (int) Math.round(clamped * (presets.length - 1));
        return presets[Math.max(0, Math.min(presets.length - 1, idx))];
    }

    /** Maps a preset index to a normalized slider value {@code [0.0, 1.0]}. */
    public static double sliderValueFromIndex(int[] presets, int index) {
        if (presets.length <= 1) {
            return 0.0;
        }
        return (double) Math.max(0, Math.min(presets.length - 1, index)) / (double) (presets.length - 1);
    }

    public static String formatChunksNumber(int chunks) {
        return String.format(Locale.ROOT, "%,d", chunks);
    }
}
