package com.dhparallelism.config;

import com.dhparallelism.DhParallelismMod;
import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import net.fabricmc.loader.api.FabricLoader;

import java.io.Reader;
import java.io.Writer;
import java.nio.file.Files;
import java.nio.file.Path;

public final class DhParallelismConfig {
    private static final Gson GSON = new GsonBuilder().setPrettyPrinting().create();
    private static final String FILE_NAME = "dh-parallelism.json";

    public static final int CURRENT_CONFIG_VERSION = 14;
    /**
     * Distant Horizons 3.5+ supports data detail levels up to 20 (section detail 26) with its
     * native indexed vertex format, covering the entire ±30M-block world border logarithmically.
     */
    public static final int MAX_SUPPORTED_DETAIL_LEVEL = 20;
    /** Vertical 3D density march step in blocks before linear zero-crossing refinement. */
    public static final int VERTICAL_SAMPLE_STEP = 4;
    /** Number of concurrent Vulkan compute execution slots in the ring buffer. */
    public static final int COMPUTE_SLOTS = 8;
    /** Maximum RLE vertical layers emitted per column. */
    public static final int MAX_RUNS_PER_COLUMN = 16;
    /**
     * Safe maximum DH render distance (in chunks) while Iris shaders or another Detail-8-capped
     * renderer is active (beyond 4,096 chunks, Detail-8 section count grows quadratically O(R^2)).
     */
    public static final int IRIS_SAFE_RENDER_DISTANCE_CHUNKS = 4096;

    /**
     * Used to migrate old config files when defaults change. Do not edit.
     * Defaults to 0 so files written before this field existed are detected as old.
     */
    public int configVersion = 0;
    public volatile boolean enabled = true;
    /** -1 = auto-select best discrete GPU, otherwise explicit Vulkan physical device index (JSON-only). */
    public volatile int preferredGpuIndex = -1;
    /**
     * Frame-friendly GPU pacing preset (paired with the automatic Frame-Time Governor except in UNLIMITED).
     * Duty percentages are Vulkan compute share (sized to leave headroom for Minecraft + DH OpenGL rendering):
     *  - "SMOOTH":    20% Vulkan duty cycle, max 2 tiles/dispatch (~50-55% total GPU)
     *  - "BALANCED":  35% Vulkan duty cycle, max 4 tiles/dispatch (~65-70% total GPU, default)
     *  - "FAST":      65% Vulkan duty cycle, max 8 tiles/dispatch (~90-95% total GPU)
     *  - "UNLIMITED": 100% Vulkan duty cycle, max 16 tiles/dispatch, governor bypassed
     */
    public volatile String gpuThrottleMode = "BALANCED";
    /**
     * Memory ceiling (in MB) for the in-memory LZ4-compressed Virtual LOD section cache
     * (default = 256 MB, clamped 64..2048 MB).
     */
    public volatile int virtualLodCacheMemoryMb = 256;
    /**
     * Lazy / zoom-aware Detail-0 LOD radius in chunks (default = 16):
     *  - {@code > 0}: generate 1x1 block Detail-0 LODs only within this chunk radius OR when
     *    the player zooms into a distant section (spyglass / zoom mods).
     *  - {@code 0}: Zoom / Near-Real-Chunks Only (defers all distant Detail-0 until zoomed in).
     *  - {@code -1}: DH Default (no Detail-0 distance clamping).
     */
    public volatile int lazyDetail0RadiusChunks = 16;
    /** Show the auto-fading top-right GPU shader compile & LOD streaming progress HUD card. */
    public volatile boolean showProgressHud = true;
    /** Check GitHub once per launch for newer DH Parallelism releases and notify in chat. */
    public volatile boolean checkForUpdates = true;
    /**
     * Enables client-side GPU LOD streaming on multiplayer servers that do not have Distant Horizons
     * installed, after the player enters and verifies the world seed via /dhparallelism seed <seed>.
     */
    public volatile boolean enableMultiplayerSeedGen = true;

    // ---- Visual & Structure Feature Toggles ----

    /** Generate deterministic biome-accurate 3D trees, giant mushrooms, cacti, and Nether fungi on the GPU. */
    public volatile boolean enableProceduralTrees = true;
    /** Generate deterministic 3D Frozen Ocean icebergs and Ice Spikes spires on the GPU. */
    public volatile boolean enableProceduralIceFeatures = true;
    /** Freeze cold water to ice and place snow layers on GPU LODs using exact vanilla Biome temperature noise. */
    public volatile boolean enableSnowAndIce = true;
    /** Generate biome-matched surface & underwater foliage on fine GPU LODs. */
    public volatile boolean enableSurfaceFoliage = true;
    /** Generate deterministic seed-accurate surface lava lakes and Basalt Deltas lava/magma puddles (Detail 0..2). */
    public volatile boolean enableSurfaceLakes = true;
    /** Carve major surface-breaking ravines / canyons (CanyonWorldCarver) on GPU LODs (Detail 0..2). */
    public volatile boolean enableSurfaceRavines = true;
    /** Generate seed-accurate Overworld landmarks (Ocean Monuments, Mansions, Temples, Outposts). */
    public volatile boolean enableOverworldStructures = true;
    /** Generate seed-accurate Overworld Villages on GPU LODs. */
    public volatile boolean enableVillageStructures = true;
    /** Generate seed-accurate Nether Fortresses & Bastion Remnants on GPU LODs in The Nether. */
    public volatile boolean enableNetherStructures = true;
    /** Generate exact seed-accurate End Cities & floating End Ships on GPU LODs in The End. */
    public volatile boolean enableEndStructures = true;

    public void clamp() {
        virtualLodCacheMemoryMb = Math.max(64, Math.min(2048, virtualLodCacheMemoryMb));
        if (lazyDetail0RadiusChunks < 0) {
            lazyDetail0RadiusChunks = -1;
        } else {
            lazyDetail0RadiusChunks = Math.min(128, lazyDetail0RadiusChunks);
        }
        String mode = gpuThrottleMode;
        if (mode == null
                || (!mode.equals("SMOOTH")
                && !mode.equals("BALANCED")
                && !mode.equals("FAST")
                && !mode.equals("UNLIMITED"))) {
            gpuThrottleMode = "BALANCED";
        }
    }

    public int getThrottleDutyCyclePercent() {
        String mode = gpuThrottleMode;
        return switch (mode != null ? mode : "BALANCED") {
            case "SMOOTH" -> 20;
            case "FAST" -> 65;
            case "UNLIMITED" -> 100;
            default -> 35; // BALANCED
        };
    }

    public int getThrottleMaxBatchTiles() {
        String mode = gpuThrottleMode;
        return switch (mode != null ? mode : "BALANCED") {
            case "SMOOTH" -> 2;
            case "FAST" -> 8;
            case "UNLIMITED" -> 16;
            default -> 4; // BALANCED
        };
    }

    public long getThrottleMinCooldownMs() {
        String mode = gpuThrottleMode;
        return switch (mode != null ? mode : "BALANCED") {
            case "SMOOTH" -> 2L;
            case "BALANCED" -> 1L;
            default -> 0L;
        };
    }

    public boolean isGpuThrottled() {
        return getThrottleDutyCyclePercent() < 100;
    }

    /** Returns the active LandmarkStructureCompiler family enable bitmask for this config. */
    public int getLandmarkFamilyMask() {
        int mask = 0;
        if (enableOverworldStructures) mask |= com.dhparallelism.compiler.LandmarkStructureCompiler.MASK_OVERWORLD_LANDMARKS;
        if (enableVillageStructures)   mask |= com.dhparallelism.compiler.LandmarkStructureCompiler.MASK_VILLAGES;
        if (enableNetherStructures)    mask |= com.dhparallelism.compiler.LandmarkStructureCompiler.MASK_NETHER_LANDMARKS;
        if (enableEndStructures)       mask |= com.dhparallelism.compiler.LandmarkStructureCompiler.MASK_END_LANDMARKS;
        return mask;
    }

    /**
     * Upgrades config files written by older versions. Returns true if anything changed.
     */
    public boolean migrate() {
        if (configVersion == CURRENT_CONFIG_VERSION) {
            return false;
        }
        if (configVersion < 5) {
            enableProceduralTrees = true;
            enableSnowAndIce = true;
        }
        if (configVersion < 6) {
            gpuThrottleMode = "BALANCED";
            lazyDetail0RadiusChunks = 16;
        }
        if (configVersion < 7) {
            enableSurfaceFoliage = true;
        }
        if (configVersion < 8 && virtualLodCacheMemoryMb <= 0) {
            virtualLodCacheMemoryMb = 256;
        }
        if (configVersion < 10) {
            enableOverworldStructures = true;
            enableVillageStructures = true;
            enableNetherStructures = true;
        }
        if (configVersion < 11) {
            enableSurfaceLakes = true;
            enableSurfaceRavines = true;
        }
        if (configVersion < 14) {
            showProgressHud = true;
        }
        configVersion = CURRENT_CONFIG_VERSION;
        return true;
    }

    public static DhParallelismConfig load() {
        Path configPath;
        try {
            configPath = FabricLoader.getInstance().getConfigDir().resolve(FILE_NAME);
        } catch (Throwable ignored) {
            DhParallelismConfig cfg = new DhParallelismConfig();
            cfg.clamp();
            return cfg;
        }

        if (Files.exists(configPath)) {
            try (Reader reader = Files.newBufferedReader(configPath)) {
                DhParallelismConfig loaded = GSON.fromJson(reader, DhParallelismConfig.class);
                if (loaded != null) {
                    boolean migrated = loaded.migrate();
                    loaded.clamp();
                    if (migrated) {
                        loaded.save();
                    }
                    return loaded;
                }
            } catch (Exception e) {
                DhParallelismMod.LOGGER.warn("Failed to read {}, using defaults: {}", configPath, e.getMessage());
            }
        }

        DhParallelismConfig defaults = new DhParallelismConfig();
        defaults.configVersion = CURRENT_CONFIG_VERSION;
        defaults.clamp();
        defaults.save();
        return defaults;
    }

    public void save() {
        try {
            Path configPath = FabricLoader.getInstance().getConfigDir().resolve(FILE_NAME);
            Files.createDirectories(configPath.getParent());
            try (Writer writer = Files.newBufferedWriter(configPath)) {
                GSON.toJson(this, writer);
            }
        } catch (Throwable e) {
            DhParallelismMod.LOGGER.warn("Failed to write config {}: {}", FILE_NAME, e.getMessage());
        }
    }
}
