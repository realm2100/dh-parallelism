package com.dhparallelism.config;

import com.dhparallelism.DhParallelismMod;
import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import net.fabricmc.loader.api.FabricLoader;

import java.io.IOException;
import java.io.Reader;
import java.io.Writer;
import java.nio.file.Files;
import java.nio.file.Path;

public final class DhParallelismConfig {
    private static final Gson GSON = new GsonBuilder().setPrettyPrinting().create();
    private static final String FILE_NAME = "dh-parallelism.json";

    public static final int CURRENT_CONFIG_VERSION = 7;
    /** Distant Horizons' own generator supports data detail levels up to 12; match it. */
    public static final int MAX_SUPPORTED_DETAIL_LEVEL = 12;

    /**
     * Used to migrate old config files when defaults change. Do not edit.
     * Defaults to 0 so files written before this field existed are detected as old (Gson runs
     * the no-arg constructor, so a non-zero initializer would mask them).
     */
    public int configVersion = 0;
    public boolean enabled = true;
    /** -1 = auto-select best discrete GPU, otherwise explicit Vulkan physical device index. */
    public int preferredGpuIndex = -1;
    /**
     * Largest DH data detail level generated directly on the GPU (0 = 1 block per column, 4 = 16 blocks,
     * 8 = 256 blocks, 12 = 4096 blocks). Sections coarser than this are split by DH into 4^n finer
     * sections and downsampled on the CPU, which is very slow at large render distances.
     */
    public int maxDetailLevel = MAX_SUPPORTED_DETAIL_LEVEL;
    /**
     * When true, forces Distant Horizons to generate every LOD at full 1x1 block precision (detail 0)
     * upfront and downsample upward instead of generating coarse distant LODs on-demand when zooming in.
     * Default is false (fast distance-scaled LODs).
     */
    public boolean forceDetail0Everywhere = false;
    /**
     * Lazy / zoom-aware Detail-0 LOD radius in chunks (default = 16):
     *  - {@code > 0}: generate 1x1 block Detail-0 LODs only within this chunk radius OR when
     *    the player zooms into a distant section (spyglass / zoom mods). Beyond this radius, LODs stay
     *    at ultra-fast Detail 1+ until approached or zoomed in.
     *  - {@code 0}: Zoom / Near-Real-Chunks Only (defers all distant Detail-0 generation until zoomed in).
     *  - {@code -1}: DH Default (no Detail-0 distance clamping).
     * Ignored when {@link #forceDetail0Everywhere} is true.
     */
    public int lazyDetail0RadiusChunks = 16;
    /**
     * Enables client-side GPU LOD generation on multiplayer servers that do not have Distant Horizons
     * installed, after the player enters and verifies the world seed via /dhparallelism seed <seed>.
     */
    public boolean enableMultiplayerSeedGen = true;
    /**
     * Extra radius in chunks to pre-generate beyond Distant Horizons' current render distance when
     * DH's CPU queues are idle (0 = disabled, default = 32 chunks).
     * Automatically disabled when DH's render distance exceeds highRenderDistanceWarningThreshold.
     */
    public int lookaheadBufferChunks = 32;
    /**
     * Distant Horizons render distance (in chunks) above which DH Parallelism displays a warning in chat
     * and disables extra lookahead pre-generation to avoid excessive VRAM/disk usage (default = 512).
     */
    public int highRenderDistanceWarningThreshold = 512;
    /** Vertical sampling step in blocks before linear surface refinement (1, 2, or 4). */
    public int verticalSampleStep = 4;
    /** Number of concurrent Vulkan compute execution slots (ring buffer of command/staging buffers). */
    public int computeSlots = 8;
    /**
     * Frame-friendly GPU & CPU feed-rate throttle preset so background LOD generation never chokes
     * Minecraft's render frames or pegs the CPU via DH's meshing/SQLite workers:
     *  - "SMOOTH":    ~25% GPU duty cycle, max 2 tiles/dispatch, tight DH CPU backpressure
     *  - "BALANCED":  ~45% GPU duty cycle, max 4 tiles/dispatch, balanced DH CPU backpressure (default)
     *  - "FAST":      ~75% GPU duty cycle, max 8 tiles/dispatch, relaxed DH CPU backpressure
     *  - "UNLIMITED": 100% GPU duty cycle, max 16 tiles/dispatch, no backpressure (max pre-gen / benchmarks)
     */
    public String gpuThrottleMode = "BALANCED";
    /**
     * Automatically paces GPU LOD dispatches when Distant Horizons' downstream CPU workers
     * (meshing, SQLite saving, parent downsampling) are backed up, preventing 100% CPU spikes.
     * Ignored in UNLIMITED throttle mode.
     */
    public boolean dhCpuBackpressure = true;
    /** Maximum RLE vertical layers emitted per column (must be >= 4 and <= 32). */
    public int maxRunsPerColumn = 16;
    /** Compile and evaluate Minecraft MaterialRules (grass/sand/snow/terracotta/deepslate/bedrock) on GPU. */
    public boolean enableMaterialRules = true;
    /**
     * When false (default, "fast" mode): runs 100% on the Vulkan GPU for all detail levels 0..12
     * (~10k-12k chunks/s at detail 0, up to ~2M chunks/s at detail 4) with 99.2% exact biomes,
     * exact vanilla snow/frozen-ocean rules, GPU 3D icebergs, GPU 3D biome trees, and full lighting.
     * When true ("parity" mode): delegates detail 0 to DH's real chunk pipeline (GPU StepBiomes +
     * GPU StepTerrain + CPU surface-only StepFeatures + DhLightingEngine) for 100% vanilla parity.
     * Switchable in-game via /dhparallelism mode fast|parity.
     */
    public boolean parityMode = false;
    /**
     * When true (default), offloads Distant Horizons' heavy CPU noise stages (StepBiomes + StepTerrain)
     * during parity-mode detail-0 chunk generation to the Vulkan GPU while running real vanilla StepFeatures.
     */
    public boolean gpuAccelerateChunkSteps = true;
    /**
     * When true (default), skips purely subterranean features (buried ores, geodes, dungeons, dripstone,
     * glow lichen, sculk, cave springs) ONLY inside Distant Horizons' temporary LOD chunks (never touching
     * real saved Minecraft chunks).
     */
    public boolean skipInvisibleUndergroundFeatures = true;
    /** Fill air below seaLevel with the dimension's default fluid (water in Overworld, lava in Nether). */
    public boolean enableSeaLevelFluid = true;
    /**
     * Generate deterministic biome-accurate 3D trees, giant mushrooms, cacti, and Nether fungi on the GPU.
     */
    public boolean enableProceduralTrees = true;
    /**
     * Generate deterministic 3D Frozen Ocean icebergs and Ice Spikes spires on the GPU.
     * Can be toggled OFF independently if you prefer flat ice biomes until real chunks load.
     */
    public boolean enableProceduralIceFeatures = true;
    /** Freeze cold water to ice and place snow layers on GPU LODs using exact vanilla Biome temperature noise. */
    public boolean enableSnowAndIce = true;
    /**
     * Generate biome-matched surface foliage (bamboo stalks, riverbank sugar cane, grass, ferns, flowers,
     * pink petals, dead bushes, and Nether roots) on fine GPU LODs.
     */
    public boolean enableSurfaceFoliage = true;
    /**
     * Independent DH Parallelism progress indicator (decoupled from Distant Horizons' own progress setting):
     * "HUD" (default, auto-fading top-right card), "ACTIONBAR", "CHAT", "LOG", or "OFF".
     */
    public String progressDisplayMode = "HUD";
    /** Enable Distant Horizons API setter validation (slower CPU ingestion, useful for debugging). */
    public boolean runDhApiValidation = false;
    /** Dump generated GLSL shaders to config/dh-parallelism-shaders/ for inspection. */
    public boolean dumpGeneratedShaders = false;

    public void clamp() {
        maxDetailLevel = Math.max(0, Math.min(MAX_SUPPORTED_DETAIL_LEVEL, maxDetailLevel));
        if (verticalSampleStep != 1 && verticalSampleStep != 2 && verticalSampleStep != 4 && verticalSampleStep != 8) {
            verticalSampleStep = 4;
        }
        computeSlots = Math.max(1, Math.min(16, computeSlots));
        maxRunsPerColumn = Math.max(4, Math.min(32, maxRunsPerColumn));
        lookaheadBufferChunks = Math.max(0, Math.min(256, lookaheadBufferChunks));
        highRenderDistanceWarningThreshold = Math.max(128, Math.min(2048, highRenderDistanceWarningThreshold));
        if (lazyDetail0RadiusChunks < 0) {
            lazyDetail0RadiusChunks = -1;
        } else {
            lazyDetail0RadiusChunks = Math.min(128, lazyDetail0RadiusChunks);
        }
        if (progressDisplayMode == null
                || (!progressDisplayMode.equals("HUD")
                && !progressDisplayMode.equals("ACTIONBAR")
                && !progressDisplayMode.equals("CHAT")
                && !progressDisplayMode.equals("LOG")
                && !progressDisplayMode.equals("OFF"))) {
            progressDisplayMode = "HUD";
        }
        if (gpuThrottleMode == null
                || (!gpuThrottleMode.equals("SMOOTH")
                && !gpuThrottleMode.equals("BALANCED")
                && !gpuThrottleMode.equals("FAST")
                && !gpuThrottleMode.equals("UNLIMITED"))) {
            gpuThrottleMode = "BALANCED";
        }
    }

    public int getThrottleDutyCyclePercent() {
        return switch (gpuThrottleMode != null ? gpuThrottleMode : "BALANCED") {
            case "SMOOTH" -> 30;
            case "FAST" -> 85;
            case "UNLIMITED" -> 100;
            default -> 60; // BALANCED
        };
    }

    public int getThrottleMaxBatchTiles() {
        return switch (gpuThrottleMode != null ? gpuThrottleMode : "BALANCED") {
            case "SMOOTH" -> 4;
            case "FAST" -> 12;
            case "UNLIMITED" -> 16;
            default -> 8; // BALANCED
        };
    }

    public long getThrottleMinCooldownMs() {
        return switch (gpuThrottleMode != null ? gpuThrottleMode : "BALANCED") {
            case "SMOOTH" -> 4L;
            case "BALANCED" -> 1L;
            default -> 0L;
        };
    }

    /** Maximum concurrent DH WorldGenerationQueue sections kept in flight for the GPU batcher. */
    public int getMaxInFlightDhTasks() {
        return switch (gpuThrottleMode != null ? gpuThrottleMode : "BALANCED") {
            case "SMOOTH" -> 16;
            case "FAST" -> 40;
            case "UNLIMITED" -> 48;
            default -> 32; // BALANCED
        };
    }

    /** Retrieval queue floor for DH's GeneratedFullDataSourceProvider so save/meshing queues don't balloon. */
    public int getDhQueueFloor() {
        return switch (gpuThrottleMode != null ? gpuThrottleMode : "BALANCED") {
            case "SMOOTH" -> 64;
            case "FAST" -> 192;
            case "UNLIMITED" -> 256;
            default -> 128; // BALANCED
        };
    }

    /** High-water backlog ceiling across DH's CPU FileHandler + UpdatePropagator (+ extreme RenderLoading excess). */
    public int getDhCpuBacklogLimit() {
        return switch (gpuThrottleMode != null ? gpuThrottleMode : "BALANCED") {
            case "SMOOTH" -> 64;
            case "FAST" -> 320;
            case "UNLIMITED" -> Integer.MAX_VALUE;
            default -> 160; // BALANCED
        };
    }

    public boolean isGpuThrottled() {
        return getThrottleDutyCyclePercent() < 100;
    }

    /**
     * Upgrades config files written by older versions. Returns true if anything changed.
     * Files from before configVersion existed deserialize with configVersion = 0.
     */
    public boolean migrate() {
        if (configVersion == CURRENT_CONFIG_VERSION) {
            return false;
        }
        if (configVersion < 2 && maxDetailLevel == 4) {
            // 1.0.x/1.1.0 default of 4 forced DH to split far sections into thousands of tiny ones
            DhParallelismMod.LOGGER.info("Migrating dh-parallelism config: maxDetailLevel 4 -> {}", MAX_SUPPORTED_DETAIL_LEVEL);
            maxDetailLevel = MAX_SUPPORTED_DETAIL_LEVEL;
        }
        if (configVersion < 5) {
            // v5 defaults to full-GPU fast mode (~90%+ visual parity with fixed 19-ary biomes,
            // exact vanilla snow/frozen-ocean rules, GPU 3D icebergs, and GPU 3D biome trees at 10k+ chunks/s)
            parityMode = false;
            gpuAccelerateChunkSteps = true;
            skipInvisibleUndergroundFeatures = true;
            enableProceduralTrees = true;
            enableSnowAndIce = true;
        }
        if (configVersion < 6) {
            // v6 adds frame-friendly GPU throttling, DH CPU-queue backpressure, and lazy/zoom Detail-0 gating
            gpuThrottleMode = "BALANCED";
            dhCpuBackpressure = true;
            lazyDetail0RadiusChunks = 16;
            if (lookaheadBufferChunks == 64) {
                lookaheadBufferChunks = 32;
            }
        }
        if (configVersion < 7) {
            // v7 defaults progressDisplayMode to the auto-fading top-right HUD card and enables surface foliage
            enableSurfaceFoliage = true;
            if (progressDisplayMode == null || progressDisplayMode.equals("ACTIONBAR")) {
                progressDisplayMode = "HUD";
            }
        } else if (configVersion > CURRENT_CONFIG_VERSION) {
            // Cleanly normalize future configs back to current defaults
            dhCpuBackpressure = true;
            if (maxRunsPerColumn > 16) {
                maxRunsPerColumn = 16;
            }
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
