package com.dhparallelism.client;

import com.dhparallelism.DhParallelismMod;
import com.dhparallelism.config.DhParallelismConfig;
import com.dhparallelism.generator.WorldGeneratorManager;
import net.minecraft.ChatFormatting;
import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.components.Button;
import net.minecraft.client.gui.components.CycleButton;
import net.minecraft.client.gui.components.Tooltip;
import net.minecraft.client.gui.layouts.LinearLayout;
import net.minecraft.client.gui.screens.Screen;
import net.minecraft.client.gui.screens.options.OptionsSubScreen;
import net.minecraft.network.chat.CommonComponents;
import net.minecraft.network.chat.Component;

import java.util.List;

/**
 * Native Minecraft 26.4 in-game configuration screen for DH Parallelism (accessible via Mod Menu).
 * Allows switching between Fast 100%-GPU Mode and Full Parity Mode live without restarting.
 */
public final class DhParallelismConfigScreen extends OptionsSubScreen {
    private static final List<Integer> COMPUTE_SLOT_OPTIONS = List.of(2, 4, 8, 12, 16);
    private static final List<Integer> STEP_Y_OPTIONS = List.of(1, 2, 4, 8);
    private static final List<Integer> MAX_DETAIL_OPTIONS = List.of(4, 6, 8, 10, 12);
    private static final List<Integer> LAZY_DETAIL0_OPTIONS = List.of(0, 12, 16, 24, 32, 48, 64, -1);
    private static final List<Integer> LOOKAHEAD_OPTIONS = List.of(0, 16, 32, 64, 96, 128, 192, 256);
    private static final List<Integer> HIGH_RD_WARN_OPTIONS = List.of(256, 384, 512, 768, 1024);
    private static final List<String> PROGRESS_DISPLAY_OPTIONS = List.of("HUD", "ACTIONBAR", "CHAT", "LOG", "OFF");
    private static final List<String> GPU_THROTTLE_OPTIONS = List.of("SMOOTH", "BALANCED", "FAST", "UNLIMITED");

    private final DhParallelismConfig config;
    private CycleButton<Boolean> treesButton;
    private CycleButton<Boolean> iceFeaturesButton;
    private CycleButton<Boolean> snowButton;
    private CycleButton<Boolean> foliageButton;
    private CycleButton<Boolean> gpuChunkStepsButton;
    private CycleButton<Boolean> skipBuriedButton;
    private CycleButton<Integer> maxDetailButton;
    private CycleButton<Integer> lazyDetail0Button;

    public DhParallelismConfigScreen(Screen lastScreen) {
        super(lastScreen, Minecraft.getInstance().options, Component.literal("DH Parallelism Configuration"));
        WorldGeneratorManager manager = DhParallelismMod.getManager();
        this.config = manager != null ? manager.getConfig() : DhParallelismConfig.load();
    }

    @Override
    protected void addOptions() {
        WorldGeneratorManager manager = DhParallelismMod.getManager();
        String gpuSummary = manager != null ? manager.getGpuSummary() : "Initializes on world load";

        this.list.addHeader(Component.literal("General & Generation Mode").withStyle(ChatFormatting.GOLD));

        // Full-width Generation Mode selector (Fast GPU vs Full Parity)
        CycleButton<Boolean> modeButton = CycleButton.booleanBuilder(
                        Component.literal("Full Parity (Vanilla Detail 0)").withStyle(ChatFormatting.AQUA),
                        Component.literal("Fast GPU (~95% Parity, 10k+ ch/s)").withStyle(ChatFormatting.GREEN),
                        config.parityMode
                )
                .withTooltip(parity -> Tooltip.create(parity
                        ? Component.literal(
                        "Full Parity Mode: GPU generates distant LODs (detail 1..12) and accelerates StepBiomes + StepTerrain, while DH runs real vanilla detail-0 features (villages, monuments, exact trees, lighting).\nApplies immediately to newly generated LODs.")
                        : Component.literal(
                        "Fast 100%-GPU Mode (Recommended): GPU generates ALL LOD detail levels (0..12) at 10,000+ chunks/s with 99.2% exact biomes, sculpted 3D Frozen Ocean icebergs, 3D biome trees, snow/ice, and full lighting.\nApplies immediately to newly generated LODs.")))
                .create(0, 0, 310, 20, Component.literal("Mode"), (btn, parity) -> {
                    config.parityMode = parity;
                    config.enableProceduralTrees = !parity;
                    config.enableProceduralIceFeatures = !parity;
                    config.enableSurfaceFoliage = !parity;
                    config.enableSnowAndIce = true;
                    if (treesButton != null) {
                        treesButton.setValue(config.enableProceduralTrees);
                    }
                    if (iceFeaturesButton != null) {
                        iceFeaturesButton.setValue(config.enableProceduralIceFeatures);
                    }
                    if (foliageButton != null) {
                        foliageButton.setValue(config.enableSurfaceFoliage);
                    }
                    if (snowButton != null) {
                        snowButton.setValue(config.enableSnowAndIce);
                    }
                    saveAndNotify();
                });
        this.list.addBig(modeButton);

        CycleButton<Boolean> enabledButton = CycleButton.onOffBuilder(config.enabled)
                .withTooltip(v -> Tooltip.create(Component.literal(
                        "Master switch for Vulkan GPU LOD world generation. Turn OFF to fall back to vanilla Distant Horizons CPU generation.")))
                .create(0, 0, 150, 20, Component.literal("GPU Generation"), (btn, val) -> {
                    config.enabled = val;
                    saveAndNotify();
                });

        String currentHud = PROGRESS_DISPLAY_OPTIONS.contains(config.progressDisplayMode)
                ? config.progressDisplayMode : "HUD";
        CycleButton<String> progressHudButton = CycleButton.<String>builder(
                        v -> Component.literal(switch (v) {
                            case "HUD" -> "HUD Card";
                            case "ACTIONBAR" -> "Actionbar";
                            case "CHAT" -> "Chat";
                            case "LOG" -> "Log Only";
                            default -> "OFF";
                        }), currentHud)
                .withValues(PROGRESS_DISPLAY_OPTIONS)
                .withTooltip(v -> Tooltip.create(Component.literal(
                        "Controls DH Parallelism's own GPU generation progress indicator completely independently of Distant Horizons' progress setting:\n• HUD Card (default): auto-fading top-right progress card\n• Actionbar / Chat / Log Only / OFF")))
                .create(0, 0, 150, 20, Component.literal("Progress HUD"), (btn, val) -> {
                    config.progressDisplayMode = val;
                    saveAndNotify();
                });
        this.list.addSmall(enabledButton, progressHudButton);

        Button gpuInfoButton = Button.builder(
                        Component.literal("Active Vulkan GPU: " + truncate(gpuSummary, 34)),
                        btn -> {}
                )
                .width(310)
                .tooltip(Tooltip.create(Component.literal("Detected Vulkan Compute Device:\n" + gpuSummary)))
                .build();
        gpuInfoButton.active = false;
        this.list.addBig(gpuInfoButton);

        this.list.addHeader(Component.literal("GPU Surface & Visual Features").withStyle(ChatFormatting.GOLD));

        this.treesButton = CycleButton.onOffBuilder(config.enableProceduralTrees)
                .withTooltip(v -> Tooltip.create(Component.literal(
                        "Generates 3D biome-matched trees, cacti, giant mushrooms, and Nether fungi (with canopy shading) on the GPU.\nApplies immediately to newly generated LODs.")))
                .create(0, 0, 150, 20, Component.literal("3D Trees"), (btn, val) -> {
                    config.enableProceduralTrees = val;
                    saveAndNotify();
                });

        this.iceFeaturesButton = CycleButton.onOffBuilder(config.enableProceduralIceFeatures)
                .withTooltip(v -> Tooltip.create(Component.literal(
                        "Generates procedural 3D Frozen Ocean icebergs and Ice Spikes spires on the GPU.\nTurn OFF if you prefer clean flat ice/snow surfaces until real chunks load.\nApplies immediately to newly generated LODs.")))
                .create(0, 0, 150, 20, Component.literal("Icebergs & Spikes"), (btn, val) -> {
                    config.enableProceduralIceFeatures = val;
                    saveAndNotify();
                });
        this.list.addSmall(this.treesButton, this.iceFeaturesButton);

        this.snowButton = CycleButton.onOffBuilder(config.enableSnowAndIce)
                .withTooltip(v -> Tooltip.create(Component.literal(
                        "Applies exact Minecraft height-adjusted biome temperature, precipitation, snow layers, and sea-level ice floes on the GPU.\nApplies immediately to newly generated LODs.")))
                .create(0, 0, 150, 20, Component.literal("Snow & Ice"), (btn, val) -> {
                    config.enableSnowAndIce = val;
                    saveAndNotify();
                });

        CycleButton<Boolean> materialRulesButton = CycleButton.onOffBuilder(config.enableMaterialRules)
                .withTooltip(v -> Tooltip.create(Component.literal(
                        "Compiles full Minecraft surface rules (grass, sand, Badlands terracotta bands, deepslate, bedrock, cliff steepness) to GPU.\nRequires rejoining the world to recompile shaders.")))
                .create(0, 0, 150, 20, Component.literal("Material Rules"), (btn, val) -> {
                    config.enableMaterialRules = val;
                    saveAndNotify();
                });
        this.list.addSmall(this.snowButton, materialRulesButton);

        this.foliageButton = CycleButton.onOffBuilder(config.enableSurfaceFoliage)
                .withTooltip(v -> Tooltip.create(Component.literal(
                        "Generates biome-matched surface & underwater vegetation (bamboo, sugar cane, grass, ferns, flowers, pink petals, seagrass, kelp, and warm-ocean coral reefs) on GPU LODs.\nApplies immediately to newly generated LODs.")))
                .create(0, 0, 150, 20, Component.literal("Foliage & Seabed"), (btn, val) -> {
                    config.enableSurfaceFoliage = val;
                    saveAndNotify();
                });

        CycleButton<Boolean> fluidButton = CycleButton.onOffBuilder(config.enableSeaLevelFluid)
                .withTooltip(v -> Tooltip.create(Component.literal(
                        "Fills oceans/rivers with water (Overworld) and lava seas (Nether) up to sea level.\nRequires rejoining the world to recompile shaders.")))
                .create(0, 0, 150, 20, Component.literal("Sea-Level Fluids"), (btn, val) -> {
                    config.enableSeaLevelFluid = val;
                    saveAndNotify();
                });
        this.list.addSmall(this.foliageButton, fluidButton);

        this.list.addHeader(Component.literal("Parity Mode Chunk Acceleration").withStyle(ChatFormatting.GOLD));

        this.gpuChunkStepsButton = CycleButton.onOffBuilder(config.gpuAccelerateChunkSteps)
                .withTooltip(v -> Tooltip.create(Component.literal(
                        "In Full Parity Mode, offloads vanilla StepBiomes (99.2% exact) and StepTerrain (3,400+ ch/s) to the Vulkan GPU before CPU StepFeatures.")))
                .create(0, 0, 150, 20, Component.literal("GPU Chunk Steps"), (btn, val) -> {
                    config.gpuAccelerateChunkSteps = val;
                    saveAndNotify();
                });

        this.skipBuriedButton = CycleButton.onOffBuilder(config.skipInvisibleUndergroundFeatures)
                .withTooltip(v -> Tooltip.create(Component.literal(
                        "In Full Parity Mode, skips 69% of buried underground features (ores, geodes, dungeons, dripstone) inside DH's LOD generator while keeping all surface features 100% intact.")))
                .create(0, 0, 150, 20, Component.literal("Skip Buried Features"), (btn, val) -> {
                    config.skipInvisibleUndergroundFeatures = val;
                    saveAndNotify();
                });
        this.list.addSmall(this.gpuChunkStepsButton, this.skipBuriedButton);

        this.list.addHeader(Component.literal("Performance, CPU Backpressure & Vulkan Tuning").withStyle(ChatFormatting.GOLD));

        String currentThrottle = GPU_THROTTLE_OPTIONS.contains(config.gpuThrottleMode)
                ? config.gpuThrottleMode : "BALANCED";
        CycleButton<String> throttleButton = CycleButton.<String>builder(
                        v -> Component.literal(switch (v) {
                            case "SMOOTH" -> "Smooth (30%)";
                            case "FAST" -> "Fast (85%)";
                            case "UNLIMITED" -> "Unlimited";
                            default -> "Balanced (60%)";
                        }), currentThrottle)
                .withValues(GPU_THROTTLE_OPTIONS)
                .withTooltip(v -> Tooltip.create(Component.literal(
                        "Paces GPU compute bursts and DH queue concurrency so Minecraft stays buttery smooth:\n"
                                + "• Smooth (30%): lightest CPU/GPU impact\n"
                                + "• Balanced (60%, default): smooth FPS + high throughput\n"
                                + "• Fast (85%): faster worldgen\n"
                                + "• Unlimited: 100% uncapped pre-gen / benchmark throughput\nApplies immediately.")))
                .create(0, 0, 150, 20, Component.literal("GPU Throttle"), (btn, val) -> {
                    config.gpuThrottleMode = val;
                    saveAndNotify();
                });

        CycleButton<Boolean> backpressureButton = CycleButton.onOffBuilder(config.dhCpuBackpressure)
                .withTooltip(v -> Tooltip.create(Component.literal(
                        "Automatically paces GPU dispatches when Distant Horizons' downstream CPU workers (meshing, SQLite saves, downsampling) are backed up — preventing 100% CPU spikes during generation.\nIgnored in Unlimited throttle mode.")))
                .create(0, 0, 150, 20, Component.literal("CPU Backpressure"), (btn, val) -> {
                    config.dhCpuBackpressure = val;
                    saveAndNotify();
                });
        this.list.addSmall(throttleButton, backpressureButton);

        int currentSlots = closestOption(COMPUTE_SLOT_OPTIONS, config.computeSlots);
        CycleButton<Integer> slotsButton = CycleButton.<Integer>builder(
                        v -> Component.literal(String.valueOf(v)), currentSlots)
                .withValues(COMPUTE_SLOT_OPTIONS)
                .withTooltip(v -> Tooltip.create(Component.literal(
                        "Number of concurrent Vulkan execution slots in the ring buffer (default: 8).\nRequires rejoining the world to recreate pipelines.")))
                .create(0, 0, 150, 20, Component.literal("Compute Slots"), (btn, val) -> {
                    config.computeSlots = val;
                    saveAndNotify();
                });

        int currentStepY = closestOption(STEP_Y_OPTIONS, config.verticalSampleStep);
        CycleButton<Integer> stepYButton = CycleButton.<Integer>builder(
                        v -> Component.literal(v + " blocks"), currentStepY)
                .withValues(STEP_Y_OPTIONS)
                .withTooltip(v -> Tooltip.create(Component.literal(
                        "Vertical 3D density march step size before linear zero-crossing refinement (default: 4 blocks; lower = slower, slightly finer caves/overhangs).\nRequires rejoining the world to recompile shaders.")))
                .create(0, 0, 150, 20, Component.literal("Vertical Step"), (btn, val) -> {
                    config.verticalSampleStep = val;
                    saveAndNotify();
                });
        this.list.addSmall(slotsButton, stepYButton);

        int currentMaxDetail = closestOption(MAX_DETAIL_OPTIONS, config.maxDetailLevel);
        this.maxDetailButton = CycleButton.<Integer>builder(
                        v -> Component.literal(String.valueOf(v)), currentMaxDetail)
                .withValues(MAX_DETAIL_OPTIONS)
                .withTooltip(v -> Tooltip.create(Component.literal(
                        "Maximum Distant Horizons LOD detail level handled directly by the GPU (default: 12).\nIgnored when 'Force Detail 0' is enabled.")))
                .create(0, 0, 150, 20, Component.literal("Max Detail Level"), (btn, val) -> {
                    config.maxDetailLevel = val;
                    saveAndNotify();
                });
        this.maxDetailButton.active = !config.forceDetail0Everywhere;

        CycleButton<Boolean> forceDetail0Button = CycleButton.onOffBuilder(config.forceDetail0Everywhere)
                .withTooltip(v -> Tooltip.create(Component.literal(
                        "Forces Distant Horizons to pre-generate ALL LODs at full 1x1 block detail (detail 0) and downsample upward, eliminating zoom-in pop-in/refinement.\nTakes longer upfront at large render distances. Default: OFF.\nRequires rejoining the world to apply.")))
                .create(0, 0, 150, 20, Component.literal("Force Detail 0"), (btn, val) -> {
                    config.forceDetail0Everywhere = val;
                    if (this.maxDetailButton != null) {
                        this.maxDetailButton.active = !val;
                    }
                    if (this.lazyDetail0Button != null) {
                        this.lazyDetail0Button.active = !val;
                    }
                    saveAndNotify();
                });
        this.list.addSmall(forceDetail0Button, this.maxDetailButton);

        int currentLazyD0 = LAZY_DETAIL0_OPTIONS.contains(config.lazyDetail0RadiusChunks)
                ? config.lazyDetail0RadiusChunks
                : (config.lazyDetail0RadiusChunks < 0 ? -1 : closestPositiveOption(LAZY_DETAIL0_OPTIONS, config.lazyDetail0RadiusChunks));
        this.lazyDetail0Button = CycleButton.<Integer>builder(
                        v -> Component.literal(v == 0 ? "Zoom Only" : (v < 0 ? "DH Default" : v + " ch + Zoom")),
                        currentLazyD0)
                .withValues(LAZY_DETAIL0_OPTIONS)
                .withTooltip(v -> Tooltip.create(Component.literal(
                        "Lazy / zoom-aware Detail-0 LOD radius (default: 16 ch + Zoom).\n"
                                + "Defers 1x1 Detail-0 LODs beyond this radius until you walk closer or zoom in with a spyglass / zoom mod.\n"
                                + "Applies immediately.")))
                .create(0, 0, 310, 20, Component.literal("Detail-0 Radius"), (btn, val) -> {
                    config.lazyDetail0RadiusChunks = val;
                    saveAndNotify();
                });
        this.lazyDetail0Button.active = !config.forceDetail0Everywhere;
        this.list.addBig(this.lazyDetail0Button);

        this.list.addHeader(Component.literal("Multiplayer & Lookahead Pre-Gen").withStyle(ChatFormatting.GOLD));

        int currentDhRd = ClientMultiplayerLodManager.getDhRenderDistanceChunks();
        CycleButton<Boolean> mpSeedButton = CycleButton.onOffBuilder(config.enableMultiplayerSeedGen)
                .withTooltip(v -> Tooltip.create(Component.literal(
                        "On multiplayer servers without Distant Horizons installed, prompts in chat for the world seed (/dhparallelism seed <seed>), verifies it against currently rendered chunks (biomes & terrain heights), and generates missing LODs on your GPU.")))
                .create(0, 0, 150, 20, Component.literal("MP Seed Gen"), (btn, val) -> {
                    config.enableMultiplayerSeedGen = val;
                    saveAndNotify();
                });

        int currentLookahead = closestOption(LOOKAHEAD_OPTIONS, config.lookaheadBufferChunks);
        CycleButton<Integer> lookaheadButton = CycleButton.<Integer>builder(
                        v -> Component.literal(v == 0 ? "OFF" : "+" + v + " ch"), currentLookahead)
                .withValues(LOOKAHEAD_OPTIONS)
                .withTooltip(v -> Tooltip.create(Component.literal(
                        "Extra radius in chunks to pre-generate beyond Distant Horizons' render distance (default: +64 ch) so moving around doesn't trigger generation spikes.\nAutomatically paused when DH render distance exceeds the High RD Warning threshold (current DH RD: "
                                + currentDhRd + " ch).")))
                .create(0, 0, 150, 20, Component.literal("Lookahead Buffer"), (btn, val) -> {
                    config.lookaheadBufferChunks = val;
                    saveAndNotify();
                });
        this.list.addSmall(mpSeedButton, lookaheadButton);

        int currentWarnRd = closestOption(HIGH_RD_WARN_OPTIONS, config.highRenderDistanceWarningThreshold);
        CycleButton<Integer> highRdWarnButton = CycleButton.<Integer>builder(
                        v -> Component.literal(v + " ch"), currentWarnRd)
                .withValues(HIGH_RD_WARN_OPTIONS)
                .withTooltip(v -> Tooltip.create(Component.literal(
                        "Warns in chat and pauses extra lookahead pre-generation when Distant Horizons render distance exceeds this value (default: 512 ch; current DH RD: "
                                + currentDhRd + " ch).")))
                .create(0, 0, 150, 20, Component.literal("High RD Warning"), (btn, val) -> {
                    config.highRenderDistanceWarningThreshold = val;
                    saveAndNotify();
                });

        CycleButton<Boolean> dumpShadersButton = CycleButton.onOffBuilder(config.dumpGeneratedShaders)
                .withTooltip(v -> Tooltip.create(Component.literal(
                        "Debug option: writes the JIT-compiled GLSL 450 compute shaders to config/dh-parallelism-shaders/ on world load.")))
                .create(0, 0, 150, 20, Component.literal("Dump Shaders"), (btn, val) -> {
                    config.dumpGeneratedShaders = val;
                    saveAndNotify();
                });
        this.list.addSmall(highRdWarnButton, dumpShadersButton);
    }

    @Override
    protected void addFooter() {
        LinearLayout footer = this.layout.addToFooter(LinearLayout.horizontal().spacing(8));
        footer.addChild(Button.builder(Component.literal("Reset Defaults"), btn -> resetToDefaults())
                .width(150)
                .tooltip(Tooltip.create(Component.literal("Restore all DH Parallelism settings to recommended v2.0 defaults (Fast GPU Mode).")))
                .build());
        footer.addChild(Button.builder(CommonComponents.GUI_DONE, btn -> this.onClose())
                .width(150)
                .build());
    }

    private void resetToDefaults() {
        DhParallelismConfig defaults = new DhParallelismConfig();
        config.enabled = defaults.enabled;
        config.preferredGpuIndex = defaults.preferredGpuIndex;
        config.maxDetailLevel = defaults.maxDetailLevel;
        config.forceDetail0Everywhere = defaults.forceDetail0Everywhere;
        config.lazyDetail0RadiusChunks = defaults.lazyDetail0RadiusChunks;
        config.enableMultiplayerSeedGen = defaults.enableMultiplayerSeedGen;
        config.lookaheadBufferChunks = defaults.lookaheadBufferChunks;
        config.highRenderDistanceWarningThreshold = defaults.highRenderDistanceWarningThreshold;
        config.verticalSampleStep = defaults.verticalSampleStep;
        config.computeSlots = defaults.computeSlots;
        config.gpuThrottleMode = defaults.gpuThrottleMode;
        config.dhCpuBackpressure = defaults.dhCpuBackpressure;
        config.maxRunsPerColumn = defaults.maxRunsPerColumn;
        config.enableMaterialRules = defaults.enableMaterialRules;
        config.parityMode = defaults.parityMode;
        config.gpuAccelerateChunkSteps = defaults.gpuAccelerateChunkSteps;
        config.skipInvisibleUndergroundFeatures = defaults.skipInvisibleUndergroundFeatures;
        config.enableSeaLevelFluid = defaults.enableSeaLevelFluid;
        config.enableProceduralTrees = defaults.enableProceduralTrees;
        config.enableProceduralIceFeatures = defaults.enableProceduralIceFeatures;
        config.enableSnowAndIce = defaults.enableSnowAndIce;
        config.progressDisplayMode = defaults.progressDisplayMode;
        config.runDhApiValidation = defaults.runDhApiValidation;
        config.dumpGeneratedShaders = defaults.dumpGeneratedShaders;
        saveAndNotify();
        this.rebuildWidgets();
    }

    private void saveAndNotify() {
        config.save();
        WorldGeneratorManager manager = DhParallelismMod.getManager();
        if (manager != null) {
            manager.onConfigUpdated();
        }
    }

    @Override
    public void onClose() {
        saveAndNotify();
        super.onClose();
    }

    private static int closestOption(List<Integer> options, int value) {
        int best = options.get(0);
        int bestDist = Math.abs(value - best);
        for (int opt : options) {
            int d = Math.abs(value - opt);
            if (d < bestDist) {
                bestDist = d;
                best = opt;
            }
        }
        return best;
    }

    private static int closestPositiveOption(List<Integer> options, int value) {
        int best = 16;
        int bestDist = Integer.MAX_VALUE;
        for (int opt : options) {
            if (opt < 0) continue;
            int d = Math.abs(value - opt);
            if (d < bestDist) {
                bestDist = d;
                best = opt;
            }
        }
        return best;
    }

    private static String truncate(String s, int maxLen) {
        if (s == null) return "Unknown";
        return s.length() <= maxLen ? s : s.substring(0, maxLen - 1) + "…";
    }
}
