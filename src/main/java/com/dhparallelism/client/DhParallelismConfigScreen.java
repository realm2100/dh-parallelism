package com.dhparallelism.client;

import com.dhparallelism.DhParallelismMod;
import com.dhparallelism.config.DhParallelismConfig;
import com.dhparallelism.generator.WorldGeneratorManager;
import net.minecraft.ChatFormatting;
import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.components.AbstractSliderButton;
import net.minecraft.client.gui.components.Button;
import net.minecraft.client.gui.components.CycleButton;
import net.minecraft.client.gui.components.Tooltip;
import net.minecraft.client.gui.layouts.LinearLayout;
import net.minecraft.client.gui.screens.Screen;
import net.minecraft.client.gui.screens.options.OptionsSubScreen;
import net.minecraft.client.input.KeyEvent;
import net.minecraft.client.input.MouseButtonEvent;
import net.minecraft.network.chat.CommonComponents;
import net.minecraft.network.chat.Component;

import java.util.List;

/**
 * Native Minecraft 26.4 in-game configuration screen for DH Parallelism (accessible via the
 * Options screen, DH's config screen, Mod Menu, or {@code /dhp config}).
 */
public final class DhParallelismConfigScreen extends OptionsSubScreen {
    private static final List<Integer> LAZY_DETAIL0_OPTIONS = List.of(0, 12, 16, 24, 32, 48, 64, -1);
    private static final List<Integer> VIRTUAL_CACHE_MB_OPTIONS = List.of(128, 256, 512, 1024);
    private static final List<String> GPU_THROTTLE_OPTIONS = List.of("SMOOTH", "BALANCED", "FAST", "UNLIMITED");

    private final DhParallelismConfig config;
    private RenderDistanceSlider renderDistanceSlider;

    public DhParallelismConfigScreen(Screen lastScreen) {
        super(lastScreen, Minecraft.getInstance().options, Component.translatable("dhparallelism.config.title"));
        WorldGeneratorManager manager = DhParallelismMod.getManager();
        this.config = manager != null ? manager.getConfig() : DhParallelismConfig.load();
    }

    @Override
    protected void addOptions() {
        WorldGeneratorManager manager = DhParallelismMod.getManager();
        Component gpuSummaryComp = manager != null
                ? Component.literal(manager.getGpuSummary())
                : Component.translatable("dhparallelism.config.gpu_init_pending");
        String gpuSummaryStr = gpuSummaryComp.getString();

        this.list.addHeader(Component.translatable("dhparallelism.config.section.general").withStyle(ChatFormatting.GOLD));

        CycleButton<Boolean> enabledButton = CycleButton.onOffBuilder(config.enabled)
                .withTooltip(v -> Tooltip.create(Component.translatable("dhparallelism.config.gpu_gen.tooltip")))
                .create(0, 0, 150, 20, Component.translatable("dhparallelism.config.gpu_gen"), (btn, val) -> {
                    config.enabled = val;
                    saveAndNotify();
                });

        CycleButton<Boolean> progressHudButton = CycleButton.onOffBuilder(config.showProgressHud)
                .withTooltip(v -> Tooltip.create(Component.translatable("dhparallelism.config.progress_hud.tooltip")))
                .create(0, 0, 150, 20, Component.translatable("dhparallelism.config.progress_hud"), (btn, val) -> {
                    config.showProgressHud = val;
                    saveAndNotify();
                });
        this.list.addSmall(enabledButton, progressHudButton);

        Button gpuInfoButton = Button.builder(
                        Component.translatable("dhparallelism.config.active_gpu", truncate(gpuSummaryStr, 34)),
                        btn -> {}
                )
                .width(310)
                .tooltip(Tooltip.create(Component.translatable("dhparallelism.config.active_gpu.tooltip", gpuSummaryStr)))
                .build();
        gpuInfoButton.active = false;
        this.list.addBig(gpuInfoButton);

        this.renderDistanceSlider = new RenderDistanceSlider(0, 0, 310, 20);
        this.list.addBig(this.renderDistanceSlider);

        this.list.addHeader(Component.translatable("dhparallelism.config.section.visual").withStyle(ChatFormatting.GOLD));

        CycleButton<Boolean> treesButton = CycleButton.onOffBuilder(config.enableProceduralTrees)
                .withTooltip(v -> Tooltip.create(Component.translatable("dhparallelism.config.trees.tooltip")))
                .create(0, 0, 150, 20, Component.translatable("dhparallelism.config.trees"), (btn, val) -> {
                    config.enableProceduralTrees = val;
                    saveAndNotify();
                });

        CycleButton<Boolean> iceFeaturesButton = CycleButton.onOffBuilder(config.enableProceduralIceFeatures)
                .withTooltip(v -> Tooltip.create(Component.translatable("dhparallelism.config.ice.tooltip")))
                .create(0, 0, 150, 20, Component.translatable("dhparallelism.config.ice"), (btn, val) -> {
                    config.enableProceduralIceFeatures = val;
                    saveAndNotify();
                });
        this.list.addSmall(treesButton, iceFeaturesButton);

        CycleButton<Boolean> snowButton = CycleButton.onOffBuilder(config.enableSnowAndIce)
                .withTooltip(v -> Tooltip.create(Component.translatable("dhparallelism.config.snow.tooltip")))
                .create(0, 0, 150, 20, Component.translatable("dhparallelism.config.snow"), (btn, val) -> {
                    config.enableSnowAndIce = val;
                    saveAndNotify();
                });

        CycleButton<Boolean> foliageButton = CycleButton.onOffBuilder(config.enableSurfaceFoliage)
                .withTooltip(v -> Tooltip.create(Component.translatable("dhparallelism.config.foliage.tooltip")))
                .create(0, 0, 150, 20, Component.translatable("dhparallelism.config.foliage"), (btn, val) -> {
                    config.enableSurfaceFoliage = val;
                    saveAndNotify();
                });
        this.list.addSmall(snowButton, foliageButton);

        CycleButton<Boolean> surfaceLakesButton = CycleButton.onOffBuilder(config.enableSurfaceLakes)
                .withTooltip(v -> Tooltip.create(Component.translatable("dhparallelism.config.surface_lakes.tooltip")))
                .create(0, 0, 150, 20, Component.translatable("dhparallelism.config.surface_lakes"), (btn, val) -> {
                    config.enableSurfaceLakes = val;
                    saveAndNotify();
                });

        CycleButton<Boolean> surfaceRavinesButton = CycleButton.onOffBuilder(config.enableSurfaceRavines)
                .withTooltip(v -> Tooltip.create(Component.translatable("dhparallelism.config.surface_ravines.tooltip")))
                .create(0, 0, 150, 20, Component.translatable("dhparallelism.config.surface_ravines"), (btn, val) -> {
                    config.enableSurfaceRavines = val;
                    saveAndNotify();
                });
        this.list.addSmall(surfaceLakesButton, surfaceRavinesButton);

        CycleButton<Boolean> overworldStructuresButton = CycleButton.onOffBuilder(config.enableOverworldStructures)
                .withTooltip(v -> Tooltip.create(Component.translatable("dhparallelism.config.overworld_structures.tooltip")))
                .create(0, 0, 150, 20, Component.translatable("dhparallelism.config.overworld_structures"), (btn, val) -> {
                    config.enableOverworldStructures = val;
                    saveAndNotify();
                });

        CycleButton<Boolean> villageStructuresButton = CycleButton.onOffBuilder(config.enableVillageStructures)
                .withTooltip(v -> Tooltip.create(Component.translatable("dhparallelism.config.village_structures.tooltip")))
                .create(0, 0, 150, 20, Component.translatable("dhparallelism.config.village_structures"), (btn, val) -> {
                    config.enableVillageStructures = val;
                    saveAndNotify();
                });
        this.list.addSmall(overworldStructuresButton, villageStructuresButton);

        CycleButton<Boolean> netherStructuresButton = CycleButton.onOffBuilder(config.enableNetherStructures)
                .withTooltip(v -> Tooltip.create(Component.translatable("dhparallelism.config.nether_structures.tooltip")))
                .create(0, 0, 150, 20, Component.translatable("dhparallelism.config.nether_structures"), (btn, val) -> {
                    config.enableNetherStructures = val;
                    saveAndNotify();
                });

        CycleButton<Boolean> endCitiesButton = CycleButton.onOffBuilder(config.enableEndStructures)
                .withTooltip(v -> Tooltip.create(Component.translatable("dhparallelism.config.end_cities.tooltip")))
                .create(0, 0, 150, 20, Component.translatable("dhparallelism.config.end_cities"), (btn, val) -> {
                    config.enableEndStructures = val;
                    saveAndNotify();
                });
        this.list.addSmall(netherStructuresButton, endCitiesButton);

        this.list.addHeader(Component.translatable("dhparallelism.config.section.perf").withStyle(ChatFormatting.GOLD));

        String currentThrottle = GPU_THROTTLE_OPTIONS.contains(config.gpuThrottleMode)
                ? config.gpuThrottleMode : "BALANCED";
        CycleButton<String> throttleButton = CycleButton.<String>builder(
                        v -> Component.translatable(switch (v) {
                            case "SMOOTH" -> "dhparallelism.config.throttle.smooth";
                            case "FAST" -> "dhparallelism.config.throttle.fast";
                            case "UNLIMITED" -> "dhparallelism.config.throttle.unlimited";
                            default -> "dhparallelism.config.throttle.balanced";
                        }), currentThrottle)
                .withValues(GPU_THROTTLE_OPTIONS)
                .withTooltip(v -> Tooltip.create(Component.translatable("dhparallelism.config.throttle.tooltip")))
                .create(0, 0, 150, 20, Component.translatable("dhparallelism.config.throttle"), (btn, val) -> {
                    config.gpuThrottleMode = val;
                    saveAndNotify();
                });

        int currentVirtualCacheMb = closestOption(VIRTUAL_CACHE_MB_OPTIONS, config.virtualLodCacheMemoryMb);
        CycleButton<Integer> virtualCacheSizeButton = CycleButton.<Integer>builder(
                        v -> Component.translatable("dhparallelism.config.virtual_cache.value", v), currentVirtualCacheMb)
                .withValues(VIRTUAL_CACHE_MB_OPTIONS)
                .withTooltip(v -> Tooltip.create(Component.translatable("dhparallelism.config.virtual_cache.tooltip")))
                .create(0, 0, 150, 20, Component.translatable("dhparallelism.config.virtual_cache"), (btn, val) -> {
                    config.virtualLodCacheMemoryMb = val;
                    saveAndNotify();
                });
        this.list.addSmall(throttleButton, virtualCacheSizeButton);

        int currentLazyD0 = LAZY_DETAIL0_OPTIONS.contains(config.lazyDetail0RadiusChunks)
                ? config.lazyDetail0RadiusChunks
                : (config.lazyDetail0RadiusChunks < 0 ? -1 : closestPositiveOption(LAZY_DETAIL0_OPTIONS, config.lazyDetail0RadiusChunks));
        CycleButton<Integer> lazyDetail0Button = CycleButton.<Integer>builder(
                        v -> v == 0
                                ? Component.translatable("dhparallelism.config.detail0_radius.zoom")
                                : (v < 0
                                ? Component.translatable("dhparallelism.config.detail0_radius.default")
                                : Component.translatable("dhparallelism.config.detail0_radius.chunks", v)),
                        currentLazyD0)
                .withValues(LAZY_DETAIL0_OPTIONS)
                .withTooltip(v -> Tooltip.create(Component.translatable("dhparallelism.config.detail0_radius.tooltip")))
                .create(0, 0, 150, 20, Component.translatable("dhparallelism.config.detail0_radius"), (btn, val) -> {
                    config.lazyDetail0RadiusChunks = val;
                    saveAndNotify();
                });

        CycleButton<Boolean> mpSeedButton = CycleButton.onOffBuilder(config.enableMultiplayerSeedGen)
                .withTooltip(v -> Tooltip.create(Component.translatable("dhparallelism.config.mp_seed.tooltip")))
                .create(0, 0, 150, 20, Component.translatable("dhparallelism.config.mp_seed"), (btn, val) -> {
                    config.enableMultiplayerSeedGen = val;
                    saveAndNotify();
                });
        this.list.addSmall(lazyDetail0Button, mpSeedButton);
    }

    @Override
    protected void addFooter() {
        LinearLayout footer = this.layout.addToFooter(LinearLayout.horizontal().spacing(8));
        footer.addChild(Button.builder(Component.translatable("dhparallelism.config.reset"), btn -> resetToDefaults())
                .width(150)
                .tooltip(Tooltip.create(Component.translatable("dhparallelism.config.reset.tooltip")))
                .build());
        footer.addChild(Button.builder(CommonComponents.GUI_DONE, btn -> this.onClose())
                .width(150)
                .build());
    }

    private void resetToDefaults() {
        DhParallelismConfig defaults = new DhParallelismConfig();
        config.enabled = defaults.enabled;
        config.preferredGpuIndex = defaults.preferredGpuIndex;
        config.gpuThrottleMode = defaults.gpuThrottleMode;
        config.virtualLodCacheMemoryMb = defaults.virtualLodCacheMemoryMb;
        config.lazyDetail0RadiusChunks = defaults.lazyDetail0RadiusChunks;
        config.showProgressHud = defaults.showProgressHud;
        config.enableMultiplayerSeedGen = defaults.enableMultiplayerSeedGen;
        config.enableProceduralTrees = defaults.enableProceduralTrees;
        config.enableProceduralIceFeatures = defaults.enableProceduralIceFeatures;
        config.enableSnowAndIce = defaults.enableSnowAndIce;
        config.enableSurfaceFoliage = defaults.enableSurfaceFoliage;
        config.enableSurfaceLakes = defaults.enableSurfaceLakes;
        config.enableSurfaceRavines = defaults.enableSurfaceRavines;
        config.enableOverworldStructures = defaults.enableOverworldStructures;
        config.enableVillageStructures = defaults.enableVillageStructures;
        config.enableNetherStructures = defaults.enableNetherStructures;
        config.enableEndStructures = defaults.enableEndStructures;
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
        if (this.renderDistanceSlider != null) {
            this.renderDistanceSlider.commitIfDirty();
        }
        saveAndNotify();
        super.onClose();
    }

    /**
     * Stepped logarithmic render distance slider synchronized with Distant Horizons.
     * Automatically caps at 4,096 chunks with a warning tooltip whenever Iris shaders or another
     * Detail-8-capped renderer is active, and unlocks up to 1,875,000 chunks (World Border)
     * with DH 3.5+'s native indexed renderer.
     */
    private static final class RenderDistanceSlider extends AbstractSliderButton {
        private final boolean detail8Limited;
        private final int[] presets;
        private int selectedChunks;
        private int committedChunks;

        RenderDistanceSlider(int x, int y, int width, int height) {
            super(x, y, width, height, Component.empty(), 0.0);
            this.detail8Limited = DhRenderDistanceController.isDetail8Limited();
            this.presets = DhRenderDistanceController.getActivePresets();
            int currentRd = DhRenderDistanceController.getEffectiveRenderDistanceChunks();
            int maxAllowed = detail8Limited
                    ? DhRenderDistanceController.IRIS_SAFE_RENDER_DISTANCE_CHUNKS
                    : DhRenderDistanceController.MAX_RENDER_DISTANCE_CHUNKS;
            this.committedChunks = Math.max(DhRenderDistanceController.MIN_RENDER_DISTANCE_CHUNKS,
                    Math.min(maxAllowed, currentRd));
            this.selectedChunks = this.committedChunks;
            int idx = DhRenderDistanceController.closestPresetIndex(presets, this.committedChunks);
            this.value = DhRenderDistanceController.sliderValueFromIndex(presets, idx);
            updateMessage();
            updateTooltip();
        }

        @Override
        protected void updateMessage() {
            String numStr = DhRenderDistanceController.formatChunksNumber(selectedChunks);
            if (detail8Limited && selectedChunks >= DhRenderDistanceController.IRIS_SAFE_RENDER_DISTANCE_CHUNKS) {
                setMessage(Component.translatable("dhparallelism.config.render_distance.iris_capped", numStr)
                        .withStyle(ChatFormatting.YELLOW));
            } else if (selectedChunks >= DhRenderDistanceController.MAX_RENDER_DISTANCE_CHUNKS) {
                setMessage(Component.translatable("dhparallelism.config.render_distance.world_border", numStr));
            } else {
                setMessage(Component.translatable("dhparallelism.config.render_distance.value", numStr));
            }
        }

        private void updateTooltip() {
            if (detail8Limited) {
                int savedUnclamped = DhRenderDistanceController.getClampedFromChunks();
                if (savedUnclamped > DhRenderDistanceController.IRIS_SAFE_RENDER_DISTANCE_CHUNKS) {
                    setTooltip(Tooltip.create(Component.translatable(
                            "dhparallelism.config.render_distance.tooltip.iris_clamped",
                            DhRenderDistanceController.formatChunksNumber(DhRenderDistanceController.IRIS_SAFE_RENDER_DISTANCE_CHUNKS),
                            DhRenderDistanceController.formatChunksNumber(savedUnclamped)
                    )));
                } else {
                    setTooltip(Tooltip.create(Component.translatable(
                            "dhparallelism.config.render_distance.tooltip.iris",
                            DhRenderDistanceController.formatChunksNumber(DhRenderDistanceController.IRIS_SAFE_RENDER_DISTANCE_CHUNKS),
                            DhRenderDistanceController.formatChunksNumber(DhRenderDistanceController.MAX_RENDER_DISTANCE_CHUNKS)
                    )));
                }
            } else {
                setTooltip(Tooltip.create(Component.translatable(
                        "dhparallelism.config.render_distance.tooltip",
                        DhRenderDistanceController.formatChunksNumber(DhRenderDistanceController.MAX_RENDER_DISTANCE_CHUNKS)
                )));
            }
        }

        @Override
        protected void applyValue() {
            this.selectedChunks = DhRenderDistanceController.presetFromSliderValue(presets, this.value);
            updateMessage();
        }

        @Override
        public void onRelease(MouseButtonEvent event) {
            super.onRelease(event);
            commitIfDirty();
        }

        @Override
        public boolean keyPressed(KeyEvent event) {
            boolean handled = super.keyPressed(event);
            if (handled) {
                commitIfDirty();
            }
            return handled;
        }

        void commitIfDirty() {
            if (selectedChunks != committedChunks) {
                committedChunks = DhRenderDistanceController.setUserRenderDistanceChunks(selectedChunks);
                selectedChunks = committedChunks;
                updateMessage();
                updateTooltip();
            }
        }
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
