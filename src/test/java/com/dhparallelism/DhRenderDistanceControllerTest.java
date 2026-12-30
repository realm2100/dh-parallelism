package com.dhparallelism;

import com.dhparallelism.client.DhRenderDistanceController;
import com.dhparallelism.config.DhParallelismConfig;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class DhRenderDistanceControllerTest {

    @Test
    void testPresetOrderingAndBounds() {
        int[] full = DhRenderDistanceController.FULL_SLIDER_PRESETS;
        int[] iris = DhRenderDistanceController.IRIS_SLIDER_PRESETS;

        assertEquals(DhRenderDistanceController.MIN_RENDER_DISTANCE_CHUNKS, full[0]);
        assertEquals(DhRenderDistanceController.MAX_RENDER_DISTANCE_CHUNKS, full[full.length - 1]);
        assertEquals(DhRenderDistanceController.MIN_RENDER_DISTANCE_CHUNKS, iris[0]);
        assertEquals(DhRenderDistanceController.IRIS_SAFE_RENDER_DISTANCE_CHUNKS, iris[iris.length - 1]);

        for (int i = 1; i < full.length; i++) {
            assertTrue(full[i] > full[i - 1], "FULL_SLIDER_PRESETS must be strictly increasing");
        }
        for (int i = 1; i < iris.length; i++) {
            assertTrue(iris[i] > iris[i - 1], "IRIS_SLIDER_PRESETS must be strictly increasing");
            assertTrue(iris[i] <= DhRenderDistanceController.IRIS_SAFE_RENDER_DISTANCE_CHUNKS);
        }
    }

    @Test
    void testLogScaleSliderRoundTripAndClamping() {
        int[] full = DhRenderDistanceController.FULL_SLIDER_PRESETS;
        for (int i = 0; i < full.length; i++) {
            assertEquals(i, DhRenderDistanceController.closestPresetIndex(full, full[i]));
            double sliderVal = DhRenderDistanceController.sliderValueFromIndex(full, i);
            assertEquals(full[i], DhRenderDistanceController.presetFromSliderValue(full, sliderVal));
        }

        // Out-of-range inputs clamp cleanly
        assertEquals(0, DhRenderDistanceController.closestPresetIndex(full, 1));
        assertEquals(full.length - 1, DhRenderDistanceController.closestPresetIndex(full, 5_000_000));
        assertEquals(full[0], DhRenderDistanceController.presetFromSliderValue(full, -0.5));
        assertEquals(full[full.length - 1], DhRenderDistanceController.presetFromSliderValue(full, 1.5));

        // Iris presets cap anything > 4096 at 4096
        int[] iris = DhRenderDistanceController.IRIS_SLIDER_PRESETS;
        assertEquals(iris.length - 1, DhRenderDistanceController.closestPresetIndex(iris, 65536));
        assertEquals(4096, DhRenderDistanceController.presetFromSliderValue(iris, 1.0));
    }

    @Test
    void testMaxSupportedDetailLevelMatchesDhNativeIndexedLimit() {
        assertEquals(20, DhParallelismConfig.MAX_SUPPORTED_DETAIL_LEVEL);
        assertEquals(4096, DhParallelismConfig.IRIS_SAFE_RENDER_DISTANCE_CHUNKS);
        assertEquals("1,875,000", DhRenderDistanceController.formatChunksNumber(1_875_000));
    }
}
