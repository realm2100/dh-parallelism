package com.dhparallelism.mixin.client;

import com.dhparallelism.client.DhParallelismLoadingHud;
import com.dhparallelism.generator.WorldGeneratorManager;
import net.minecraft.ChatFormatting;
import net.minecraft.client.gui.Font;
import net.minecraft.client.gui.GuiGraphicsExtractor;
import net.minecraft.client.gui.screens.LevelLoadingScreen;
import net.minecraft.network.chat.Component;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Redirect;

import java.util.Locale;

/**
 * Replaces Minecraft's static "Loading terrain..." text on LevelLoadingScreen while DH Parallelism
 * is compiling its Vulkan compute shaders on first load, showing animated progress and elapsed time
 * so the player knows the game is actively compiling shaders rather than frozen.
 */
@Mixin(LevelLoadingScreen.class)
public abstract class LevelLoadingScreenMixin {
    @Redirect(
            method = "extractRenderState",
            at = @At(
                    value = "INVOKE",
                    target = "Lnet/minecraft/client/gui/GuiGraphicsExtractor;centeredText(Lnet/minecraft/client/gui/Font;Lnet/minecraft/network/chat/Component;III)V"
            )
    )
    private void dhParallelism$showShaderCompileStatus(
            GuiGraphicsExtractor graphics,
            Font font,
            Component originalText,
            int x,
            int y,
            int color
    ) {
        String compilingDim = WorldGeneratorManager.getActiveCompileDimension();
        if (compilingDim == null) {
            graphics.centeredText(font, originalText, x, y, color);
            return;
        }

        double elapsedSec = WorldGeneratorManager.getActiveCompileElapsedSeconds();
        int dotCount = (int) ((System.currentTimeMillis() / 400L) % 3L) + 1;
        String dots = ".".repeat(dotCount);

        String localizedDim = DhParallelismLoadingHud.localizeDimensionName(compilingDim);
        Component title = Component.translatable("dhparallelism.loading.title", localizedDim, dots)
                .withStyle(ChatFormatting.AQUA);
        Component subtitle = Component.translatable(
                        "dhparallelism.loading.subtitle",
                        String.format(Locale.ROOT, "%.1f", elapsedSec))
                .withStyle(ChatFormatting.GRAY);

        graphics.centeredText(font, title, x, y - 6, 0xFFFFFFFF);
        graphics.centeredText(font, subtitle, x, y + 6, 0xFFAAAAAA);
    }
}
