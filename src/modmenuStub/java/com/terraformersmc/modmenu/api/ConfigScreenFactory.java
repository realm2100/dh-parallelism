package com.terraformersmc.modmenu.api;

import net.minecraft.client.gui.screens.Screen;

/**
 * Compile-only stub of Mod Menu's ConfigScreenFactory interface.
 * Never packaged into the built mod JAR; resolved against Mod Menu at runtime when installed.
 */
@FunctionalInterface
public interface ConfigScreenFactory<T extends Screen> {
    T create(Screen parent);
}
