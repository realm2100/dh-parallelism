package com.terraformersmc.modmenu.api;

/**
 * Compile-only stub of Mod Menu's ModMenuApi entrypoint interface.
 * Never packaged into the built mod JAR; resolved against Mod Menu at runtime when installed.
 */
public interface ModMenuApi {
    default ConfigScreenFactory<?> getModConfigScreenFactory() {
        return screen -> null;
    }
}
