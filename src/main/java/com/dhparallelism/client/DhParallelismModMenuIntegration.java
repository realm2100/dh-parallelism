package com.dhparallelism.client;

import com.terraformersmc.modmenu.api.ConfigScreenFactory;
import com.terraformersmc.modmenu.api.ModMenuApi;

/**
 * Mod Menu integration entrypoint exposing DH Parallelism's native in-game configuration screen.
 */
public final class DhParallelismModMenuIntegration implements ModMenuApi {
    @Override
    public ConfigScreenFactory<?> getModConfigScreenFactory() {
        return DhParallelismConfigScreen::new;
    }
}
