package com.dhparallelism.client;

import com.dhparallelism.DhParallelismMod;
import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.reflect.TypeToken;
import net.fabricmc.loader.api.FabricLoader;

import java.io.Reader;
import java.io.Writer;
import java.lang.reflect.Type;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Locale;
import java.util.Map;
import java.util.OptionalLong;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Persists verified world seeds per multiplayer server address in config/dh-parallelism-seeds.json
 * so the player only needs to enter a server's seed once.
 */
public final class MultiplayerSeedStore {
    private static final Gson GSON = new GsonBuilder().setPrettyPrinting().create();
    private static final String FILE_NAME = "dh-parallelism-seeds.json";
    private static final Type MAP_TYPE = new TypeToken<Map<String, SeedEntry>>() {}.getType();

    public static final class SeedEntry {
        public long seed;
        public boolean forced;

        public SeedEntry() {}

        public SeedEntry(long seed, boolean forced) {
            this.seed = seed;
            this.forced = forced;
        }
    }

    private final Map<String, SeedEntry> entries = new ConcurrentHashMap<>();
    private final Path filePath;

    public MultiplayerSeedStore(Path filePath) {
        this.filePath = filePath;
    }

    public static MultiplayerSeedStore loadDefault() {
        Path path = null;
        try {
            path = FabricLoader.getInstance().getConfigDir().resolve(FILE_NAME);
        } catch (Throwable ignored) {
        }
        MultiplayerSeedStore store = new MultiplayerSeedStore(path);
        store.load();
        return store;
    }

    public static String normalizeServerKey(String rawIp) {
        if (rawIp == null || rawIp.isBlank()) {
            return "unknown";
        }
        String key = rawIp.trim().toLowerCase(Locale.ROOT);
        if (!key.contains(":")) {
            key = key + ":25565";
        }
        return key;
    }

    public void load() {
        if (filePath == null || !Files.isRegularFile(filePath)) {
            return;
        }
        try (Reader reader = Files.newBufferedReader(filePath)) {
            Map<String, SeedEntry> loaded = GSON.fromJson(reader, MAP_TYPE);
            if (loaded != null) {
                entries.clear();
                entries.putAll(loaded);
            }
        } catch (Throwable t) {
            DhParallelismMod.LOGGER.warn("Failed to load multiplayer seed store {}: {}", filePath, t.getMessage());
        }
    }

    public void save() {
        if (filePath == null) {
            return;
        }
        try {
            if (filePath.getParent() != null) {
                Files.createDirectories(filePath.getParent());
            }
            try (Writer writer = Files.newBufferedWriter(filePath)) {
                GSON.toJson(entries, MAP_TYPE, writer);
            }
        } catch (Throwable t) {
            DhParallelismMod.LOGGER.warn("Failed to save multiplayer seed store {}: {}", filePath, t.getMessage());
        }
    }

    public OptionalLong getSeed(String serverKey) {
        SeedEntry entry = entries.get(normalizeServerKey(serverKey));
        return entry != null ? OptionalLong.of(entry.seed) : OptionalLong.empty();
    }

    public SeedEntry getEntry(String serverKey) {
        return entries.get(normalizeServerKey(serverKey));
    }

    public void putSeed(String serverKey, long seed, boolean forced) {
        entries.put(normalizeServerKey(serverKey), new SeedEntry(seed, forced));
        save();
    }

    public boolean removeSeed(String serverKey) {
        SeedEntry removed = entries.remove(normalizeServerKey(serverKey));
        if (removed != null) {
            save();
            return true;
        }
        return false;
    }
}
