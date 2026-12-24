package com.dhparallelism.client;

import com.dhparallelism.DhParallelismMod;
import com.dhparallelism.compiler.WorldShaderAssembler;
import com.dhparallelism.config.DhParallelismConfig;
import com.dhparallelism.generator.GpuLodWorldGenerator;
import com.dhparallelism.generator.VirtualLodService;
import com.dhparallelism.generator.WorldGeneratorManager;
import com.dhparallelism.vulkan.VulkanComputeContext;
import com.seibel.distanthorizons.api.interfaces.world.IDhApiLevelWrapper;
import com.seibel.distanthorizons.core.api.internal.SharedApi;
import com.seibel.distanthorizons.core.config.Config;
import com.seibel.distanthorizons.core.file.fullDatafile.V2.FullDataSourceProviderV2;
import com.seibel.distanthorizons.core.level.AbstractDhLevel;
import com.seibel.distanthorizons.core.level.DhClientLevel;
import com.seibel.distanthorizons.core.level.IDhClientLevel;
import com.seibel.distanthorizons.core.level.IDhLevel;
import com.seibel.distanthorizons.core.render.DhApiRenderProxy;
import com.seibel.distanthorizons.core.world.AbstractDhWorld;
import net.minecraft.ChatFormatting;
import net.minecraft.client.Minecraft;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.client.multiplayer.ServerData;
import net.minecraft.core.BlockPos;
import net.minecraft.network.chat.ClickEvent;
import net.minecraft.network.chat.Component;
import net.minecraft.network.chat.HoverEvent;
import net.minecraft.resources.ResourceKey;
import net.minecraft.world.level.Level;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Optional;
import java.util.OptionalLong;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Client-side controller providing:
 *  1. Multiplayer Virtual GPU LOD streaming on servers WITHOUT Distant Horizons installed (after
 *     the user enters and verifies the world seed via /dhparallelism seed <seed>).
 *  2. High DH render distance warning (default > 512 chunks) and /dhp clearlods cleanup.
 *  3. Independent non-HUD progress reporting (ACTIONBAR / CHAT / LOG).
 */
public final class ClientMultiplayerLodManager {
    private static final int JOIN_HANDSHAKE_GRACE_TICKS = 60; // 3 seconds for DH server handshake + chunks to arrive

    private final MultiplayerSeedStore seedStore = MultiplayerSeedStore.loadDefault();

    private String currentSessionKey = null;
    private int ticksInSession = 0;
    private boolean promptedForSeed = false;
    private boolean warnedHighRd = false;
    private boolean autoSeedAttempted = false;
    private int autoSeedRetryCount = 0;
    private int nextAutoSeedTick = 0;

    private volatile WorkerSession activeMultiplayerSession = null;
    private volatile boolean multiplayerWorkerStarting = false;
    private volatile boolean seedVerifyInProgress = false;
    private final AtomicLong sessionEpoch = new AtomicLong(0);
    private final AtomicBoolean clearLodDbInProgress = new AtomicBoolean(false);

    private static final class WorkerSession {
        final long epoch;
        final String serverKey;
        final String dimensionId;
        final long seed;
        final IDhClientLevel dhLevel;
        final GpuLodWorldGenerator generator;
        volatile boolean stopped = false;

        WorkerSession(long epoch, String serverKey, String dimensionId, long seed,
                      IDhClientLevel dhLevel, GpuLodWorldGenerator generator) {
            this.epoch = epoch;
            this.serverKey = serverKey;
            this.dimensionId = dimensionId;
            this.seed = seed;
            this.dhLevel = dhLevel;
            this.generator = generator;
        }
    }

    public MultiplayerSeedStore getSeedStore() {
        return seedStore;
    }

    public void onClientTick(Minecraft mc) {
        if (mc.level == null || mc.player == null) {
            if (currentSessionKey != null) {
                resetSession(true);
            }
            return;
        }

        WorldGeneratorManager manager = DhParallelismMod.getManager();
        if (manager == null) {
            return;
        }
        DhParallelismConfig config = manager.getConfig();

        String dimId = mc.level.dimension().identifier().toString();
        boolean isSingleplayer = mc.hasSingleplayerServer();
        String serverKey = isSingleplayer ? "singleplayer" : resolveServerKey(mc);
        String sessionKey = serverKey + "|" + dimId;

        if (!sessionKey.equals(currentSessionKey)) {
            // Do NOT wipe VirtualLodService across all dimensions on initial world join or dimension
            // change: DH's render workers may already be loading sections for the newly entered
            // dimension, and completing their in-flight virtual futures with null produces permanent
            // 0-vertex holes. stopMultiplayerWorker() already clears only the previous MP dimension.
            resetSession(false);
            currentSessionKey = sessionKey;
        }

        ticksInSession++;

        if (ticksInSession % 20 != 0) {
            return;
        }

        // 1. High DH render distance warning (once per session, both singleplayer & multiplayer)
        int dhRd = getDhRenderDistanceChunks();
        if (!warnedHighRd && dhRd > DhParallelismConfig.HIGH_RENDER_DISTANCE_WARNING_CHUNKS) {
            warnedHighRd = true;
            sendChat(mc, Component.translatable(
                    "dhparallelism.mp.high_rd_warning",
                    dhRd, DhParallelismConfig.HIGH_RENDER_DISTANCE_WARNING_CHUNKS
            ).withStyle(ChatFormatting.YELLOW));
        }

        if (!config.enabled || isSingleplayer) {
            return;
        }

        // 2. Multiplayer without DH installed
        if (!config.enableMultiplayerSeedGen || ticksInSession < JOIN_HANDSHAKE_GRACE_TICKS) {
            return;
        }

        IDhClientLevel dhLevel = findMatchingDhClientLevel(mc.level);
        if (!(dhLevel instanceof DhClientLevel clientOnlyLevel)) {
            return;
        }
        // If server HAS Distant Horizons worldgen ready, let DH server handle it!
        if (clientOnlyLevel.shouldDoWorldGen()) {
            return;
        }

        if (multiplayerWorkerStarting || seedVerifyInProgress
                || (activeMultiplayerSession != null && !activeMultiplayerSession.stopped)) {
            return;
        }

        // Try saved seed automatically once enough client chunks have loaded (with exponential backoff for void lobbies)
        if (!autoSeedAttempted) {
            if (ticksInSession < nextAutoSeedTick) {
                return;
            }
            MultiplayerSeedStore.SeedEntry saved = seedStore.getEntry(serverKey);
            if (saved != null) {
                boolean resolved = applyMultiplayerSeed(mc, saved.seed, saved.forced, true);
                if (resolved) {
                    autoSeedAttempted = true;
                } else {
                    autoSeedRetryCount++;
                    if (autoSeedRetryCount >= 8) {
                        autoSeedAttempted = true; // Stop retrying indefinitely in empty/void lobbies
                    } else {
                        nextAutoSeedTick = ticksInSession + (20 << Math.min(autoSeedRetryCount - 1, 4));
                    }
                }
                return;
            }
            autoSeedAttempted = true;
        }

        // Prompt the user once in chat with a clickable command suggestion
        if (!promptedForSeed) {
            promptedForSeed = true;
            Component clickable = Component.literal("/dhparallelism seed <seed>")
                    .withStyle(style -> style
                            .withColor(ChatFormatting.AQUA)
                            .withUnderlined(true)
                            .withClickEvent(new ClickEvent.SuggestCommand("/dhparallelism seed "))
                            .withHoverEvent(new HoverEvent.ShowText(
                                    Component.translatable("dhparallelism.mp.seed_prompt.hover"))));
            Component msg = Component.translatable("dhparallelism.mp.seed_prompt.prefix")
                    .withStyle(ChatFormatting.GOLD)
                    .append(Component.translatable("dhparallelism.mp.seed_prompt.before")
                            .withStyle(ChatFormatting.GRAY))
                    .append(clickable)
                    .append(Component.translatable("dhparallelism.mp.seed_prompt.after")
                            .withStyle(ChatFormatting.GRAY));
            sendChat(mc, msg);
        }
    }

    public void onDisconnect() {
        resetSession(true);
    }

    public synchronized void resetSession() {
        resetSession(true);
    }

    private synchronized void resetSession(boolean clearVirtualLodService) {
        sessionEpoch.incrementAndGet();
        stopMultiplayerWorker();
        currentSessionKey = null;
        ticksInSession = 0;
        promptedForSeed = false;
        warnedHighRd = false;
        autoSeedAttempted = false;
        autoSeedRetryCount = 0;
        nextAutoSeedTick = 0;
        seedVerifyInProgress = false;
        if (clearVirtualLodService) {
            WorldGeneratorManager manager = DhParallelismMod.getManager();
            if (manager != null) {
                manager.getMetrics().reset();
                manager.getVirtualLodService().clearAll();
            }
        }
    }

    /**
     * Handles `/dhparallelism seed <rawSeed> [force]` on multiplayer servers without DH.
     */
    public void handleSeedCommand(Minecraft mc, String rawSeed, boolean force) {
        if (mc.level == null || mc.player == null) {
            return;
        }
        if (mc.hasSingleplayerServer()) {
            sendChat(mc, Component.translatable("dhparallelism.mp.singleplayer_seed")
                    .withStyle(ChatFormatting.YELLOW));
            return;
        }
        OptionalLong parsed = SeedVerifier.parseSeed(rawSeed);
        if (parsed.isEmpty()) {
            sendChat(mc, Component.translatable("dhparallelism.mp.invalid_seed", rawSeed)
                    .withStyle(ChatFormatting.RED));
            return;
        }
        applyMultiplayerSeed(mc, parsed.getAsLong(), force, false);
    }

    public void handleSeedClearCommand(Minecraft mc) {
        String serverKey = resolveServerKey(mc);
        stopMultiplayerWorker();
        boolean removed = seedStore.removeSeed(serverKey);
        sendChat(mc, Component.translatable(
                        removed ? "dhparallelism.mp.seed_cleared" : "dhparallelism.mp.seed_none_saved",
                        serverKey)
                .withStyle(ChatFormatting.YELLOW));
    }

    public void handleClearLodsCommand(Minecraft mc, boolean allDimensions) {
        handleClearLodsCommand(mc, allDimensions ? "all" : null);
    }

    /**
     * Returns tab-completion suggestions for {@code /dhp clearlods <dimension>}.
     */
    public List<String> getClearLodsDimensionSuggestions() {
        List<String> options = new ArrayList<>(List.of("overworld", "nether", "end", "all"));
        try {
            AbstractDhWorld dhWorld = SharedApi.getAbstractDhWorld();
            if (dhWorld != null) {
                for (IDhLevel lvl : dhWorld.getAllLoadedLevels()) {
                    if (lvl == null || lvl.getLevelWrapper() == null) {
                        continue;
                    }
                    String dimName = lvl.getLevelWrapper().getDimensionName();
                    if (dimName == null || dimName.isBlank()) {
                        continue;
                    }
                    String lower = dimName.toLowerCase(Locale.ROOT);
                    if (lower.equals("overworld") || lower.equals("minecraft:overworld")
                            || lower.equals("the_nether") || lower.equals("minecraft:the_nether")
                            || lower.equals("the_end") || lower.equals("minecraft:the_end")) {
                        continue;
                    }
                    if (!options.contains(dimName)) {
                        options.add(dimName);
                    }
                }
            }
        } catch (Throwable ignored) {
        }
        return options;
    }

    /**
     * Clears Distant Horizons LOD SQLite data for the current dimension ({@code rawDimension == null}),
     * all dimensions ({@code "all"}), or a specific dimension ({@code "overworld"}, {@code "nether"},
     * {@code "end"}, or any full/custom dimension identifier). Handles both currently loaded DH levels
     * and unloaded dimension SQLite files on disk.
     */
    public void handleClearLodsCommand(Minecraft mc, String rawDimension) {
        if (mc == null || mc.level == null) {
            return;
        }
        if (!clearLodDbInProgress.compareAndSet(false, true)) {
            sendChat(mc, Component.translatable("dhparallelism.mp.clearlods.in_progress")
                    .withStyle(ChatFormatting.YELLOW));
            return;
        }

        ClientLevel clientLevel = mc.level;
        String currentDimId = clientLevel.dimension().identifier().toString();
        String trimmed = rawDimension == null ? "" : rawDimension.trim();
        boolean allDimensions = "all".equalsIgnoreCase(trimmed);
        String targetDimId = allDimensions
                ? "all"
                : (trimmed.isEmpty() || "current".equalsIgnoreCase(trimmed))
                        ? currentDimId
                        : normalizeClearLodsDimension(trimmed);
        String targetDimPath = extractDimensionPath(targetDimId);
        boolean targetingCurrentDim = allDimensions || matchesDimension(currentDimId, targetDimId, targetDimPath);

        sendChat(mc, (allDimensions
                ? Component.translatable("dhparallelism.mp.clearlods.start_all")
                : Component.translatable("dhparallelism.mp.clearlods.start_dim", targetDimId))
                .withStyle(ChatFormatting.YELLOW));

        Thread cleaner = new Thread(() -> {
            try {
                AbstractDhWorld dhWorld = SharedApi.getAbstractDhWorld();
                if (dhWorld == null) {
                    sendChat(mc, Component.translatable("dhparallelism.mp.clearlods.no_world")
                            .withStyle(ChatFormatting.RED));
                    return;
                }

                List<IDhLevel> allLoaded = new ArrayList<>();
                List<IDhLevel> targets = new ArrayList<>();
                java.util.Set<java.io.File> loadedSaveDirs = new java.util.HashSet<>();
                for (IDhLevel lvl : dhWorld.getAllLoadedLevels()) {
                    if (lvl == null) {
                        continue;
                    }
                    allLoaded.add(lvl);
                    try {
                        var saveStruct = lvl.getSaveStructure();
                        if (saveStruct != null && lvl.getLevelWrapper() != null) {
                            java.io.File sf = saveStruct.getSaveFolder(lvl.getLevelWrapper());
                            if (sf != null) {
                                loadedSaveDirs.add(sf.getCanonicalFile());
                            }
                        }
                    } catch (Throwable ignored) {
                    }

                    if (allDimensions) {
                        targets.add(lvl);
                    } else {
                        Object wrapped = lvl.getLevelWrapper().getWrappedMcObject();
                        String dhName = lvl.getLevelWrapper().getDimensionName();
                        boolean matchByCurrentObj = targetingCurrentDim && wrapped == clientLevel;
                        if (matchByCurrentObj || matchesDimension(dhName, targetDimId, targetDimPath)) {
                            targets.add(lvl);
                        }
                    }
                }

                // 1. Cancel queued DH retrieval requests first so workers stop writing old data
                for (IDhLevel lvl : targets) {
                    FullDataSourceProviderV2 provider = lvl.getFullDataProvider();
                    if (provider != null) {
                        try {
                            // Safely drains queued retrieval tasks without nulling DH's worldGenQueueRef
                            provider.removeRetrievalRequestIf(pos -> true);
                        } catch (Throwable ignored) {
                        }
                    }
                }
                if (!targets.isEmpty()) {
                    try {
                        Thread.sleep(150);
                    } catch (InterruptedException ignored) {
                        Thread.currentThread().interrupt();
                    }
                }

                // 2. Delete all stored LOD sections & chunk hashes from loaded DH levels' SQLite DBs
                WorldGeneratorManager manager = DhParallelismMod.getManager();
                VirtualLodService virtualService = manager != null ? manager.getVirtualLodService() : null;
                if (virtualService != null) {
                    if (allDimensions) {
                        virtualService.clearCacheOnly();
                    } else {
                        virtualService.clearCacheForDimension(targetDimId);
                    }
                }
                long totalBytesCleared = 0L;
                int clearedLevels = 0;
                for (IDhLevel lvl : targets) {
                    FullDataSourceProviderV2 provider = lvl.getFullDataProvider();
                    if (provider != null && provider.repo != null) {
                        try {
                            totalBytesCleared += Math.max(0L, provider.repo.getTotalDataSizeInBytes());
                        } catch (Throwable ignored) {
                        }
                        provider.repo.deleteAll();
                        if (virtualService != null) {
                            virtualService.clearOverlayIndexForProvider(provider);
                        }
                        clearedLevels++;
                    }
                    if (lvl instanceof AbstractDhLevel absLvl && absLvl.chunkHashRepo != null) {
                        try {
                            absLvl.chunkHashRepo.deleteAll();
                        } catch (Throwable ignored) {
                        }
                    }
                }

                // 2b. Also clear unloaded dimension SQLite files on disk (e.g. running `/dhp clearlods end` while in Overworld)
                int clearedOfflineDirs = 0;
                if (allDimensions || targets.isEmpty()) {
                    List<java.io.File> offlineDirs = findUnloadedDhSaveDirs(
                            allLoaded, loadedSaveDirs, allDimensions, targetDimId, targetDimPath);
                    for (java.io.File dir : offlineDirs) {
                        long deletedBytes = deleteDhSqliteFilesInDir(dir);
                        if (deletedBytes > 0L) {
                            totalBytesCleared += deletedBytes;
                            clearedOfflineDirs++;
                        }
                    }
                }

                if (clearedLevels == 0 && clearedOfflineDirs == 0) {
                    sendChat(mc, Component.translatable("dhparallelism.mp.clearlods.not_found", targetDimId)
                            .withStyle(ChatFormatting.YELLOW));
                    return;
                }

                // 3. Clear DH render caches & reset telemetry so fresh GPU LODs regenerate immediately
                boolean clearedAnyClientCache = false;
                for (IDhLevel lvl : targets) {
                    if (lvl instanceof IDhClientLevel cl) {
                        try {
                            cl.clearRenderCache(true);
                            clearedAnyClientCache = true;
                        } catch (Throwable ignored) {
                        }
                    }
                }
                if (!clearedAnyClientCache && targetingCurrentDim) {
                    try {
                        DhApiRenderProxy.INSTANCE.clearRenderDataCache();
                    } catch (Throwable ignored) {
                    }
                }

                if (targetingCurrentDim) {
                    if (manager != null) {
                        manager.getMetrics().reset();
                    }
                    DhParallelismLoadingHud.reset();
                }

                double clearedMb = totalBytesCleared / (1024.0 * 1024.0);
                int totalCleared = clearedLevels + clearedOfflineDirs;
                String scope = allDimensions
                        ? (totalCleared + " dimension(s)")
                        : (clearedOfflineDirs > 0 && clearedLevels == 0
                                ? targetDimId + " (offline DB)"
                                : targetDimId);
                String tail = targetingCurrentDim
                        ? " — regenerating fresh LODs!"
                        : " — fresh LODs will generate next time you visit that dimension!";
                DhParallelismMod.LOGGER.info(
                        "Cleared Distant Horizons LOD database for {} ({} MB removed)",
                        scope, String.format(Locale.ROOT, "%.1f", clearedMb));
                sendChat(mc, Component.translatable(
                        "dhparallelism.mp.clearlods.done",
                        scope, String.format(Locale.ROOT, "%.1f", clearedMb), tail
                ).withStyle(ChatFormatting.GREEN));
            } catch (Throwable t) {
                DhParallelismMod.LOGGER.error("Failed to clear Distant Horizons LOD database", t);
                sendChat(mc, Component.translatable("dhparallelism.mp.clearlods.failed", String.valueOf(t.getMessage()))
                        .withStyle(ChatFormatting.RED));
            } finally {
                clearLodDbInProgress.set(false);
            }
        }, "DH-Parallelism-ClearLodDb");
        cleaner.setDaemon(true);
        cleaner.start();
    }

    private static String normalizeClearLodsDimension(String raw) {
        String lower = raw.trim().toLowerCase(Locale.ROOT);
        return switch (lower) {
            case "overworld", "minecraft:overworld" -> "minecraft:overworld";
            case "nether", "the_nether", "dim-1", "minecraft:the_nether" -> "minecraft:the_nether";
            case "end", "the_end", "dim1", "minecraft:the_end" -> "minecraft:the_end";
            default -> lower;
        };
    }

    private static String extractDimensionPath(String dimId) {
        int colon = dimId.indexOf(':');
        return colon >= 0 ? dimId.substring(colon + 1) : dimId;
    }

    private static boolean matchesDimension(String candidate, String targetDimId, String targetDimPath) {
        if (candidate == null || candidate.isBlank()) {
            return false;
        }
        String lower = candidate.trim().toLowerCase(Locale.ROOT);
        String normTarget = targetDimId.toLowerCase(Locale.ROOT);
        String normPath = targetDimPath.toLowerCase(Locale.ROOT);
        if (lower.equals(normTarget) || lower.equals(normPath) || lower.endsWith(":" + normPath)) {
            return true;
        }
        String sanitized = normTarget.replace(':', '_');
        return lower.equals(sanitized) || lower.endsWith("_" + normPath);
    }

    /**
     * Locates unloaded Distant Horizons dimension save directories on disk for both singleplayer
     * ({@code <world>/data}, {@code <world>/DIM-1/data}, {@code <world>/DIM1/data},
     * {@code <world>/dimensions/<ns>/<path>/data}) and multiplayer
     * ({@code Distant_Horizons_server_data/<server>/<dim>/}).
     */
    private static List<java.io.File> findUnloadedDhSaveDirs(
            List<IDhLevel> allLoaded,
            java.util.Set<java.io.File> loadedSaveDirs,
            boolean allDimensions,
            String targetDimId,
            String targetDimPath
    ) {
        List<java.io.File> found = new ArrayList<>();
        java.util.Set<java.io.File> seen = new java.util.HashSet<>(loadedSaveDirs);
        java.util.Set<java.io.File> candidateRoots = new java.util.LinkedHashSet<>();

        for (IDhLevel lvl : allLoaded) {
            try {
                var saveStruct = lvl.getSaveStructure();
                if (saveStruct == null || lvl.getLevelWrapper() == null) {
                    continue;
                }
                java.io.File sf = saveStruct.getSaveFolder(lvl.getLevelWrapper());
                if (sf == null) {
                    continue;
                }
                java.io.File parent = sf.getParentFile();
                if (parent != null) {
                    candidateRoots.add(parent);
                    // Singleplayer: <world>/data -> parent is <world>; <world>/DIM1/data -> grandparent is <world>
                    if ("data".equalsIgnoreCase(sf.getName()) && parent.getParentFile() != null) {
                        String pName = parent.getName();
                        if ("DIM-1".equals(pName) || "DIM1".equals(pName)) {
                            candidateRoots.add(parent.getParentFile());
                        } else if (parent.getParentFile().getParentFile() != null
                                && "dimensions".equals(parent.getParentFile().getParentFile().getName())
                                && parent.getParentFile().getParentFile().getParentFile() != null) {
                            candidateRoots.add(parent.getParentFile().getParentFile().getParentFile());
                        }
                    }
                }
            } catch (Throwable ignored) {
            }
        }

        for (java.io.File root : candidateRoots) {
            if (!root.isDirectory()) {
                continue;
            }
            // Case 1: Singleplayer world directory layout
            addIfUnloadedDhDir(found, seen, new java.io.File(root, "data"),
                    allDimensions || matchesDimension("minecraft:overworld", targetDimId, targetDimPath));
            addIfUnloadedDhDir(found, seen, new java.io.File(root, "DIM-1/data"),
                    allDimensions || matchesDimension("minecraft:the_nether", targetDimId, targetDimPath));
            addIfUnloadedDhDir(found, seen, new java.io.File(root, "DIM1/data"),
                    allDimensions || matchesDimension("minecraft:the_end", targetDimId, targetDimPath));

            java.io.File dimensionsDir = new java.io.File(root, "dimensions");
            if (dimensionsDir.isDirectory()) {
                java.io.File[] namespaces = dimensionsDir.listFiles(java.io.File::isDirectory);
                if (namespaces != null) {
                    for (java.io.File nsDir : namespaces) {
                        java.io.File[] dims = nsDir.listFiles(java.io.File::isDirectory);
                        if (dims != null) {
                            for (java.io.File dimDir : dims) {
                                String dimId = nsDir.getName() + ":" + dimDir.getName();
                                addIfUnloadedDhDir(found, seen, new java.io.File(dimDir, "data"),
                                        allDimensions || matchesDimension(dimId, targetDimId, targetDimPath));
                            }
                        }
                    }
                }
            }

            // Case 2: Multiplayer server save root (<serverFolder>/<dimFolder>/DistantHorizons.sqlite)
            java.io.File[] children = root.listFiles(java.io.File::isDirectory);
            if (children != null) {
                for (java.io.File child : children) {
                    String name = child.getName();
                    if ("data".equalsIgnoreCase(name) || "DIM-1".equals(name) || "DIM1".equals(name) || "dimensions".equals(name)) {
                        continue;
                    }
                    boolean match = allDimensions || matchesDimension(name, targetDimId, targetDimPath);
                    addIfUnloadedDhDir(found, seen, child, match);
                }
            }
        }
        return found;
    }

    private static void addIfUnloadedDhDir(
            List<java.io.File> found,
            java.util.Set<java.io.File> seen,
            java.io.File dir,
            boolean matches
    ) {
        if (!matches || dir == null || !dir.isDirectory()) {
            return;
        }
        try {
            java.io.File canon = dir.getCanonicalFile();
            if (seen.contains(canon)) {
                return;
            }
            java.io.File db = new java.io.File(canon, "DistantHorizons.sqlite");
            if (db.isFile()) {
                seen.add(canon);
                found.add(canon);
            }
        } catch (Throwable ignored) {
        }
    }

    private static long deleteDhSqliteFilesInDir(java.io.File dir) {
        long freed = 0L;
        String[] names = {
                "DistantHorizons.sqlite",
                "DistantHorizons.sqlite-wal",
                "DistantHorizons.sqlite-shm",
                "DistantHorizons.sqlite-journal"
        };
        for (String name : names) {
            java.io.File f = new java.io.File(dir, name);
            if (f.isFile()) {
                long len = f.length();
                if (f.delete()) {
                    freed += len;
                }
            }
        }
        return freed;
    }

    public void handleSeedStatusCommand(Minecraft mc) {
        WorkerSession s = activeMultiplayerSession;
        if (s != null && !s.stopped) {
            int dhRd = getDhRenderDistanceChunks();
            WorldGeneratorManager mgr = DhParallelismMod.getManager();
            int cachedSections = mgr != null
                    ? mgr.getVirtualLodService().getCache().getEntryCount(s.dimensionId)
                    : 0;
            sendChat(mc, Component.translatable(
                    "dhparallelism.mp.seed_status.active",
                    s.dimensionId, s.seed, String.format(Locale.ROOT, "%,d", cachedSections), dhRd
            ).withStyle(ChatFormatting.GREEN));
        } else {
            String serverKey = resolveServerKey(mc);
            OptionalLong saved = seedStore.getSeed(serverKey);
            sendChat(mc, (saved.isPresent()
                            ? Component.translatable("dhparallelism.mp.seed_status.saved", serverKey, saved.getAsLong())
                            : Component.translatable("dhparallelism.mp.seed_status.none"))
                    .withStyle(ChatFormatting.GRAY));
        }
    }

    private boolean applyMultiplayerSeed(Minecraft mc, long seed, boolean force, boolean silentAuto) {
        ClientLevel level = mc.level;
        if (level == null || mc.player == null) {
            return false;
        }
        WorldGeneratorManager manager = DhParallelismMod.getManager();
        if (manager == null) {
            return false;
        }
        DhParallelismConfig config = manager.getConfig();

        IDhClientLevel dhLevel = findMatchingDhClientLevel(level);
        if (dhLevel == null) {
            if (!silentAuto) {
                sendChat(mc, Component.translatable("dhparallelism.mp.level_not_loaded")
                        .withStyle(ChatFormatting.RED));
            }
            return false;
        }
        if (dhLevel instanceof DhClientLevel clientOnly && clientOnly.shouldDoWorldGen()) {
            if (!silentAuto) {
                sendChat(mc, Component.translatable("dhparallelism.mp.server_has_dh")
                        .withStyle(ChatFormatting.YELLOW));
            }
            return true;
        }

        ResourceKey<Level> dimension = level.dimension();
        if (!SeedVerifier.isVanillaSupportedDimension(dimension)) {
            if (!silentAuto) {
                sendChat(mc, Component.translatable("dhparallelism.mp.unsupported_dim", dimension.identifier().toString())
                        .withStyle(ChatFormatting.RED));
            }
            return true;
        }

        // Fast main-thread column snapshot (<0.1 ms, zero registry/noise work on render thread!)
        BlockPos playerPos = mc.player.blockPosition();
        List<SeedVerifier.ClientColumnSample> samples = SeedVerifier.snapshotClientLevel(level, playerPos, dimension);
        if (samples.size() < 8 && !force) {
            if (!silentAuto) {
                sendChat(mc, Component.literal("[DH Parallelism] Not enough chunks loaded around you yet to verify the seed; wait a moment and try again.")
                        .withStyle(ChatFormatting.YELLOW));
            }
            return false;
        }

        String serverKey = resolveServerKey(mc);
        long verifyEpoch = sessionEpoch.get();
        seedVerifyInProgress = true;

        // Run heavy VanillaRegistries / RandomState / 3D density verification asynchronously off the render thread
        Thread verifier = new Thread(() -> {
            try {
                Optional<SeedVerifier.DimensionWorldgen> optWorldgen = SeedVerifier.buildVanillaWorldgen(dimension, seed);
                if (verifyEpoch != sessionEpoch.get()) {
                    return;
                }
                if (optWorldgen.isEmpty()) {
                    if (!silentAuto) {
                        mc.execute(() -> sendChat(mc, Component.translatable(
                                "dhparallelism.mp.unsupported_dim", dimension.identifier().toString())
                                .withStyle(ChatFormatting.RED)));
                    }
                    return;
                }
                SeedVerifier.DimensionWorldgen worldgen = optWorldgen.get();
                SeedVerifier.VerificationResult check = SeedVerifier.verifyAgainstSnapshot(samples, seed, worldgen);
                if (verifyEpoch != sessionEpoch.get()) {
                    return;
                }

                mc.execute(() -> {
                    if (verifyEpoch != sessionEpoch.get()) {
                        return;
                    }
                    if (!check.enoughChunksLoaded() && !force) {
                        if (!silentAuto) {
                            sendChat(mc, Component.literal("[DH Parallelism] " + check.summary())
                                    .withStyle(ChatFormatting.YELLOW));
                        } else {
                            // Allow retry with backoff on next tick
                            autoSeedAttempted = false;
                            autoSeedRetryCount++;
                            if (autoSeedRetryCount >= 8) {
                                autoSeedAttempted = true;
                            } else {
                                nextAutoSeedTick = ticksInSession + (20 << Math.min(autoSeedRetryCount - 1, 4));
                            }
                        }
                        return;
                    }
                    if (!check.terrainMatched() && !force) {
                        sendChat(mc, Component.translatable("dhparallelism.mp.seed_mismatch", check.summary(), seed)
                                .withStyle(ChatFormatting.RED));
                        return;
                    }

                    seedStore.putSeed(serverKey, seed, force);
                    promptedForSeed = true;
                    autoSeedAttempted = true;

                    int dhRd = getDhRenderDistanceChunks();
                    sendChat(mc, Component.translatable(
                            "dhparallelism.mp.seed_verified",
                            check.summary(), dimension.identifier().toString(), dhRd
                    ).withStyle(ChatFormatting.GREEN));

                    startMultiplayerWorker(mc, serverKey, dimension.identifier().toString(), seed, worldgen, dhLevel, manager);
                });
            } catch (Throwable t) {
                DhParallelismMod.LOGGER.error("Async multiplayer seed verification failed", t);
            } finally {
                seedVerifyInProgress = false;
            }
        }, "DH-Parallelism-SeedVerify");
        verifier.setDaemon(true);
        verifier.setPriority(Thread.MIN_PRIORITY);
        verifier.start();
        return true;
    }

    private synchronized void startMultiplayerWorker(
            Minecraft mc,
            String serverKey,
            String dimId,
            long seed,
            SeedVerifier.DimensionWorldgen worldgen,
            IDhClientLevel dhLevel,
            WorldGeneratorManager manager
    ) {
        stopMultiplayerWorker();
        long epoch = sessionEpoch.incrementAndGet();
        multiplayerWorkerStarting = true;
        DhParallelismConfig config = manager.getConfig();

        Thread launcher = new Thread(() -> {
            long compileStartNanos = System.nanoTime();
            VulkanComputeContext vk = manager.getOrInitVulkan();
            if (epoch != sessionEpoch.get()) {
                return;
            }
            if (vk == null) {
                multiplayerWorkerStarting = false;
                String reason = manager.getGpuSummary();
                DhParallelismMod.LOGGER.error("Client-side multiplayer GPU LOD generator aborted: Vulkan {}", reason);
                mc.execute(() -> sendChat(mc, Component.translatable("dhparallelism.mp.vulkan_failed", reason)
                        .withStyle(ChatFormatting.RED)));
                return;
            }
            GpuLodWorldGenerator generator = null;
            WorldGeneratorManager.beginCompileStatus(dimId);
            try {
                WorldShaderAssembler.CompiledDimensionShader compiled = WorldShaderAssembler.assemble(
                        worldgen.settings(),
                        worldgen.randomState(),
                        worldgen.biomeSource(),
                        worldgen.hasSkyLight(),
                        worldgen.hasCeiling(),
                        config
                );
                IDhApiLevelWrapper levelWrapper = dhLevel.getLevelWrapper();
                generator = new GpuLodWorldGenerator(
                        "client:" + dimId, levelWrapper, compiled, vk, config, manager.getMetrics());
                WorldGeneratorManager.endCompileStatus();

                WorkerSession session = new WorkerSession(epoch, serverKey, dimId, seed, dhLevel, generator);
                synchronized (ClientMultiplayerLodManager.this) {
                    if (epoch != sessionEpoch.get()) {
                        generator.close();
                        return;
                    }
                    activeMultiplayerSession = session;
                    multiplayerWorkerStarting = false;
                    // Register inside the synchronized session guard so stopMultiplayerWorker()
                    // can never close this generator before registration and leave a closed handle registered.
                    manager.registerClientVirtualGenerator(dimId, generator);
                }

                manager.getVirtualLodService().clearCacheForDimension(dimId);
                try {
                    dhLevel.clearRenderCache(true);
                } catch (Throwable ignored) {
                }

                double compileSec = (System.nanoTime() - compileStartNanos) / 1_000_000_000.0;
                String gpuShort = generator.getShortGpuName();
                DhParallelismMod.LOGGER.info(
                        "Started client-side multiplayer Virtual GPU LOD generator for {} on {} in {}s (seed={})",
                        dimId, vk.getDeviceName(), String.format(Locale.ROOT, "%.1f", compileSec), seed);
                String secStr = String.format(Locale.ROOT, "%.1f", compileSec);
                mc.execute(() -> sendChat(mc, Component.translatable(
                        "dhparallelism.mp.shader_ready.virtual",
                        gpuShort, secStr
                ).withStyle(ChatFormatting.GREEN)));
            } catch (Throwable t) {
                WorldGeneratorManager.endCompileStatus();
                if (epoch == sessionEpoch.get()) {
                    multiplayerWorkerStarting = false;
                }
                DhParallelismMod.LOGGER.error("Client-side multiplayer GPU LOD generator error in {}", dimId, t);
                String errText = t.getClass().getSimpleName() + (t.getMessage() != null ? ": " + t.getMessage() : "");
                mc.execute(() -> sendChat(mc, Component.translatable("dhparallelism.mp.gen_failed", errText)
                        .withStyle(ChatFormatting.RED)));
                if (generator != null) {
                    try {
                        generator.close();
                    } catch (Throwable ignored) {
                    }
                }
            }
        }, "DH-Parallelism-MultiplayerGPU-" + dimId.replace(':', '_'));
        launcher.setDaemon(true);
        launcher.setPriority(Thread.MIN_PRIORITY);
        launcher.start();
    }

    private synchronized void stopMultiplayerWorker() {
        multiplayerWorkerStarting = false;
        WorkerSession s = activeMultiplayerSession;
        activeMultiplayerSession = null;
        if (s != null) {
            s.stopped = true;
            WorldGeneratorManager mgr = DhParallelismMod.getManager();
            if (mgr != null) {
                mgr.unregisterClientVirtualGenerator(s.dimensionId, s.generator);
                mgr.getVirtualLodService().clearCacheForDimension(s.dimensionId);
            }
            s.generator.beginFastShutdown();
            try {
                s.generator.close();
            } catch (Throwable ignored) {
            }
        }
    }

    public static int getDhRenderDistanceChunks() {
        try {
            Integer val = Config.Client.Advanced.Graphics.Quality.lodChunkRenderDistanceRadius.get();
            return val != null ? Math.max(16, val) : 128;
        } catch (Throwable ignored) {
            return 128;
        }
    }

    private static IDhClientLevel findMatchingDhClientLevel(ClientLevel clientLevel) {
        try {
            AbstractDhWorld world = SharedApi.getAbstractDhWorld();
            if (world == null) {
                return null;
            }
            for (IDhLevel lvl : world.getAllLoadedLevels()) {
                if (lvl instanceof IDhClientLevel cl) {
                    Object wrapped = cl.getLevelWrapper().getWrappedMcObject();
                    if (wrapped == clientLevel) {
                        return cl;
                    }
                    // Fallback match by dimension name in case wrapper holds a proxy
                    String dimName = clientLevel.dimension().identifier().toString();
                    if (dimName.equals(cl.getLevelWrapper().getDimensionName())) {
                        return cl;
                    }
                }
            }
        } catch (Throwable ignored) {
        }
        return null;
    }

    private static String resolveServerKey(Minecraft mc) {
        ServerData data = mc.getCurrentServer();
        if (data != null && data.ip != null && !data.ip.isBlank()) {
            return MultiplayerSeedStore.normalizeServerKey(data.ip);
        }
        return "multiplayer";
    }

    public GpuLodWorldGenerator getActiveMultiplayerGenerator() {
        WorkerSession mpSession = activeMultiplayerSession;
        return (mpSession != null && !mpSession.stopped) ? mpSession.generator : null;
    }

    private static void sendChat(Minecraft mc, Component msg) {
        mc.execute(() -> {
            if (mc.player != null) {
                mc.player.sendSystemMessage(msg);
            } else if (mc.gui != null) {
                mc.gui.chatListener().handleSystemMessage(msg, false);
            }
        });
    }
}
