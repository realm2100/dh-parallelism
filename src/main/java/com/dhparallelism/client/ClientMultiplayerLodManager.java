package com.dhparallelism.client;

import com.dhparallelism.DhParallelismMod;
import com.dhparallelism.compiler.WorldShaderAssembler;
import com.dhparallelism.config.DhParallelismConfig;
import com.dhparallelism.generator.GpuLodWorldGenerator;
import com.dhparallelism.generator.WorldGeneratorManager;
import com.dhparallelism.vulkan.VulkanComputeContext;
import com.seibel.distanthorizons.api.enums.worldGeneration.EDhApiWorldGenerationStep;
import com.seibel.distanthorizons.api.interfaces.world.IDhApiLevelWrapper;
import com.seibel.distanthorizons.core.api.internal.SharedApi;
import com.seibel.distanthorizons.core.config.Config;
import com.seibel.distanthorizons.core.util.FormatUtil;
import com.seibel.distanthorizons.core.dataObjects.fullData.sources.FullDataSourceV2;
import com.seibel.distanthorizons.core.file.fullDatafile.V2.FullDataSourceProviderV2;
import com.seibel.distanthorizons.core.level.DhClientLevel;
import com.seibel.distanthorizons.core.level.IDhClientLevel;
import com.seibel.distanthorizons.core.level.IDhLevel;
import com.seibel.distanthorizons.core.pos.DhSectionPos;
import com.seibel.distanthorizons.core.world.AbstractDhWorld;
import it.unimi.dsi.fastutil.bytes.ByteArrayList;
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
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalLong;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.Semaphore;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Client-side controller providing:
 *  1. Multiplayer GPU LOD generation on servers WITHOUT Distant Horizons installed (after user enters
 *     and verifies the world seed via /dhparallelism seed <seed>).
 *  2. Configurable lookahead pre-generation ring (default +64 chunks beyond DH render distance) in both
 *     multiplayer and singleplayer so moving around doesn't trigger generation spikes.
 *  3. High DH render distance warning (default > 512 chunks) with automatic lookahead safety cap.
 */
public final class ClientMultiplayerLodManager {
    private static final int JOIN_HANDSHAKE_GRACE_TICKS = 60; // 3 seconds for DH server handshake + chunks to arrive
    private static final int MAX_IN_FLIGHT_SQLITE_WRITES = 6;
    private static final int SECTION_COLUMN_COUNT = FullDataSourceV2.WIDTH * FullDataSourceV2.WIDTH; // 4096
    private static final int MAX_VERIFIED_TIMESTAMP_CACHE = 16_384;
    /** Sentinel returned by checkNeedsGeneration when all 4096 columns are already >= FEATURES. */
    private static final byte[] SENTINEL_ALREADY_COMPLETE = new byte[0];
    /** Sentinel returned by checkNeedsGeneration when the entire section should be written without masking. */
    private static final byte[] SENTINEL_GENERATE_FULL = new byte[1];

    private final MultiplayerSeedStore seedStore = MultiplayerSeedStore.loadDefault();

    private String currentSessionKey = null;
    private int ticksInSession = 0;
    private boolean promptedForSeed = false;
    private boolean warnedHighRd = false;
    private boolean autoSeedAttempted = false;
    private long lastChatLogProgressMs = 0L;

    private volatile WorkerSession activeMultiplayerSession = null;
    private volatile boolean multiplayerWorkerStarting = false;
    private volatile Thread singleplayerLookaheadThread = null;
    private volatile boolean singleplayerLookaheadRunning = false;
    private final AtomicLong sessionEpoch = new AtomicLong(0);

    private static final class WorkerSession {
        final long epoch;
        final String serverKey;
        final String dimensionId;
        final long seed;
        final IDhClientLevel dhLevel;
        final GpuLodWorldGenerator generator;
        final AtomicInteger generatedSections = new AtomicInteger();
        final AtomicLong lastProgressUiMs = new AtomicLong();
        /** Worker-thread-only cache of pos -> LastModifiedUnixDateTime already verified 100% hole-free. */
        final Map<Long, Long> verifiedCompleteTimestamps = new HashMap<>();
        volatile boolean stopped = false;
        Thread workerThread;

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
                resetSession();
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
            resetSession();
            currentSessionKey = sessionKey;
        }

        ticksInSession++;

        // 0. Independent DH Parallelism Progress HUD (every 10 ticks = 0.5s, decoupled from DH's progress setting!)
        if (ticksInSession % 10 == 0) {
            updateDecoupledProgressHud(mc, dimId, isSingleplayer, manager, config);
        }

        if (ticksInSession % 20 != 0) {
            return;
        }

        // 1. High DH render distance warning (once per session, both singleplayer & multiplayer)
        int dhRd = getDhRenderDistanceChunks();
        if (!warnedHighRd && dhRd > config.highRenderDistanceWarningThreshold) {
            warnedHighRd = true;
            sendChat(mc, Component.literal(String.format(
                    Locale.ROOT,
                    "[DH Parallelism] Warning: Distant Horizons render distance is very high (%d chunks > %d). "
                            + "LOD area scales with r^2 and may use heavy VRAM/disk space. Extra lookahead pre-generation is paused above %d.",
                    dhRd, config.highRenderDistanceWarningThreshold, config.highRenderDistanceWarningThreshold
            )).withStyle(ChatFormatting.YELLOW));
        }

        if (!config.enabled) {
            return;
        }

        // 2. Singleplayer: gentle lookahead ring beyond DH render distance once main queue is idle
        if (isSingleplayer) {
            if (ticksInSession >= JOIN_HANDSHAKE_GRACE_TICKS
                    && config.lookaheadBufferChunks > 0
                    && dhRd <= config.highRenderDistanceWarningThreshold
                    && !singleplayerLookaheadRunning) {
                startSingleplayerLookahead(mc, dimId, manager);
            }
            return;
        }

        // 3. Multiplayer without DH installed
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

        if (multiplayerWorkerStarting || (activeMultiplayerSession != null && !activeMultiplayerSession.stopped)) {
            return;
        }

        // Try saved seed automatically once enough client chunks have loaded
        if (!autoSeedAttempted) {
            MultiplayerSeedStore.SeedEntry saved = seedStore.getEntry(serverKey);
            if (saved != null) {
                boolean resolved = applyMultiplayerSeed(mc, saved.seed, saved.forced, true);
                if (resolved) {
                    autoSeedAttempted = true;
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
                                    Component.literal("Click to enter this server's world seed"))));
            Component msg = Component.literal("[DH Parallelism] ")
                    .withStyle(ChatFormatting.GOLD)
                    .append(Component.literal("This server does not have Distant Horizons installed. Run ")
                            .withStyle(ChatFormatting.GRAY))
                    .append(clickable)
                    .append(Component.literal(" to generate distant LODs on your GPU.")
                            .withStyle(ChatFormatting.GRAY));
            sendChat(mc, msg);
        }
    }

    public void onDisconnect() {
        resetSession();
    }

    public synchronized void resetSession() {
        sessionEpoch.incrementAndGet();
        stopMultiplayerWorker();
        stopSingleplayerLookahead();
        currentSessionKey = null;
        ticksInSession = 0;
        promptedForSeed = false;
        warnedHighRd = false;
        autoSeedAttempted = false;
        WorldGeneratorManager manager = DhParallelismMod.getManager();
        if (manager != null) {
            manager.getMetrics().reset();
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
            sendChat(mc, Component.literal("[DH Parallelism] You are in singleplayer — the world seed is already read automatically.")
                    .withStyle(ChatFormatting.YELLOW));
            return;
        }
        OptionalLong parsed = SeedVerifier.parseSeed(rawSeed);
        if (parsed.isEmpty()) {
            sendChat(mc, Component.literal("[DH Parallelism] Invalid seed: '" + rawSeed + "'")
                    .withStyle(ChatFormatting.RED));
            return;
        }
        applyMultiplayerSeed(mc, parsed.getAsLong(), force, false);
    }

    public void handleSeedClearCommand(Minecraft mc) {
        String serverKey = resolveServerKey(mc);
        stopMultiplayerWorker();
        boolean removed = seedStore.removeSeed(serverKey);
        sendChat(mc, Component.literal(removed
                        ? "[DH Parallelism] Cleared saved seed and stopped client GPU LOD generation for " + serverKey + "."
                        : "[DH Parallelism] No saved seed found for " + serverKey + ".")
                .withStyle(ChatFormatting.YELLOW));
    }

    public void handleSeedStatusCommand(Minecraft mc) {
        WorkerSession s = activeMultiplayerSession;
        if (s != null && !s.stopped) {
            int dhRd = getDhRenderDistanceChunks();
            int buf = computeEffectiveLookahead(dhRd, DhParallelismMod.getManager().getConfig());
            sendChat(mc, Component.literal(String.format(
                    Locale.ROOT,
                    "[DH Parallelism] Multiplayer GPU LOD ACTIVE (%s, seed=%d): %,d sections generated | DH RD=%d + %d lookahead = %d chunks.",
                    s.dimensionId, s.seed, s.generatedSections.get(), dhRd, buf, dhRd + buf
            )).withStyle(ChatFormatting.GREEN));
        } else {
            String serverKey = resolveServerKey(mc);
            OptionalLong saved = seedStore.getSeed(serverKey);
            sendChat(mc, Component.literal(saved.isPresent()
                            ? "[DH Parallelism] Saved seed for " + serverKey + ": " + saved.getAsLong() + " (idle)."
                            : "[DH Parallelism] No active multiplayer seed generator. Use /dhparallelism seed <seed>.")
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
                sendChat(mc, Component.literal("[DH Parallelism] Distant Horizons client level is not loaded yet. Try again in a moment.")
                        .withStyle(ChatFormatting.RED));
            }
            return false;
        }
        if (dhLevel instanceof DhClientLevel clientOnly && clientOnly.shouldDoWorldGen()) {
            if (!silentAuto) {
                sendChat(mc, Component.literal("[DH Parallelism] This server already has Distant Horizons installed; server-side DH handles LODs.")
                        .withStyle(ChatFormatting.YELLOW));
            }
            return true;
        }

        ResourceKey<Level> dimension = level.dimension();
        Optional<SeedVerifier.DimensionWorldgen> optWorldgen = SeedVerifier.buildVanillaWorldgen(dimension, seed);
        if (optWorldgen.isEmpty()) {
            if (!silentAuto) {
                sendChat(mc, Component.literal("[DH Parallelism] Client-side GPU seed generation supports vanilla Overworld, Nether, and End dimensions (current: "
                        + dimension.identifier() + ").").withStyle(ChatFormatting.RED));
            }
            return true;
        }

        SeedVerifier.DimensionWorldgen worldgen = optWorldgen.get();
        BlockPos playerPos = mc.player.blockPosition();
        SeedVerifier.VerificationResult check = SeedVerifier.verifyAgainstClientLevel(level, playerPos, seed, worldgen);

        if (!check.enoughChunksLoaded() && !force) {
            if (!silentAuto) {
                sendChat(mc, Component.literal("[DH Parallelism] " + check.summary())
                        .withStyle(ChatFormatting.YELLOW));
            }
            return false;
        }

        if (!check.terrainMatched() && !force) {
            sendChat(mc, Component.literal("[DH Parallelism] Seed does not match currently rendered chunks ("
                    + check.summary() + ") — either the seed is incorrect or this server uses custom worldgen. Run '/dhparallelism seed "
                    + seed + " force' to generate anyway.")
                    .withStyle(ChatFormatting.RED));
            return true;
        }

        String serverKey = resolveServerKey(mc);
        seedStore.putSeed(serverKey, seed, force);
        promptedForSeed = true;
        autoSeedAttempted = true;

        int dhRd = getDhRenderDistanceChunks();
        int effectiveBuf = computeEffectiveLookahead(dhRd, config);
        sendChat(mc, Component.literal(String.format(
                Locale.ROOT,
                "[DH Parallelism] Seed verified (%s)! Compiling Vulkan GPU LOD generator for %s (target radius: %d + %d lookahead = %d chunks)...",
                check.summary(), dimension.identifier(), dhRd, effectiveBuf, dhRd + effectiveBuf
        )).withStyle(ChatFormatting.GREEN));

        startMultiplayerWorker(mc, serverKey, dimension.identifier().toString(), seed, worldgen, dhLevel, manager);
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
                mc.execute(() -> sendChat(mc, Component.literal(
                        "[DH Parallelism] Could not initialize Vulkan compute GPU (" + reason
                                + "). Update your GPU drivers or check latest.log.")
                        .withStyle(ChatFormatting.RED)));
                return;
            }
            GpuLodWorldGenerator generator = null;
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

                WorkerSession session = new WorkerSession(epoch, serverKey, dimId, seed, dhLevel, generator);
                synchronized (ClientMultiplayerLodManager.this) {
                    if (epoch != sessionEpoch.get()) {
                        generator.close();
                        return;
                    }
                    activeMultiplayerSession = session;
                    multiplayerWorkerStarting = false;
                    session.workerThread = Thread.currentThread();
                }

                double compileSec = (System.nanoTime() - compileStartNanos) / 1_000_000_000.0;
                String gpuShort = generator.getShortGpuName();
                DhParallelismMod.LOGGER.info(
                        "Started client-side multiplayer GPU LOD generator for {} on {} in {}s (seed={})",
                        dimId, vk.getDeviceName(), String.format(Locale.ROOT, "%.1f", compileSec), seed);
                mc.execute(() -> sendChat(mc, Component.literal(String.format(
                        Locale.ROOT,
                        "[DH Parallelism] GPU shader ready on %s (%.1fs) — generating LODs...",
                        gpuShort, compileSec
                )).withStyle(ChatFormatting.GREEN)));

                runMultiplayerGenerationLoop(mc, session, config);
            } catch (Throwable t) {
                if (epoch == sessionEpoch.get()) {
                    multiplayerWorkerStarting = false;
                }
                DhParallelismMod.LOGGER.error("Client-side multiplayer GPU LOD generator error in {}", dimId, t);
                String errText = t.getClass().getSimpleName() + (t.getMessage() != null ? ": " + t.getMessage() : "");
                mc.execute(() -> sendChat(mc, Component.literal(
                        "[DH Parallelism] GPU LOD generator failed (" + errText + "). Check latest.log.")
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
        launcher.start();
    }

    private void runMultiplayerGenerationLoop(Minecraft mc, WorkerSession session, DhParallelismConfig config) {
        FullDataSourceProviderV2 provider = session.dhLevel.getFullDataProvider();
        if (provider == null || provider.repo == null) {
            return;
        }
        Semaphore writePermits = new Semaphore(MAX_IN_FLIGHT_SQLITE_WRITES);
        ByteArrayList stepBuf = new ByteArrayList(SECTION_COLUMN_COUNT);

        try {
            while (!session.stopped && session.epoch == sessionEpoch.get()) {
                if (!config.enabled) {
                    Thread.sleep(500);
                    continue;
                }
                var player = mc.player;
                if (player == null || mc.level == null) {
                    break;
                }

                int playerChunkX = player.chunkPosition().x();
                int playerChunkZ = player.chunkPosition().z();
                int dhRd = getDhRenderDistanceChunks();
                int effectiveBuf = computeEffectiveLookahead(dhRd, config);
                int targetRadiusChunks = Math.max(16, dhRd + effectiveBuf);

                // Pass 1: Bottom-up repair of ALL preexisting partially-filled sections (detail 0 -> 4)
                // touching previously visited chunks so no empty holes remain alongside real chunk data,
                // and no partially-empty finer child ever propagates holes upward over coarser parents.
                int repairedExisting = repairPartiallyFilledExistingSections(
                        session, provider, writePermits, MAX_IN_FLIGHT_SQLITE_WRITES, stepBuf,
                        playerChunkX, playerChunkZ, targetRadiusChunks, false
                );

                // Pass 2: Spiral outward from radius 0 (NOT client renderDistance, which may exceed server
                // view-distance and leave a moat!). Any already-visited real LIGHT chunks are preserved
                // column-by-column while empty/unvisited columns in the same section are cleanly filled.
                int generatedThisPass = repairedExisting + generateSpiralRings(
                        session, provider, writePermits, stepBuf,
                        playerChunkX, playerChunkZ,
                        0, targetRadiusChunks,
                        config.forceDetail0Everywhere, false
                );

                // Ensure all async SQLite merges from this pass finish committing before the next scan
                if (generatedThisPass > 0) {
                    drainWritePermits(writePermits, MAX_IN_FLIGHT_SQLITE_WRITES);
                } else {
                    Thread.sleep(400);
                }
            }
        } catch (InterruptedException ignored) {
        } finally {
            // Wait briefly for pending writes then close pipeline cleanly
            try {
                writePermits.tryAcquire(MAX_IN_FLIGHT_SQLITE_WRITES, 3, TimeUnit.SECONDS);
            } catch (InterruptedException ignored) {
            }
            session.generator.close();
        }
    }

    private synchronized void startSingleplayerLookahead(Minecraft mc, String dimId, WorldGeneratorManager manager) {
        stopSingleplayerLookahead();
        long epoch = sessionEpoch.get();
        singleplayerLookaheadRunning = true;

        Thread t = new Thread(() -> {
            final int spPermits = 4;
            Semaphore writePermits = new Semaphore(spPermits);
            ByteArrayList stepBuf = new ByteArrayList(SECTION_COLUMN_COUNT);
            WorkerSession wrapper = null;
            try {
                while (singleplayerLookaheadRunning && epoch == sessionEpoch.get()) {
                    DhParallelismConfig config = manager.getConfig();
                    int dhRd = getDhRenderDistanceChunks();
                    int effectiveBuf = computeEffectiveLookahead(dhRd, config);
                    if (!config.enabled || effectiveBuf <= 0 || mc.level == null || mc.player == null) {
                        Thread.sleep(1000);
                        continue;
                    }

                    GpuLodWorldGenerator gen = manager.getGeneratorFor(dimId);
                    IDhClientLevel dhLevel = findMatchingDhClientLevel(mc.level);
                    if (gen == null || !gen.isGpuActive() || !gen.isIdle() || dhLevel == null) {
                        Thread.sleep(600);
                        continue;
                    }

                    FullDataSourceProviderV2 provider = dhLevel.getFullDataProvider();
                    if (provider == null || provider.repo == null) {
                        Thread.sleep(1000);
                        continue;
                    }

                    if (wrapper == null || wrapper.generator != gen || wrapper.dhLevel != dhLevel) {
                        wrapper = new WorkerSession(epoch, "singleplayer", dimId, 0L, dhLevel, gen);
                    }

                    int playerCx = mc.player.chunkPosition().x();
                    int playerCz = mc.player.chunkPosition().z();

                    // Pre-generate only the outer lookahead ring [dhRd .. dhRd + effectiveBuf]
                    int generated = generateSpiralRings(
                            wrapper, provider, writePermits, stepBuf,
                            playerCx, playerCz,
                            dhRd, dhRd + effectiveBuf,
                            config.forceDetail0Everywhere, true
                    );
                    if (generated > 0) {
                        drainWritePermits(writePermits, spPermits);
                    }
                    Thread.sleep(generated == 0 ? 1500 : 150);
                }
            } catch (InterruptedException ignored) {
            } catch (Throwable err) {
                DhParallelismMod.LOGGER.debug("Singleplayer lookahead paused: {}", err.getMessage());
            } finally {
                singleplayerLookaheadRunning = false;
            }
        }, "DH-Parallelism-Lookahead-" + dimId.replace(':', '_'));
        t.setDaemon(true);
        singleplayerLookaheadThread = t;
        t.start();
    }

    /**
     * Scans all existing sections in SQLite within {@code radiusChunks} bottom-up (detail 0 -> 4) and
     * fills any unpopulated ({@code EMPTY} / {@code DOWN_SAMPLED}) hole columns while strictly preserving
     * every preexisting {@code LIGHT} (real visited chunk) and {@code FEATURES} column.
     */
    private int repairPartiallyFilledExistingSections(
            WorkerSession session,
            FullDataSourceProviderV2 provider,
            Semaphore writePermits,
            int totalPermits,
            ByteArrayList stepBuf,
            int centerCx,
            int centerCz,
            int radiusChunks,
            boolean singleplayerLookahead
    ) throws InterruptedException {
        int totalRepaired = 0;
        List<FullDataSourceV2> batch = new ArrayList<>(GpuLodWorldGenerator.MAX_BATCH_TILES);
        List<byte[]> batchMasks = new ArrayList<>(GpuLodWorldGenerator.MAX_BATCH_TILES);

        for (byte dataDetail = 0; dataDetail <= 4; dataDetail++) {
            if (isSessionAborted(session, singleplayerLookahead)) {
                closeBatch(batch, batchMasks);
                return totalRepaired;
            }

            byte sectionDetail = (byte) (DhSectionPos.SECTION_MINIMUM_DETAIL_LEVEL + dataDetail);
            int chunksPerSection = 4 << dataDetail;
            int minSecX = Math.floorDiv(centerCx - radiusChunks, chunksPerSection);
            int maxSecX = Math.floorDiv(centerCx + radiusChunks, chunksPerSection);
            int minSecZ = Math.floorDiv(centerCz - radiusChunks, chunksPerSection);
            int maxSecZ = Math.floorDiv(centerCz + radiusChunks, chunksPerSection);

            Map<Long, Long> existingMap = provider.repo.getTimestampsForRange(
                    sectionDetail, minSecX, minSecZ, maxSecX + 1, maxSecZ + 1);
            if (existingMap == null || existingMap.isEmpty()) {
                continue;
            }

            // Collect candidate existing sections whose timestamps haven't been verified complete yet,
            // sorted closest-to-player first so visible holes around the player vanish immediately.
            // Strictly bounded to radiusChunks so outer applyToParent edge sections beyond target radius
            // aren't chased into an extra halo of coarse detail-4 generations.
            List<long[]> candidates = new ArrayList<>();
            long maxR2 = (long) radiusChunks * radiusChunks;
            for (Map.Entry<Long, Long> entry : existingMap.entrySet()) {
                long pos = entry.getKey();
                Long ts = entry.getValue();
                if (ts != null && ts.equals(session.verifiedCompleteTimestamps.get(pos))) {
                    continue;
                }
                int secX = DhSectionPos.getX(pos);
                int secZ = DhSectionPos.getZ(pos);
                long dCx = (secX * chunksPerSection + (chunksPerSection >> 1)) - (long) centerCx;
                long dCz = (secZ * chunksPerSection + (chunksPerSection >> 1)) - (long) centerCz;
                long dist2 = dCx * dCx + dCz * dCz;
                if (dist2 <= maxR2) {
                    candidates.add(new long[]{pos, dist2, ts != null ? ts : -1L});
                }
            }
            if (candidates.isEmpty()) {
                continue;
            }
            candidates.sort(Comparator.comparingLong(a -> a[1]));

            int repairedThisDetail = 0;
            for (long[] c : candidates) {
                if (isSessionAborted(session, singleplayerLookahead)) {
                    closeBatch(batch, batchMasks);
                    return totalRepaired;
                }
                long pos = c[0];
                Long ts = c[2] >= 0L ? c[2] : null;
                byte[] mask = checkNeedsGeneration(provider, pos, ts, stepBuf, session);
                if (mask == SENTINEL_ALREADY_COMPLETE) {
                    continue;
                }

                batch.add(FullDataSourceV2.createEmpty(pos));
                batchMasks.add(mask == SENTINEL_GENERATE_FULL ? null : mask);
                if (batch.size() >= GpuLodWorldGenerator.MAX_BATCH_TILES) {
                    int flushed = flushStandaloneBatch(session, writePermits, batch, batchMasks, dataDetail, singleplayerLookahead);
                    repairedThisDetail += flushed;
                    totalRepaired += flushed;
                }
            }

            if (!batch.isEmpty()) {
                int flushed = flushStandaloneBatch(session, writePermits, batch, batchMasks, dataDetail, singleplayerLookahead);
                repairedThisDetail += flushed;
                totalRepaired += flushed;
            }

            // Wait for finer detail repairs to commit before repairing parents so child->parent propagation
            // always sees complete children.
            if (repairedThisDetail > 0) {
                drainWritePermits(writePermits, totalPermits);
            }
        }
        return totalRepaired;
    }

    /**
     * Generates missing LOD sections (and fills any holes in partially-filled sections) spiralling
     * outward from {@code (centerCx, centerCz)} between {@code minRadiusChunks} and {@code maxRadiusChunks},
     * choosing distance-appropriate detail levels (or detail 0 everywhere when {@code forceDetail0} is true).
     * Never overwrites preexisting visited real chunks ({@code LIGHT}) or already-complete columns!
     */
    private int generateSpiralRings(
            WorkerSession session,
            FullDataSourceProviderV2 provider,
            Semaphore writePermits,
            ByteArrayList stepBuf,
            int centerCx,
            int centerCz,
            int minRadiusChunks,
            int maxRadiusChunks,
            boolean forceDetail0,
            boolean singleplayerLookahead
    ) throws InterruptedException {
        int totalGenerated = 0;

        // Ring definitions: {dataDetail, innerChunkRadius, outerChunkRadius}
        // Generous overlaps (>= 2x chunksPerSection) guarantee no section corner falls into a ring crack.
        int[][] rings = forceDetail0
                ? new int[][]{{0, minRadiusChunks, maxRadiusChunks}}
                : new int[][]{
                {0, minRadiusChunks, Math.min(maxRadiusChunks, 40)},
                {1, Math.max(minRadiusChunks, 24), Math.min(maxRadiusChunks, 104)},
                {2, Math.max(minRadiusChunks, 72), Math.min(maxRadiusChunks, 208)},
                {3, Math.max(minRadiusChunks, 144), Math.min(maxRadiusChunks, 416)},
                {4, Math.max(minRadiusChunks, 288), maxRadiusChunks}
        };

        List<FullDataSourceV2> batch = new ArrayList<>(GpuLodWorldGenerator.MAX_BATCH_TILES);
        List<byte[]> batchMasks = new ArrayList<>(GpuLodWorldGenerator.MAX_BATCH_TILES);

        for (int[] ring : rings) {
            byte dataDetail = (byte) ring[0];
            int innerR = ring[1];
            int outerR = ring[2];
            if (outerR <= innerR) {
                continue;
            }

            byte sectionDetail = (byte) (DhSectionPos.SECTION_MINIMUM_DETAIL_LEVEL + dataDetail);
            int chunksPerSection = 4 << dataDetail; // 64 blocks = 4 chunks at detail 0
            int centerSecX = Math.floorDiv(centerCx, chunksPerSection);
            int centerSecZ = Math.floorDiv(centerCz, chunksPerSection);
            int minSecR = Math.max(0, (innerR - chunksPerSection) / chunksPerSection);
            int maxSecR = (outerR + chunksPerSection - 1) / chunksPerSection;
            int effInnerR = Math.max(0, innerR - (chunksPerSection >> 1));
            long minR2 = innerR <= 0 ? 0L : (long) effInnerR * effInnerR;
            long maxR2 = (long) outerR * outerR;

            // Single indexed SQLite range query for all existing sections in this ring's bounding box
            Map<Long, Long> existingMap = provider.repo.getTimestampsForRange(
                    sectionDetail,
                    centerSecX - maxSecR, centerSecZ - maxSecR,
                    centerSecX + maxSecR + 1, centerSecZ + maxSecR + 1
            );

            for (int sr = minSecR; sr <= maxSecR; sr++) {
                if (isSessionAborted(session, singleplayerLookahead)) {
                    closeBatch(batch, batchMasks);
                    return totalGenerated;
                }
                // In singleplayer lookahead, yield immediately if DH's main queue becomes busy
                if (singleplayerLookahead && !session.generator.isIdle()) {
                    closeBatch(batch, batchMasks);
                    return totalGenerated;
                }

                for (int dx = -sr; dx <= sr; dx++) {
                    for (int dz = -sr; dz <= sr; dz++) {
                        if (sr > 0 && Math.abs(dx) != sr && Math.abs(dz) != sr) {
                            continue;
                        }
                        if (isSessionAborted(session, singleplayerLookahead)) {
                            closeBatch(batch, batchMasks);
                            return totalGenerated;
                        }

                        int secX = centerSecX + dx;
                        int secZ = centerSecZ + dz;
                        int secCenterCx = secX * chunksPerSection + (chunksPerSection >> 1);
                        int secCenterCz = secZ * chunksPerSection + (chunksPerSection >> 1);
                        long dCx = secCenterCx - centerCx;
                        long dCz = secCenterCz - centerCz;
                        long dist2 = dCx * dCx + dCz * dCz;
                        if (dist2 < minR2 || dist2 > maxR2) {
                            continue;
                        }

                        long pos = DhSectionPos.encode(sectionDetail, secX, secZ);
                        Long existingTs = existingMap != null ? existingMap.get(pos) : null;
                        byte[] mask = checkNeedsGeneration(provider, pos, existingTs, stepBuf, session);
                        if (mask == SENTINEL_ALREADY_COMPLETE) {
                            continue;
                        }

                        batch.add(FullDataSourceV2.createEmpty(pos));
                        batchMasks.add(mask == SENTINEL_GENERATE_FULL ? null : mask);
                        if (batch.size() >= GpuLodWorldGenerator.MAX_BATCH_TILES) {
                            totalGenerated += flushStandaloneBatch(session, writePermits, batch, batchMasks, dataDetail, singleplayerLookahead);
                        }
                    }
                }
            }

            if (!batch.isEmpty()) {
                totalGenerated += flushStandaloneBatch(session, writePermits, batch, batchMasks, dataDetail, singleplayerLookahead);
            }
        }
        return totalGenerated;
    }

    /**
     * Checks whether section {@code pos} is missing or has any unpopulated ({@code < FEATURES}) hole columns.
     * Returns {@link #SENTINEL_ALREADY_COMPLETE} if all 4096 columns are already filled, {@link #SENTINEL_GENERATE_FULL}
     * if the entire section should be written, or a 4096-byte copy of existing column generation steps to preserve.
     */
    private static byte[] checkNeedsGeneration(
            FullDataSourceProviderV2 provider,
            long pos,
            Long existingTimestamp,
            ByteArrayList stepBuf,
            WorkerSession session
    ) {
        if (existingTimestamp == null) {
            return SENTINEL_GENERATE_FULL;
        }
        if (existingTimestamp.equals(session.verifiedCompleteTimestamps.get(pos))) {
            return SENTINEL_ALREADY_COMPLETE;
        }

        stepBuf.clear();
        provider.repo.getColumnGenerationStepForPos(pos, stepBuf);
        if (!hasUnpopulatedColumns(stepBuf)) {
            if (session.verifiedCompleteTimestamps.size() >= MAX_VERIFIED_TIMESTAMP_CACHE) {
                session.verifiedCompleteTimestamps.clear();
            }
            session.verifiedCompleteTimestamps.put(pos, existingTimestamp);
            return SENTINEL_ALREADY_COMPLETE;
        }

        // Section exists in SQLite but has holes (e.g., touches preexisting visited chunks):
        // preserve every column that already has >= FEATURES (including real LIGHT chunks).
        session.verifiedCompleteTimestamps.remove(pos);
        if (stepBuf.size() < SECTION_COLUMN_COUNT) {
            return SENTINEL_GENERATE_FULL;
        }
        byte featuresVal = EDhApiWorldGenerationStep.FEATURES.value;
        boolean anyPopulated = false;
        for (int i = 0; i < SECTION_COLUMN_COUNT; i++) {
            if (stepBuf.getByte(i) >= featuresVal) {
                anyPopulated = true;
                break;
            }
        }
        if (!anyPopulated) {
            return SENTINEL_GENERATE_FULL;
        }
        byte[] mask = new byte[SECTION_COLUMN_COUNT];
        stepBuf.getElements(0, mask, 0, SECTION_COLUMN_COUNT);
        return mask;
    }

    /**
     * Returns {@code true} if {@code columnSteps} is missing data or contains at least one column below
     * {@link EDhApiWorldGenerationStep#FEATURES} (such as {@code EMPTY} or {@code DOWN_SAMPLED}).
     */
    public static boolean hasUnpopulatedColumns(ByteArrayList columnSteps) {
        if (columnSteps == null || columnSteps.size() < SECTION_COLUMN_COUNT) {
            return true;
        }
        byte featuresVal = EDhApiWorldGenerationStep.FEATURES.value;
        for (int i = 0; i < SECTION_COLUMN_COUNT; i++) {
            if (columnSteps.getByte(i) < featuresVal) {
                return true;
            }
        }
        return false;
    }

    /**
     * Masks out columns in {@code generated} that are already populated ({@code >= FEATURES}, including
     * real visited {@code LIGHT} chunks) by setting their step to {@code EMPTY} and clearing their data.
     * DH's {@code FullDataSourceV2.updateFromSameDetailLevel} ignores {@code EMPTY} incoming columns,
     * ensuring preexisting chunks are untouched while every hole column is filled seamlessly.
     */
    public static void maskAlreadyPopulatedColumns(FullDataSourceV2 generated, byte[] existingSteps) {
        if (generated == null || existingSteps == null) {
            return;
        }
        int limit = Math.min(SECTION_COLUMN_COUNT, Math.min(existingSteps.length, generated.columnGenerationSteps.size()));
        byte featuresVal = EDhApiWorldGenerationStep.FEATURES.value;
        byte emptyVal = EDhApiWorldGenerationStep.EMPTY.value;
        for (int i = 0; i < limit; i++) {
            if (existingSteps[i] >= featuresVal) {
                generated.columnGenerationSteps.set(i, emptyVal);
                if (generated.dataPoints[i] != null) {
                    generated.dataPoints[i].clear();
                }
            }
        }
    }

    private static void drainWritePermits(Semaphore writePermits, int totalPermits) throws InterruptedException {
        writePermits.acquire(totalPermits);
        writePermits.release(totalPermits);
    }

    private int flushStandaloneBatch(
            WorkerSession session,
            Semaphore writePermits,
            List<FullDataSourceV2> batch,
            List<byte[]> batchMasks,
            byte dataDetail,
            boolean singleplayerLookahead
    ) throws InterruptedException {
        if (batch.isEmpty()) {
            return 0;
        }
        if (isSessionAborted(session, singleplayerLookahead)) {
            closeBatch(batch, batchMasks);
            return 0;
        }

        session.generator.generateStandaloneBatch(batch, dataDetail);

        int count = batch.size();
        for (int i = 0; i < count; i++) {
            FullDataSourceV2 ds = batch.get(i);
            byte[] existingMask = i < batchMasks.size() ? batchMasks.get(i) : null;
            if (isSessionAborted(session, singleplayerLookahead)) {
                ds.close();
                continue;
            }
            if (existingMask != null) {
                maskAlreadyPopulatedColumns(ds, existingMask);
            }
            writePermits.acquire();
            try {
                CompletableFuture<Void> fut = session.dhLevel.updateDataSourcesAsync(ds);
                fut.whenComplete((v, err) -> {
                    try {
                        ds.close();
                    } finally {
                        writePermits.release();
                    }
                });
            } catch (Throwable t) {
                ds.close();
                writePermits.release();
            }
        }
        batch.clear();
        batchMasks.clear();
        session.generatedSections.addAndGet(count);

        // Gentle pacing for background lookahead so SQLite & client render thread stay buttery smooth
        if (singleplayerLookahead) {
            Thread.sleep(25);
        }
        return count;
    }

    private boolean isSessionAborted(WorkerSession session, boolean singleplayerLookahead) {
        if (session.epoch != sessionEpoch.get()) {
            return true;
        }
        if (singleplayerLookahead) {
            return !singleplayerLookaheadRunning;
        }
        return session.stopped;
    }

    private static void closeBatch(List<FullDataSourceV2> batch, List<byte[]> batchMasks) {
        for (FullDataSourceV2 ds : batch) {
            try {
                ds.close();
            } catch (Throwable ignored) {
            }
        }
        batch.clear();
        batchMasks.clear();
    }

    private synchronized void stopMultiplayerWorker() {
        multiplayerWorkerStarting = false;
        WorkerSession s = activeMultiplayerSession;
        activeMultiplayerSession = null;
        if (s != null) {
            s.stopped = true;
            Thread t = s.workerThread;
            if (t != null) {
                t.interrupt();
            }
        }
    }

    private synchronized void stopSingleplayerLookahead() {
        singleplayerLookaheadRunning = false;
        Thread t = singleplayerLookaheadThread;
        singleplayerLookaheadThread = null;
        if (t != null) {
            t.interrupt();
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

    public static int computeEffectiveLookahead(int dhRenderDistance, DhParallelismConfig config) {
        if (config == null || config.lookaheadBufferChunks <= 0) {
            return 0;
        }
        if (dhRenderDistance > config.highRenderDistanceWarningThreshold) {
            return 0;
        }
        return Math.min(config.lookaheadBufferChunks, 256);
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

    private void updateDecoupledProgressHud(
            Minecraft mc,
            String dimId,
            boolean isSingleplayer,
            WorldGeneratorManager manager,
            DhParallelismConfig config
    ) {
        String mode = config.progressDisplayMode;
        if (mode == null || mode.equals("OFF") || !config.enabled || mc.player == null) {
            return;
        }

        GpuLodWorldGenerator activeGen = null;
        boolean isMp = false;
        if (isSingleplayer) {
            activeGen = manager.getGeneratorFor(dimId);
        } else {
            WorkerSession mpSession = activeMultiplayerSession;
            if (mpSession != null && !mpSession.stopped) {
                activeGen = mpSession.generator;
                isMp = true;
            }
        }
        if (activeGen == null || !activeGen.isGpuActive()) {
            return;
        }

        var metrics = activeGen.getMetrics();
        boolean recentlyActive = metrics.isActivelyGenerating(2_500L);
        long dhEstRem = isMp ? 0L : activeGen.getLastDhEstimatedRemaining();
        long dhQueued = isMp ? 0L : activeGen.getLastDhQueuedChunks();
        if (!recentlyActive && (dhEstRem + dhQueued) <= 0L) {
            return;
        }

        double cps = metrics.getRecentChunksPerSecond();
        long done = metrics.getTotalChunksEquivalent();
        String gpuTag = isMp ? ("GPU: " + activeGen.getShortGpuName() + " | MP") : ("GPU: " + activeGen.getShortGpuName());

        StringBuilder body = new StringBuilder();
        if (dhEstRem > 0L && cps > 0.0 && (dhEstRem + dhQueued) >= cps) {
            long totalRem = dhEstRem + dhQueued;
            long etaSec = Math.max(1L, (long) Math.ceil(totalRem / cps));
            body.append(String.format(Locale.ROOT, "%,d left · ETA %s · %,.0f ch/s",
                    totalRem, FormatUtil.formatEta(java.time.Duration.ofSeconds(etaSec)), cps));
        } else {
            body.append(String.format(Locale.ROOT, "Generating · %,d done", done));
            if (cps > 0.0) {
                body.append(String.format(Locale.ROOT, " · %,.0f ch/s", cps));
            }
        }

        if (mode.equals("ACTIONBAR")) {
            Component overlay = Component.literal("[" + gpuTag + "] ")
                    .withStyle(ChatFormatting.AQUA)
                    .append(Component.literal(body.toString()).withStyle(ChatFormatting.WHITE));
            mc.player.sendOverlayMessage(overlay);
        } else {
            long nowMs = System.currentTimeMillis();
            if (nowMs - lastChatLogProgressMs < 5_000L) {
                return;
            }
            lastChatLogProgressMs = nowMs;
            String plain = "[DH Parallelism | " + gpuTag + "] " + body;
            if (mode.equals("CHAT")) {
                mc.player.sendSystemMessage(Component.literal(plain).withStyle(ChatFormatting.GRAY));
            } else if (mode.equals("LOG")) {
                DhParallelismMod.LOGGER.info(plain);
            }
        }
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
