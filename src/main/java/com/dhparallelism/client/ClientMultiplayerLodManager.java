package com.dhparallelism.client;

import com.dhparallelism.DhParallelismMod;
import com.dhparallelism.compiler.WorldShaderAssembler;
import com.dhparallelism.config.DhParallelismConfig;
import com.dhparallelism.generator.GpuLodWorldGenerator;
import com.dhparallelism.generator.WorldGeneratorManager;
import com.dhparallelism.vulkan.VulkanComputeContext;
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

    private final MultiplayerSeedStore seedStore = MultiplayerSeedStore.loadDefault();

    private String currentSessionKey = null;
    private int ticksInSession = 0;
    private boolean promptedForSeed = false;
    private boolean warnedHighRd = false;
    private boolean autoSeedAttempted = false;
    private long lastChatLogProgressMs = 0L;

    private volatile WorkerSession activeMultiplayerSession = null;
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

        if (activeMultiplayerSession != null && !activeMultiplayerSession.stopped) {
            return;
        }

        // Try saved seed automatically once per session
        if (!autoSeedAttempted) {
            autoSeedAttempted = true;
            MultiplayerSeedStore.SeedEntry saved = seedStore.getEntry(serverKey);
            if (saved != null) {
                applyMultiplayerSeed(mc, saved.seed, saved.forced, true);
                return;
            }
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

    private void applyMultiplayerSeed(Minecraft mc, long seed, boolean force, boolean silentAuto) {
        ClientLevel level = mc.level;
        if (level == null || mc.player == null) {
            return;
        }
        WorldGeneratorManager manager = DhParallelismMod.getManager();
        if (manager == null) {
            return;
        }
        DhParallelismConfig config = manager.getConfig();

        IDhClientLevel dhLevel = findMatchingDhClientLevel(level);
        if (dhLevel == null) {
            if (!silentAuto) {
                sendChat(mc, Component.literal("[DH Parallelism] Distant Horizons client level is not loaded yet. Try again in a moment.")
                        .withStyle(ChatFormatting.RED));
            }
            return;
        }
        if (dhLevel instanceof DhClientLevel clientOnly && clientOnly.shouldDoWorldGen()) {
            if (!silentAuto) {
                sendChat(mc, Component.literal("[DH Parallelism] This server already has Distant Horizons installed; server-side DH handles LODs.")
                        .withStyle(ChatFormatting.YELLOW));
            }
            return;
        }

        ResourceKey<Level> dimension = level.dimension();
        Optional<SeedVerifier.DimensionWorldgen> optWorldgen = SeedVerifier.buildVanillaWorldgen(dimension, seed);
        if (optWorldgen.isEmpty()) {
            if (!silentAuto) {
                sendChat(mc, Component.literal("[DH Parallelism] Client-side GPU seed generation supports vanilla Overworld, Nether, and End dimensions (current: "
                        + dimension.identifier() + ").").withStyle(ChatFormatting.RED));
            }
            return;
        }

        SeedVerifier.DimensionWorldgen worldgen = optWorldgen.get();
        BlockPos playerPos = mc.player.blockPosition();
        SeedVerifier.VerificationResult check = SeedVerifier.verifyAgainstClientLevel(level, playerPos, seed, worldgen);

        if (!check.enoughChunksLoaded() && !force) {
            if (!silentAuto) {
                sendChat(mc, Component.literal("[DH Parallelism] " + check.summary())
                        .withStyle(ChatFormatting.YELLOW));
            }
            return;
        }

        if (!check.terrainMatched() && !force) {
            sendChat(mc, Component.literal("[DH Parallelism] Seed does not match currently rendered chunks ("
                    + check.summary() + ") — either the seed is incorrect or this server uses custom worldgen. Run '/dhparallelism seed "
                    + seed + " force' to generate anyway.")
                    .withStyle(ChatFormatting.RED));
            return;
        }

        String serverKey = resolveServerKey(mc);
        seedStore.putSeed(serverKey, seed, force);

        int dhRd = getDhRenderDistanceChunks();
        int effectiveBuf = computeEffectiveLookahead(dhRd, config);
        sendChat(mc, Component.literal(String.format(
                Locale.ROOT,
                "[DH Parallelism] Seed verified (%s)! Compiling Vulkan GPU LOD generator for %s (target radius: %d + %d lookahead = %d chunks)...",
                check.summary(), dimension.identifier(), dhRd, effectiveBuf, dhRd + effectiveBuf
        )).withStyle(ChatFormatting.GREEN));

        startMultiplayerWorker(mc, serverKey, dimension.identifier().toString(), seed, worldgen, dhLevel, manager);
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
        DhParallelismConfig config = manager.getConfig();

        Thread launcher = new Thread(() -> {
            VulkanComputeContext vk = manager.getOrInitVulkan();
            if (vk == null || epoch != sessionEpoch.get()) {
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
                    session.workerThread = Thread.currentThread();
                }

                DhParallelismMod.LOGGER.info(
                        "Started client-side multiplayer GPU LOD generator for {} on {} (seed={})",
                        dimId, vk.getDeviceName(), seed);

                runMultiplayerGenerationLoop(mc, session, config);
            } catch (Throwable t) {
                DhParallelismMod.LOGGER.error("Client-side multiplayer GPU LOD generator error in {}", dimId, t);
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
                int clientRealViewChunks = Math.max(4, mc.options.renderDistance().get());

                int generatedThisPass = generateSpiralRings(
                        session, provider, writePermits,
                        playerChunkX, playerChunkZ,
                        clientRealViewChunks, targetRadiusChunks,
                        config.forceDetail0Everywhere, false
                );

                // Once all rings around the player are populated, sleep lightly until player moves
                if (generatedThisPass == 0) {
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
            Semaphore writePermits = new Semaphore(4);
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

                    int playerCx = mc.player.chunkPosition().x();
                    int playerCz = mc.player.chunkPosition().z();

                    // Pre-generate only the outer lookahead ring [dhRd .. dhRd + effectiveBuf]
                    WorkerSession wrapper = new WorkerSession(epoch, "singleplayer", dimId, 0L, dhLevel, gen);
                    int generated = generateSpiralRings(
                            wrapper, provider, writePermits,
                            playerCx, playerCz,
                            dhRd, dhRd + effectiveBuf,
                            config.forceDetail0Everywhere, true
                    );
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
     * Generates missing LOD sections spiralling outward from {@code (centerCx, centerCz)} between
     * {@code minRadiusChunks} and {@code maxRadiusChunks}, choosing distance-appropriate detail levels
     * (or detail 0 everywhere when {@code forceDetail0} is true). Never overwrites existing sections!
     */
    private int generateSpiralRings(
            WorkerSession session,
            FullDataSourceProviderV2 provider,
            Semaphore writePermits,
            int centerCx,
            int centerCz,
            int minRadiusChunks,
            int maxRadiusChunks,
            boolean forceDetail0,
            boolean singleplayerLookahead
    ) throws InterruptedException {
        int totalGenerated = 0;

        // Ring definitions: {dataDetail, innerChunkRadius, outerChunkRadius}
        int[][] rings = forceDetail0
                ? new int[][]{{0, minRadiusChunks, maxRadiusChunks}}
                : new int[][]{
                {0, minRadiusChunks, Math.min(maxRadiusChunks, 32)},
                {1, Math.max(minRadiusChunks, 28), Math.min(maxRadiusChunks, 96)},
                {2, Math.max(minRadiusChunks, 88), Math.min(maxRadiusChunks, 192)},
                {3, Math.max(minRadiusChunks, 176), Math.min(maxRadiusChunks, 384)},
                {4, Math.max(minRadiusChunks, 352), maxRadiusChunks}
        };

        List<FullDataSourceV2> batch = new ArrayList<>(GpuLodWorldGenerator.MAX_BATCH_TILES);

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
            int minSecR = Math.max(0, innerR / chunksPerSection);
            int maxSecR = (outerR + chunksPerSection - 1) / chunksPerSection;
            long minR2 = (long) innerR * innerR;
            long maxR2 = (long) outerR * outerR;

            for (int sr = minSecR; sr <= maxSecR; sr++) {
                if (isSessionAborted(session, singleplayerLookahead)) {
                    closeBatch(batch);
                    return totalGenerated;
                }
                // In singleplayer lookahead, yield immediately if DH's main queue becomes busy
                if (singleplayerLookahead && !session.generator.isIdle()) {
                    closeBatch(batch);
                    return totalGenerated;
                }

                for (int dx = -sr; dx <= sr; dx++) {
                    for (int dz = -sr; dz <= sr; dz++) {
                        if (sr > 0 && Math.abs(dx) != sr && Math.abs(dz) != sr) {
                            continue;
                        }
                        if (isSessionAborted(session, singleplayerLookahead)) {
                            closeBatch(batch);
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
                        // NEVER overwrite existing LODs or visited player builds!
                        if (provider.repo.existsWithKey(pos)) {
                            continue;
                        }

                        batch.add(FullDataSourceV2.createEmpty(pos));
                        if (batch.size() >= GpuLodWorldGenerator.MAX_BATCH_TILES) {
                            totalGenerated += flushStandaloneBatch(session, writePermits, batch, dataDetail, singleplayerLookahead);
                        }
                    }
                }
            }

            if (!batch.isEmpty()) {
                totalGenerated += flushStandaloneBatch(session, writePermits, batch, dataDetail, singleplayerLookahead);
            }
        }
        return totalGenerated;
    }

    private int flushStandaloneBatch(
            WorkerSession session,
            Semaphore writePermits,
            List<FullDataSourceV2> batch,
            byte dataDetail,
            boolean singleplayerLookahead
    ) throws InterruptedException {
        if (batch.isEmpty()) {
            return 0;
        }
        if (isSessionAborted(session, singleplayerLookahead)) {
            closeBatch(batch);
            return 0;
        }

        session.generator.generateStandaloneBatch(batch, dataDetail);

        int count = batch.size();
        for (FullDataSourceV2 ds : batch) {
            if (isSessionAborted(session, singleplayerLookahead)) {
                ds.close();
                continue;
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

    private static void closeBatch(List<FullDataSourceV2> batch) {
        for (FullDataSourceV2 ds : batch) {
            try {
                ds.close();
            } catch (Throwable ignored) {
            }
        }
        batch.clear();
    }

    private synchronized void stopMultiplayerWorker() {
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
