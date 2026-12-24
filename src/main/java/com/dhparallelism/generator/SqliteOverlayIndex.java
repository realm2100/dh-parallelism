package com.dhparallelism.generator;

import com.dhparallelism.DhParallelismMod;
import com.seibel.distanthorizons.core.sql.repo.FullDataSourceV2Repo;
import it.unimi.dsi.fastutil.longs.LongArrayList;

import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Lightweight per-provider sparse index of {@code DhSectionPos} keys present in Distant Horizons'
 * SQLite {@code FullData} table, with cached classification of whether each SQLite row contains
 * visited/real ({@code LIGHT}) columns.
 *
 * <p>Avoids hitting SQLite disk/locks altogether for the 95%+ of distant sections that have never
 * been visited or only hold legacy {@code FEATURES}-level rows.
 */
public final class SqliteOverlayIndex {
    /** Section is guaranteed absent from SQLite. */
    public static final byte STATE_ABSENT = 0;
    /** Section exists in SQLite (discovered on startup or after an update), not yet classified. */
    public static final byte STATE_PRESENT_UNKNOWN = 1;
    /** Section exists in SQLite but has 0 {@code LIGHT} columns (e.g. legacy FEATURES row). */
    public static final byte STATE_NO_LIGHT = 2;
    /** Section exists in SQLite with a mix of {@code LIGHT} and non-{@code LIGHT} columns. */
    public static final byte STATE_PARTIAL_LIGHT = 3;
    /** Section exists in SQLite with all 4,096 columns at {@code >= LIGHT}. */
    public static final byte STATE_COMPLETE_LIGHT = 4;

    // Packs (monotonicVersion << 8) | (state & 0xFFL) so stale readers classifying an old SQLite
    // snapshot can never overwrite a concurrent real-chunk LIGHT save (TOCTOU protection).
    private final ConcurrentHashMap<Long, Long> versionedStateByPos = new ConcurrentHashMap<>();
    private final AtomicInteger activeOverlayCount = new AtomicInteger(0);
    private final AtomicBoolean initialized = new AtomicBoolean(false);
    private final Object initLock = new Object();

    public static byte unpackState(long token) {
        return (byte) (token & 0xFFL);
    }

    private static boolean isActiveState(byte state) {
        return state != STATE_ABSENT && state != STATE_NO_LIGHT;
    }

    private static long pack(long version, byte state) {
        return (version << 8) | (state & 0xFFL);
    }

    /**
     * Lazily populates the index once from {@code SELECT DetailLevel, PosX, PosZ FROM FullData}
     * via DH's {@link FullDataSourceV2Repo#getAllPositions()}.
     */
    public void ensureInitialized(FullDataSourceV2Repo repo) {
        if (initialized.get() || repo == null) {
            return;
        }
        synchronized (initLock) {
            if (initialized.get()) {
                return;
            }
            try {
                LongArrayList allPositions = repo.getAllPositions();
                if (allPositions != null) {
                    int n = allPositions.size();
                    long initialUnknown = pack(1L, STATE_PRESENT_UNKNOWN);
                    int inserted = 0;
                    for (int i = 0; i < n; i++) {
                        // Preserve any state already recorded by a concurrent real-chunk write
                        if (versionedStateByPos.putIfAbsent(allPositions.getLong(i), initialUnknown) == null) {
                            inserted++;
                        }
                    }
                    if (inserted > 0) {
                        activeOverlayCount.addAndGet(inserted);
                    }
                }
                initialized.set(true);
            } catch (Throwable t) {
                // Do NOT mark initialized on transient failure so subsequent reads retry rather than
                // permanently treating all pre-existing SQLite LIGHT builds as STATE_ABSENT.
                DhParallelismMod.LOGGER.warn("Failed to scan SQLite overlay index (will retry): {}", t.getMessage());
            }
        }
    }

    public long getVersionedState(long pos) {
        Long token = versionedStateByPos.get(pos);
        return token != null ? token : 0L; // version 0, STATE_ABSENT
    }

    public byte getState(long pos) {
        return unpackState(getVersionedState(pos));
    }

    public void setState(long pos, byte state) {
        if (state == STATE_ABSENT) {
            Long prev = versionedStateByPos.remove(pos);
            if (prev != null && isActiveState(unpackState(prev))) {
                activeOverlayCount.decrementAndGet();
            }
        } else {
            versionedStateByPos.compute(pos, (k, prev) -> {
                boolean wasActive = prev != null && isActiveState(unpackState(prev));
                boolean nowActive = isActiveState(state);
                if (wasActive != nowActive) {
                    activeOverlayCount.addAndGet(nowActive ? 1 : -1);
                }
                long nextVer = (prev != null ? (prev >>> 8) : 0L) + 1L;
                return pack(nextVer, state);
            });
        }
    }

    /**
     * Atomically updates the classified state for {@code pos} ONLY if no concurrent modification
     * has changed the entry since {@code expectedToken} was read. Prevents a stale SQLite read
     * from clobbering a concurrent {@link #markModified(long, byte)} real-chunk save.
     */
    public boolean compareAndSetState(long pos, long expectedToken, byte newState) {
        if (expectedToken == 0L) {
            if (newState == STATE_ABSENT) {
                return true;
            }
            if (versionedStateByPos.putIfAbsent(pos, pack(1L, newState)) == null) {
                if (isActiveState(newState)) {
                    activeOverlayCount.incrementAndGet();
                }
                return true;
            }
            return false;
        }
        boolean wasActive = isActiveState(unpackState(expectedToken));
        if (newState == STATE_ABSENT) {
            if (versionedStateByPos.remove(pos, expectedToken)) {
                if (wasActive) {
                    activeOverlayCount.decrementAndGet();
                }
                return true;
            }
            return false;
        }
        long expectedVersion = expectedToken >>> 8;
        if (versionedStateByPos.replace(pos, expectedToken, pack(expectedVersion, newState))) {
            boolean nowActive = isActiveState(newState);
            if (wasActive != nowActive) {
                activeOverlayCount.addAndGet(nowActive ? 1 : -1);
            }
            return true;
        }
        return false;
    }

    public void markModified(long pos, byte knownStateOrUnknown) {
        byte targetState = (knownStateOrUnknown == STATE_ABSENT) ? STATE_PRESENT_UNKNOWN : knownStateOrUnknown;
        setState(pos, targetState);
    }

    public void remove(long pos) {
        Long prev = versionedStateByPos.remove(pos);
        if (prev != null && isActiveState(unpackState(prev))) {
            activeOverlayCount.decrementAndGet();
        }
    }

    public void clear() {
        versionedStateByPos.clear();
        activeOverlayCount.set(0);
        initialized.set(true);
    }

    public void resetForRescan() {
        synchronized (initLock) {
            versionedStateByPos.clear();
            activeOverlayCount.set(0);
            initialized.set(false);
        }
    }

    /**
     * Returns the number of tracked SQLite keys that are either active {@code LIGHT} overlays or
     * not yet classified (excludes rows proven to have 0 {@code LIGHT} columns), in O(1) time.
     */
    public int getActiveOverlayKeyCount() {
        return Math.max(0, activeOverlayCount.get());
    }

    public int getTotalTrackedKeyCount() {
        return versionedStateByPos.size();
    }
}
