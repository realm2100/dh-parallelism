package com.dhparallelism.generator;

import com.dhparallelism.config.DhParallelismConfig;
import com.seibel.distanthorizons.core.util.threading.PriorityTaskPicker;
import com.seibel.distanthorizons.core.util.threading.ThreadPoolUtil;

/**
 * Monitors Distant Horizons' downstream CPU write/propagation queues (SQLite FileHandler and
 * parent UpdatePropagator, plus extreme RenderLoading meshing excess) so the GPU generator
 * prevents runaway CPU/RAM backlogs without starving full GPU micro-batches.
 */
public final class DhCpuBackpressure {
    /** Normal camera/horizon meshing buffer ignored before RenderLoading counts toward backpressure. */
    private static final int RENDER_QUEUE_FREE_HEADROOM = 128;

    private DhCpuBackpressure() {}

    /**
     * Returns the weighted downstream CPU backlog: full {@code FileHandler + UpdatePropagator} queue
     * depth plus 1/4 of any extreme {@code RenderLoading} excess above {@value #RENDER_QUEUE_FREE_HEADROOM}.
     */
    public static int getTotalCpuBacklog() {
        int total = 0;
        try {
            PriorityTaskPicker.Executor fileExec = ThreadPoolUtil.getFileHandlerExecutor();
            if (fileExec != null) {
                total += Math.max(0, fileExec.getQueueSize());
            }
            PriorityTaskPicker.Executor propExec = ThreadPoolUtil.getUpdatePropagatorExecutor();
            if (propExec != null) {
                total += Math.max(0, propExec.getQueueSize());
            }
            PriorityTaskPicker.Executor renderExec = ThreadPoolUtil.getRenderLoadingExecutor();
            if (renderExec != null) {
                int renderExcess = Math.max(0, renderExec.getQueueSize() - RENDER_QUEUE_FREE_HEADROOM);
                total += renderExcess / 4;
            }
        } catch (Throwable ignored) {
            // DH thread pools may not be initialized in headless unit tests
        }
        return total;
    }

    /**
     * Returns {@code true} when backpressure is enabled and DH's downstream write/propagation pools
     * exceed the active throttle preset's high-water mark.
     */
    public static boolean isBacklogged(DhParallelismConfig config) {
        if (config == null || !config.dhCpuBackpressure || !config.isGpuThrottled()) {
            return false;
        }
        return getTotalCpuBacklog() >= config.getDhCpuBacklogLimit();
    }

    /**
     * Computes a gentle adaptive pause (0..12 ms) only when DH's downstream write/propagation
     * queues exceed 75% of the active preset ceiling. Never starves the GPU into 1-tile trickles.
     */
    public static long getAdaptivePauseMs(DhParallelismConfig config) {
        if (config == null || !config.dhCpuBackpressure || !config.isGpuThrottled()) {
            return 0L;
        }
        int limit = config.getDhCpuBacklogLimit();
        if (limit <= 0 || limit == Integer.MAX_VALUE) {
            return 0L;
        }
        int backlog = getTotalCpuBacklog();
        int softStart = (limit * 3) / 4;
        if (backlog < softStart) {
            return 0L;
        }
        if (backlog < limit) {
            return 1L + (3L * (backlog - softStart)) / Math.max(1, limit - softStart);
        }
        int excess = backlog - limit;
        return Math.min(12L, 4L + (excess / 16L) * 2L);
    }

    /**
     * Returns {@code true} when DH's downstream write/propagation queues are nearly empty, making it
     * safe for low-priority background lookahead pre-generation to run unobtrusively.
     */
    public static boolean isIdleForLookahead() {
        return getTotalCpuBacklog() <= 8;
    }
}
