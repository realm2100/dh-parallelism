package com.dhparallelism.stats;

import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.LongAdder;

/**
 * Lock-free performance telemetry for GPU LOD generation.
 */
public final class GenerationMetrics {
    private final LongAdder totalSections = new LongAdder();
    private final LongAdder totalChunksEquivalent = new LongAdder();
    private final LongAdder totalColumns = new LongAdder();
    private final LongAdder totalGpuNanos = new LongAdder();
    private final LongAdder totalCpuUnpackNanos = new LongAdder();

    // Rolling window (1-second buckets) + EMA smoothing for stable HUD display
    private final AtomicLong windowStartNanos = new AtomicLong(System.nanoTime());
    private final LongAdder windowChunks = new LongAdder();
    private volatile double lastChunksPerSecond = 0.0;
    private volatile double smoothedChunksPerSecond = 0.0;
    private volatile double peakChunksPerSecond = 0.0;
    private volatile long lastRecordTimeMs = 0L;

    private static final long IDLE_WINDOW_RESET_NANOS = 5_000_000_000L;

    public void recordSection(int widthInColumns, int detailLevel, long gpuNanos, long cpuUnpackNanos) {
        long columns = (long) widthInColumns * widthInColumns;
        // Each column spans (1 << detailLevel) blocks; 1 chunk = 16x16 = 256 blocks
        long blocksPerCol = 1L << detailLevel;
        long totalBlocks = columns * blocksPerCol * blocksPerCol;
        long chunks = Math.max(1L, totalBlocks / 256L);

        totalSections.increment();
        totalColumns.add(columns);
        totalChunksEquivalent.add(chunks);
        totalGpuNanos.add(gpuNanos);
        totalCpuUnpackNanos.add(cpuUnpackNanos);
        lastRecordTimeMs = System.currentTimeMillis();

        long now = System.nanoTime();
        long start = windowStartNanos.get();
        long elapsed = now - start;
        if (elapsed > IDLE_WINDOW_RESET_NANOS && windowStartNanos.compareAndSet(start, now)) {
            // Discard stale pre-idle bucket so resuming after an idle gap never divides one
            // new section by the entire idle duration.
            windowChunks.reset();
            lastChunksPerSecond = 0.0;
            smoothedChunksPerSecond = 0.0;
            windowChunks.add(chunks);
        } else {
            windowChunks.add(chunks);
            if (elapsed >= 1_000_000_000L && windowStartNanos.compareAndSet(start, now)) {
                long c = windowChunks.sumThenReset();
                double cps = c * (1_000_000_000.0 / elapsed);
                lastChunksPerSecond = cps;
                double prev = smoothedChunksPerSecond;
                smoothedChunksPerSecond = (prev <= 0.0) ? cps : (prev * 0.6 + cps * 0.4);
                if (cps > peakChunksPerSecond) {
                    peakChunksPerSecond = cps;
                }
            }
        }
    }

    public long getTotalSections() {
        return totalSections.sum();
    }

    public long getTotalChunksEquivalent() {
        return totalChunksEquivalent.sum();
    }

    public long getTotalColumns() {
        return totalColumns.sum();
    }

    public double getAvgGpuMs() {
        long s = totalSections.sum();
        return s == 0 ? 0.0 : (totalGpuNanos.sum() / 1_000_000.0) / s;
    }

    public double getAvgCpuUnpackMs() {
        long s = totalSections.sum();
        return s == 0 ? 0.0 : (totalCpuUnpackNanos.sum() / 1_000_000.0) / s;
    }

    public double getRecentChunksPerSecond() {
        long lastMs = lastRecordTimeMs;
        if (lastMs == 0L || (System.currentTimeMillis() - lastMs) > 5_000L) {
            return 0.0;
        }
        double smoothed = smoothedChunksPerSecond;
        if (smoothed > 0.0) {
            return smoothed;
        }
        // First-second immediate estimate before the first 1s window rolls over
        long elapsed = System.nanoTime() - windowStartNanos.get();
        long c = windowChunks.sum();
        if (c > 0 && elapsed >= 150_000_000L) {
            return c * (1_000_000_000.0 / elapsed);
        }
        return lastChunksPerSecond;
    }

    public boolean isActivelyGenerating(long graceMillis) {
        long lastMs = lastRecordTimeMs;
        return lastMs > 0L && (System.currentTimeMillis() - lastMs) <= graceMillis;
    }

    public double getPeakChunksPerSecond() {
        return peakChunksPerSecond;
    }

    public void reset() {
        totalSections.reset();
        totalChunksEquivalent.reset();
        totalColumns.reset();
        totalGpuNanos.reset();
        totalCpuUnpackNanos.reset();
        windowChunks.reset();
        windowStartNanos.set(System.nanoTime());
        lastChunksPerSecond = 0.0;
        smoothedChunksPerSecond = 0.0;
        peakChunksPerSecond = 0.0;
        lastRecordTimeMs = 0L;
    }
}
