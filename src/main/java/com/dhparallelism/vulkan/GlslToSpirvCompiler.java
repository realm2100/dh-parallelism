package com.dhparallelism.vulkan;

import com.dhparallelism.DhParallelismMod;
import net.fabricmc.loader.api.FabricLoader;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.util.shaderc.Shaderc;

import java.lang.ref.SoftReference;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.HexFormat;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Compiles GLSL 450 compute shaders to SPIR-V bytecode at runtime using LWJGL's bundled Shaderc,
 * with both an in-memory cache and a transparent SHA-256 on-disk SPIR-V cache so repeat world loads
 * initialize in milliseconds.
 */
public final class GlslToSpirvCompiler {
    private static final String CACHE_DIR_NAME = "dh-parallelism-cache";
    private static final int MAX_MEMORY_CACHE_ENTRIES = 12;
    private static final ConcurrentHashMap<String, SoftReference<byte[]>> MEMORY_CACHE = new ConcurrentHashMap<>();

    public enum OptLevel {
        ZERO(Shaderc.shaderc_optimization_level_zero, "o0"),
        SIZE(Shaderc.shaderc_optimization_level_size, "os"),
        PERFORMANCE(Shaderc.shaderc_optimization_level_performance, "opt");

        final int shadercLevel;
        final String tag;

        OptLevel(int shadercLevel, String tag) {
            this.shadercLevel = shadercLevel;
            this.tag = tag;
        }
    }

    private GlslToSpirvCompiler() {}

    public static ByteBuffer compileComputeShader(String glslSource, String debugName) {
        return compileComputeShader(glslSource, debugName, OptLevel.PERFORMANCE);
    }

    public static ByteBuffer compileComputeShader(String glslSource, String debugName, boolean optimize) {
        return compileComputeShader(glslSource, debugName, optimize ? OptLevel.PERFORMANCE : OptLevel.ZERO);
    }

    public static ByteBuffer compileComputeShader(String glslSource, String debugName, OptLevel optLevel) {
        String cacheKey = "comp_" + optLevel.tag + "_" + sha256Hex(glslSource);
        SoftReference<byte[]> memRef = MEMORY_CACHE.get(cacheKey);
        byte[] memHit = memRef != null ? memRef.get() : null;
        if (memHit != null) {
            ByteBuffer buf = MemoryUtil.memAlloc(memHit.length);
            buf.put(memHit).flip();
            return buf;
        }

        ByteBuffer cached = tryReadCache(cacheKey);
        if (cached != null) {
            cacheInMemory(cacheKey, cached);
            DhParallelismMod.LOGGER.info("Loaded cached SPIR-V shader for {} ({} bytes)", debugName, cached.remaining());
            return cached;
        }

        ByteBuffer compiled = compileUncached(glslSource, debugName, optLevel);
        cacheInMemory(cacheKey, compiled);
        tryWriteCache(cacheKey, compiled);
        return compiled;
    }

    private static void cacheInMemory(String key, ByteBuffer spirv) {
        if (MEMORY_CACHE.size() >= MAX_MEMORY_CACHE_ENTRIES) {
            MEMORY_CACHE.entrySet().removeIf(e -> e.getValue().get() == null);
            if (MEMORY_CACHE.size() >= MAX_MEMORY_CACHE_ENTRIES) {
                int removed = 0;
                for (String k : MEMORY_CACHE.keySet()) {
                    if (removed++ >= (MAX_MEMORY_CACHE_ENTRIES >>> 1)) break;
                    MEMORY_CACHE.remove(k);
                }
            }
        }
        byte[] bytes = new byte[spirv.remaining()];
        int pos = spirv.position();
        spirv.get(bytes);
        spirv.position(pos);
        MEMORY_CACHE.put(key, new SoftReference<>(bytes));
    }

    public static ByteBuffer compileUncached(String glslSource, String debugName) {
        return compileUncached(glslSource, debugName, OptLevel.ZERO);
    }

    public static ByteBuffer compileUncached(String glslSource, String debugName, OptLevel optLevel) {
        long compiler = Shaderc.shaderc_compiler_initialize();
        if (compiler == MemoryUtil.NULL) {
            throw new IllegalStateException("Failed to initialize shaderc compiler");
        }
        long options = Shaderc.shaderc_compile_options_initialize();
        if (options == MemoryUtil.NULL) {
            Shaderc.shaderc_compiler_release(compiler);
            throw new IllegalStateException("Failed to initialize shaderc compile options");
        }

        ByteBuffer sourceBuf = MemoryUtil.memUTF8(glslSource, false);
        ByteBuffer fileNameBuf = MemoryUtil.memUTF8(debugName, true);
        ByteBuffer entryBuf = MemoryUtil.memUTF8("main", true);
        long result = MemoryUtil.NULL;
        try {
            // Default OptLevel.ZERO avoids shaderc -O exhaustive helper inlining bloat on large Overworld
            // shaders; OptLevel.SIZE (-Os) or OptLevel.PERFORMANCE (-O) can be used for compact hot shaders.
            Shaderc.shaderc_compile_options_set_optimization_level(options, optLevel.shadercLevel);
            Shaderc.shaderc_compile_options_set_target_env(
                    options, Shaderc.shaderc_target_env_vulkan, Shaderc.shaderc_env_version_vulkan_1_1);
            Shaderc.shaderc_compile_options_set_target_spirv(
                    options, Shaderc.shaderc_spirv_version_1_3);

            result = Shaderc.shaderc_compile_into_spv(
                    compiler,
                    sourceBuf,
                    Shaderc.shaderc_glsl_compute_shader,
                    fileNameBuf,
                    entryBuf,
                    options
            );

            if (result == MemoryUtil.NULL) {
                throw new IllegalStateException("shaderc_compile_into_spv returned NULL for " + debugName);
            }

            int status = Shaderc.shaderc_result_get_compilation_status(result);
            if (status != Shaderc.shaderc_compilation_status_success) {
                String errorMsg = Shaderc.shaderc_result_get_error_message(result);
                throw new IllegalStateException(
                        "GLSL -> SPIR-V compilation failed for " + debugName + " (status=" + status + "):\n" + errorMsg);
            }

            ByteBuffer spvView = Shaderc.shaderc_result_get_bytes(result);
            if (spvView == null || spvView.remaining() == 0) {
                throw new IllegalStateException("Empty SPIR-V output for " + debugName);
            }

            ByteBuffer copy = MemoryUtil.memAlloc(spvView.remaining());
            copy.put(spvView).flip();
            return copy;
        } finally {
            if (result != MemoryUtil.NULL) {
                Shaderc.shaderc_result_release(result);
            }
            MemoryUtil.memFree(entryBuf);
            MemoryUtil.memFree(fileNameBuf);
            MemoryUtil.memFree(sourceBuf);
            Shaderc.shaderc_compile_options_release(options);
            Shaderc.shaderc_compiler_release(compiler);
        }
    }

    private static Path resolveCacheFile(String key) {
        try {
            Path configDir = FabricLoader.getInstance().getConfigDir();
            return configDir.resolve(CACHE_DIR_NAME).resolve(key + ".spv");
        } catch (Throwable ignored) {
            return null;
        }
    }

    private static ByteBuffer tryReadCache(String key) {
        Path file = resolveCacheFile(key);
        if (file == null || !Files.isRegularFile(file)) {
            return null;
        }
        try {
            byte[] bytes = Files.readAllBytes(file);
            if (bytes.length < 16 || (bytes.length % 4) != 0) {
                return null;
            }
            // Validate SPIR-V magic number (0x07230203 little-endian) to reject truncated/corrupt files
            if ((bytes[0] & 0xFF) != 0x03 || (bytes[1] & 0xFF) != 0x02
                    || (bytes[2] & 0xFF) != 0x23 || (bytes[3] & 0xFF) != 0x07) {
                return null;
            }
            ByteBuffer buf = MemoryUtil.memAlloc(bytes.length);
            buf.put(bytes).flip();
            return buf;
        } catch (Throwable ignored) {
            return null;
        }
    }

    private static void tryWriteCache(String key, ByteBuffer spirv) {
        Path file = resolveCacheFile(key);
        if (file == null) {
            return;
        }
        Path tmp = null;
        try {
            Files.createDirectories(file.getParent());
            byte[] bytes = new byte[spirv.remaining()];
            int pos = spirv.position();
            spirv.get(bytes);
            spirv.position(pos);
            tmp = file.resolveSibling(key + "." + Thread.currentThread().threadId() + "." + System.nanoTime() + ".tmp");
            Files.write(tmp, bytes);
            try {
                Files.move(tmp, file,
                        java.nio.file.StandardCopyOption.ATOMIC_MOVE,
                        java.nio.file.StandardCopyOption.REPLACE_EXISTING);
            } catch (java.nio.file.AtomicMoveNotSupportedException e) {
                Files.move(tmp, file, java.nio.file.StandardCopyOption.REPLACE_EXISTING);
            }
            tmp = null;
        } catch (Throwable ignored) {
        } finally {
            if (tmp != null) {
                try {
                    Files.deleteIfExists(tmp);
                } catch (Throwable ignored) {
                }
            }
        }
    }

    private static String sha256Hex(String text) {
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            byte[] digest = md.digest(text.getBytes(StandardCharsets.UTF_8));
            return HexFormat.of().formatHex(digest);
        } catch (Exception e) {
            return Integer.toHexString(text.hashCode());
        }
    }
}
