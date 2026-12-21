package com.dhparallelism.vulkan;

import com.dhparallelism.DhParallelismMod;
import net.fabricmc.loader.api.FabricLoader;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.util.shaderc.Shaderc;

import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.HexFormat;

/**
 * Compiles GLSL 450 compute shaders to SPIR-V bytecode at runtime using LWJGL's bundled Shaderc,
 * with a transparent SHA-256 on-disk SPIR-V cache so repeat world loads initialize in milliseconds.
 */
public final class GlslToSpirvCompiler {
    private static final String CACHE_DIR_NAME = "dh-parallelism-cache";

    private GlslToSpirvCompiler() {}

    public static ByteBuffer compileComputeShader(String glslSource, String debugName) {
        String hash = sha256Hex(glslSource);
        ByteBuffer cached = tryReadCache(hash);
        if (cached != null) {
            DhParallelismMod.LOGGER.info("Loaded cached SPIR-V shader for {} ({} bytes)", debugName, cached.remaining());
            return cached;
        }

        ByteBuffer compiled = compileUncached(glslSource, debugName);
        tryWriteCache(hash, compiled);
        return compiled;
    }

    public static ByteBuffer compileUncached(String glslSource, String debugName) {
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
            // Use optimization_level_zero: shaderc's -O exhaustively inlines all helpers, bloating
            // Overworld SPIR-V to ~3.8 MB and stalling vkCreateComputePipelines for 15-120+ seconds
            // on older CPUs/drivers. The GPU Vulkan driver's own backend compiler optimizes SPIR-V.
            Shaderc.shaderc_compile_options_set_optimization_level(
                    options, Shaderc.shaderc_optimization_level_zero);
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

    private static Path resolveCacheFile(String hash) {
        try {
            Path configDir = FabricLoader.getInstance().getConfigDir();
            return configDir.resolve(CACHE_DIR_NAME).resolve(hash + ".spv");
        } catch (Throwable ignored) {
            return null;
        }
    }

    private static ByteBuffer tryReadCache(String hash) {
        Path file = resolveCacheFile(hash);
        if (file == null || !Files.isRegularFile(file)) {
            return null;
        }
        try {
            byte[] bytes = Files.readAllBytes(file);
            if (bytes.length < 16 || (bytes.length % 4) != 0) {
                return null;
            }
            ByteBuffer buf = MemoryUtil.memAlloc(bytes.length);
            buf.put(bytes).flip();
            return buf;
        } catch (Throwable ignored) {
            return null;
        }
    }

    private static void tryWriteCache(String hash, ByteBuffer spirv) {
        Path file = resolveCacheFile(hash);
        if (file == null) {
            return;
        }
        try {
            Files.createDirectories(file.getParent());
            byte[] bytes = new byte[spirv.remaining()];
            int pos = spirv.position();
            spirv.get(bytes);
            spirv.position(pos);
            Files.write(file, bytes);
        } catch (Throwable ignored) {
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
