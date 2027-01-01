package com.dhparallelism.vulkan;

import com.dhparallelism.DhParallelismMod;
import net.fabricmc.loader.api.FabricLoader;
import org.lwjgl.PointerBuffer;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.*;

import java.nio.ByteBuffer;
import java.nio.IntBuffer;
import java.nio.LongBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.concurrent.locks.ReentrantLock;

import static org.lwjgl.vulkan.EXTGlobalPriority.VK_EXT_GLOBAL_PRIORITY_EXTENSION_NAME;
import static org.lwjgl.vulkan.EXTGlobalPriority.VK_QUEUE_GLOBAL_PRIORITY_LOW_EXT;
import static org.lwjgl.vulkan.EXTGlobalPriority.VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_EXT;
import static org.lwjgl.vulkan.KHRGlobalPriority.VK_KHR_GLOBAL_PRIORITY_EXTENSION_NAME;
import static org.lwjgl.vulkan.KHRGlobalPriority.VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR;
import static org.lwjgl.vulkan.KHRGlobalPriority.VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR;
import static org.lwjgl.vulkan.VK10.*;
import static org.lwjgl.vulkan.VK11.VK_API_VERSION_1_1;

/**
 * Self-contained headless Vulkan compute context completely independent of Minecraft's render thread
 * (works seamlessly whether Minecraft uses Vulkan or OpenGL, and on dedicated servers with a GPU).
 */
public final class VulkanComputeContext implements AutoCloseable {
    private static final int VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR = 0x00000001;
    private static final String KHR_PORTABILITY_ENUMERATION = "VK_KHR_portability_enumeration";
    private static final String KHR_PORTABILITY_SUBSET = "VK_KHR_portability_subset";

    private final VkInstance instance;
    private final VkPhysicalDevice physicalDevice;
    private final VkDevice device;
    private final VkQueue computeQueue;
    private final int computeQueueFamilyIndex;
    private final String deviceName;
    private final int deviceType;
    private final boolean lowGlobalPriorityEnabled;
    private final VkPhysicalDeviceMemoryProperties memoryProperties;
    private final long pipelineCache;
    private final ReentrantLock queueSubmitLock = new ReentrantLock();
    private volatile boolean closed = false;

    private VulkanComputeContext(
            VkInstance instance,
            VkPhysicalDevice physicalDevice,
            VkDevice device,
            VkQueue computeQueue,
            int computeQueueFamilyIndex,
            String deviceName,
            int deviceType,
            boolean lowGlobalPriorityEnabled,
            VkPhysicalDeviceMemoryProperties memoryProperties,
            long pipelineCache
    ) {
        this.instance = instance;
        this.physicalDevice = physicalDevice;
        this.device = device;
        this.computeQueue = computeQueue;
        this.computeQueueFamilyIndex = computeQueueFamilyIndex;
        this.deviceName = deviceName;
        this.deviceType = deviceType;
        this.lowGlobalPriorityEnabled = lowGlobalPriorityEnabled;
        this.memoryProperties = memoryProperties;
        this.pipelineCache = pipelineCache;
    }

    public static VulkanComputeContext create(int preferredGpuIndex) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            boolean hasPortability = supportsInstanceExtension(KHR_PORTABILITY_ENUMERATION);

            VkApplicationInfo appInfo = VkApplicationInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_APPLICATION_INFO)
                    .pApplicationName(stack.UTF8("DH Parallelism"))
                    .applicationVersion(VK_MAKE_VERSION(4, 2, 0))
                    .pEngineName(stack.UTF8("DH Parallelism Compute"))
                    .engineVersion(VK_MAKE_VERSION(4, 2, 0))
                    .apiVersion(VK_API_VERSION_1_1);

            VkInstanceCreateInfo createInfo = VkInstanceCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO)
                    .pApplicationInfo(appInfo);

            if (hasPortability) {
                PointerBuffer extensions = stack.mallocPointer(1);
                extensions.put(0, stack.UTF8(KHR_PORTABILITY_ENUMERATION));
                createInfo.ppEnabledExtensionNames(extensions);
                createInfo.flags(VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR);
            }

            PointerBuffer pInstance = stack.mallocPointer(1);
            checkVk(vkCreateInstance(createInfo, null, pInstance), "vkCreateInstance");
            VkInstance instance = new VkInstance(pInstance.get(0), createInfo);

            VkDevice device = null;
            VkPhysicalDeviceMemoryProperties memProps = null;
            long pipelineCache = VK_NULL_HANDLE;
            try {
                IntBuffer deviceCount = stack.mallocInt(1);
                checkVk(vkEnumeratePhysicalDevices(instance, deviceCount, null), "vkEnumeratePhysicalDevices(count)");
                int count = deviceCount.get(0);
                if (count == 0) {
                    throw new IllegalStateException("No Vulkan-capable physical devices found");
                }

                PointerBuffer devices = stack.mallocPointer(count);
                checkVk(vkEnumeratePhysicalDevices(instance, deviceCount, devices), "vkEnumeratePhysicalDevices");

                VkPhysicalDevice chosenDevice = null;
                int chosenQueueFamily = -1;
                String chosenName = null;
                int chosenType = VK_PHYSICAL_DEVICE_TYPE_OTHER;
                int bestScore = Integer.MIN_VALUE;

                VkPhysicalDeviceProperties props = VkPhysicalDeviceProperties.calloc(stack);
                for (int i = 0; i < count; i++) {
                    VkPhysicalDevice candidate = new VkPhysicalDevice(devices.get(i), instance);
                    vkGetPhysicalDeviceProperties(candidate, props);
                    int qFamily = findComputeQueueFamily(candidate);
                    if (qFamily < 0) {
                        continue;
                    }

                    int type = props.deviceType();
                    String name = props.deviceNameString();
                    int score = scoreDevice(type, props.limits().maxComputeWorkGroupInvocations());
                    if (preferredGpuIndex == i) {
                        score = Integer.MAX_VALUE;
                    }

                    DhParallelismMod.LOGGER.info("Detected Vulkan GPU [{}]: {} (type={}, computeQueueFamily={})",
                            i, name, deviceTypeName(type), qFamily);

                    if (score > bestScore) {
                        bestScore = score;
                        chosenDevice = candidate;
                        chosenQueueFamily = qFamily;
                        chosenName = name;
                        chosenType = type;
                    }
                }

                if (chosenDevice == null) {
                    throw new IllegalStateException("No Vulkan physical device with a compute queue family found");
                }

                boolean hasKhrGlobalPrio = supportsDeviceExtension(chosenDevice, VK_KHR_GLOBAL_PRIORITY_EXTENSION_NAME);
                boolean hasExtGlobalPrio = !hasKhrGlobalPrio
                        && supportsDeviceExtension(chosenDevice, VK_EXT_GLOBAL_PRIORITY_EXTENSION_NAME);
                boolean hasPortabilitySubset = supportsDeviceExtension(chosenDevice, KHR_PORTABILITY_SUBSET);

                boolean lowGlobalPriorityEnabled = false;

                // Request LOW global queue priority so background compute dispatches never starve Minecraft's render frames
                if (hasKhrGlobalPrio || hasExtGlobalPrio) {
                    try (MemoryStack devStack = MemoryStack.stackPush()) {
                        VkDeviceQueueGlobalPriorityCreateInfoKHR prioInfo = VkDeviceQueueGlobalPriorityCreateInfoKHR.calloc(devStack)
                                .sType(hasKhrGlobalPrio
                                        ? VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR
                                        : VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_EXT)
                                .globalPriority(hasKhrGlobalPrio
                                        ? VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR
                                        : VK_QUEUE_GLOBAL_PRIORITY_LOW_EXT);

                        VkDeviceQueueCreateInfo.Buffer queueCreateInfo = VkDeviceQueueCreateInfo.calloc(1, devStack)
                                .sType(VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO)
                                .pNext(prioInfo.address())
                                .queueFamilyIndex(chosenQueueFamily)
                                .pQueuePriorities(devStack.floats(0.25f));

                        int extCount = 1 + (hasPortabilitySubset ? 1 : 0);
                        PointerBuffer devExts = devStack.mallocPointer(extCount);
                        int ei = 0;
                        devExts.put(ei++, devStack.UTF8(hasKhrGlobalPrio
                                ? VK_KHR_GLOBAL_PRIORITY_EXTENSION_NAME
                                : VK_EXT_GLOBAL_PRIORITY_EXTENSION_NAME));
                        if (hasPortabilitySubset) {
                            devExts.put(ei++, devStack.UTF8(KHR_PORTABILITY_SUBSET));
                        }

                        VkDeviceCreateInfo deviceCreateInfo = VkDeviceCreateInfo.calloc(devStack)
                                .sType(VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO)
                                .pQueueCreateInfos(queueCreateInfo)
                                .ppEnabledExtensionNames(devExts);

                        PointerBuffer pDevice = devStack.mallocPointer(1);
                        int res = vkCreateDevice(chosenDevice, deviceCreateInfo, null, pDevice);
                        if (res == VK_SUCCESS) {
                            device = new VkDevice(pDevice.get(0), chosenDevice, deviceCreateInfo);
                            lowGlobalPriorityEnabled = true;
                        } else {
                            DhParallelismMod.LOGGER.debug(
                                    "VK low global queue priority not permitted (VkResult={}); falling back to standard queue priority",
                                    res);
                        }
                    }
                }

                if (device == null) {
                    VkDeviceQueueCreateInfo.Buffer queueCreateInfo = VkDeviceQueueCreateInfo.calloc(1, stack)
                            .sType(VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO)
                            .queueFamilyIndex(chosenQueueFamily)
                            .pQueuePriorities(stack.floats(0.25f));

                    VkDeviceCreateInfo deviceCreateInfo = VkDeviceCreateInfo.calloc(stack)
                            .sType(VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO)
                            .pQueueCreateInfos(queueCreateInfo);

                    if (hasPortabilitySubset) {
                        PointerBuffer devExts = stack.mallocPointer(1);
                        devExts.put(0, stack.UTF8(KHR_PORTABILITY_SUBSET));
                        deviceCreateInfo.ppEnabledExtensionNames(devExts);
                    }

                    PointerBuffer pDevice = stack.mallocPointer(1);
                    checkVk(vkCreateDevice(chosenDevice, deviceCreateInfo, null, pDevice), "vkCreateDevice");
                    device = new VkDevice(pDevice.get(0), chosenDevice, deviceCreateInfo);
                }

                PointerBuffer pQueue = stack.mallocPointer(1);
                vkGetDeviceQueue(device, chosenQueueFamily, 0, pQueue);
                VkQueue computeQueue = new VkQueue(pQueue.get(0), device);

                memProps = VkPhysicalDeviceMemoryProperties.calloc();
                vkGetPhysicalDeviceMemoryProperties(chosenDevice, memProps);

                pipelineCache = createPipelineCache(device);

                DhParallelismMod.LOGGER.info(
                        "Selected Vulkan compute GPU: {} ({}) on queue family {} [lowGlobalPriority={}]",
                        chosenName, deviceTypeName(chosenType), chosenQueueFamily, lowGlobalPriorityEnabled);

                return new VulkanComputeContext(
                        instance, chosenDevice, device, computeQueue,
                        chosenQueueFamily, chosenName, chosenType, lowGlobalPriorityEnabled, memProps, pipelineCache
                );
            } catch (Throwable t) {
                if (pipelineCache != VK_NULL_HANDLE && device != null) {
                    vkDestroyPipelineCache(device, pipelineCache, null);
                }
                if (memProps != null) {
                    memProps.free();
                }
                if (device != null) {
                    vkDestroyDevice(device, null);
                }
                vkDestroyInstance(instance, null);
                throw t;
            }
        }
    }

    private static boolean supportsDeviceExtension(VkPhysicalDevice device, String extName) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            IntBuffer count = stack.mallocInt(1);
            if (vkEnumerateDeviceExtensionProperties(device, (ByteBuffer) null, count, null) != VK_SUCCESS) {
                return false;
            }
            int n = count.get(0);
            if (n == 0) {
                return false;
            }
            VkExtensionProperties.Buffer props = VkExtensionProperties.calloc(n);
            try {
                if (vkEnumerateDeviceExtensionProperties(device, (ByteBuffer) null, count, props) != VK_SUCCESS) {
                    return false;
                }
                for (int i = 0; i < n; i++) {
                    if (extName.equals(props.get(i).extensionNameString())) {
                        return true;
                    }
                }
                return false;
            } finally {
                props.free();
            }
        }
    }

    private static boolean supportsInstanceExtension(String extName) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            IntBuffer count = stack.mallocInt(1);
            if (vkEnumerateInstanceExtensionProperties((ByteBuffer) null, count, null) != VK_SUCCESS) {
                return false;
            }
            int n = count.get(0);
            if (n == 0) {
                return false;
            }
            VkExtensionProperties.Buffer props = VkExtensionProperties.calloc(n);
            try {
                if (vkEnumerateInstanceExtensionProperties((ByteBuffer) null, count, props) != VK_SUCCESS) {
                    return false;
                }
                for (int i = 0; i < n; i++) {
                    if (extName.equals(props.get(i).extensionNameString())) {
                        return true;
                    }
                }
                return false;
            } finally {
                props.free();
            }
        }
    }

    private static int findComputeQueueFamily(VkPhysicalDevice device) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            IntBuffer count = stack.mallocInt(1);
            vkGetPhysicalDeviceQueueFamilyProperties(device, count, null);
            int n = count.get(0);
            if (n == 0) {
                return -1;
            }
            VkQueueFamilyProperties.Buffer props = VkQueueFamilyProperties.calloc(n, stack);
            vkGetPhysicalDeviceQueueFamilyProperties(device, count, props);

            int fallbackCompute = -1;
            for (int i = 0; i < n; i++) {
                int flags = props.get(i).queueFlags();
                if ((flags & VK_QUEUE_COMPUTE_BIT) != 0) {
                    // Prefer dedicated async compute queue (no graphics bit) to avoid render contention
                    if ((flags & VK_QUEUE_GRAPHICS_BIT) == 0) {
                        return i;
                    }
                    if (fallbackCompute < 0) {
                        fallbackCompute = i;
                    }
                }
            }
            return fallbackCompute;
        }
    }

    private static int scoreDevice(int deviceType, int maxWorkGroupInvocations) {
        int base = switch (deviceType) {
            case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU -> 100_000;
            case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU -> 50_000;
            case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU -> 10_000;
            case VK_PHYSICAL_DEVICE_TYPE_CPU -> 1_000;
            default -> 0;
        };
        return base + Math.min(maxWorkGroupInvocations, 4096);
    }

    public static String deviceTypeName(int deviceType) {
        return switch (deviceType) {
            case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU -> "Discrete GPU";
            case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU -> "Integrated GPU";
            case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU -> "Virtual GPU";
            case VK_PHYSICAL_DEVICE_TYPE_CPU -> "CPU";
            default -> "Other";
        };
    }

    public VkDevice getDevice() {
        return device;
    }

    public VkPhysicalDevice getPhysicalDevice() {
        return physicalDevice;
    }

    public int getComputeQueueFamilyIndex() {
        return computeQueueFamilyIndex;
    }

    public String getDeviceName() {
        return deviceName;
    }

    public int getDeviceType() {
        return deviceType;
    }

    public boolean isLowGlobalPriorityEnabled() {
        return lowGlobalPriorityEnabled;
    }

    public long getPipelineCache() {
        return pipelineCache;
    }

    public synchronized void savePipelineCache() {
        if (closed || pipelineCache == VK_NULL_HANDLE) {
            return;
        }
        Path cacheFile = resolvePipelineCacheFile();
        if (cacheFile == null) {
            return;
        }
        try (MemoryStack stack = MemoryStack.stackPush()) {
            PointerBuffer pSize = stack.mallocPointer(1);
            if (vkGetPipelineCacheData(device, pipelineCache, pSize, null) != VK_SUCCESS) {
                return;
            }
            long size = pSize.get(0);
            if (size <= 0 || size > 64L * 1024 * 1024) {
                return;
            }
            ByteBuffer data = MemoryUtil.memAlloc((int) size);
            try {
                if (vkGetPipelineCacheData(device, pipelineCache, pSize, data) == VK_SUCCESS) {
                    int actual = (int) pSize.get(0);
                    byte[] bytes = new byte[actual];
                    data.get(0, bytes, 0, actual);
                    Files.createDirectories(cacheFile.getParent());
                    Files.write(cacheFile, bytes);
                }
            } finally {
                MemoryUtil.memFree(data);
            }
        } catch (Throwable ignored) {
        }
    }

    private static Path resolvePipelineCacheFile() {
        try {
            return FabricLoader.getInstance().getConfigDir()
                    .resolve("dh-parallelism-cache")
                    .resolve("vk-pipeline-cache.bin");
        } catch (Throwable ignored) {
            return null;
        }
    }

    private static long createPipelineCache(VkDevice device) {
        ByteBuffer initialData = null;
        Path cacheFile = resolvePipelineCacheFile();
        if (cacheFile != null && Files.isRegularFile(cacheFile)) {
            try {
                byte[] bytes = Files.readAllBytes(cacheFile);
                if (bytes.length > 0 && bytes.length <= 64 * 1024 * 1024) {
                    initialData = MemoryUtil.memAlloc(bytes.length);
                    initialData.put(bytes).flip();
                }
            } catch (Throwable ignored) {
            }
        }
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkPipelineCacheCreateInfo info = VkPipelineCacheCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO);
            if (initialData != null) {
                info.pInitialData(initialData);
            }
            LongBuffer pCache = stack.mallocLong(1);
            if (vkCreatePipelineCache(device, info, null, pCache) == VK_SUCCESS) {
                return pCache.get(0);
            }
            return VK_NULL_HANDLE;
        } finally {
            if (initialData != null) {
                MemoryUtil.memFree(initialData);
            }
        }
    }

    public boolean isClosed() {
        return closed;
    }

    public void submitToComputeQueue(VkSubmitInfo submitInfo, long fence) {
        queueSubmitLock.lock();
        try {
            if (closed) {
                throw new IllegalStateException("VulkanComputeContext is closed");
            }
            checkVk(vkQueueSubmit(computeQueue, submitInfo, fence), "vkQueueSubmit");
        } finally {
            queueSubmitLock.unlock();
        }
    }

    /**
     * Externally synchronized wrapper around {@code vkDeviceWaitIdle} so multiple threads
     * closing pipelines or submitting queue work never violate Vulkan's queue synchronization rules.
     */
    public void waitDeviceIdle() {
        queueSubmitLock.lock();
        try {
            if (!closed) {
                vkDeviceWaitIdle(device);
            }
        } finally {
            queueSubmitLock.unlock();
        }
    }

    public int findMemoryType(int typeFilter, int requiredProperties, int preferredProperties) {
        int fallback = -1;
        for (int i = 0; i < memoryProperties.memoryTypeCount(); i++) {
            if ((typeFilter & (1 << i)) != 0) {
                int flags = memoryProperties.memoryTypes(i).propertyFlags();
                if ((flags & preferredProperties) == preferredProperties) {
                    return i;
                }
                if (fallback < 0 && (flags & requiredProperties) == requiredProperties) {
                    fallback = i;
                }
            }
        }
        if (fallback >= 0) {
            return fallback;
        }
        throw new IllegalStateException("Failed to find suitable Vulkan memory type (required=" + requiredProperties + ")");
    }

    public BufferAllocation createHostBuffer(long sizeBytes, int usage, boolean preferCached) {
        long allocSize = Math.max(16L, sizeBytes);
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkBufferCreateInfo bufferInfo = VkBufferCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO)
                    .size(allocSize)
                    .usage(usage)
                    .sharingMode(VK_SHARING_MODE_EXCLUSIVE);

            LongBuffer pBuffer = stack.mallocLong(1);
            checkVk(vkCreateBuffer(device, bufferInfo, null, pBuffer), "vkCreateBuffer");
            long buffer = pBuffer.get(0);
            long memory = VK_NULL_HANDLE;
            try {
                VkMemoryRequirements memReqs = VkMemoryRequirements.calloc(stack);
                vkGetBufferMemoryRequirements(device, buffer, memReqs);

                int required = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
                int preferred = preferCached ? (required | VK_MEMORY_PROPERTY_HOST_CACHED_BIT) : required;
                int memType = findMemoryType(memReqs.memoryTypeBits(), required, preferred);
                boolean isDeviceLocal = (memoryProperties.memoryTypes(memType).propertyFlags()
                        & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;

                VkMemoryAllocateInfo allocInfo = VkMemoryAllocateInfo.calloc(stack)
                        .sType(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO)
                        .allocationSize(memReqs.size())
                        .memoryTypeIndex(memType);

                LongBuffer pMemory = stack.mallocLong(1);
                checkVk(vkAllocateMemory(device, allocInfo, null, pMemory), "vkAllocateMemory");
                memory = pMemory.get(0);

                checkVk(vkBindBufferMemory(device, buffer, memory, 0), "vkBindBufferMemory");

                PointerBuffer pMapped = stack.mallocPointer(1);
                checkVk(vkMapMemory(device, memory, 0, allocSize, 0, pMapped), "vkMapMemory");
                long mappedAddr = pMapped.get(0);

                return new BufferAllocation(device, buffer, memory, allocSize, mappedAddr, isDeviceLocal);
            } catch (Throwable t) {
                vkDestroyBuffer(device, buffer, null);
                if (memory != VK_NULL_HANDLE) {
                    vkFreeMemory(device, memory, null);
                }
                throw t;
            }
        }
    }

    public BufferAllocation createDeviceLocalBuffer(long sizeBytes, int usage) {
        long allocSize = Math.max(16L, sizeBytes);
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkBufferCreateInfo bufferInfo = VkBufferCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO)
                    .size(allocSize)
                    .usage(usage)
                    .sharingMode(VK_SHARING_MODE_EXCLUSIVE);

            LongBuffer pBuffer = stack.mallocLong(1);
            checkVk(vkCreateBuffer(device, bufferInfo, null, pBuffer), "vkCreateBuffer(deviceLocal)");
            long buffer = pBuffer.get(0);
            long memory = VK_NULL_HANDLE;
            try {
                VkMemoryRequirements memReqs = VkMemoryRequirements.calloc(stack);
                vkGetBufferMemoryRequirements(device, buffer, memReqs);

                int memType = findMemoryType(
                        memReqs.memoryTypeBits(),
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                );

                VkMemoryAllocateInfo allocInfo = VkMemoryAllocateInfo.calloc(stack)
                        .sType(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO)
                        .allocationSize(memReqs.size())
                        .memoryTypeIndex(memType);

                LongBuffer pMemory = stack.mallocLong(1);
                checkVk(vkAllocateMemory(device, allocInfo, null, pMemory), "vkAllocateMemory(deviceLocal)");
                memory = pMemory.get(0);

                checkVk(vkBindBufferMemory(device, buffer, memory, 0), "vkBindBufferMemory(deviceLocal)");
                return new BufferAllocation(device, buffer, memory, allocSize, MemoryUtil.NULL, true);
            } catch (Throwable t) {
                vkDestroyBuffer(device, buffer, null);
                if (memory != VK_NULL_HANDLE) {
                    vkFreeMemory(device, memory, null);
                }
                throw t;
            }
        }
    }

    public BufferAllocation createDeviceLocalBufferFromInts(int[] data, int usage) {
        return createDeviceLocalBuffersFromInts(new int[][]{data}, usage)[0];
    }

    /**
     * Uploads multiple static {@code int[]} lookup tables into separate {@code DEVICE_LOCAL} VRAM
     * buffers using a single staging buffer, single transient command pool/buffer, and single fence.
     */
    public BufferAllocation[] createDeviceLocalBuffersFromInts(int[][] datasets, int usage) {
        int count = datasets.length;
        long[] sizes = new long[count];
        long[] stagingOffsets = new long[count];
        long totalBytes = 0L;
        for (int i = 0; i < count; i++) {
            long sz = Math.max(16L, (long) datasets[i].length * Integer.BYTES);
            sizes[i] = sz;
            stagingOffsets[i] = totalBytes;
            // Align each staging region to 16 bytes
            totalBytes += (sz + 15L) & ~15L;
        }

        BufferAllocation[] dsts = new BufferAllocation[count];
        try (BufferAllocation staging = createHostBuffer(totalBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false)) {
            IntBuffer stagingInts = staging.asIntBuffer();
            for (int i = 0; i < count; i++) {
                int[] data = datasets[i];
                int intOffset = (int) (stagingOffsets[i] / Integer.BYTES);
                if (data.length > 0) {
                    stagingInts.put(intOffset, data, 0, data.length);
                }
                int totalInts = (int) (sizes[i] / Integer.BYTES);
                for (int z = data.length; z < totalInts; z++) {
                    stagingInts.put(intOffset + z, 0);
                }
                dsts[i] = createDeviceLocalBuffer(sizes[i], usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
            }
            copyBuffersOneShot(staging.buffer(), dsts, stagingOffsets, sizes);
            return dsts;
        } catch (Throwable t) {
            for (BufferAllocation dst : dsts) {
                if (dst != null) {
                    dst.close();
                }
            }
            throw t;
        }
    }

    private void copyBuffersOneShot(long srcBuffer, BufferAllocation[] dstBuffers, long[] srcOffsets, long[] sizes) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkCommandPoolCreateInfo poolInfo = VkCommandPoolCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO)
                    .flags(VK_COMMAND_POOL_CREATE_TRANSIENT_BIT)
                    .queueFamilyIndex(computeQueueFamilyIndex);
            LongBuffer pPool = stack.mallocLong(1);
            checkVk(vkCreateCommandPool(device, poolInfo, null, pPool), "vkCreateCommandPool(transfer)");
            long cmdPool = pPool.get(0);

            try {
                VkCommandBufferAllocateInfo cmdAlloc = VkCommandBufferAllocateInfo.calloc(stack)
                        .sType(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO)
                        .commandPool(cmdPool)
                        .level(VK_COMMAND_BUFFER_LEVEL_PRIMARY)
                        .commandBufferCount(1);
                PointerBuffer pCmd = stack.mallocPointer(1);
                checkVk(vkAllocateCommandBuffers(device, cmdAlloc, pCmd), "vkAllocateCommandBuffers(transfer)");
                VkCommandBuffer cmd = new VkCommandBuffer(pCmd.get(0), device);

                VkCommandBufferBeginInfo beginInfo = VkCommandBufferBeginInfo.calloc(stack)
                        .sType(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO)
                        .flags(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
                checkVk(vkBeginCommandBuffer(cmd, beginInfo), "vkBeginCommandBuffer(transfer)");

                VkBufferCopy.Buffer copyRegion = VkBufferCopy.calloc(1, stack);
                for (int i = 0; i < dstBuffers.length; i++) {
                    copyRegion.get(0)
                            .srcOffset(srcOffsets[i])
                            .dstOffset(0)
                            .size(sizes[i]);
                    vkCmdCopyBuffer(cmd, srcBuffer, dstBuffers[i].buffer(), copyRegion);
                }
                checkVk(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(transfer)");

                VkFenceCreateInfo fenceInfo = VkFenceCreateInfo.calloc(stack)
                        .sType(VK_STRUCTURE_TYPE_FENCE_CREATE_INFO);
                LongBuffer pFence = stack.mallocLong(1);
                checkVk(vkCreateFence(device, fenceInfo, null, pFence), "vkCreateFence(transfer)");
                long fence = pFence.get(0);
                try {
                    VkSubmitInfo submitInfo = VkSubmitInfo.calloc(stack)
                            .sType(VK_STRUCTURE_TYPE_SUBMIT_INFO)
                            .pCommandBuffers(stack.pointers(cmd));
                    submitToComputeQueue(submitInfo, fence);
                    checkVk(vkWaitForFences(device, fence, true, 10_000_000_000L), "vkWaitForFences(transfer)");
                } finally {
                    vkDestroyFence(device, fence, null);
                }
            } finally {
                vkDestroyCommandPool(device, cmdPool, null);
            }
        }
    }

    public static void checkVk(int result, String operation) {
        if (result != VK_SUCCESS) {
            throw new IllegalStateException("Vulkan call " + operation + " failed with VkResult=" + result);
        }
    }

    @Override
    public synchronized void close() {
        if (closed) {
            return;
        }
        savePipelineCache();
        queueSubmitLock.lock();
        try {
            if (closed) {
                return;
            }
            closed = true;
            vkDeviceWaitIdle(device);
        } finally {
            queueSubmitLock.unlock();
        }
        if (pipelineCache != VK_NULL_HANDLE) {
            vkDestroyPipelineCache(device, pipelineCache, null);
        }
        memoryProperties.free();
        vkDestroyDevice(device, null);
        vkDestroyInstance(instance, null);
        DhParallelismMod.LOGGER.info("Destroyed Vulkan compute context ({})", deviceName);
    }

    public static final class BufferAllocation implements AutoCloseable {
        private final VkDevice device;
        private final long buffer;
        private final long memory;
        private final long sizeBytes;
        private final long mappedAddress;
        private final boolean deviceLocal;
        private boolean closed = false;

        BufferAllocation(VkDevice device, long buffer, long memory, long sizeBytes, long mappedAddress, boolean deviceLocal) {
            this.device = device;
            this.buffer = buffer;
            this.memory = memory;
            this.sizeBytes = sizeBytes;
            this.mappedAddress = mappedAddress;
            this.deviceLocal = deviceLocal;
        }

        public boolean isDeviceLocal() {
            return deviceLocal;
        }

        public long buffer() {
            return buffer;
        }

        public long sizeBytes() {
            return sizeBytes;
        }

        public ByteBuffer asByteBuffer() {
            if (mappedAddress == MemoryUtil.NULL) {
                throw new IllegalStateException("Buffer is not host-mapped");
            }
            return MemoryUtil.memByteBuffer(mappedAddress, (int) sizeBytes);
        }

        public IntBuffer asIntBuffer() {
            if (mappedAddress == MemoryUtil.NULL) {
                throw new IllegalStateException("Buffer is not host-mapped");
            }
            return MemoryUtil.memIntBuffer(mappedAddress, (int) (sizeBytes / Integer.BYTES));
        }

        @Override
        public void close() {
            if (closed) {
                return;
            }
            closed = true;
            if (mappedAddress != MemoryUtil.NULL) {
                vkUnmapMemory(device, memory);
            }
            vkDestroyBuffer(device, buffer, null);
            vkFreeMemory(device, memory, null);
        }
    }
}
