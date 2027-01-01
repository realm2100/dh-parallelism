package com.dhparallelism.vulkan;

import org.lwjgl.PointerBuffer;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.*;

import java.nio.ByteBuffer;
import java.nio.IntBuffer;
import java.nio.LongBuffer;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.locks.ReentrantReadWriteLock;
import java.util.function.BiConsumer;
import java.util.function.Consumer;

import static com.dhparallelism.vulkan.VulkanComputeContext.checkVk;
import static org.lwjgl.vulkan.VK10.*;

/**
 * Per-dimension Vulkan compute pipeline holding immutable worldgen tables (permutation tables,
 * biome R-tree, clay bands) and a concurrent ring pool of execution slots so multiple DH threads
 * can dispatch and unpack GPU LOD batches simultaneously without contention.
 */
public final class VulkanComputePipeline implements AutoCloseable {
    public static final int WORKGROUP_SIZE = 8;

    private final VulkanComputeContext context;
    private final long shaderModule;
    private final long descriptorSetLayout;
    private final long pipelineLayout;
    private final long pipeline;
    private final long descriptorPool;

    private final VulkanComputeContext.BufferAllocation permsBuffer;
    private final VulkanComputeContext.BufferAllocation biomeTreeBuffer;
    private final VulkanComputeContext.BufferAllocation clayBandsBuffer;
    private final VulkanComputeContext.BufferAllocation structureAtlasBuffer;
    private final boolean hasStructureBuffers;

    private final int maxTilesPerDispatch;
    private final int gridWidth;
    private final int workgroupSize;
    private final int intsPerColumn;
    private final int paramsBufferInts;
    private final int structurePieceBufferInts;

    private final List<ExecutionSlot> allSlots;
    private final BlockingQueue<ExecutionSlot> availableSlots;
    private final ReentrantReadWriteLock lifecycleLock = new ReentrantReadWriteLock();
    private volatile boolean closed = false;

    public VulkanComputePipeline(
            VulkanComputeContext context,
            ByteBuffer spirvBytes,
            int[] permTableData,
            int[] biomeTreeData,
            int[] clayBandsData,
            int slotCount,
            int gridWidth,
            int maxTilesPerDispatch,
            int maxRunsPerColumn,
            int paramsBufferInts
    ) {
        this(context, spirvBytes, permTableData, biomeTreeData, clayBandsData,
                null, 0,
                slotCount, gridWidth, WORKGROUP_SIZE, maxTilesPerDispatch, 1 + 2 * maxRunsPerColumn, paramsBufferInts);
    }

    public VulkanComputePipeline(
            VulkanComputeContext context,
            ByteBuffer spirvBytes,
            int[] permTableData,
            int[] biomeTreeData,
            int[] clayBandsData,
            int[] structureAtlasData,
            int maxStructurePieceInts,
            int slotCount,
            int gridWidth,
            int maxTilesPerDispatch,
            int maxRunsPerColumn,
            int paramsBufferInts
    ) {
        this(context, spirvBytes, permTableData, biomeTreeData, clayBandsData,
                structureAtlasData, maxStructurePieceInts,
                slotCount, gridWidth, WORKGROUP_SIZE, maxTilesPerDispatch, 1 + 2 * maxRunsPerColumn, paramsBufferInts);
    }

    public VulkanComputePipeline(
            VulkanComputeContext context,
            ByteBuffer spirvBytes,
            int[] permTableData,
            int[] biomeTreeData,
            int[] clayBandsData,
            int slotCount,
            int gridWidth,
            int workgroupSize,
            int maxTilesPerDispatch,
            int intsPerColumn,
            int paramsBufferInts
    ) {
        this(context, spirvBytes, permTableData, biomeTreeData, clayBandsData,
                null, 0,
                slotCount, gridWidth, workgroupSize, maxTilesPerDispatch, intsPerColumn, paramsBufferInts);
    }

    public VulkanComputePipeline(
            VulkanComputeContext context,
            ByteBuffer spirvBytes,
            int[] permTableData,
            int[] biomeTreeData,
            int[] clayBandsData,
            int[] structureAtlasData,
            int maxStructurePieceInts,
            int slotCount,
            int gridWidth,
            int workgroupSize,
            int maxTilesPerDispatch,
            int intsPerColumn,
            int paramsBufferInts
    ) {
        this.context = context;
        this.gridWidth = gridWidth;
        this.workgroupSize = Math.max(1, workgroupSize);
        this.maxTilesPerDispatch = Math.max(1, maxTilesPerDispatch);
        this.intsPerColumn = Math.max(1, intsPerColumn);
        this.paramsBufferInts = Math.max(16, paramsBufferInts);
        this.hasStructureBuffers = (structureAtlasData != null && structureAtlasData.length > 0 && maxStructurePieceInts > 0);
        this.structurePieceBufferInts = this.hasStructureBuffers ? maxStructurePieceInts : 0;

        VkDevice device = context.getDevice();

        // Upload all immutable worldgen tables into fast DEVICE_LOCAL VRAM in ONE batched transfer & fence
        int[][] staticInputs = this.hasStructureBuffers
                ? new int[][]{permTableData, biomeTreeData, clayBandsData, structureAtlasData}
                : new int[][]{permTableData, biomeTreeData, clayBandsData};
        VulkanComputeContext.BufferAllocation[] staticBufs = context.createDeviceLocalBuffersFromInts(
                staticInputs,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
        );
        this.permsBuffer = staticBufs[0];
        this.biomeTreeBuffer = staticBufs[1];
        this.clayBandsBuffer = staticBufs[2];
        this.structureAtlasBuffer = this.hasStructureBuffers ? staticBufs[3] : null;
        int bindingCount = this.hasStructureBuffers ? 7 : 5;

        try (MemoryStack stack = MemoryStack.stackPush()) {
            // 1. Shader module
            VkShaderModuleCreateInfo moduleInfo = VkShaderModuleCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO)
                    .pCode(spirvBytes);
            LongBuffer pModule = stack.mallocLong(1);
            checkVk(vkCreateShaderModule(device, moduleInfo, null, pModule), "vkCreateShaderModule");
            this.shaderModule = pModule.get(0);

            // 2. Descriptor set layout (5 or 7 storage buffers)
            VkDescriptorSetLayoutBinding.Buffer bindings = VkDescriptorSetLayoutBinding.calloc(bindingCount, stack);
            for (int b = 0; b < bindingCount; b++) {
                bindings.get(b)
                        .binding(b)
                        .descriptorType(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                        .descriptorCount(1)
                        .stageFlags(VK_SHADER_STAGE_COMPUTE_BIT);
            }
            VkDescriptorSetLayoutCreateInfo layoutInfo = VkDescriptorSetLayoutCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO)
                    .pBindings(bindings);
            LongBuffer pLayout = stack.mallocLong(1);
            checkVk(vkCreateDescriptorSetLayout(device, layoutInfo, null, pLayout), "vkCreateDescriptorSetLayout");
            this.descriptorSetLayout = pLayout.get(0);

            // 3. Pipeline layout
            VkPipelineLayoutCreateInfo pipeLayoutInfo = VkPipelineLayoutCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO)
                    .pSetLayouts(stack.longs(descriptorSetLayout));
            LongBuffer pPipeLayout = stack.mallocLong(1);
            checkVk(vkCreatePipelineLayout(device, pipeLayoutInfo, null, pPipeLayout), "vkCreatePipelineLayout");
            this.pipelineLayout = pPipeLayout.get(0);

            // 4. Compute pipeline
            VkPipelineShaderStageCreateInfo stageInfo = VkPipelineShaderStageCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO)
                    .stage(VK_SHADER_STAGE_COMPUTE_BIT)
                    .module(shaderModule)
                    .pName(stack.UTF8("main"));
            VkComputePipelineCreateInfo.Buffer pipeInfo = VkComputePipelineCreateInfo.calloc(1, stack)
                    .sType(VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO)
                    .stage(stageInfo)
                    .layout(pipelineLayout);
            LongBuffer pPipe = stack.mallocLong(1);
            checkVk(vkCreateComputePipelines(device, context.getPipelineCache(), pipeInfo, null, pPipe), "vkCreateComputePipelines");
            this.pipeline = pPipe.get(0);
            context.savePipelineCache();

            // 5. Descriptor pool for all slots
            VkDescriptorPoolSize.Buffer poolSize = VkDescriptorPoolSize.calloc(1, stack)
                    .type(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                    .descriptorCount(bindingCount * slotCount);
            VkDescriptorPoolCreateInfo poolInfo = VkDescriptorPoolCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO)
                    .maxSets(slotCount)
                    .pPoolSizes(poolSize);
            LongBuffer pPool = stack.mallocLong(1);
            checkVk(vkCreateDescriptorPool(device, poolInfo, null, pPool), "vkCreateDescriptorPool");
            this.descriptorPool = pPool.get(0);

            // 6. Allocate execution slots
            long outputBytes = (long) maxTilesPerDispatch * gridWidth * gridWidth * this.intsPerColumn * Integer.BYTES;
            long paramsBytes = (long) this.paramsBufferInts * Integer.BYTES;
            long pieceBytes = this.hasStructureBuffers ? ((long) this.structurePieceBufferInts * Integer.BYTES) : 0L;

            this.allSlots = new ArrayList<>(slotCount);
            this.availableSlots = new ArrayBlockingQueue<>(slotCount);

            for (int i = 0; i < slotCount; i++) {
                ExecutionSlot slot = createSlot(device, paramsBytes, outputBytes, pieceBytes);
                allSlots.add(slot);
                availableSlots.add(slot);
            }
        }
    }

    private ExecutionSlot createSlot(VkDevice device, long paramsBytes, long outputBytes, long pieceBytes) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            // Allocate descriptor set
            VkDescriptorSetAllocateInfo dsAlloc = VkDescriptorSetAllocateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO)
                    .descriptorPool(descriptorPool)
                    .pSetLayouts(stack.longs(descriptorSetLayout));
            LongBuffer pDs = stack.mallocLong(1);
            checkVk(vkAllocateDescriptorSets(device, dsAlloc, pDs), "vkAllocateDescriptorSets");
            long descriptorSet = pDs.get(0);

            // Create host-mapped params, output, and optional structure-pieces buffers.
            // On discrete GPUs where HOST_CACHED memory lives in system RAM over PCIe, route shader
            // writes to a fast DEVICE_LOCAL VRAM buffer and issue a single coalesced DMA copy back
            // to the host-cached readback buffer (eliminates uncoalesced per-run PCIe write stalls).
            VulkanComputeContext.BufferAllocation paramsBuf = context.createHostBuffer(
                    paramsBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
            VulkanComputeContext.BufferAllocation outputBuf = context.createHostBuffer(
                    outputBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
            VulkanComputeContext.BufferAllocation deviceOutputBuf = null;
            if (!outputBuf.isDeviceLocal()) {
                try {
                    deviceOutputBuf = context.createDeviceLocalBuffer(
                            outputBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
                } catch (Throwable ignored) {
                    // Fall back cleanly to direct host-mapped output if VRAM is constrained
                    deviceOutputBuf = null;
                }
            }
            VulkanComputeContext.BufferAllocation shaderOutputBuf =
                    deviceOutputBuf != null ? deviceOutputBuf : outputBuf;
            VulkanComputeContext.BufferAllocation pieceBuf = hasStructureBuffers
                    ? context.createHostBuffer(pieceBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false)
                    : null;
            if (pieceBuf != null) {
                MemoryUtil.memSet(pieceBuf.asByteBuffer(), 0);
            }

            // Bind 5 or 7 buffers to this slot's descriptor set
            VulkanComputeContext.BufferAllocation[] bufs = hasStructureBuffers
                    ? new VulkanComputeContext.BufferAllocation[]{
                            permsBuffer, biomeTreeBuffer, clayBandsBuffer, paramsBuf, shaderOutputBuf,
                            structureAtlasBuffer, pieceBuf
                    }
                    : new VulkanComputeContext.BufferAllocation[]{
                            permsBuffer, biomeTreeBuffer, clayBandsBuffer, paramsBuf, shaderOutputBuf
                    };
            int bindingCount = bufs.length;
            VkDescriptorBufferInfo.Buffer bufInfos = VkDescriptorBufferInfo.calloc(bindingCount, stack);
            VkWriteDescriptorSet.Buffer writes = VkWriteDescriptorSet.calloc(bindingCount, stack);
            for (int b = 0; b < bindingCount; b++) {
                bufInfos.get(b)
                        .buffer(bufs[b].buffer())
                        .offset(0)
                        .range(bufs[b].sizeBytes());
                writes.get(b)
                        .sType(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET)
                        .dstSet(descriptorSet)
                        .dstBinding(b)
                        .descriptorType(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                        .descriptorCount(1)
                        .pBufferInfo(VkDescriptorBufferInfo.create(bufInfos.address(b), 1));
            }
            vkUpdateDescriptorSets(device, writes, null);

            // Command pool & command buffer
            VkCommandPoolCreateInfo cmdPoolInfo = VkCommandPoolCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO)
                    .flags(VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT)
                    .queueFamilyIndex(context.getComputeQueueFamilyIndex());
            LongBuffer pCmdPool = stack.mallocLong(1);
            checkVk(vkCreateCommandPool(device, cmdPoolInfo, null, pCmdPool), "vkCreateCommandPool(slot)");
            long cmdPool = pCmdPool.get(0);

            VkCommandBufferAllocateInfo cmdAlloc = VkCommandBufferAllocateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO)
                    .commandPool(cmdPool)
                    .level(VK_COMMAND_BUFFER_LEVEL_PRIMARY)
                    .commandBufferCount(1);
            PointerBuffer pCmd = stack.mallocPointer(1);
            checkVk(vkAllocateCommandBuffers(device, cmdAlloc, pCmd), "vkAllocateCommandBuffers(slot)");
            VkCommandBuffer cmdBuf = new VkCommandBuffer(pCmd.get(0), device);

            // Fence
            VkFenceCreateInfo fenceInfo = VkFenceCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_FENCE_CREATE_INFO);
            LongBuffer pFence = stack.mallocLong(1);
            checkVk(vkCreateFence(device, fenceInfo, null, pFence), "vkCreateFence(slot)");
            long fence = pFence.get(0);

            return new ExecutionSlot(cmdPool, cmdBuf, fence, descriptorSet, paramsBuf, outputBuf, deviceOutputBuf, pieceBuf);
        }
    }

    /**
     * Dispatches a compute job onto a free GPU execution slot, waits for completion, and invokes
     * {@code outputReader} directly on the persistently-mapped GPU output IntBuffer (zero copy).
     *
     * @return GPU execution latency in nanoseconds (excluding CPU outputReader time).
     */
    public long dispatchAndRead(
            int widthCols,
            int tileCount,
            Consumer<IntBuffer> paramsWriter,
            Consumer<IntBuffer> outputReader
    ) {
        return dispatchAndRead(widthCols, tileCount, (params, pieces) -> paramsWriter.accept(params), outputReader);
    }

    /**
     * Dispatches a compute job with both params SSBO ({@code binding = 3}) and optional per-dispatch
     * structure pieces SSBO ({@code binding = 6}, {@code null} when unused).
     */
    public long dispatchAndRead(
            int widthCols,
            int tileCount,
            BiConsumer<IntBuffer, IntBuffer> paramsAndPiecesWriter,
            Consumer<IntBuffer> outputReader
    ) {
        if (widthCols > gridWidth || tileCount > maxTilesPerDispatch) {
            throw new IllegalArgumentException(
                    "Dispatch exceeds pipeline capacity: width=" + widthCols + "/" + gridWidth
                            + ", tiles=" + tileCount + "/" + maxTilesPerDispatch);
        }

        lifecycleLock.readLock().lock();
        try {
            if (closed || context.isClosed()) {
                throw new IllegalStateException("VulkanComputePipeline is closed");
            }

            ExecutionSlot slot;
            try {
                slot = availableSlots.take();
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new RuntimeException("Interrupted waiting for Vulkan compute slot", e);
            }

            boolean submitted = false;
            boolean fenceSignaled = false;
            try {
                if (closed || context.isClosed()) {
                    throw new IllegalStateException("VulkanComputePipeline closed while acquiring slot");
                }

                // Write dispatch parameters & optional structure pieces directly into host-mapped SSBOs
                IntBuffer paramsBuf = slot.paramsBuffer.asIntBuffer();
                IntBuffer piecesBuf = slot.structurePiecesBuffer != null
                        ? slot.structurePiecesBuffer.asIntBuffer()
                        : null;
                paramsAndPiecesWriter.accept(paramsBuf, piecesBuf);

                VkDevice device = context.getDevice();
                long gpuStartNanos = System.nanoTime();

                try (MemoryStack stack = MemoryStack.stackPush()) {
                    checkVk(vkResetFences(device, slot.fence), "vkResetFences");
                    checkVk(vkResetCommandBuffer(slot.commandBuffer, 0), "vkResetCommandBuffer");

                    VkCommandBufferBeginInfo beginInfo = VkCommandBufferBeginInfo.calloc(stack)
                            .sType(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO)
                            .flags(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
                    checkVk(vkBeginCommandBuffer(slot.commandBuffer, beginInfo), "vkBeginCommandBuffer");

                    vkCmdBindPipeline(slot.commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
                    vkCmdBindDescriptorSets(
                            slot.commandBuffer,
                            VK_PIPELINE_BIND_POINT_COMPUTE,
                            pipelineLayout,
                            0,
                            stack.longs(slot.descriptorSet),
                            null
                    );

                    int groupsXY = (widthCols + workgroupSize - 1) / workgroupSize;
                    vkCmdDispatch(slot.commandBuffer, groupsXY, groupsXY, tileCount);

                    if (slot.deviceOutputBuffer != null) {
                        // GPU-local barrier -> single coalesced DMA copy of only the active tiles -> host barrier
                        VkMemoryBarrier.Buffer toCopy = VkMemoryBarrier.calloc(1, stack)
                                .sType(VK_STRUCTURE_TYPE_MEMORY_BARRIER)
                                .srcAccessMask(VK_ACCESS_SHADER_WRITE_BIT)
                                .dstAccessMask(VK_ACCESS_TRANSFER_READ_BIT);
                        vkCmdPipelineBarrier(
                                slot.commandBuffer,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                VK_PIPELINE_STAGE_TRANSFER_BIT,
                                0,
                                toCopy,
                                null,
                                null
                        );

                        long activeBytes = (long) tileCount * widthCols * widthCols * intsPerColumn * Integer.BYTES;
                        VkBufferCopy.Buffer copyRegion = VkBufferCopy.calloc(1, stack)
                                .srcOffset(0L)
                                .dstOffset(0L)
                                .size(Math.min(activeBytes, slot.outputBuffer.sizeBytes()));
                        vkCmdCopyBuffer(
                                slot.commandBuffer,
                                slot.deviceOutputBuffer.buffer(),
                                slot.outputBuffer.buffer(),
                                copyRegion
                        );

                        VkMemoryBarrier.Buffer toHost = VkMemoryBarrier.calloc(1, stack)
                                .sType(VK_STRUCTURE_TYPE_MEMORY_BARRIER)
                                .srcAccessMask(VK_ACCESS_TRANSFER_WRITE_BIT)
                                .dstAccessMask(VK_ACCESS_HOST_READ_BIT);
                        vkCmdPipelineBarrier(
                                slot.commandBuffer,
                                VK_PIPELINE_STAGE_TRANSFER_BIT,
                                VK_PIPELINE_STAGE_HOST_BIT,
                                0,
                                toHost,
                                null,
                                null
                        );
                    } else {
                        // Unified-memory GPU: direct compute-to-host barrier with zero copy
                        VkMemoryBarrier.Buffer barrier = VkMemoryBarrier.calloc(1, stack)
                                .sType(VK_STRUCTURE_TYPE_MEMORY_BARRIER)
                                .srcAccessMask(VK_ACCESS_SHADER_WRITE_BIT)
                                .dstAccessMask(VK_ACCESS_HOST_READ_BIT);
                        vkCmdPipelineBarrier(
                                slot.commandBuffer,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                VK_PIPELINE_STAGE_HOST_BIT,
                                0,
                                barrier,
                                null,
                                null
                        );
                    }

                    checkVk(vkEndCommandBuffer(slot.commandBuffer), "vkEndCommandBuffer");

                    VkSubmitInfo submitInfo = VkSubmitInfo.calloc(stack)
                            .sType(VK_STRUCTURE_TYPE_SUBMIT_INFO)
                            .pCommandBuffers(stack.pointers(slot.commandBuffer));
                    context.submitToComputeQueue(submitInfo, slot.fence);
                    submitted = true;

                    checkVk(vkWaitForFences(device, slot.fence, true, 30_000_000_000L), "vkWaitForFences");
                    fenceSignaled = true;
                }

                long gpuElapsedNanos = System.nanoTime() - gpuStartNanos;

                // Read directly from persistently mapped output buffer
                outputReader.accept(slot.outputBuffer.asIntBuffer());

                return gpuElapsedNanos;
            } finally {
                if (!submitted || fenceSignaled) {
                    availableSlots.offer(slot);
                } else {
                    // Fence did not signal (timeout or device error): retire this slot rather than
                    // letting another thread reset an in-flight command buffer/fence. close() calls
                    // vkDeviceWaitIdle() before destroying all slots.
                    com.dhparallelism.DhParallelismMod.LOGGER.warn(
                            "Retiring in-flight Vulkan compute slot after fence wait failure");
                }
            }
        } finally {
            lifecycleLock.readLock().unlock();
        }
    }

    public int getGridWidth() {
        return gridWidth;
    }

    public int getMaxTilesPerDispatch() {
        return maxTilesPerDispatch;
    }

    public int getMaxRunsPerColumn() {
        return Math.max(0, (intsPerColumn - 1) / 2);
    }

    public int getIntsPerColumn() {
        return intsPerColumn;
    }

    public boolean isClosed() {
        return closed;
    }

    @Override
    public synchronized void close() {
        if (closed) {
            return;
        }
        closed = true;

        // Wait uninterruptibly for every active dispatchAndRead() (including outputReader) to finish
        lifecycleLock.writeLock().lock();
        try {
            if (context.isClosed()) {
                return;
            }
            // Externally synchronized vkDeviceWaitIdle (never races with vkQueueSubmit on other pipelines)
            context.waitDeviceIdle();

            VkDevice device = context.getDevice();
            for (ExecutionSlot slot : allSlots) {
                vkDestroyFence(device, slot.fence, null);
                vkDestroyCommandPool(device, slot.commandPool, null);
                slot.paramsBuffer.close();
                slot.outputBuffer.close();
                if (slot.deviceOutputBuffer != null) {
                    slot.deviceOutputBuffer.close();
                }
                if (slot.structurePiecesBuffer != null) {
                    slot.structurePiecesBuffer.close();
                }
            }
            vkDestroyDescriptorPool(device, descriptorPool, null);
            vkDestroyPipeline(device, pipeline, null);
            vkDestroyPipelineLayout(device, pipelineLayout, null);
            vkDestroyDescriptorSetLayout(device, descriptorSetLayout, null);
            vkDestroyShaderModule(device, shaderModule, null);

            permsBuffer.close();
            biomeTreeBuffer.close();
            clayBandsBuffer.close();
            if (structureAtlasBuffer != null) {
                structureAtlasBuffer.close();
            }
        } finally {
            lifecycleLock.writeLock().unlock();
        }
    }

    private record ExecutionSlot(
            long commandPool,
            VkCommandBuffer commandBuffer,
            long fence,
            long descriptorSet,
            VulkanComputeContext.BufferAllocation paramsBuffer,
            VulkanComputeContext.BufferAllocation outputBuffer,
            VulkanComputeContext.BufferAllocation deviceOutputBuffer,
            VulkanComputeContext.BufferAllocation structurePiecesBuffer
    ) {}
}
