#ifndef INKMAX_METAL_BRIDGE_H
#define INKMAX_METAL_BRIDGE_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct InkMetalCtx InkMetalCtx;
typedef struct InkMetalBuf InkMetalBuf;

// Initialize Metal device, command queue, and load inkmax.metallib from path.
InkMetalCtx* ink_metal_init(const char* metallib_path);
void ink_metal_free(InkMetalCtx* ctx);
const char* ink_metal_device_name(InkMetalCtx* ctx);
uint64_t ink_metal_recommended_working_set(InkMetalCtx* ctx);

// Lookup or compile a compute pipeline kernel by function name; returns kernel_id >= 0, or -1 on error.
int ink_metal_get_kernel(InkMetalCtx* ctx, const char* fn_name);

// Allocate page-aligned unified memory (MTLResourceStorageModeShared).
InkMetalBuf* ink_metal_alloc_shared(InkMetalCtx* ctx, size_t byte_len);

// Wrap an existing page-aligned (16384-byte aligned ptr AND byte_len) mmap region Zero-Copy!
// Returns NULL if alignment/OS check fails.
InkMetalBuf* ink_metal_wrap_nocopy(InkMetalCtx* ctx, void* page_aligned_ptr, size_t page_aligned_len);

void* ink_metal_buf_ptr(InkMetalBuf* buf);
size_t ink_metal_buf_len(InkMetalBuf* buf);
void ink_metal_buf_free(InkMetalBuf* buf);

// Command buffer & single-encoder graph execution:
// Begins a new command buffer and a single MTLComputeCommandEncoder.
// If concurrent != 0, creates encoder with MTLDispatchTypeConcurrent (requires explicit ink_metal_barrier() between dependent dispatches);
// if concurrent == 0, uses serial dispatch order (implicit barrier between dispatches, zero encoder-switch overhead!).
void ink_metal_begin(InkMetalCtx* ctx, int concurrent);

// Issue a buffer-scope memory barrier inside the active compute encoder (no-op if serial encoder, required if concurrent encoder).
void ink_metal_barrier(InkMetalCtx* ctx);

// Bind buffer + byte offset at buffer slot `index`.
void ink_metal_set_buf(InkMetalCtx* ctx, InkMetalBuf* buf, size_t offset, uint32_t index);

// Bind inline constant struct bytes (<= 4096 bytes) at buffer slot `index`.
void ink_metal_set_bytes(InkMetalCtx* ctx, const void* data, size_t len, uint32_t index);

// Dispatch exact threadgroup count (grid_tgs_x, grid_tgs_y, grid_tgs_z) with threads_per_threadgroup (tg_x, tg_y, tg_z).
void ink_metal_dispatch_threadgroups(
    InkMetalCtx* ctx,
    int kernel_id,
    uint32_t grid_tgs_x, uint32_t grid_tgs_y, uint32_t grid_tgs_z,
    uint32_t tg_x, uint32_t tg_y, uint32_t tg_z
);

// End encoding, commit command buffer, wait for completion, and return hardware GPU execution time in milliseconds (GPUEndTime - GPUStartTime).
double ink_metal_commit_wait(InkMetalCtx* ctx);

// Commit asynchronously without blocking CPU; call ink_metal_wait_async(ctx) later to wait and get GPU ms.
void ink_metal_commit_async(InkMetalCtx* ctx);
double ink_metal_wait_async(InkMetalCtx* ctx);

#ifdef __cplusplus
}
#endif

#endif // INKMAX_METAL_BRIDGE_H
