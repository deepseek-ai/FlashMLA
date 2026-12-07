#pragma once

#include <cstdint>

inline constexpr uint64_t flash_mla_2201_prefill_per_core_bytes(uint32_t heads) {
    // Pad the mask so every following Cube matrix and each query slot starts
    // at a 512-byte boundary. Mere DMA legality at 32 bytes is insufficient
    // for efficient ND conversion and Fixpipe stores on 2201.
    const uint64_t kv_slot = 640ull * 512 * 2 + 768 * 4;
    // Packed Q (FP16), logits (FP32), and probabilities (FP16).  PV writes
    // BF16 directly to the output, so no FP32 accumulation slot is needed.
    const uint64_t matrix_slot = heads * 512 * 2 + heads * 640 * 8 +
                                 heads * 640 * 2;
    return 3 * kv_slot + 2 * matrix_slot;
}

inline constexpr uint64_t flash_mla_2201_prefill_kv_half_bytes(uint32_t tokens) {
    return (static_cast<uint64_t>(tokens) * 512 * 2 + 511) & ~uint64_t{511};
}

inline constexpr uint64_t flash_mla_2201_prefill_workspace_bytes(
    uint32_t heads, uint32_t blocks, uint32_t tokens) {
    return flash_mla_2201_prefill_kv_half_bytes(tokens) +
           blocks * flash_mla_2201_prefill_per_core_bytes(heads);
}

extern "C" int flash_mla_2201_prefill_fused(
    void* q, void* kv, void* indices, void* lengths, void* sink,
    void* out, void* maxima, void* lse, void* workspace, void* kv_half,
    uint32_t queries, uint32_t tokens, uint32_t heads, float scale,
    uint64_t query_stride, uint64_t head_stride, uint64_t token_stride,
    uint64_t index_stride, uint32_t blocks, void* stream);

extern "C" int flash_mla_2201_prefill_fused_bm(
    void* q, void* kv, void* indices, void* lengths, void* sink,
    void* out, void* maxima, void* lse, void* workspace, void* kv_half,
    uint32_t queries, uint32_t tokens, uint32_t heads, float scale,
    uint64_t query_stride, uint64_t head_stride, uint64_t token_stride,
    uint64_t index_stride, uint32_t blocks, void* stream);

extern "C" int flash_mla_2201_gather(
    void* kv, void* indices, void* lengths, void* extra_kv, void* extra_indices, void* extra_lengths,
    void* gathered, void* mask, uint32_t queries, uint32_t tokens, uint32_t topk,
    uint32_t extra_tokens, uint32_t extra_topk, uint32_t query_first,
    uint32_t queries_per_batch, uint32_t page_size, uint64_t page_stride, uint64_t token_stride,
    uint32_t extra_page_size, uint64_t extra_page_stride, uint64_t extra_token_stride,
    uint32_t padded_topk, uint64_t index_stride, uint64_t extra_index_stride,
    uint32_t blocks, void* stream);
extern "C" int flash_mla_2201_matmul(
    void* a, void* b, void* c, uint32_t batch, uint32_t heads,
    uint32_t topk, bool pv, uint32_t blocks, void* stream);
extern "C" int flash_mla_2201_softmax(
    void* logits, void* mask, void* sink, void* probabilities, void* residual, void* maxima, void* lse,
    uint32_t queries, uint32_t heads, uint32_t topk, float scale, uint32_t blocks, void* stream);
extern "C" int flash_mla_2201_cast(
    void* input, void* correction, void* output, uint32_t rows, uint32_t blocks, void* stream);
extern "C" int flash_mla_2201_pack_q(
    void* input, void* output, uint32_t queries, uint32_t heads,
    uint64_t query_stride, uint64_t head_stride, uint32_t blocks, void* stream);
