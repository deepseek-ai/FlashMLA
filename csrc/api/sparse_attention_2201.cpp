#include "common.h"
#include "ascend_kernels/arch2201/kernel.h"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace {
void check_launch(int result, const char* stage) {
    STD_TORCH_CHECK(result == 0, "FlashMLA 2201 ", stage, " launch failed: ", result);
}

void* offset(void* ptr, int64_t bytes) {
    return static_cast<std::byte*>(ptr) + bytes;
}

struct CacheLayout {
    uint32_t tokens;
    uint32_t page_size;
    uint64_t page_stride;
    uint64_t token_stride;
};

CacheLayout cache_layout(const Tensor& cache, bool paged) {
    KU_CHECK_NDIM(cache, paged ? 4 : 3);
    KU_CHECK_DTYPE(cache, ScalarType::BFloat16);
    const int d = paged ? 3 : 2;
    STD_TORCH_CHECK(cache.size(d) == 512 && cache.size(d - 1) == 1 && cache.stride(d) == 1,
                    "2201 KV must have one head and 512 contiguous BF16 values per token");
    const int64_t tokens = paged ? cache.size(0) * cache.size(1) : cache.size(0);
    const int64_t token_stride = cache.stride(paged ? 1 : 0);
    STD_TORCH_CHECK(tokens > 0 && tokens <= INT32_MAX && token_stride >= 512 && token_stride % 16 == 0,
                    "2201 requires nonempty int32-sized KV and nonoverlapping 32-byte-aligned rows");
    const int64_t page_size = paged ? cache.size(1) : 0;
    const int64_t page_stride = paged ? cache.stride(0) : 0;
    STD_TORCH_CHECK(!paged || (page_stride % 16 == 0 &&
                    page_stride >= (page_size - 1) * token_stride + 512),
                    "KV pages must not overlap and their stride must be 32-byte aligned");
    // Avoid division for compact pages, including the common contiguous cache.
    return {static_cast<uint32_t>(tokens),
            static_cast<uint32_t>(page_stride == page_size * token_stride ? 0 : page_size),
            static_cast<uint64_t>(page_stride), static_cast<uint64_t>(token_stride)};
}

// A deliberately staged correctness baseline. Keep the workspace bounded even
// for long prefills; this is not the final fused/pipelined implementation.
std::vector<Tensor> run_attention(
    const Tensor& q, const Tensor& kv, const Tensor& indices, double sm_scale,
    int64_t d_v, const std::optional<Tensor>& attn_sink,
    const std::optional<Tensor>& topk_length,
    const std::optional<Tensor>& extra_kv = std::nullopt,
    const std::optional<Tensor>& extra_indices = std::nullopt,
    const std::optional<Tensor>& extra_topk_length = std::nullopt,
    int64_t queries_per_batch = 1, bool paged = false) {
    KU_CHECK_NDIM(q, 3);
    KU_CHECK_NDIM(indices, 3);
    KU_CHECK_NDIM(attn_sink, 1);
    KU_CHECK_NDIM(topk_length, 1);
    KU_CHECK_NDIM(extra_indices, 3);
    KU_CHECK_NDIM(extra_topk_length, 1);
    KU_CHECK_DTYPE(q, ScalarType::BFloat16);
    KU_CHECK_DTYPE(kv, ScalarType::BFloat16);
    KU_CHECK_DTYPE(indices, ScalarType::Int);
    KU_CHECK_DTYPE(attn_sink, ScalarType::Float);
    KU_CHECK_DTYPE(topk_length, ScalarType::Int);
    KU_CHECK_DTYPE(extra_kv, ScalarType::BFloat16);
    KU_CHECK_DTYPE(extra_indices, ScalarType::Int);
    KU_CHECK_DTYPE(extra_topk_length, ScalarType::Int);

    const CacheLayout main_layout = cache_layout(kv, paged);
    const CacheLayout extra_layout = extra_kv ? cache_layout(*extra_kv, paged) : CacheLayout{};
    const int64_t queries = q.size(0), heads = q.size(1), tokens = main_layout.tokens;
    const int64_t topk = indices.size(2);
    const int64_t extra_topk = extra_indices ? extra_indices->size(2) : 0;
    const int64_t extra_tokens = extra_layout.tokens;
    STD_TORCH_CHECK(extra_kv.has_value() == extra_indices.has_value(),
                    "extra_kv and extra_indices must be supplied together");
    STD_TORCH_CHECK(!extra_topk_length || extra_kv, "extra_topk_length requires extra_kv");
    STD_TORCH_CHECK(topk <= 8192 && extra_topk <= 8192 - topk && topk % 64 == 0 && extra_topk % 64 == 0,
                    "2201 requires top-k capacities divisible by 64 and their sum <= 8192");
    STD_TORCH_CHECK((heads == 64 || heads == 128) && q.size(2) == 512 && d_v == 512,
                    "The experimental 2201 backend requires H=64/128 and Dqk=Dv=512");
    STD_TORCH_CHECK(tokens > 0 && tokens <= INT32_MAX && queries <= INT32_MAX &&
                    (!extra_kv || (extra_tokens > 0 && extra_tokens <= INT32_MAX)),
                    "2201 requires a nonempty KV cache and int32 token counts");
    STD_TORCH_CHECK(queries_per_batch > 0 && queries_per_batch <= INT32_MAX &&
                    queries % queries_per_batch == 0, "Invalid queries_per_batch");
    STD_TORCH_CHECK(std::isfinite(sm_scale) && std::isfinite(static_cast<float>(sm_scale)),
                    "sm_scale must be finite and representable in float32");
    KU_CHECK_SHAPE(indices, queries, 1, topk);
    KU_CHECK_SHAPE(extra_indices, queries, 1, extra_topk);
    KU_CHECK_SHAPE(attn_sink, heads);
    KU_CHECK_SHAPE(topk_length, queries / queries_per_batch);
    KU_CHECK_SHAPE(extra_topk_length, queries / queries_per_batch);

    auto check_storage = [&](const Tensor& tensor, bool require_contiguous = true) {
        KU_CHECK_DEVICE(tensor);
        if (require_contiguous) KU_CHECK_CONTIGUOUS(tensor);
        STD_TORCH_CHECK(tensor.get_device_index() == q.get_device_index(),
                        "All 2201 inputs must be on the same NPU as q");
    };
    check_storage(q, false);
    check_storage(indices, false);
    STD_TORCH_CHECK(q.stride(2) == 1 && q.stride(1) >= 512 && q.stride(1) % 16 == 0 &&
                    q.stride(0) >= (heads - 1) * q.stride(1) + 512 && q.stride(0) % 16 == 0,
                    "2201 Q requires contiguous head features and nonoverlapping aligned rows");
    STD_TORCH_CHECK(indices.stride(2) == 1 && indices.stride(0) >= topk && (topk == 0 || indices.stride(0) % 8 == 0),
                    "2201 indices require contiguous top-k and nonoverlapping 32-byte-aligned rows");
    check_storage(kv, false);
    if (attn_sink) check_storage(*attn_sink);
    if (topk_length) check_storage(*topk_length);
    if (extra_kv) check_storage(*extra_kv, false);
    if (extra_indices) {
        check_storage(*extra_indices, false);
        STD_TORCH_CHECK(extra_indices->stride(2) == 1 && extra_indices->stride(0) >= extra_topk &&
                        (extra_topk == 0 || extra_indices->stride(0) % 8 == 0), "Invalid extra index strides");
    }
    if (extra_topk_length) check_storage(*extra_topk_length);
    torch::stable::accelerator::DeviceGuard guard(q.get_device_index());
    const char* soc = aclrtGetSocName();
    STD_TORCH_CHECK(soc && std::string_view(soc).starts_with("Ascend910_93"),
                    "This experimental FlashMLA 2201 binary targets 910C, detected ", soc ? soc : "unknown");

    Tensor out = torch::stable::new_empty(q, {queries, heads, 512});
    Tensor maxima = torch::stable::new_empty(q, {queries, heads}, ScalarType::Float);
    Tensor lse = torch::stable::new_empty(q, {queries, heads}, ScalarType::Float);
    if (queries == 0) return {out, maxima, lse};
    if (!paged && !extra_kv && topk == 640) {
        // Every block participates in the one-time KV conversion barrier, so
        // launch the full wave even for short prefills.
        const uint32_t blocks = 24;
        const int64_t workspace_size = flash_mla_2201_prefill_workspace_bytes(heads, blocks, tokens);
        Tensor workspace = torch::stable::new_empty(q, {workspace_size}, ScalarType::Byte);
        void* kv_half = workspace.data_ptr();
        void* per_core_workspace = offset(kv_half, flash_mla_2201_prefill_kv_half_bytes(tokens));
        // The block-major explicit pipeline is numerically correct but slower
        // than the production Matmul path on 910C; keep it behind a switch for
        // further experiments without regressing the default dispatch.
        constexpr bool kEnableBlockMajorPrefill = false;
        if (kEnableBlockMajorPrefill && heads == 64) {
            check_launch(flash_mla_2201_prefill_fused_bm(
                q.data_ptr(), kv.data_ptr(), indices.data_ptr(),
                topk_length ? topk_length->data_ptr() : nullptr,
                attn_sink ? attn_sink->data_ptr() : nullptr,
                out.data_ptr(), maxima.data_ptr(), lse.data_ptr(), per_core_workspace, kv_half,
                queries, tokens, heads, sm_scale, q.stride(0), q.stride(1),
                main_layout.token_stride, indices.stride(0), blocks, get_current_stream()), "fused prefill bm");
        } else {
            check_launch(flash_mla_2201_prefill_fused(
                q.data_ptr(), kv.data_ptr(), indices.data_ptr(),
                topk_length ? topk_length->data_ptr() : nullptr,
                attn_sink ? attn_sink->data_ptr() : nullptr,
                out.data_ptr(), maxima.data_ptr(), lse.data_ptr(), per_core_workspace, kv_half,
                queries, tokens, heads, sm_scale, q.stride(0), q.stride(1),
                main_layout.token_stride, indices.stride(0), blocks, get_current_stream()), "fused prefill");
        }
        return {out, maxima, lse};
    }
    int64_t padded_topk = 8192;
    for (int64_t capacity : {128, 256, 384, 512, 640, 2048, 4096, 8192}) {
        if (topk + extra_topk <= capacity) { padded_topk = capacity; break; }
    }
    // Bound intermediate memory independently of Q, H and top-k. Prefer full
    // Cube waves when that fits; long-K correctness cases can use fewer queries.
    int64_t max_chunk = (tokens + extra_tokens <= 4096 ? 144 : 96) * 640 * 64 / (padded_topk * heads);
    max_chunk = max_chunk >= 24 ? max_chunk / 24 * 24 : std::max(max_chunk, int64_t{1});
    const int64_t chunk_size = std::min(queries, max_chunk);
    Tensor gathered = torch::stable::new_empty(q, {chunk_size, padded_topk, 512});
    Tensor mask = torch::stable::new_empty(q, {chunk_size, padded_topk + 8}, ScalarType::Float);
    Tensor logits = torch::stable::new_empty(q, {chunk_size, heads, padded_topk}, ScalarType::Float);
    Tensor probabilities = torch::stable::new_empty(q, {chunk_size, heads, padded_topk});
    Tensor residual = torch::stable::new_empty(q, {chunk_size, heads, padded_topk});
    Tensor accumulation = torch::stable::new_empty(q, {chunk_size, heads, 512}, ScalarType::Float);
    Tensor correction = torch::stable::new_empty(q, {chunk_size, heads, 512}, ScalarType::Float);
    void* stream = get_current_stream();
    Tensor packed_q = q;
    if (q.stride(1) != 512 || q.stride(0) != heads * 512) {
        packed_q = torch::stable::new_empty(q, {queries, heads, 512});
        check_launch(flash_mla_2201_pack_q(q.data_ptr(), packed_q.data_ptr(), queries, heads,
                                         q.stride(0), q.stride(1), 48, stream), "pack Q");
    }
    for (int64_t first = 0; first < queries; first += chunk_size) {
        const uint32_t count = std::min(chunk_size, queries - first);
        const uint32_t cube_blocks = std::min(count, 24u);
        check_launch(flash_mla_2201_gather(
            kv.data_ptr(), topk ? offset(indices.data_ptr(), first * indices.stride(0) * 4) : nullptr,
            topk_length ? topk_length->data_ptr() : nullptr,
            extra_kv ? extra_kv->data_ptr() : nullptr,
            extra_topk ? offset(extra_indices->data_ptr(), first * extra_indices->stride(0) * 4) : nullptr,
            extra_topk_length ? extra_topk_length->data_ptr() : nullptr,
            gathered.data_ptr(), mask.data_ptr(), count, tokens, topk, extra_tokens, extra_topk,
            first, queries_per_batch, main_layout.page_size, main_layout.page_stride, main_layout.token_stride,
            extra_layout.page_size, extra_layout.page_stride, extra_layout.token_stride,
            padded_topk, indices.stride(0), extra_indices ? extra_indices->stride(0) : 0,
            std::min(count, 48u), stream), "gather");
        check_launch(flash_mla_2201_matmul(
            offset(packed_q.data_ptr(), first * heads * 512 * 2), gathered.data_ptr(), logits.data_ptr(),
            count, heads, padded_topk, false, cube_blocks, stream), "QK");
        check_launch(flash_mla_2201_softmax(
            logits.data_ptr(), mask.data_ptr(), attn_sink ? attn_sink->data_ptr() : nullptr,
            probabilities.data_ptr(), residual.data_ptr(), offset(maxima.data_ptr(), first * heads * 4),
            offset(lse.data_ptr(), first * heads * 4), count, heads, padded_topk, sm_scale, 48, stream), "softmax");
        check_launch(flash_mla_2201_matmul(
            probabilities.data_ptr(), gathered.data_ptr(), accumulation.data_ptr(),
            count, heads, padded_topk, true, cube_blocks, stream), "PV");
        check_launch(flash_mla_2201_matmul(
            residual.data_ptr(), gathered.data_ptr(), correction.data_ptr(),
            count, heads, padded_topk, true, cube_blocks, stream), "PV correction");
        check_launch(flash_mla_2201_cast(
            accumulation.data_ptr(), correction.data_ptr(), offset(out.data_ptr(), first * heads * 512 * 2),
            count * heads, 48, stream), "cast");
    }
    return {out, maxima, lse};
}

std::vector<Tensor> sparse_prefill_2201(
    const Tensor& q, const Tensor& kv, const Tensor& indices, double sm_scale,
    int64_t d_v, const std::optional<Tensor>& attn_sink,
    const std::optional<Tensor>& topk_length) {
    return run_attention(q, kv, indices, sm_scale, d_v, attn_sink, topk_length);
}

std::tuple<Tensor, Tensor, std::optional<Tensor>, std::optional<Tensor>> sparse_decode_2201(
    const Tensor& q, const Tensor& kv, const Tensor& indices,
    const std::optional<Tensor>& topk_length, const std::optional<Tensor>& attn_sink,
    const std::optional<Tensor>& tile_scheduler_metadata, const std::optional<Tensor>& num_splits,
    const std::optional<Tensor>& extra_kv, const std::optional<Tensor>& extra_indices,
    const std::optional<Tensor>& extra_topk_length, int64_t d_v, double sm_scale,
    bool enable_batch_invariant) {
    // Absolute indices address physical token slots (page * page_size + offset).
    // Padded pages retain their original strides; no whole-cache copy is performed.
    KU_CHECK_NDIM(q, 4);
    KU_CHECK_NDIM(kv, 4);
    KU_CHECK_NDIM(indices, 3);
    KU_CHECK_NDIM(extra_kv, 4);
    KU_CHECK_NDIM(extra_indices, 3);
    KU_CHECK_CONTIGUOUS(q);
    KU_CHECK_CONTIGUOUS(indices);
    KU_CHECK_CONTIGUOUS(extra_indices);
    STD_TORCH_CHECK(!tile_scheduler_metadata && !num_splits,
                    "2201 uses a direct deterministic schedule without split-KV metadata");
    STD_TORCH_CHECK(extra_kv.has_value() == extra_indices.has_value(),
                    "extra_kv and extra_indices must be supplied together");
    const int64_t batch = q.size(0), seq = q.size(1);
    STD_TORCH_CHECK(seq > 0, "2201 decode requires seq_len_q > 0");
    KU_CHECK_SHAPE(indices, batch, seq, indices.size(2));
    if (extra_indices) KU_CHECK_SHAPE(extra_indices, batch, seq, extra_indices->size(2));
    const auto flat_q = torch::stable::reshape(q, {batch * seq, q.size(2), q.size(3)});
    const auto flat_indices = torch::stable::reshape(indices, {batch * seq, 1, indices.size(2)});
    std::optional<Tensor> flat_extra_indices;
    if (extra_kv) {
        flat_extra_indices = torch::stable::reshape(*extra_indices,
            {batch * seq, 1, extra_indices->size(2)});
    }
    // Each query always uses the same reduction order, including when batch
    // invariance is requested. There is no split/combine path in this baseline.
    (void)enable_batch_invariant;
    auto result = run_attention(flat_q, kv, flat_indices, sm_scale, d_v, attn_sink,
                                topk_length, extra_kv, flat_extra_indices, extra_topk_length, seq, true);
    auto out = torch::stable::reshape(result[0], {batch, seq, q.size(2), 512});
    auto lse = torch::stable::transpose(torch::stable::reshape(result[2], {batch, seq, q.size(2)}), 1, 2);
    return {out, lse, std::nullopt, std::nullopt};
}
}  // namespace

STABLE_TORCH_LIBRARY_IMPL(flash_mla, PrivateUse1, m) {
    m.impl("sparse_prefill_fwd", TORCH_BOX(&sparse_prefill_2201));
    m.impl("sparse_decode_fwd", TORCH_BOX(&sparse_decode_2201));
}
