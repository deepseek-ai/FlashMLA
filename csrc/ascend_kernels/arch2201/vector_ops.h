#pragma once

#include "kernel_operator.h"
#include "lib/activation/softmax.h"
#include <cstdint>

using namespace AscendC;

namespace flash_mla_2201 {
constexpr uint32_t DIM = 512;
constexpr uint32_t GATHER_TILE = 32;
constexpr float INF = __builtin_inff();

template <HardEvent EVENT>
__aicore__ inline void sync_scalar() {
    SetFlag<EVENT>(EVENT_ID0);
    WaitFlag<EVENT>(EVENT_ID0);
}


template <uint32_t TOPK>
struct GatherState {
    static constexpr uint32_t MASK_STRIDE = TOPK + 8;

    TBuf<TPosition::VECCALC> kv_buffer, mask_buffer, index_buffer;

    template <typename Allocator>
    __aicore__ inline void Init(Allocator& pipe) {
        pipe.InitBuffer(kv_buffer, 2 * GATHER_TILE * DIM * sizeof(bfloat16_t));
        pipe.InitBuffer(mask_buffer, MASK_STRIDE * sizeof(float));
        pipe.InitBuffer(index_buffer, TOPK * sizeof(int32_t));
    }

    __aicore__ inline void Run(
        __gm__ bfloat16_t* kv, __gm__ int32_t* indices, __gm__ int32_t* lengths,
        __gm__ bfloat16_t* extra_kv, __gm__ int32_t* extra_indices, __gm__ int32_t* extra_lengths,
        __gm__ bfloat16_t* gathered, __gm__ float* mask, uint32_t queries, uint32_t tokens,
        uint32_t topk, uint32_t extra_tokens, uint32_t extra_topk,
        uint32_t query_first, uint32_t queries_per_batch,
        uint32_t page_size, uint64_t page_stride, uint64_t token_stride,
        uint32_t extra_page_size, uint64_t extra_page_stride, uint64_t extra_token_stride,
        uint64_t index_stride, uint64_t extra_index_stride, uint32_t lane, uint32_t lanes) {
        auto kv_tiles = kv_buffer.Get<bfloat16_t>();
        auto local_mask = mask_buffer.Get<float>();
        auto local_indices = index_buffer.Get<int32_t>();
        GlobalTensor<bfloat16_t> kg, ekg, bg;
        GlobalTensor<int32_t> ig, lg, eig, elg;
        GlobalTensor<float> mg;
        kg.SetGlobalBuffer(kv);
        bg.SetGlobalBuffer(gathered);
        ig.SetGlobalBuffer(indices);
        lg.SetGlobalBuffer(lengths);
        ekg.SetGlobalBuffer(extra_kv);
        eig.SetGlobalBuffer(extra_indices);
        elg.SetGlobalBuffer(extra_lengths);
        mg.SetGlobalBuffer(mask);
        for (uint32_t q = lane; q < queries; q += lanes) {
            const uint32_t batch = (query_first + q) / queries_per_batch;
            const int32_t limit = lengths ? lg.GetValue(batch) : topk;
            const int32_t extra_limit = extra_lengths ? elg.GetValue(batch) : extra_topk;
            if (topk + extra_topk < TOPK) {
                Duplicate(local_indices, int32_t{-1}, TOPK);
                PipeBarrier<PIPE_ALL>();
            }
            if (topk) DataCopy(local_indices, ig[static_cast<uint64_t>(q) * index_stride], topk);
            if (extra_topk) DataCopy(local_indices[topk], eig[static_cast<uint64_t>(q) * extra_index_stride], extra_topk);
            Duplicate(local_mask, 0.0f, MASK_STRIDE);
            PipeBarrier<PIPE_ALL>();
            sync_scalar<HardEvent::MTE2_S>();
            sync_scalar<HardEvent::V_S>();
            DataCacheCleanAndInvalid<int32_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_ALL>(local_indices);
            DataSyncBarrier<MemDsbT::ALL>();
            uint32_t valid_count = 0;
            for (uint32_t first = 0; first < TOPK; first += GATHER_TILE) {
                const uint32_t tile = first / GATHER_TILE;
                const auto event = static_cast<event_t>(EVENT_ID2 + tile % 2);
                auto local_kv = kv_tiles[(tile % 2) * GATHER_TILE * DIM];
                if (tile >= 2) WaitFlag<HardEvent::MTE3_V>(event);
                // Reuse waits on the previous MTE3 consumer before either pipe
                // can write this slot. Valid rows are fully overwritten by MTE2;
                // only invalid rows need Vector initialization.
                sync_scalar<HardEvent::V_MTE2>();
                uint32_t invalid_rows = 0;
                for (uint32_t t = 0; t < GATHER_TILE; ++t) {
                    const uint32_t k = first + t;
                    const int32_t index = local_indices.GetValue(k);
                    const bool is_extra = k >= topk;
                    const uint32_t slot = is_extra ? k - topk : k;
                    const uint32_t capacity = is_extra ? extra_topk : topk;
                    const int32_t active_length = is_extra ? extra_limit : limit;
                    const uint32_t cache_tokens = is_extra ? extra_tokens : tokens;
                    if (slot < capacity && static_cast<int32_t>(slot) < active_length &&
                        index >= 0 && index < cache_tokens) {
                        ++valid_count;
                        if (is_extra) {
                            const uint64_t address = extra_page_size ?
                                static_cast<uint64_t>(index / extra_page_size) * extra_page_stride +
                                static_cast<uint64_t>(index % extra_page_size) * extra_token_stride :
                                static_cast<uint64_t>(index) * extra_token_stride;
                            DataCopy(local_kv[t * DIM], ekg[address], DIM);
                        } else {
                            const uint64_t address = page_size ?
                                static_cast<uint64_t>(index / page_size) * page_stride +
                                static_cast<uint64_t>(index % page_size) * token_stride :
                                static_cast<uint64_t>(index) * token_stride;
                            DataCopy(local_kv[t * DIM], kg[address], DIM);
                        }
                    } else {
                        invalid_rows |= uint32_t{1} << t;
                        local_mask.SetValue(k, -INF);
                    }
                }
                if (invalid_rows) {
                    if (invalid_rows == uint32_t{0xffffffff}) {
                        Duplicate(local_kv.ReinterpretCast<uint16_t>(), uint16_t{0}, GATHER_TILE * DIM);
                    } else {
                        for (uint32_t t = 0; t < GATHER_TILE; ++t) {
                            if (invalid_rows & (uint32_t{1} << t)) {
                                Duplicate(local_kv[t * DIM].ReinterpretCast<uint16_t>(), uint16_t{0}, DIM);
                            }
                        }
                    }
                    sync_scalar<HardEvent::V_MTE3>();
                }
                sync_scalar<HardEvent::MTE2_MTE3>();
                DataCopy(bg[(static_cast<uint64_t>(q) * TOPK + first) * DIM],
                         local_kv, GATHER_TILE * DIM);
                SetFlag<HardEvent::MTE3_V>(event);
            }
            // Drain both slots before their event IDs are reused by the next query.
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
            if (TOPK > GATHER_TILE) WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
            local_mask.SetValue(TOPK, valid_count ? 1.0f : 0.0f);
            sync_scalar<HardEvent::S_MTE3>();
            DataCacheCleanAndInvalid<float, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_ALL>(local_mask);
            DataSyncBarrier<MemDsbT::ALL>();
            DataCopy(mg[static_cast<uint64_t>(q) * MASK_STRIDE], local_mask, TOPK + 8);
            PipeBarrier<PIPE_ALL>();
        }
    }
};

template <uint32_t TOPK>
__aicore__ inline void gather(
    __gm__ bfloat16_t* kv, __gm__ int32_t* indices, __gm__ int32_t* lengths,
    __gm__ bfloat16_t* extra_kv, __gm__ int32_t* extra_indices, __gm__ int32_t* extra_lengths,
    __gm__ bfloat16_t* gathered, __gm__ float* mask, uint32_t queries, uint32_t tokens,
    uint32_t topk, uint32_t extra_tokens, uint32_t extra_topk,
    uint32_t query_first, uint32_t queries_per_batch,
    uint32_t page_size, uint64_t page_stride, uint64_t token_stride,
    uint32_t extra_page_size, uint64_t extra_page_stride, uint64_t extra_token_stride,
    uint64_t index_stride, uint64_t extra_index_stride, uint32_t lane, uint32_t lanes) {
    TPipe pipe;
    GatherState<TOPK> state;
    state.Init(pipe);
    state.Run(kv, indices, lengths, extra_kv, extra_indices, extra_lengths, gathered, mask, queries, tokens, topk, extra_tokens, extra_topk, query_first, queries_per_batch, page_size, page_stride, token_stride, extra_page_size, extra_page_stride, extra_token_stride, index_stride, extra_index_stride, lane, lanes);
}

template <uint32_t TOPK, bool PREFETCH_HALF = false, typename OutT = bfloat16_t>
struct SoftmaxState {
    static_assert(TOPK > 0, "TOPK must be positive");
    static_assert(TOPK % 64 == 0, "TOPK must be a multiple of 64");
    static constexpr uint32_t MASK_STRIDE = TOPK + 8;
    // Keep ROWS a power-of-two divisor of 64 so a row group never spans queries.
    static constexpr uint32_t MAX_ROWS = 8192 / TOPK;
    static constexpr uint32_t ROWS = TOPK == 640 ? 32 :
        (TOPK < 640 ? 8 : (MAX_ROWS >= 8 ? 8 : (MAX_ROWS >= 4 ? 4 : (MAX_ROWS >= 2 ? 2 : 1))));
    static constexpr uint32_t META_ROWS = ROWS < 8 ? 8 : ROWS;
    static constexpr uint32_t PROB_ELEMENTS = (TOPK == 640 ? 8 : ROWS) * TOPK;
    static constexpr uint32_t ELEMENTS = ROWS * TOPK;
    // The 640-column FP32 basic-block softmax splits its 32-row tile into
    // two 16-row groups; 6 KiB covers that tiling. Other TOPK use the
    // manual 64-element reduction, which needs one 64-float row per softmax row.
    static constexpr uint32_t PREFETCH_SCRATCH_BYTES =
        TOPK == 640 ? 6144 : ROWS * 64 * sizeof(float);
    static constexpr uint32_t SCRATCH_BYTES =
        PREFETCH_HALF ? PREFETCH_SCRATCH_BYTES : ELEMENTS * sizeof(float);

    TBuf<TPosition::VECCALC> score_buffer, mask_buffer, exp_buffer, reduction_buffer,
        reduced_buffer, maxima_buffer, max_buffer, sum_buffer, sink_buffer, lse_buffer, prob_buffer;

    template <typename Allocator>
    __aicore__ inline void Init(Allocator& pipe) {
        pipe.InitBuffer(score_buffer, (PREFETCH_HALF ? 2 : 1) * ELEMENTS * sizeof(float));
        pipe.InitBuffer(mask_buffer, TOPK * sizeof(float));
        // The prefetch path computes exp in place in the score buffer.
        if constexpr (TOPK != 640 && !PREFETCH_HALF) {
            pipe.InitBuffer(exp_buffer, ELEMENTS * sizeof(float));
        }
        pipe.InitBuffer(reduction_buffer, SCRATCH_BYTES);
        pipe.InitBuffer(reduced_buffer, META_ROWS * sizeof(float));
        pipe.InitBuffer(maxima_buffer, META_ROWS * sizeof(float));
        pipe.InitBuffer(max_buffer, META_ROWS * 8 * sizeof(float));
        pipe.InitBuffer(sum_buffer, META_ROWS * 8 * sizeof(float));
        pipe.InitBuffer(sink_buffer, META_ROWS * sizeof(float));
        pipe.InitBuffer(lse_buffer, META_ROWS * sizeof(float));
        pipe.InitBuffer(prob_buffer, 2 * PROB_ELEMENTS * sizeof(OutT));
    }

    __aicore__ inline void Run(
        __gm__ float* logits, __gm__ float* mask, __gm__ float* sink,
        __gm__ OutT* probabilities, __gm__ bfloat16_t* residual,
        __gm__ float* maxima, __gm__ float* lse,
        uint32_t queries, uint32_t heads, float scale, uint32_t lane, uint32_t lanes,
        bool partitioned_validity = false, bool half_output = false) {
        auto score = score_buffer.Get<float>();
        auto row_mask = mask_buffer.Get<float>();
        auto exp_values = score;
        if constexpr (TOPK != 640 && !PREFETCH_HALF) exp_values = exp_buffer.Get<float>();
        auto scratch = reduction_buffer.Get<float>();
        auto reduced = reduced_buffer.Get<float>();
        auto max_values = maxima_buffer.Get<float>();
        auto max_broadcast = max_buffer.Get<float>();
        auto sum_broadcast = sum_buffer.Get<float>();
        auto sink_values = sink_buffer.Get<float>();
        auto lse_values = lse_buffer.Get<float>();
        auto prob = prob_buffer.Get<OutT>();
        auto low_prob = prob[PROB_ELEMENTS];
        GlobalTensor<float> sg, mg, sinkg, maxg, lseg;
        GlobalTensor<bfloat16_t> pg, rg;
        GlobalTensor<OutT> hg;
        sg.SetGlobalBuffer(logits);
        mg.SetGlobalBuffer(mask);
        sinkg.SetGlobalBuffer(sink);
        maxg.SetGlobalBuffer(maxima);
        lseg.SetGlobalBuffer(lse);
        pg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(probabilities));
        if constexpr (PREFETCH_HALF) half_output = true;
        if (!half_output) rg.SetGlobalBuffer(residual);
        if (half_output) hg.SetGlobalBuffer(probabilities);
        // The FP16 P path leaves the last stores of a row group in flight
        // across the group boundary.  Drain them just before the next group
        // first overwrites the P buffer so the store tail overlaps the next
        // group's score load and softmax arithmetic.
        bool pending_half_stores = false;
        uint32_t group = 0;
        [[maybe_unused]] uint32_t last_query = ~uint32_t{0};
        if constexpr (PREFETCH_HALF) {
            if (lane * ROWS < queries * heads) {
                sync_scalar<HardEvent::V_MTE2>();
                DataCopy(score, sg[static_cast<uint64_t>(lane * ROWS) * TOPK], ELEMENTS);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID6);
            }
        }
        for (uint32_t first_row = lane * ROWS; first_row < queries * heads;
             first_row += lanes * ROWS, ++group) {
            if constexpr (PREFETCH_HALF) {
                score = score_buffer.Get<float>()[(group % 2) * ELEMENTS];
                exp_values = score;
            }
            const uint64_t offset = static_cast<uint64_t>(first_row) * TOPK;
            const uint32_t query = first_row / heads;
            const uint64_t mask_offset = static_cast<uint64_t>(query) * MASK_STRIDE;
            // The fused schedule reuses this address for successive queries.
            // A scalar GM load must not reuse a prior query's cached validity bit.
            DataCacheCleanAndInvalid<float, CacheLine::SINGLE_CACHE_LINE>(mg[mask_offset + TOPK]);
            if (partitioned_validity) {
                DataCacheCleanAndInvalid<float, CacheLine::SINGLE_CACHE_LINE>(mg[mask_offset + TOPK + 16]);
            }
            DataSyncBarrier<MemDsbT::ALL>();
            // Compare the mask bits instead of using floating-point equality:
            // -Ofast attaches nnan/ninf to float compares, which the 2201
            // backend cannot select. The mask only contains 0.0f and 1.0f.
            const bool empty =
                __builtin_bit_cast(uint32_t, mg.GetValue(mask_offset + TOPK)) == 0 &&
                (!partitioned_validity ||
                 __builtin_bit_cast(uint32_t, mg.GetValue(mask_offset + TOPK + 16)) == 0);
            const bool full = partitioned_validity &&
                __builtin_bit_cast(uint32_t, mg.GetValue(mask_offset + TOPK + 8)) != 0 &&
                __builtin_bit_cast(uint32_t, mg.GetValue(mask_offset + TOPK + 24)) != 0;
            // The previous row group may still be reading score/row_mask on
            // PIPE_V.  This also applies to the first group of a Run: the last
            // group of the preceding Run can still have Vector reads in flight
            // when the next MTE2 load is issued.  Wait on that dependency
            // unconditionally; a PIPE_ALL fence would serialize every pipe.
            if constexpr (PREFETCH_HALF) {
                WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(EVENT_ID6 + group % 2));
                // Reload when the row group crosses into a new query. Within
                // one query all head groups share the same validity mask.
                // Supported heads (64/128) are multiples of ROWS, so a group
                // never spans two queries.
                if (query != last_query && !full) {
                    DataCopy(row_mask, mg[mask_offset], TOPK);
                    sync_scalar<HardEvent::MTE2_V>();
                }
                last_query = query;
                const uint32_t next = first_row + lanes * ROWS;
                if (next < queries * heads) {
                    const auto event = static_cast<event_t>(EVENT_ID6 + (group + 1) % 2);
                    if (group >= 1) WaitFlag<HardEvent::V_MTE2>(event);
                    DataCopy(score_buffer.Get<float>()[((group + 1) % 2) * ELEMENTS],
                             sg[static_cast<uint64_t>(next) * TOPK], ELEMENTS);
                    SetFlag<HardEvent::MTE2_V>(event);
                }
            } else {
                sync_scalar<HardEvent::V_MTE2>();
                DataCopy(score, sg[offset], ELEMENTS);
                if (!full) DataCopy(row_mask, mg[mask_offset], TOPK);
                sync_scalar<HardEvent::MTE2_V>();
            }
            Muls(score, score, scale, ELEMENTS);
            if constexpr (TOPK == 640) {
                // Repeat across heads: ten Vector instructions apply the mask
                // to 32 rows, instead of issuing one instruction per row.
                if (!full) {
                    for (uint32_t k = 0; k < TOPK; k += 64) {
                        Add(score[k], score[k], row_mask[k], uint64_t{64}, ROWS,
                            {1, 1, 1, TOPK / 8, TOPK / 8, 0});
                    }
                }
            } else {
                for (uint32_t r = 0; r < ROWS; ++r) Add(score[r * TOPK], score[r * TOPK], row_mask, TOPK);
            }
            if constexpr (TOPK == 640) {
                if (empty) {
                    Duplicate(max_values, -INF, ROWS);
                    Duplicate(reduced, 0.0f, ROWS);
                    Duplicate(exp_values, 0.0f, ELEMENTS);
                } else {
                    constexpr SoftMaxShapeInfo shape{ROWS, TOPK, ROWS, TOPK};
                    constexpr auto tiling = SoftMaxFlashV2TilingFunc(
                        shape, sizeof(float), sizeof(float), SCRATCH_BYTES, false, true);
                    static constexpr SoftmaxConfig config{
                        false, 0, 0, SoftmaxMode::SOFTMAX_OUTPUT_WITHOUT_BRC};
                    SoftmaxFlashV2<float, false, true, true, false, config>(
                        exp_values, reduced, max_values, score, lse_values,
                        sum_broadcast, max_broadcast, scratch.ReinterpretCast<uint8_t>(), tiling, shape);
                }
                sync_scalar<HardEvent::V_MTE3>();
                DataCopyPad(maxg[first_row], max_values, DataCopyExtParams{1, ROWS * 4, 0, 0, 0});
            } else {
                // Reduce ten 64-element vectors per row, keeping eight rows in flight.
                // All reduction/broadcast values remain on the Vector pipeline.
                if constexpr (TOPK <= 640) {
                    Muls(scratch, score, 1.0f, uint64_t{64}, ROWS, {1, 1, 8, TOPK / 8});
                } else {
                    for (uint32_t r = 0; r < ROWS; ++r) Muls(scratch[r * 64], score[r * TOPK], 1.0f, 64);
                }
                PipeBarrier<PIPE_V>();
                for (uint32_t k = 1; k < TOPK / 64; ++k) {
                    if constexpr (TOPK <= 640) {
                        Max(scratch, scratch, score[k * 64], uint64_t{64}, ROWS, {1, 1, 1, 8, 8, TOPK / 8});
                    } else {
                        for (uint32_t r = 0; r < ROWS; ++r) Max(scratch[r * 64], scratch[r * 64], score[r * TOPK + k * 64], 64);
                    }
                    PipeBarrier<PIPE_V>();
                }
                WholeReduceMax(max_values, scratch, uint64_t{64}, ROWS, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                PipeBarrier<PIPE_ALL>();
                DataCopyPad(maxg[first_row], max_values, DataCopyExtParams{1, ROWS * 4, 0, 0, 0});
                // Empty rows retain -inf maxima but need a finite exponential origin.
                Maxs(reduced, max_values, -3.402823466e38f, ROWS);
                PipeBarrier<PIPE_V>();
                Brcb(max_broadcast, reduced, 1, {1, 8});
                PipeBarrier<PIPE_V>();
                for (uint32_t r = 0; r < ROWS; ++r) {
                    Sub(exp_values[r * TOPK], score[r * TOPK], max_broadcast[r * 8],
                        uint64_t{64}, TOPK / 64, {1, 1, 0, 8, 8, 0});
                }
                PipeBarrier<PIPE_V>();
                Exp(exp_values, exp_values, ELEMENTS);
                PipeBarrier<PIPE_V>();
                if constexpr (TOPK <= 640) {
                    Muls(scratch, exp_values, 1.0f, uint64_t{64}, ROWS, {1, 1, 8, TOPK / 8});
                } else {
                    for (uint32_t r = 0; r < ROWS; ++r) Muls(scratch[r * 64], exp_values[r * TOPK], 1.0f, 64);
                }
                PipeBarrier<PIPE_V>();
                for (uint32_t k = 1; k < TOPK / 64; ++k) {
                    if constexpr (TOPK <= 640) {
                        Add(scratch, scratch, exp_values[k * 64], uint64_t{64}, ROWS, {1, 1, 1, 8, 8, TOPK / 8});
                    } else {
                        for (uint32_t r = 0; r < ROWS; ++r) Add(scratch[r * 64], scratch[r * 64], exp_values[r * TOPK + k * 64], 64);
                    }
                    PipeBarrier<PIPE_V>();
                }
                WholeReduceSum(reduced, scratch, uint64_t{64}, ROWS, 1, 1, 8);
                PipeBarrier<PIPE_V>();
            }
            Ln(lse_values, reduced, ROWS);
            Add(lse_values, lse_values, max_values, ROWS);
            if (empty) Duplicate(lse_values, INF, ROWS);
            sync_scalar<HardEvent::V_MTE3>();
            DataCopyPad(lseg[first_row], lse_values, DataCopyExtParams{1, ROWS * 4, 0, 0, 0});
            if (sink) {
                DataCopyPad(sink_values, sinkg[first_row % heads],
                            DataCopyExtParams{1, ROWS * 4, 0, 0, 0}, DataCopyPadExtParams<float>{false, 0, 0, 0});
                sync_scalar<HardEvent::MTE2_V>();
            } else {
                Duplicate(sink_values, -INF, ROWS);
            }
            // Reuse max_values only after its GM store has finished.
            sync_scalar<HardEvent::MTE3_V>();
            Maxs(max_values, max_values, -3.402823466e38f, ROWS);
            Sub(sink_values, sink_values, max_values, ROWS);
            Exp(sink_values, sink_values, ROWS);
            Add(reduced, reduced, sink_values, ROWS);
            Maxs(reduced, reduced, 1e-30f, ROWS);
            Reciprocal(reduced, reduced, ROWS);
            Brcb(sum_broadcast, reduced, META_ROWS / 8, {1, 8});
            if constexpr (TOPK == 640) {
                for (uint32_t k = 0; k < TOPK; k += 64) {
                    Mul(exp_values[k], exp_values[k], sum_broadcast, uint64_t{64}, ROWS,
                        {1, 1, 0, TOPK / 8, TOPK / 8, 1});
                }
            } else {
                for (uint32_t r = 0; r < ROWS; ++r) {
                    Mul(exp_values[r * TOPK], exp_values[r * TOPK], sum_broadcast[r * 8],
                        uint64_t{64}, TOPK / 64, {1, 1, 0, 8, 8, 0});
                }
            }
            if (half_output) {
                // Double-buffer the FP16 P stores.  The prob buffer already
                // has room for two PROB_ELEMENTS chunks; use one event per
                // half so Cast(chunk+1) overlaps DataCopy(chunk).
                auto half_prob = prob;
                // EVENT_ID0 is used by sync_scalar(); keep the P-store
                // events on free slots so the two never alias.
                constexpr event_t EV0 = EVENT_ID4;
                constexpr event_t EV1 = EVENT_ID5;
                constexpr uint32_t CHUNKS = ELEMENTS / PROB_ELEMENTS;
                if (pending_half_stores) {
                    WaitFlag<HardEvent::MTE3_V>(EV0);
                    if constexpr (CHUNKS > 1) WaitFlag<HardEvent::MTE3_V>(EV1);
                }
                Cast(half_prob, exp_values[0], RoundMode::CAST_RINT, PROB_ELEMENTS);
                for (uint32_t chunk = 0; chunk < CHUNKS; ++chunk) {
                    const event_t ev = (chunk % 2 == 0) ? EV0 : EV1;
                    auto dst = half_prob[(chunk % 2) * PROB_ELEMENTS];
                    SetFlag<HardEvent::V_MTE3>(ev);
                    WaitFlag<HardEvent::V_MTE3>(ev);
                    DataCopy(hg[offset + chunk * PROB_ELEMENTS], dst, PROB_ELEMENTS);
                    SetFlag<HardEvent::MTE3_V>(ev);
                    if (chunk + 1 < CHUNKS) {
                        const event_t next_ev = ((chunk + 1) % 2 == 0) ? EV0 : EV1;
                        if (chunk >= 1) WaitFlag<HardEvent::MTE3_V>(next_ev);
                        Cast(half_prob[((chunk + 1) % 2) * PROB_ELEMENTS],
                             exp_values[(chunk + 1) * PROB_ELEMENTS],
                             RoundMode::CAST_RINT, PROB_ELEMENTS);
                    }
                }
                if constexpr (PREFETCH_HALF) {
                    if (first_row + 2 * lanes * ROWS < queries * heads) {
                        SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(EVENT_ID6 + group % 2));
                    }
                }
                pending_half_stores = true;
                continue;
            }
            if constexpr (!PREFETCH_HALF) {
                for (uint32_t first = 0; first < ELEMENTS; first += PROB_ELEMENTS) {
                    Cast(prob, exp_values[first], RoundMode::CAST_RINT, PROB_ELEMENTS);
                    PipeBarrier<PIPE_V>();
                    // Retain a second BF16 component for small/cancelling outputs.
                    Cast(scratch, prob, RoundMode::CAST_NONE, PROB_ELEMENTS);
                    PipeBarrier<PIPE_V>();
                    Sub(scratch, exp_values[first], scratch, PROB_ELEMENTS);
                    PipeBarrier<PIPE_V>();
                    Cast(low_prob, scratch, RoundMode::CAST_RINT, PROB_ELEMENTS);
                    PipeBarrier<PIPE_ALL>();
                    // Separate high/low buffers stay intact until both stores drain.
                    auto bf_prob = prob.template ReinterpretCast<bfloat16_t>();
                    auto bf_low_prob = low_prob.template ReinterpretCast<bfloat16_t>();
                    DataCopy(pg[offset + first], bf_prob, PROB_ELEMENTS);
                    DataCopy(rg[offset + first], bf_low_prob, PROB_ELEMENTS);
                    PipeBarrier<PIPE_ALL>();
                }
            }
        }
        if (half_output && pending_half_stores) {
            constexpr event_t EV0 = EVENT_ID4;
            constexpr event_t EV1 = EVENT_ID5;
            constexpr uint32_t CHUNKS = ELEMENTS / PROB_ELEMENTS;
            WaitFlag<HardEvent::MTE3_V>(EV0);
            if constexpr (CHUNKS > 1) WaitFlag<HardEvent::MTE3_V>(EV1);
        }
        if constexpr (PREFETCH_HALF) {
            // The next gather reuses this UB arena. Its first index DMA
            // overlaps the second logits slot, so retire Vector reads before
            // that DMA can start, not just before the next softmax load.
            sync_scalar<HardEvent::V_MTE2>();
        }
    }
};

template <uint32_t TOPK, bool PREFETCH_HALF = false>
__aicore__ inline void softmax(
    __gm__ float* logits, __gm__ float* mask, __gm__ float* sink,
    __gm__ bfloat16_t* probabilities, __gm__ bfloat16_t* residual,
    __gm__ float* maxima, __gm__ float* lse,
    uint32_t queries, uint32_t heads, float scale, uint32_t lane, uint32_t lanes,
    bool partitioned_validity = false, bool half_output = false) {
    TPipe pipe;
    SoftmaxState<TOPK, PREFETCH_HALF> state;
    state.Init(pipe);
    state.Run(logits, mask, sink, probabilities, residual, maxima, lse, queries,
              heads, scale, lane, lanes, partitioned_validity, half_output);
}

struct CastState {
    static constexpr uint32_t ROWS = 32;

    TBuf<TPosition::VECCALC> in_buffer, correction_buffer, out_buffer;

    template <typename Allocator>
    __aicore__ inline void Init(Allocator& pipe) {
        pipe.InitBuffer(in_buffer, ROWS * DIM * sizeof(float));
        pipe.InitBuffer(correction_buffer, ROWS * DIM * sizeof(float));
        pipe.InitBuffer(out_buffer, ROWS * DIM * sizeof(bfloat16_t));
    }

    __aicore__ inline void Run(
        __gm__ float* input, __gm__ float* correction, __gm__ bfloat16_t* output, uint32_t rows, uint32_t lane, uint32_t lanes) {
        auto x = in_buffer.Get<float>();
        auto c = correction_buffer.Get<float>();
        auto y = out_buffer.Get<bfloat16_t>();
        GlobalTensor<float> ig, cg;
        GlobalTensor<bfloat16_t> og;
        ig.SetGlobalBuffer(input);
        if (correction) cg.SetGlobalBuffer(correction);
        og.SetGlobalBuffer(output);
        for (uint32_t row = lane * ROWS; row < rows; row += lanes * ROWS) {
            const uint32_t count = (rows - row < ROWS ? rows - row : ROWS) * DIM;
            DataCopy(x, ig[static_cast<uint64_t>(row) * DIM], count);
            if (correction) DataCopy(c, cg[static_cast<uint64_t>(row) * DIM], count);
            PipeBarrier<PIPE_ALL>();
            if (correction) {
                Add(x, x, c, count);
                PipeBarrier<PIPE_V>();
            }
            Cast(y, x, RoundMode::CAST_RINT, count);
            PipeBarrier<PIPE_ALL>();
            DataCopy(og[static_cast<uint64_t>(row) * DIM], y, count);
            PipeBarrier<PIPE_ALL>();
        }
    }
};

__aicore__ inline void cast(
    __gm__ float* input, __gm__ float* correction, __gm__ bfloat16_t* output, uint32_t rows, uint32_t lane, uint32_t lanes) {
    TPipe pipe;
    CastState state;
    state.Init(pipe);
    state.Run(input, correction, output, rows, lane, lanes);
}

struct PackQState {
    static constexpr uint32_t ROWS = 32;

    TBuf<TPosition::VECCALC> buffer, half_buffer, fp32_buffer, nz_buffer;

    template <typename Allocator>
    __aicore__ inline void Init(Allocator& pipe) {
        pipe.InitBuffer(buffer, ROWS * DIM * sizeof(bfloat16_t));
        pipe.InitBuffer(half_buffer, ROWS * DIM * sizeof(float16_t));
        pipe.InitBuffer(fp32_buffer, 16 * DIM * sizeof(float));
        pipe.InitBuffer(nz_buffer, 2 * (ROWS + 1) * DIM * sizeof(float16_t));
    }

    template <uint32_t R>
    __aicore__ inline void LoadTile(
        LocalTensor<bfloat16_t> tile, GlobalTensor<bfloat16_t>& ig,
        uint32_t first, uint32_t heads, uint64_t query_stride, uint64_t head_stride) {
        const uint64_t source = (first / heads) * query_stride +
                                (first % heads) * head_stride;
        const uint64_t gap_blocks = (head_stride - DIM) / 16;
        if (gap_blocks <= 65535) {
            DataCopy(tile, ig[source], DataCopyParams{
                R, DIM / 16, static_cast<uint16_t>(gap_blocks), 0});
        } else {
            for (uint32_t row = 0; row < R; ++row) {
                DataCopy(tile[row * DIM], ig[source + row * head_stride], DIM);
            }
        }
    }

    template <uint32_t R>
    __aicore__ inline void RunNzPipelined(
        __gm__ bfloat16_t* input, __gm__ bfloat16_t* output,
        uint32_t queries, uint32_t heads, uint64_t query_stride, uint64_t head_stride,
        uint32_t lane, uint32_t lanes) {
        auto tile = buffer.Get<bfloat16_t>();
        auto half_tiles = half_buffer.Get<float16_t>();
        auto fp32 = fp32_buffer.Get<float>();
        auto nz_tiles = nz_buffer.Get<float16_t>();
        GlobalTensor<bfloat16_t> ig;
        GlobalTensor<float16_t> hg;
        ig.SetGlobalBuffer(input);
        // Q is streamed once (512 MiB per call); keep it out of L2 so the
        // gathered KV panels and kv_half stay resident.
        ig.template SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
        hg.SetGlobalBuffer(reinterpret_cast<__gm__ float16_t*>(output));
        constexpr event_t LOAD_EV = EVENT_ID2;
        constexpr event_t STORE_EV0 = EVENT_ID3;
        constexpr event_t STORE_EV1 = EVENT_ID4;
        uint32_t count = 0;
        for (uint32_t first = lane * R; first < queries * heads; first += lanes * R) {
            ++count;
        }
        if (!count) return;
        uint32_t first = lane * R;
        LoadTile<R>(tile, ig, first, heads, query_stride, head_stride);
        SetFlag<HardEvent::MTE2_V>(LOAD_EV);
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t slot = i & 1;
            auto half_tile = half_tiles;
            auto nz = nz_tiles[slot * (R + 1) * DIM];
            WaitFlag<HardEvent::MTE2_V>(LOAD_EV);
            for (uint32_t row = 0; row < R; row += 16) {
                Cast(fp32, tile[row * DIM], RoundMode::CAST_NONE, 16 * DIM);
                PipeBarrier<PIPE_V>();
                Cast(half_tile[row * DIM], fp32, RoundMode::CAST_RINT, 16 * DIM);
                PipeBarrier<PIPE_V>();
            }
            if (i + 1 < count) {
                sync_scalar<HardEvent::V_MTE2>();
                LoadTile<R>(tile, ig, first + lanes * R, heads, query_stride, head_stride);
                SetFlag<HardEvent::MTE2_V>(LOAD_EV);
            }
            if (i >= 2) {
                WaitFlag<HardEvent::MTE3_V>(slot ? STORE_EV1 : STORE_EV0);
            }
            for (uint32_t chunk = 0; chunk < DIM / 128; ++chunk) {
                Copy(nz[chunk * 8 * (R + 1) * 16], half_tile[chunk * 128],
                     uint64_t{128}, R,
                     CopyRepeatParams{R + 1, 1, 1, DIM / 16});
            }
            sync_scalar<HardEvent::V_MTE3>();
            DataCopy(hg[static_cast<uint64_t>(first) * 16], nz,
                     DataCopyParams{DIM / 16, R, 1,
                                    static_cast<uint16_t>(heads - R)});
            SetFlag<HardEvent::MTE3_V>(slot ? STORE_EV1 : STORE_EV0);
            first += lanes * R;
        }
        WaitFlag<HardEvent::MTE3_V>(STORE_EV0);
        if (count >= 2) WaitFlag<HardEvent::MTE3_V>(STORE_EV1);
        sync_scalar<HardEvent::V_MTE2>();
    }

    __aicore__ inline void Run(
        __gm__ bfloat16_t* input, __gm__ bfloat16_t* output, uint32_t queries, uint32_t heads,
        uint64_t query_stride, uint64_t head_stride, uint32_t lane, uint32_t lanes,
        bool nz_output = false) {
        if (nz_output && queries * heads > lanes * ROWS) {
            RunNzPipelined<ROWS>(input, output, queries, heads, query_stride,
                                 head_stride, lane, lanes);
            return;
        }
        auto tile = buffer.Get<bfloat16_t>();
        auto half_tile = half_buffer.Get<float16_t>();
        auto fp32 = fp32_buffer.Get<float>();
        auto nz = nz_buffer.Get<float16_t>();
        GlobalTensor<bfloat16_t> ig, og;
        GlobalTensor<float16_t> hg;
        ig.SetGlobalBuffer(input);
        og.SetGlobalBuffer(output);
        if (nz_output) hg.SetGlobalBuffer(reinterpret_cast<__gm__ float16_t*>(output));
        for (uint32_t first = lane * ROWS; first < queries * heads; first += lanes * ROWS) {
            const uint64_t source = (first / heads) * query_stride + (first % heads) * head_stride;
            const uint64_t gap_blocks = (head_stride - DIM) / 16;
            if (gap_blocks <= 65535) {
                DataCopy(tile, ig[source], DataCopyParams{
                    ROWS, DIM / 16, static_cast<uint16_t>(gap_blocks), 0});
            } else {
                for (uint32_t r = 0; r < ROWS; ++r) {
                    DataCopy(tile[r * DIM], ig[source + r * head_stride], DIM);
                }
            }
            PipeBarrier<PIPE_ALL>();
            if (nz_output) {
                for (uint32_t row = 0; row < ROWS; row += 8) {
                    Cast(fp32, tile[row * DIM], RoundMode::CAST_NONE, 8 * DIM);
                    PipeBarrier<PIPE_V>();
                    Cast(half_tile[row * DIM], fp32, RoundMode::CAST_RINT, 8 * DIM);
                    PipeBarrier<PIPE_V>();
                }
                PipeBarrier<PIPE_ALL>();
                for (uint32_t chunk = 0; chunk < DIM / 128; ++chunk) {
                    Copy(nz[chunk * 8 * (ROWS + 1) * 16], half_tile[chunk * 128],
                         uint64_t{128}, ROWS,
                         CopyRepeatParams{ROWS + 1, 1, 1, DIM / 16});
                }
                PipeBarrier<PIPE_ALL>();
                DataCopy(hg[static_cast<uint64_t>(first) * 16], nz,
                         DataCopyParams{DIM / 16, ROWS, 1,
                                        static_cast<uint16_t>(heads - ROWS)});
            } else {
                DataCopy(og[static_cast<uint64_t>(first) * DIM], tile, ROWS * DIM);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }
};

// BF16 direct-MMA variant: the source and destination are already BF16, so
// the pack stage only performs the ND -> NZ transpose and skips the
// BF16 -> FP32 -> FP16 conversion.
struct PackQBf16State {
    static constexpr uint32_t ROWS = 32;

    TBuf<TPosition::VECCALC> buffer, nz_buffer;

    template <typename Allocator>
    __aicore__ inline void Init(Allocator& pipe) {
        pipe.InitBuffer(buffer, 2 * ROWS * DIM * sizeof(bfloat16_t));
        pipe.InitBuffer(nz_buffer, 2 * (ROWS + 1) * DIM * sizeof(bfloat16_t));
    }

    template <uint32_t R>
    __aicore__ inline void LoadTile(
        LocalTensor<bfloat16_t> tile, GlobalTensor<bfloat16_t>& ig,
        uint32_t first, uint32_t heads, uint64_t query_stride, uint64_t head_stride) {
        const uint64_t source = (first / heads) * query_stride +
                                (first % heads) * head_stride;
        const uint64_t gap_blocks = (head_stride - DIM) / 16;
        if (gap_blocks <= 65535) {
            DataCopy(tile, ig[source], DataCopyParams{
                R, DIM / 16, static_cast<uint16_t>(gap_blocks), 0});
        } else {
            for (uint32_t row = 0; row < R; ++row) {
                DataCopy(tile[row * DIM], ig[source + row * head_stride], DIM);
            }
        }
    }

    __aicore__ inline void Run(
        __gm__ bfloat16_t* input, __gm__ bfloat16_t* output,
        uint32_t queries, uint32_t heads, uint64_t query_stride, uint64_t head_stride,
        uint32_t lane, uint32_t lanes) {
        constexpr uint32_t R = ROWS;
        auto tiles = buffer.Get<bfloat16_t>();
        auto nz_tiles = nz_buffer.Get<bfloat16_t>();
        GlobalTensor<bfloat16_t> ig, og;
        ig.SetGlobalBuffer(input);
        ig.template SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
        og.SetGlobalBuffer(output);
        constexpr event_t LOAD_EV = EVENT_ID2;
        constexpr event_t STORE_EV0 = EVENT_ID3;
        constexpr event_t STORE_EV1 = EVENT_ID4;
        uint32_t count = 0;
        for (uint32_t first = lane * R; first < queries * heads; first += lanes * R) {
            ++count;
        }
        if (!count) return;
        uint32_t first = lane * R;
        LoadTile<R>(tiles, ig, first, heads, query_stride, head_stride);
        SetFlag<HardEvent::MTE2_V>(LOAD_EV);
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t slot = i & 1;
            auto tile = tiles[slot * R * DIM];
            auto nz = nz_tiles[slot * (R + 1) * DIM];
            WaitFlag<HardEvent::MTE2_V>(LOAD_EV);
            if (i + 1 < count) {
                sync_scalar<HardEvent::V_MTE2>();
                LoadTile<R>(tiles[(1 - slot) * R * DIM], ig, first + lanes * R,
                            heads, query_stride, head_stride);
                SetFlag<HardEvent::MTE2_V>(LOAD_EV);
            }
            if (i >= 2) {
                WaitFlag<HardEvent::MTE3_V>(slot ? STORE_EV1 : STORE_EV0);
            }
            for (uint32_t chunk = 0; chunk < DIM / 128; ++chunk) {
                Copy(nz[chunk * 8 * (R + 1) * 16], tile[chunk * 128],
                     uint64_t{128}, R,
                     CopyRepeatParams{R + 1, 1, 1, DIM / 16});
            }
            sync_scalar<HardEvent::V_MTE3>();
            DataCopy(og[static_cast<uint64_t>(first) * 16], nz,
                     DataCopyParams{DIM / 16, R, 1,
                                    static_cast<uint16_t>(heads - R)});
            SetFlag<HardEvent::MTE3_V>(slot ? STORE_EV1 : STORE_EV0);
            first += lanes * R;
        }
        WaitFlag<HardEvent::MTE3_V>(STORE_EV0);
        if (count >= 2) WaitFlag<HardEvent::MTE3_V>(STORE_EV1);
        sync_scalar<HardEvent::V_MTE2>();
    }
};

__aicore__ inline void pack_q(
    __gm__ bfloat16_t* input, __gm__ bfloat16_t* output, uint32_t queries, uint32_t heads,
    uint64_t query_stride, uint64_t head_stride, uint32_t lane, uint32_t lanes,
    bool nz_output = false) {
    TPipe pipe;
    PackQState state;
    state.Init(pipe);
    state.Run(input, output, queries, heads, query_stride, head_stride, lane, lanes, nz_output);
}

}  // namespace flash_mla_2201
