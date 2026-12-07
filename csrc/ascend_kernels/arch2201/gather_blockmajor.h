#pragma once

#include "kernel_operator.h"
#include "vector_ops.h"

using namespace AscendC;

namespace flash_mla_2201 {

// Gather 640 sparse KV rows into five 128-token block-major NZ tiles:
// [block][channel/16][token-in-block][16].  Each of the two AIV lanes owns a
// 64-token half of every block, so the AIC can load one contiguous 128 KiB
// block for QK and one contiguous 32 KiB slice for each PV V tile.
struct BlockMajorGatherState {
    static constexpr uint32_t DIM = 512;
    static constexpr uint32_t TOPK = 640;
    static constexpr uint32_t BLOCK = 128;
    static constexpr uint32_t HALF = 64;
    static constexpr uint32_t BLOCKS = TOPK / BLOCK;
    static constexpr uint32_t MASK_STRIDE = TOPK + 32;

    TBuf<TPosition::VECCALC> nz_buffer, index_buffer, mask_buffer;
    TBuf<TPosition::VECCALC> index_float_buffer, validity_buffer;

    template <typename Allocator>
    __aicore__ inline void Init(Allocator& pipe) {
        pipe.InitBuffer(nz_buffer, 2 * HALF * DIM * sizeof(float16_t));
        pipe.InitBuffer(index_buffer, TOPK * sizeof(int32_t));
        pipe.InitBuffer(mask_buffer, MASK_STRIDE * sizeof(float));
        pipe.InitBuffer(index_float_buffer, HALF * sizeof(float));
        pipe.InitBuffer(validity_buffer, 128);
    }

    __aicore__ inline void GatherToken(LocalTensor<float16_t> dst,
                                       GlobalTensor<float16_t> kg,
                                       int32_t index) {
        DataCopy(dst, kg[static_cast<uint64_t>(index) * DIM],
                 DataCopyParams{static_cast<uint16_t>(DIM / 16), 1, 0,
                                static_cast<uint16_t>(HALF - 1)});
    }

    __aicore__ inline void Run(
        __gm__ float16_t* kv, __gm__ int32_t* indices, __gm__ int32_t* lengths,
        __gm__ float16_t* gathered, __gm__ float* mask, uint32_t query,
        uint32_t tokens, uint32_t partition) {
        auto nz_all = nz_buffer.Get<float16_t>();
        auto local_indices = index_buffer.Get<int32_t>();
        auto local_mask = mask_buffer.Get<float>();
        GlobalTensor<float16_t> kg, gg;
        GlobalTensor<int32_t> ig, lg;
        GlobalTensor<float> mg;
        kg.SetGlobalBuffer(kv);
        gg.SetGlobalBuffer(gathered);
        ig.SetGlobalBuffer(indices);
        lg.SetGlobalBuffer(lengths);
        mg.SetGlobalBuffer(mask);

        DataCopy(local_indices, ig[0], TOPK);
        Duplicate(local_mask, 0.0f, MASK_STRIDE);
        sync_scalar<HardEvent::MTE2_S>();
        sync_scalar<HardEvent::V_S>();
        DataCacheCleanAndInvalid<int32_t, CacheLine::ENTIRE_DATA_CACHE,
                                DcciDst::CACHELINE_ALL>(local_indices);
        DataSyncBarrier<MemDsbT::ALL>();

        const int32_t limit = lengths ? lg.GetValue(query)
                                      : static_cast<int32_t>(TOPK);
        uint32_t valid_count = 0;
        for (uint32_t block = 0; block < BLOCKS; ++block) {
            const uint32_t first = block * BLOCK + partition * HALF;
            const uint32_t slot = block % 2;
            auto nz = nz_all[slot * HALF * DIM];
            if (block >= 2) {
                WaitFlag<HardEvent::MTE3_V>(
                    static_cast<event_t>(EVENT_ID2 + slot));
            }

            bool full = false;
            if (limit >= static_cast<int32_t>(first + HALF) &&
                tokens <= (1u << 24)) {
                auto index_float = index_float_buffer.Get<float>();
                auto validity = validity_buffer.Get<uint8_t>();
                sync_scalar<HardEvent::MTE2_V>();
                Cast(index_float, local_indices[first], RoundMode::CAST_RINT,
                     HALF);
                PipeBarrier<PIPE_V>();
                CompareScalar(validity, index_float, 0.0f, CMPMODE::GE, HALF);
                CompareScalar(validity[64], index_float,
                              static_cast<float>(static_cast<int32_t>(tokens)),
                              CMPMODE::LT, HALF);
                sync_scalar<HardEvent::V_S>();
                auto words = validity.ReinterpretCast<uint32_t>();
                full = (words.GetValue(0) & words.GetValue(16)) ==
                           ~uint32_t{0} &&
                       (words.GetValue(1) & words.GetValue(17)) ==
                           ~uint32_t{0};
            }

            if (full) {
                #pragma unroll 64
                for (uint32_t t = 0; t < HALF; ++t) {
                    GatherToken(nz[t * 16], kg, local_indices.GetValue(first + t));
                }
                valid_count += HALF;
            } else {
                uint64_t invalid_rows = 0;
                for (uint32_t t = 0; t < HALF; ++t) {
                    const uint32_t k = first + t;
                    const int32_t index = local_indices.GetValue(k);
                    if (static_cast<int32_t>(k) < limit && index >= 0 &&
                        static_cast<uint32_t>(index) < tokens) {
                        ++valid_count;
                        GatherToken(nz[t * 16], kg, index);
                    } else {
                        invalid_rows |= uint64_t{1} << t;
                        local_mask.SetValue(k, -INF);
                    }
                }
                if (invalid_rows) {
                    if (invalid_rows == ~uint64_t{0}) {
                        Duplicate(nz.ReinterpretCast<uint16_t>(), uint16_t{0},
                                  HALF * DIM);
                    } else {
                        for (uint32_t t = 0; t < HALF; ++t) {
                            if (invalid_rows & (uint64_t{1} << t)) {
                                for (uint32_t c = 0; c < DIM / 16; ++c) {
                                    Duplicate(
                                        nz[c * HALF * 16 + t * 16]
                                            .ReinterpretCast<uint16_t>(),
                                        uint16_t{0}, 16);
                                }
                            }
                        }
                    }
                    sync_scalar<HardEvent::V_MTE3>();
                }
            }

            sync_scalar<HardEvent::MTE2_MTE3>();
            DataCopy(gg[static_cast<uint64_t>(block) * BLOCK * DIM +
                        partition * HALF * 16],
                     nz, DataCopyParams{static_cast<uint16_t>(DIM / 16),
                                        static_cast<uint16_t>(HALF), 0,
                                        static_cast<uint16_t>(BLOCK - HALF)});
            SetFlag<HardEvent::MTE3_V>(
                static_cast<event_t>(EVENT_ID2 + slot));
        }
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);

        local_mask.SetValue(TOPK, valid_count ? 1.0f : 0.0f);
        local_mask.SetValue(TOPK + 8,
                            valid_count == TOPK / 2 ? 1.0f : 0.0f);
        sync_scalar<HardEvent::S_MTE3>();
        for (uint32_t block = 0; block < BLOCKS; ++block) {
            const uint32_t first = block * BLOCK + partition * HALF;
            DataCopy(mg[first], local_mask[first], HALF);
        }
        DataCopy(mg[TOPK + partition * 16], local_mask[TOPK], 8);
        DataCopy(mg[TOPK + 8 + partition * 16], local_mask[TOPK + 8], 8);
        PipeBarrier<PIPE_ALL>();
    }
};

}  // namespace flash_mla_2201
