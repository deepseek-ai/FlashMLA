#pragma once

#include "kernel_operator.h"

namespace flash_mla_2201 {

// H64 QK uses explicit L1/L0 tiles. Its TPipe lifetime must end before a
// Matmul API product starts, because both products own the same Cube storage.
class QkProduct64 {
    static constexpr uint32_t HEADS = 64;
    static constexpr uint32_t TOPK = 640;
    static constexpr uint32_t DIM = 512;
    static constexpr uint32_t BLOCK_N = 128;
    static constexpr uint32_t BLOCK_K = 128;
    static constexpr uint32_t L0_AB_SLOT = 16384;  // BF16 elements: 32 KiB.
    static constexpr uint32_t L0_C_SLOT = 16384;   // FP32 elements: 64 KiB.

    AscendC::TBuf<AscendC::TPosition::A1> q_buffer;
    AscendC::TBuf<AscendC::TPosition::B1> kv_buffer;
    AscendC::TBuf<AscendC::TPosition::A2> a_buffer;
    AscendC::TBuf<AscendC::TPosition::B2> b_buffer;
    AscendC::TBuf<AscendC::TPosition::CO1> c_buffer;

public:
    __aicore__ inline void Init(AscendC::TPipe& pipe) {
        pipe.InitBuffer(q_buffer, HEADS * DIM * sizeof(bfloat16_t));
        pipe.InitBuffer(kv_buffer, 2 * BLOCK_N * DIM * sizeof(bfloat16_t));
        pipe.InitBuffer(a_buffer, 65536);
        pipe.InitBuffer(b_buffer, 65536);
        pipe.InitBuffer(c_buffer, 131072);
    }

    __aicore__ inline void Run(
        __gm__ bfloat16_t* query, __gm__ bfloat16_t* keys, __gm__ float* logits) {
        using namespace AscendC;
        GlobalTensor<bfloat16_t> q, kv;
        GlobalTensor<float> out;
        q.SetGlobalBuffer(query);
        kv.SetGlobalBuffer(keys);
        out.SetGlobalBuffer(logits);
        auto ql = q_buffer.Get<bfloat16_t>();
        auto vl = kv_buffer.Get<bfloat16_t>();
        auto al = a_buffer.Get<bfloat16_t>();
        auto bl = b_buffer.Get<bfloat16_t>();
        auto cl = c_buffer.Get<float>();
        Nd2NzParams query_copy;
        query_copy.ndNum = 1;
        query_copy.nValue = HEADS;
        query_copy.dValue = DIM;
        query_copy.srcDValue = DIM;
        query_copy.dstNzC0Stride = HEADS;
        query_copy.dstNzNStride = 1;
        DataCopy(ql, q, query_copy);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
        for (uint32_t slot = 0; slot < 2; ++slot) {
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(slot));
            SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(slot));
            SetFlag<HardEvent::FIX_M>(static_cast<event_t>(slot));
        }
        auto fetch = [&](uint32_t first) __aicore__ {
            const uint32_t slot = (first / BLOCK_N) % 2;
            WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(slot));
            Nd2NzParams key_copy;
            key_copy.ndNum = 1;
            key_copy.nValue = BLOCK_N;
            key_copy.dValue = DIM;
            key_copy.srcDValue = DIM;
            key_copy.dstNzC0Stride = BLOCK_N;
            key_copy.dstNzNStride = 1;
            DataCopy(vl[slot * BLOCK_N * DIM], kv[first * DIM], key_copy);
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(slot));
        };
        fetch(0);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
        for (uint32_t first = 0; first < TOPK; first += BLOCK_N) {
            const uint32_t n_slot = (first / BLOCK_N) % 2;
            if (first + BLOCK_N < TOPK) fetch(first + BLOCK_N);
            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(n_slot));
            WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(n_slot));
            for (uint32_t depth = 0; depth < DIM; depth += BLOCK_K) {
                const uint32_t k_slot = (depth / BLOCK_K) % 2;
                WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(k_slot));
                LoadData2DParams load_a;
                load_a.repeatTimes = BLOCK_K / 16;
                load_a.srcStride = HEADS / 16;
                load_a.ifTranspose = false;
                for (uint32_t row = 0; row < HEADS; row += 16) {
                    LoadData(al[k_slot * L0_AB_SLOT + row * BLOCK_K],
                             ql[depth * HEADS + row * 16], load_a);
                }
                LoadData2DParams load_b;
                load_b.repeatTimes = BLOCK_N / 16;
                load_b.srcStride = 1;
                load_b.ifTranspose = false;
                for (uint32_t offset = 0; offset < BLOCK_K; offset += 16) {
                    LoadData(bl[k_slot * L0_AB_SLOT + offset * BLOCK_N],
                             vl[n_slot * BLOCK_N * DIM + (depth + offset) * BLOCK_N], load_b);
                }
                SetFlag<HardEvent::MTE1_M>(static_cast<event_t>(k_slot));
                if (depth + BLOCK_K == DIM) {
                    SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(n_slot));
                }
                WaitFlag<HardEvent::MTE1_M>(static_cast<event_t>(k_slot));
                MmadParams product;
                product.m = HEADS;
                product.n = BLOCK_N;
                product.k = BLOCK_K;
                product.cmatrixInitVal = depth == 0;
                Mmad(cl[n_slot * L0_C_SLOT], al[k_slot * L0_AB_SLOT],
                     bl[k_slot * L0_AB_SLOT], product);
                SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(k_slot));
            }
            SetFlag<HardEvent::M_FIX>(static_cast<event_t>(n_slot));
            WaitFlag<HardEvent::M_FIX>(static_cast<event_t>(n_slot));
            FixpipeParamsV220 store;
            store.nSize = BLOCK_N;
            store.mSize = HEADS;
            store.srcStride = HEADS;
            store.dstStride = TOPK;
            Fixpipe<float, float, CFG_ROW_MAJOR>(out[first], cl[n_slot * L0_C_SLOT], store);
            SetFlag<HardEvent::FIX_M>(static_cast<event_t>(n_slot));
        }
        for (uint32_t slot = 0; slot < 2; ++slot) {
            WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(slot));
            WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(slot));
            WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(slot));
        }
        PipeBarrier<PIPE_ALL>();
    }
};

}  // namespace flash_mla_2201
