#pragma once

#include "kernel_operator.h"

using namespace AscendC;

namespace flash_mla_2201 {
// H64 cross-query QK(q)+PV(q-1) pipeline with QK C double buffering,
// PV outer C2, double-buffered QK KV, two 32 KiB PV V slice slots, and the
// full 64x640 P resident in L1.  KV is supplied in 128-token block-major NZ
// so QK reads one contiguous 128 KiB block and each PV V slice reads one
// contiguous 32 KiB block.  The V slice slots let the next block's V
// load overlap the current block's second MMAD instead of waiting for both
// slices of the current block to retire.
// Event ID0 is borrowed for KV slot 1 after Q reaches L1 and is returned to
// the Q buffer at the end of the query.
class QkPvPipeKv2V2_64 {
    static constexpr uint32_t H = 64;
    static constexpr uint32_t DIM = 512;
    static constexpr uint32_t TOPK = 640;
    static constexpr uint32_t QK_BN = 128;
    static constexpr uint32_t QK_BK = 128;
    static constexpr uint32_t QK_N_BLOCKS = TOPK / QK_BN;
    static constexpr uint32_t QK_K_BLOCKS = DIM / QK_BK;
    static constexpr uint32_t PV_BN = 128;
    static constexpr uint32_t PV_BK = 128;
    static constexpr uint32_t PV_C_BUFFERS = 2;
    static constexpr uint32_t QK_KV_BUFFERS = 2;
    static constexpr uint32_t PV_V_BUFFERS = 2;
    static constexpr uint32_t PV_N_BLOCKS = DIM / PV_BN;
    static constexpr uint32_t PV_N_CHUNKS = PV_N_BLOCKS / PV_C_BUFFERS;
    static constexpr uint32_t PV_K_BLOCKS = TOPK / PV_BK;
    static constexpr uint32_t STEPS = QK_N_BLOCKS * QK_K_BLOCKS;

    TBuf<TPosition::A1> q_buffer;
    TBuf<TPosition::B1> kv_buffer;
    TBuf<TPosition::A1> p_buffer;
    TBuf<TPosition::B1> v_buffer;
    TBuf<TPosition::A2> qk_a_buffer;
    TBuf<TPosition::B2> qk_b_buffer;
    TBuf<TPosition::CO1> qk_c_buffer;
    TBuf<TPosition::A2> pv_a_buffer;
    TBuf<TPosition::B2> pv_b_buffer;
    TBuf<TPosition::CO1> pv_c_buffer;

    __aicore__ inline void InitFlags(uint32_t mode) {
        if (mode != 2) {
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
            SetFlag<HardEvent::FIX_M>(EVENT_ID2);
            SetFlag<HardEvent::FIX_M>(EVENT_ID3);
        }
        if (mode != 0) {
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID6);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID7);
            SetFlag<HardEvent::FIX_M>(EVENT_ID4);
        }
    }

    __aicore__ inline void DrainFlags(uint32_t mode) {
        if (mode != 2) {
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
            WaitFlag<HardEvent::FIX_M>(EVENT_ID2);
            WaitFlag<HardEvent::FIX_M>(EVENT_ID3);
        }
        if (mode != 0) {
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID7);
            WaitFlag<HardEvent::FIX_M>(EVENT_ID4);
        }
    }

    __aicore__ inline void CopyQ(GlobalTensor<float16_t> qg) {
        auto ql = q_buffer.Get<float16_t>();
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        DataCopy(ql, qg, H * DIM);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    }

    __aicore__ inline void CopyP(GlobalTensor<float16_t> pg) {
        auto pl = p_buffer.Get<float16_t>();
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        Nd2NzParams p;
        p.ndNum = 1;
        p.nValue = H;
        p.dValue = TOPK;
        p.srcDValue = TOPK;
        p.dstNzC0Stride = H;
        p.dstNzNStride = 1;
        p.srcNdMatrixStride = 0;
        p.dstNzMatrixStride = 0;
        DataCopy(pl, pg, p);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
    }

    __aicore__ inline void FetchKv(GlobalTensor<float16_t> kg, uint32_t block,
                                   uint32_t slot) {
        auto kv = kv_buffer.Get<float16_t>();
        const event_t event = slot == 0 ? EVENT_ID1 : EVENT_ID0;
        WaitFlag<HardEvent::MTE1_MTE2>(event);
        DataCopy(kv[slot * QK_BN * DIM],
                 kg[static_cast<uint64_t>(block) * QK_BN * DIM],
                 DataCopyParams{32, static_cast<uint16_t>(QK_BN), 0, 0});
        SetFlag<HardEvent::MTE2_MTE1>(event);
    }

    __aicore__ inline void FetchVSlice(GlobalTensor<float16_t> vg,
                                       uint32_t chunk, uint32_t k, uint32_t n,
                                       uint32_t slot) {
        auto v = v_buffer.Get<float16_t>();
        const event_t event = static_cast<event_t>(EVENT_ID3 + slot);
        WaitFlag<HardEvent::MTE1_MTE2>(event);
        const uint32_t n_global = chunk * PV_C_BUFFERS + n;
        const uint64_t source =
            static_cast<uint64_t>(k) * QK_BN * DIM +
            static_cast<uint64_t>(n_global * (PV_BN / 16)) * PV_BK * 16;
        DataCopy(v[slot * PV_BN * PV_BK], vg[source],
                 DataCopyParams{static_cast<uint16_t>(PV_BN / 16),
                                static_cast<uint16_t>(PV_BK), 0, 0});
        SetFlag<HardEvent::MTE2_MTE1>(event);
    }

    __aicore__ inline void LoadQkA(uint32_t k) {
        auto q = q_buffer.Get<float16_t>();
        auto a = qk_a_buffer.Get<float16_t>();
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
        LoadData2DParams p;
        p.repeatTimes = QK_BK / 16;
        p.srcStride = H / 16;
        p.ifTranspose = false;
        for (uint32_t row = 0; row < H; row += 16) {
            LoadData(a[row * QK_BK], q[k * QK_BK * H + row * 16], p);
        }
        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
    }

    __aicore__ inline void LoadQkB(uint32_t block, uint32_t k,
                                   uint32_t block_slot) {
        auto kv = kv_buffer.Get<float16_t>();
        auto b = qk_b_buffer.Get<float16_t>();
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
        LoadData2DParams p;
        p.repeatTimes = QK_BN / 16;
        p.srcStride = 1;
        p.ifTranspose = false;
        for (uint32_t kk = 0; kk < QK_BK; kk += 16) {
            LoadData(b[kk * QK_BN],
                     kv[block_slot * QK_BN * DIM + k * QK_BK * QK_BN +
                        kk * QK_BN], p);
        }
        SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
    }

    __aicore__ inline void MmadQk(uint32_t n, uint32_t k) {
        auto a = qk_a_buffer.Get<float16_t>();
        auto b = qk_b_buffer.Get<float16_t>();
        auto c = qk_c_buffer.Get<float>();
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
        MmadParams p;
        p.m = H;
        p.n = QK_BN;
        p.k = QK_BK;
        p.cmatrixSource = false;
        p.cmatrixInitVal = k == 0;
        p.unitFlag = 0;
        Mmad(c[(n % 2) * H * QK_BN], a, b, p);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
    }

    __aicore__ inline void LoadPvA(uint32_t k) {
        auto p = p_buffer.Get<float16_t>();
        auto a = pv_a_buffer.Get<float16_t>();
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
        LoadData2DParams params;
        params.repeatTimes = PV_BK / 16;
        params.srcStride = H / 16;
        params.ifTranspose = false;
        for (uint32_t row = 0; row < H; row += 16) {
            LoadData(a[row * PV_BK], p[k * PV_BK * H + row * 16], params);
        }
        SetFlag<HardEvent::MTE1_M>(EVENT_ID2);
    }

    __aicore__ inline void LoadPvB(uint32_t n, uint32_t k, uint32_t v_slot) {
        auto v = v_buffer.Get<float16_t>();
        auto b = pv_b_buffer.Get<float16_t>();
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID7);
        LoadData2DParams params;
        params.repeatTimes = PV_BN / 16;
        params.srcStride = PV_BK / 16;
        params.ifTranspose = true;
        for (uint32_t kk = 0; kk < PV_BK; kk += 16) {
            LoadData(b[kk * PV_BN],
                     v[v_slot * PV_BN * PV_BK + kk * 16], params);
        }
        SetFlag<HardEvent::MTE1_M>(EVENT_ID3);
    }

    __aicore__ inline void MmadPv(uint32_t n, uint32_t k) {
        auto a = pv_a_buffer.Get<float16_t>();
        auto b = pv_b_buffer.Get<float16_t>();
        auto c = pv_c_buffer.Get<float>();
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID3);
        if (n == 0) {
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID2);
        }
        MmadParams p;
        p.m = H;
        p.n = PV_BN;
        p.k = PV_BK;
        p.cmatrixSource = false;
        p.cmatrixInitVal = k == 0;
        p.unitFlag = 0;
        Mmad(c[n * H * PV_BN], a, b, p);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID7);
        if (n + 1 == PV_C_BUFFERS) {
            SetFlag<HardEvent::M_MTE1>(EVENT_ID6);
        }
    }

public:
    __aicore__ inline void Init(TPipe& pipe) {
        static_assert(QK_N_BLOCKS * QK_K_BLOCKS ==
                      PV_N_CHUNKS * PV_K_BLOCKS * PV_C_BUFFERS);
        static_assert(H * DIM * 2 + QK_KV_BUFFERS * QK_BN * DIM * 2 +
                      H * TOPK * 2 +
                      PV_V_BUFFERS * PV_BN * PV_BK * 2 <= 512 * 1024);
        static_assert(H * QK_BK * 2 + H * PV_BK * 2 <= 64 * 1024);
        static_assert(QK_BN * QK_BK * 2 + PV_BN * PV_BK * 2 <= 64 * 1024);
        static_assert(2 * H * QK_BN * 4 +
                      PV_C_BUFFERS * H * PV_BN * 4 <= 128 * 1024);
        pipe.InitBuffer(q_buffer, H * DIM * sizeof(float16_t));
        pipe.InitBuffer(kv_buffer, QK_KV_BUFFERS * QK_BN * DIM * sizeof(float16_t));
        pipe.InitBuffer(p_buffer, H * TOPK * sizeof(float16_t));
        pipe.InitBuffer(v_buffer, PV_V_BUFFERS * PV_BN * PV_BK *
                                  sizeof(float16_t));
        pipe.InitBuffer(qk_a_buffer, H * QK_BK * sizeof(float16_t));
        pipe.InitBuffer(qk_b_buffer, QK_BN * QK_BK * sizeof(float16_t));
        pipe.InitBuffer(qk_c_buffer, 2 * H * QK_BN * sizeof(float));
        pipe.InitBuffer(pv_a_buffer, H * PV_BK * sizeof(float16_t));
        pipe.InitBuffer(pv_b_buffer, PV_BN * PV_BK * sizeof(float16_t));
        pipe.InitBuffer(pv_c_buffer, PV_C_BUFFERS * H * PV_BN * sizeof(float));
    }

    // mode: 0 = QK only, 1 = QK and PV, 2 = PV only.
    __aicore__ inline void RunStep(uint32_t mode, __gm__ float16_t* q,
                                   __gm__ float16_t* kv,
                                   __gm__ float16_t* p, __gm__ float16_t* v,
                                   __gm__ float* logits, __gm__ bfloat16_t* out) {
        GlobalTensor<float16_t> qg, kg, pg, vg;
        GlobalTensor<float> lg;
        GlobalTensor<bfloat16_t> og;
        if (q) qg.SetGlobalBuffer(q);
        if (kv) kg.SetGlobalBuffer(kv);
        if (p) pg.SetGlobalBuffer(p);
        if (v) vg.SetGlobalBuffer(v);
        if (logits) lg.SetGlobalBuffer(logits);
        if (out) og.SetGlobalBuffer(out);
        auto qk_c = qk_c_buffer.Get<float>();
        auto pv_c = pv_c_buffer.Get<float>();

        InitFlags(mode);
        if (mode != 2) {
            CopyQ(qg);
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            FetchKv(kg, 0, 0);
            FetchKv(kg, 1, 1);
        }
        if (mode != 0) {
            CopyP(pg);
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            FetchVSlice(vg, 0, 0, 0, 0);
            FetchVSlice(vg, 0, 0, 1, 1);
        }

        for (uint32_t t = 0; t < STEPS; ++t) {
            const uint32_t qk_n = t / QK_K_BLOCKS;
            const uint32_t qk_k = t % QK_K_BLOCKS;
            const uint32_t pv_chunk = t / (PV_K_BLOCKS * PV_C_BUFFERS);
            const uint32_t pv_within = t % (PV_K_BLOCKS * PV_C_BUFFERS);
            const uint32_t pv_k = pv_within / PV_C_BUFFERS;
            const uint32_t pv_n = pv_within % PV_C_BUFFERS;

            if (mode != 2) {
                if (qk_k == 0) {
                    WaitFlag<HardEvent::MTE2_MTE1>(
                        qk_n % 2 == 0 ? EVENT_ID1 : EVENT_ID0);
                    WaitFlag<HardEvent::FIX_M>(
                        static_cast<event_t>(EVENT_ID2 + qk_n % 2));
                }
                LoadQkA(qk_k);
                LoadQkB(qk_n, qk_k, qk_n % 2);
                MmadQk(qk_n, qk_k);
                if (qk_k + 1 == QK_K_BLOCKS) {
                    const event_t kv_event = qk_n % 2 == 0 ? EVENT_ID1 : EVENT_ID0;
                    if (qk_n + QK_KV_BUFFERS < QK_N_BLOCKS) {
                        SetFlag<HardEvent::MTE1_MTE2>(kv_event);
                        FetchKv(kg, qk_n + QK_KV_BUFFERS, qk_n % 2);
                    } else if (qk_n % 2 == 0) {
                        SetFlag<HardEvent::MTE1_MTE2>(kv_event);
                    }
                    SetFlag<HardEvent::M_FIX>(
                        static_cast<event_t>(EVENT_ID0 + qk_n % 2));
                    WaitFlag<HardEvent::M_FIX>(
                        static_cast<event_t>(EVENT_ID0 + qk_n % 2));
                    FixpipeParamsV220 fq;
                    fq.nSize = QK_BN;
                    fq.mSize = H;
                    fq.srcStride = H;
                    fq.dstStride = TOPK;
                    fq.unitFlag = 0;
                    Fixpipe<float, float, CFG_ROW_MAJOR>(
                        lg[qk_n * QK_BN], qk_c[(qk_n % 2) * H * QK_BN], fq);
                    SetFlag<HardEvent::FIX_M>(
                        static_cast<event_t>(EVENT_ID2 + qk_n % 2));
                    if (qk_n + 1 == QK_N_BLOCKS) {
                        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                    }
                }
            }

            if (mode != 0) {
                if (pv_within == 0) {
                    WaitFlag<HardEvent::FIX_M>(EVENT_ID4);
                }
                if (pv_n == 0) {
                    LoadPvA(pv_k);
                    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                }
                if (pv_n == 1) {
                    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
                }
                LoadPvB(pv_n, pv_k, pv_n);
                SetFlag<HardEvent::MTE1_MTE2>(
                    static_cast<event_t>(EVENT_ID3 + pv_n));
                if (pv_k + 1 < PV_K_BLOCKS) {
                    FetchVSlice(vg, pv_chunk, pv_k + 1, pv_n, pv_n);
                } else if (pv_chunk + 1 < PV_N_CHUNKS) {
                    FetchVSlice(vg, pv_chunk + 1, 0, pv_n, pv_n);
                }
                MmadPv(pv_n, pv_k);
                if (pv_within + 1 == PV_K_BLOCKS * PV_C_BUFFERS) {
                    SetFlag<HardEvent::M_FIX>(EVENT_ID2);
                    WaitFlag<HardEvent::M_FIX>(EVENT_ID2);
                    for (uint32_t n = 0; n < PV_C_BUFFERS; ++n) {
                        FixpipeParamsV220 fp;
                        fp.nSize = PV_BN;
                        fp.mSize = H;
                        fp.srcStride = H;
                        fp.dstStride = DIM;
                        fp.unitFlag = 0;
                        fp.quantPre = QuantMode_t::F322BF16;
                        Fixpipe<bfloat16_t, float, CFG_ROW_MAJOR>(
                            og[(pv_chunk * PV_C_BUFFERS + n) * PV_BN],
                            pv_c[n * H * PV_BN], fp);
                    }
                    SetFlag<HardEvent::FIX_M>(EVENT_ID4);
                }
            }
        }
        if (mode != 0) SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        DrainFlags(mode);
    }
};

}  // namespace flash_mla_2201
