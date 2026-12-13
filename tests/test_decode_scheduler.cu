// Standalone regression for the split-KV scheduler, without attention weights.
// From the project root (substitute the target GPU architecture as needed):
// nvcc -std=c++20 -arch=sm_100a --expt-relaxed-constexpr --expt-extended-lambda
//   -DFLASH_MLA_IS_BUILD_ON_CUDA -Icsrc -Icsrc/3rdparty/cutlass/include
//   -Icsrc/3rdparty/kerutils/include tests/test_decode_scheduler.cu
//   csrc/cuda_kernels/smxx/decode/get_decoding_sched_meta/get_decoding_sched_meta.cu
//   -o test_decode_scheduler && ./test_decode_scheduler

#include "cuda_kernels/smxx/decode/get_decoding_sched_meta/get_decoding_sched_meta.h"
#include <kerutils/kerutils.cuh>
#include <algorithm>
#include <cassert>
#include <vector>

// Build the greedy schedule one request at a time, independent of the GPU's
// period calculation. Compare all seven fields (the eighth is padding).
static void check(const GetDecodeSchedMetaParams& p) {
    const int overhead = p.fixed_overhead_num_blocks;
    int cost = 0;
    std::vector<int> blocks(p.b);
    for (int i = 0; i < p.b; ++i) {
        int main = p.topk_length ? p.topk_length[i] : p.topk;
        int extra = p.extra_topk_length ? p.extra_topk_length[i] : p.extra_topk;
        blocks[i] = ku::ceil_div(std::max(1, main), 64) + ku::ceil_div(extra, 64);
        cost += blocks[i] + overhead;
    }
    int req = 0, offset = 0, split = 0, total = 0;
    assert(p.num_splits_ptr[0] == 0);
    for (int i = 0; i < p.num_sm_parts; ++i) {
        const auto& m = p.tile_scheduler_metadata_ptr[i];
        assert(m.begin_req_idx == req && m.begin_block_idx == offset && m.begin_split_idx == split);
        const bool continued = offset != 0;
        int left = ku::ceil_div(cost, p.num_sm_parts);
        while (req < p.b && left > 0) {
            int take = std::min(left, blocks[req] - offset);
            ++total;
            offset += take;
            left -= take + overhead;
            if (offset == blocks[req]) {
                ++req;
                assert(p.num_splits_ptr[req] == total);
                offset = split = 0;
            } else {
                ++split;
            }
        }
        assert(m.end_req_idx == (offset ? req : req - 1));
        assert(m.end_block_idx == (offset ? offset : blocks[req - 1]));
        bool same = m.begin_req_idx == m.end_req_idx;
        assert(m.is_first_req_splitted == (continued || (same && offset)));
        assert(m.is_last_req_splitted == (offset || (same && continued)));
    }
    assert(req == p.b && offset == 0);
}

int main() {
    constexpr int max_batch = 1024, max_parts = 148;
    int *lens, *extra, *splits;
    DecodingSchedMeta* meta;
    KU_CUDA_CHECK(cudaMallocManaged(&lens, max_batch * sizeof(int)));
    KU_CUDA_CHECK(cudaMallocManaged(&extra, max_batch * sizeof(int)));
    KU_CUDA_CHECK(cudaMallocManaged(&splits, (max_batch + 1) * sizeof(int)));
    KU_CUDA_CHECK(cudaMallocManaged(&meta, max_parts * sizeof(DecodingSchedMeta)));

    for (int b : {1, 7, 32, 63, 74, 128, 149, 321, max_batch})
    for (int parts : {1, 19, 37, 74, max_parts})
    for (int overhead : {3, 5})
    for (int extra_topk : {0, 100, 512})
    for (int topk : {0, 2048})
    for (int mode = 0; mode < 4; ++mode) {
        if (!extra_topk && (mode & 2)) continue;
        if (!topk && mode) continue;  // Direct launcher with a padding-only main cache
        GetDecodeSchedMetaParams p{b, 1, 64, overhead, parts, topk, extra_topk,
                                    mode & 1 ? lens : nullptr, mode & 2 ? extra : nullptr,
                                    meta, splits, nullptr};
        for (int variant = 0; variant < 3; ++variant) {
            for (int i = 0; i < b; ++i) {
                // Fixed block counts with different tails, ragged, and graph padding.
                lens[i] = variant == 0 ? 2048 - i % 64 : variant == 1 ? i * 137 % 2049 : 0;
                extra[i] = variant == 0 ? extra_topk : variant == 1 ? i * 29 % (extra_topk + 1) : 0;
            }
            smxx::decode::run_get_decoding_sched_meta_kernel(p);
            KU_CUDA_CHECK(cudaDeviceSynchronize());
            check(p);
            if (!mode) break;
        }
    }
    KU_CUDA_CHECK(cudaFree(lens));
    KU_CUDA_CHECK(cudaFree(extra));
    KU_CUDA_CHECK(cudaFree(splits));
    KU_CUDA_CHECK(cudaFree(meta));
}
