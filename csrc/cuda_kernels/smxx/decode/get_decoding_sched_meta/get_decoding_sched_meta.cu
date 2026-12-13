/*
Sparse Attention Decoding — Tile Scheduler Metadata Generation (GPU Architecture-Independent)

Computes the work partitioning metadata for split-KV decoding. The scheduler
greedily assigns KV blocks from all batch requests to num_sm_parts SM partitions,
producing a DecodingSchedMeta descriptor per partition and a cumulative split
count array (num_splits_ptr). Supports optional per-request topk_length and
extra KV cache (extra_topk or extra_topk_length).

Template parameters:
  HAVE_TOPK_LEN      — Whether per-request topk_length is provided
  HAVE_EXTRA_TOPK    — Whether extra KV cache is enabled
  HAVE_EXTRA_TOPK_LEN — Whether per-request extra_topk_length is provided

Grid: one warp per 32 output rows for fixed lengths, one warp total for dynamic lengths
Block: [32, 1, 1]

I/O: See GetDecodeSchedMetaParams in csrc/params.h
*/
#include "get_decoding_sched_meta.h"

#include <kerutils/kerutils.cuh>
#include <algorithm>
#include <climits>

namespace smxx::decode {

// With uniform block counts, model each request as data followed
// by a gap for its overhead. A partition advances by 'budget' in this padded
// coordinate. Landing in a gap skips to the next request, so the greedy
// schedule repeats from that point. Each warp can find the first such reset
// independently, then write its descriptors and split prefixes in parallel.
__device__ __forceinline__ void write_uniform_schedule(const GetDecodeSchedMetaParams& params, unsigned blocks) {
    const unsigned stride = blocks + params.fixed_overhead_num_blocks;
    const unsigned parts = params.num_sm_parts;
    const unsigned budget = ku::ceil_div(params.b * stride, parts);
    // If no reset occurs before the last partition, this first period
    // already covers the batch.
    unsigned period = parts;
    for (unsigned i = threadIdx.x + 1; i < parts; i += 32) {
        unsigned offset = i * budget % stride;
        if (!offset || offset >= blocks) {
            period = i;
            break;
        }
    }
    period = __reduce_min_sync(0xffffffff, period);
    const unsigned requests_per_period = ku::ceil_div(period * budget, stride);

    for (unsigned i = blockIdx.x * 32 + threadIdx.x; i < parts; i += gridDim.x * 32) {
        const unsigned start = (i / period) * requests_per_period * stride + (i % period) * budget;
        unsigned end = start + budget - 1;
        DecodingSchedMeta meta{};
        if (start >= params.b * stride) {
            meta.begin_req_idx = params.b;
            meta.end_req_idx = params.b - 1;
            meta.end_block_idx = blocks;
        } else {
            end = min(end, params.b * stride - 1);
            meta.begin_req_idx = start / stride;
            meta.begin_block_idx = start % stride;
            meta.end_req_idx = end / stride;
            meta.end_block_idx = min(end % stride + 1, blocks);
            // Within one request all prior cuts are exactly one budget apart.
            meta.begin_split_idx = ku::ceil_div(start % stride, budget);
            meta.is_first_req_splitted = meta.begin_block_idx != 0;
            meta.is_last_req_splitted = unsigned(meta.end_block_idx) != blocks;
            if (meta.begin_req_idx == meta.end_req_idx) {
                meta.is_first_req_splitted = meta.is_last_req_splitted = meta.is_first_req_splitted || meta.is_last_req_splitted;
            }
        }
        params.tile_scheduler_metadata_ptr[i] = meta;
    }
    for (unsigned i = blockIdx.x * 32 + threadIdx.x; i <= params.b; i += gridDim.x * 32) {
        // The last partition of each full period ends on a request boundary.
        // Every earlier cut adds one split. Only count cuts strictly before i.
        unsigned tail = (i % requests_per_period) * stride;
        unsigned cuts = (i / requests_per_period) * (period - 1) + (tail ? (tail - 1) / budget : 0);
        params.num_splits_ptr[i] = i + cuts;
    }
}


__global__ void get_fixed_mla_metadata_kernel(__grid_constant__ const GetDecodeSchedMetaParams params, unsigned blocks) {
    write_uniform_schedule(params, blocks);
}

template<bool HAVE_TOPK_LEN, bool HAVE_EXTRA_TOPK, bool HAVE_EXTRA_TOPK_LEN>
__global__ void __launch_bounds__(32, 1, 1)
get_mla_metadata_kernel(__grid_constant__ const GetDecodeSchedMetaParams params) {
    DecodingSchedMeta *tile_scheduler_metadata_ptr = params.tile_scheduler_metadata_ptr;
    int *num_splits_ptr = params.num_splits_ptr;
    int batch_size = params.b;
    unsigned block_size_topk = params.block_size_topk;
    int fixed_overhead_num_blocks = params.fixed_overhead_num_blocks;
    int num_sm_parts = params.num_sm_parts;

    extern __shared__ int shared_mem[];
    int* __restrict__ num_blocks_shared = shared_mem; // [batch_size]
    int* __restrict__ num_splits_shared = shared_mem + batch_size; // [batch_size+1]

    int total_num_blocks = 0;
    int min_blocks = INT_MAX, max_blocks = 0;
    for (int i = threadIdx.x; i < batch_size; i += 32) {
        unsigned main_len = HAVE_TOPK_LEN ? __ldg(params.topk_length + i) : params.topk;
        // Keep at least one main block, even for graph padding. The extra
        // cache always starts on a new block.
        int num_blocks = ku::ceil_div(max(main_len, 1u), block_size_topk);
        if constexpr (HAVE_EXTRA_TOPK) {
            unsigned extra_len = HAVE_EXTRA_TOPK_LEN ? __ldg(params.extra_topk_length + i) : params.extra_topk;
            num_blocks += ku::ceil_div(extra_len, block_size_topk);
        }
        min_blocks = min(min_blocks, num_blocks);
        max_blocks = max(max_blocks, num_blocks);
        total_num_blocks += num_blocks + fixed_overhead_num_blocks;
        num_blocks_shared[i] = num_blocks;
    }
    min_blocks = __reduce_min_sync(0xffffffff, min_blocks);
    max_blocks = __reduce_max_sync(0xffffffff, max_blocks);
    // Lengths may differ within the last block. Choose on device so a
    // captured graph can switch back to greedy scheduling on every replay.
    if (min_blocks == max_blocks) {
        write_uniform_schedule(params, min_blocks);
        return;
    }
    total_num_blocks = __reduce_add_sync(0xffffffff, total_num_blocks);
    __syncwarp();

    if (cute::elect_one_sync()) {
        int payload = (int)ku::ceil_div((uint32_t)total_num_blocks, (uint32_t)num_sm_parts) + fixed_overhead_num_blocks;

        int now_req_idx = 0;        // The first unfinished (not all blocks are allocated to some SM part) request
        int now_block = 0;          // The first unfinished block index of the current request
        int now_n_split_idx = 0;    // The number of splits of the current request
        int cum_num_splits = 0;     // The summation of splits of all previous requests
        num_splits_shared[0] = 0;
        for (int i = 0; i < num_sm_parts; ++i) {
            DecodingSchedMeta cur_meta;
            cur_meta.begin_req_idx = now_req_idx;
            cur_meta.begin_block_idx = now_block;
            cur_meta.begin_split_idx = now_n_split_idx;
            cur_meta.is_first_req_splitted = now_block != 0;
            int remain_payload = payload;
            while (now_req_idx < batch_size) {
                int num_blocks = num_blocks_shared[now_req_idx];
                int now_remain_blocks = num_blocks - now_block;
                if (remain_payload >= now_remain_blocks + fixed_overhead_num_blocks) {
                    // Consume the entire request
                    // Update `cum_num_splits` and `now_req_idx`, and jump to the next request
                    cum_num_splits += now_n_split_idx + 1;
                    num_splits_shared[now_req_idx + 1] = cum_num_splits;
                    remain_payload -= now_remain_blocks + fixed_overhead_num_blocks;
                    ++now_req_idx;
                    now_block = 0;
                    now_n_split_idx = 0;
                } else {
                    if (remain_payload - fixed_overhead_num_blocks > 0) {
                        // Consume part of the request
                        now_block += remain_payload - fixed_overhead_num_blocks;
                        ++now_n_split_idx;
                        remain_payload = 0;
                    } else {
                        // Skip
                    }
                    break;
                }
            }
            cur_meta.end_req_idx = now_block > 0 ? now_req_idx : now_req_idx - 1;
            cur_meta.end_block_idx = now_block > 0 ? now_block : num_blocks_shared[now_req_idx-1];
            cur_meta.is_last_req_splitted = now_block > 0;
            if (cur_meta.begin_req_idx == cur_meta.end_req_idx) {
                cur_meta.is_first_req_splitted = cur_meta.is_last_req_splitted = cur_meta.is_first_req_splitted || cur_meta.is_last_req_splitted;
            }
            #ifdef KERUTILS_ENABLE_SM100A
                KU_STG_256(tile_scheduler_metadata_ptr+i, &cur_meta, "evict_normal", "evict_normal");
            #else
                tile_scheduler_metadata_ptr[i] = cur_meta;
            #endif
        }
        KU_TRAP_ONLY_DEVICE_ASSERT(now_req_idx == batch_size && now_block == 0 && now_n_split_idx == 0);
    }
    __syncwarp();

    for (int i = threadIdx.x; i <= batch_size; i += 32) {
        num_splits_ptr[i] = num_splits_shared[i];
    }
}


void run_get_decoding_sched_meta_kernel(const GetDecodeSchedMetaParams& params) {
    KU_ASSERT(params.b > 0 && params.num_sm_parts > 0 && params.block_size_topk > 0);
    KU_ASSERT(params.topk >= 0 && params.extra_topk >= 0 && params.fixed_overhead_num_blocks >= 0);
    const uint64_t blocks = ku::ceil_div<uint64_t>(std::max(1, params.topk), params.block_size_topk)
                          + ku::ceil_div<uint64_t>(params.extra_topk, params.block_size_topk);
    // Bound the padded coordinates even for broadcast indices. Each partition
    // can round its budget up by one and skip at most one overhead gap.
    const uint64_t overhead = params.fixed_overhead_num_blocks;
    KU_ASSERT(params.b * (blocks + overhead) + params.num_sm_parts * (overhead + 1) <= INT_MAX,
              "Split-KV schedule exceeds the 32-bit block range");
    if (!params.topk_length && !params.extra_topk_length) {
        int grid = std::max(params.b, params.num_sm_parts - 1) / 32 + 1;
        get_fixed_mla_metadata_kernel<<<grid, 32, 0, params.stream>>>(params, static_cast<unsigned>(blocks));
        KU_CHECK_KERNEL_LAUNCH();
        return;
    }
    const size_t smem_size = (size_t(params.b) * 2 + 1) * sizeof(int);
    KU_ASSERT(smem_size <= INT_MAX);
    auto kernel = 
        params.topk_length != nullptr ?
            (params.extra_topk != 0 ?
                (params.extra_topk_length != nullptr ?
                    get_mla_metadata_kernel<true, true, true> :
                    get_mla_metadata_kernel<true, true, false>
                ) :
                get_mla_metadata_kernel<true, false, false>
            ) :
            (params.extra_topk != 0 ?
                (params.extra_topk_length != nullptr ?
                    get_mla_metadata_kernel<false, true, true> :
                    get_mla_metadata_kernel<false, true, false>
                ) :
                get_mla_metadata_kernel<false, false, false>
            );
    KU_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
    kernel<<<1, 32, smem_size, params.stream>>>(params);
    KU_CHECK_KERNEL_LAUNCH();
}

}
