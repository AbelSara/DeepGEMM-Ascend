#pragma once

#include <torch/types.h>

#include <deep_gemm/layout/mega_moe.hpp>

#include "../jit/jit.hpp"

namespace deep_gemm {

struct MegaMoEArgs {
    const mega_moe::layout::Workspace& workspace;

    mega_moe::layout::SymBuffer sym_buffer;
    const torch::Tensor& y;
    int32_t* cumulative_local_expert_recv_stats;
    mega_moe::layout::Weights weights;
    uint32_t num_tokens;
    float activation_clamp;
    bool situglu;
    float gate_beta, up_beta;
    void* rms_weight;
    float rms_eps;
    std::optional<bool> low_latency;
};

static void launch_mega_moe(const MegaMoEArgs& args) {
    const auto& workspace = args.workspace;
    const auto& config = workspace.config;
    const auto num_local_experts = config.num_experts / config.num_ranks;
    bool is_low_latency = false;
    if (args.low_latency.has_value()) {
        is_low_latency = args.low_latency.value();
        if (is_low_latency)
            DJ_HOST_ASSERT(args.num_tokens <= mega_moe::layout::kNumFastSrcSlotsPerExpert);
    } else {
        // Derive a cross-rank-consistent default from registered capacity.
        const auto num_expected_m_blocks = num_local_experts *
            ceil_div(uint64_t{config.num_max_tokens_per_rank} * config.num_topk,
                     uint64_t{num_local_experts} * mega_moe::layout::BLOCK_M);
        is_low_latency = num_local_experts <= mega_moe::layout::kNumCompletionMBlocks and
                         num_expected_m_blocks <= mega_moe::layout::kNumCompletionMBlocks;
    }
    const bool fp4_routed_fp8_shared = config.shared_w8a8 and config.linear2_fp4;
    const uint64_t routed_assignments = uint64_t{args.num_tokens} * config.num_topk;
    const uint64_t rows_per_local_expert_wave = uint64_t{num_local_experts} * mega_moe::layout::BLOCK_M;
    // Direct loads leave AIV0 available for the regular EP8 native FP4 epilogue.
    // Keep the original half-tile threshold for other geometries.
    const bool regular_w4 = config.regular_w4_ep8();
    const bool direct_routed_fp4 = config.linear2_fp4 and config.num_shared_experts > 0 and
        (regular_w4 or routed_assignments <= rows_per_local_expert_wave / 2);
    // Four 32 KiB source stages improve routed-only FP4 latency for light expert loads.
    const uint64_t max_rows_for_short_k = config.linear2_fp4 ? 96 : 80;
    const bool short_routed_k = is_low_latency and config.num_shared_experts == 0 and
        config.linear1_fp4 and routed_assignments <= num_local_experts * max_rows_for_short_k;
    // With up to two routed M tiles per expert, dispatch inputs during shared Linear1.
    const bool overlap_shared_dispatch = not is_low_latency and fp4_routed_fp8_shared and config.num_shared_experts == 1 and
        not direct_routed_fp4 and routed_assignments <= 2 * rows_per_local_expert_wave;
    // Row ownership and the dispatch-ready count are local to each rank.
    // Packed W4A8 keeps AIV0 busy expanding weights. It benefits from peer
    // returns earlier than native W4A4, which also repartitions Linear1.
    const uint32_t small_m_limit = regular_w4 ? (config.linear2_fp4 ? 16u : 3u) : 64u;
    const bool balance_decode_rows = (config.m2_projected or regular_w4) and is_low_latency and
        args.num_tokens <= small_m_limit;
    // Keep rows for a destination contiguous on the rank that computes the expert.
    const bool projected_ep8 = config.m2_projected and config.num_ranks == 8 and
        config.num_experts == 512 and config.num_topk == 12 and config.num_shared_experts == 1;
    // Group DeepSeek returns by destination for small batches. Under uniform
    // EP8 traffic this is at most eight rows per expert on average.
    const bool sparse_deepseek = config.deepseek_w4a4_ep8() and args.num_tokens <= 64 and
        not args.situglu and args.rms_weight == nullptr and args.y.scalar_type() == torch::kBFloat16;
    const bool peer_return = is_low_latency and (sparse_deepseek or
        (args.num_tokens > small_m_limit and
         ((projected_ep8 and args.num_tokens <= 128) or (regular_w4 and args.num_tokens <= 1024))));
    // Hand dispatch to the weight pipeline only once there are enough
    // local tiles to hide a pull behind the routed weight transfers.
    const bool native_pull = not is_low_latency and config.deepseek_w4a4_ep8() and
        args.num_tokens >= 6144 and not args.situglu and args.rms_weight == nullptr and
        args.y.scalar_type() == torch::kBFloat16;
    const auto code = std::format(R"(
#include <deep_gemm/mega_moe.hpp>

static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::mega_moe::mega_moe_impl<{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}>);
}}

)",
        config.num_ranks, config.num_experts, config.num_shared_experts, config.num_max_tokens_per_rank,
        config.num_topk, config.hidden, config.intermediate_hidden,
        is_low_latency, workspace.num_max_progress_blocks,
        args.y.scalar_type() == torch::kFloat32 ? "float" : "bfloat16_t",
        args.rms_weight != nullptr, config.linear1_fp4, config.linear2_fp4, config.shared_w8a8, direct_routed_fp4, overlap_shared_dispatch, short_routed_k, config.routed_w8a8, args.situglu, config.m2_projected, balance_decode_rows, peer_return, native_pull);
    if (runtime->get_dry_run()) {
        jit->compile_without_load("mega_moe", code);
        return;
    }
    const auto kernel = jit->compile("mega_moe", code);

    const auto stream = get_current_npu_stream();
    jit->launch(kernel, {.stream = stream, .num_blocks = kNumAICores},
                args.y.data_ptr(), args.cumulative_local_expert_recv_stats, args.weights, args.num_tokens, args.activation_clamp, args.gate_beta, args.up_beta,
                args.sym_buffer, args.rms_weight, args.rms_eps);
}

} // namespace deep_gemm
