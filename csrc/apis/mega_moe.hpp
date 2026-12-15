#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include <c10/core/DeviceGuard.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <pybind11/functional.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/torch.h>

#include <deep_gemm/layout/mega_moe.hpp>

#include "../backends/hccl.hpp"
#include "../jit/jit.hpp"
#include "../jit_kernels/mega_moe.hpp"

namespace deep_gemm::mega_moe {

namespace py = pybind11;

static layout::Workspace get_workspace(uint32_t num_ranks, uint32_t num_experts,
                                       uint32_t num_max_tokens_per_rank, uint32_t num_topk,
                                       uint32_t hidden, uint32_t intermediate_hidden, uint32_t num_shared_experts,
                                       const std::string& mma_type, bool shared_w8a8, bool m2_projected = false) {
    DJ_HOST_ASSERT(num_ranks > 0 and num_ranks < 256);
    DJ_HOST_ASSERT(num_experts > 0 and num_experts % num_ranks == 0);
    DJ_HOST_ASSERT(num_experts <= layout::kNumMaxExperts and num_experts / num_ranks <= layout::kNumMaxLocalExperts);
    DJ_HOST_ASSERT(num_max_tokens_per_rank > 0);
    DJ_HOST_ASSERT(num_topk > 0 and num_topk <= 32);
    DJ_HOST_ASSERT(num_shared_experts <= 2);
    DJ_HOST_ASSERT(hidden > 0 and hidden % (layout::BLOCK_N * kNumLocalityDomains) == 0);
    DJ_HOST_ASSERT(intermediate_hidden >= 512 and
                   intermediate_hidden % layout::BLOCK_N == 0);
    DJ_HOST_ASSERT(static_cast<uint64_t>(num_ranks) * num_max_tokens_per_rank * num_topk <
                   layout::kCountArrivalBit);
    const bool linear2_fp4 = mma_type == "fp4xfp4+fp4xfp4";
    const bool linear1_fp4 = linear2_fp4 or mma_type == "fp4xfp4+fp8xfp4";
    const bool routed_w8a8 = mma_type == "fp8xfp8+fp8xfp8";
    DJ_HOST_ASSERT(linear1_fp4 or routed_w8a8 or mma_type == "fp8xfp4" or mma_type == "fp8xfp4+fp8xfp4",
                   "Unsupported MegaMoE mma_type: {}", mma_type);
    if (m2_projected)
        DJ_HOST_ASSERT(routed_w8a8 and not shared_w8a8 and num_shared_experts == 1 and hidden == 1536 and
                       intermediate_hidden == 1536 and num_topk == 12 and num_experts == 512);
    return layout::Workspace{{num_ranks, num_experts, num_shared_experts, num_max_tokens_per_rank,
                              num_topk, hidden, intermediate_hidden, linear1_fp4, linear2_fp4, shared_w8a8 and linear1_fp4 and num_shared_experts > 0, routed_w8a8, m2_projected}};
}

// The root Tensor owns the HCCL lease and peer offsets; data views borrow its memory
struct SymmBuffer {
    torch::Tensor buffer;
    torch::Tensor buffer_offsets;
    std::vector<int64_t> buffer_ptrs;

    SymmBuffer(uint32_t rank_idx, uint32_t num_ranks, const std::string& hccl_group_name, int64_t num_bytes) {
        DJ_HOST_ASSERT(num_bytes > 0 and num_ranks > 0 and rank_idx < num_ranks);
        auto allocation = HCCLSymmetricBuffer::acquire(hccl_group_name, rank_idx, num_ranks, num_bytes);
        int32_t device_idx;
        DJ_ACL_CHECK(aclrtGetDevice(&device_idx));
        const c10::Device device(c10::DeviceType::PrivateUse1, device_idx);
        buffer_ptrs.assign(allocation->peer_ptrs.begin(), allocation->peer_ptrs.end());
        buffer_offsets = torch::tensor(buffer_ptrs, torch::TensorOptions().dtype(torch::kInt64)).sub_(buffer_ptrs[rank_idx]).to(device);
        buffer = torch::from_blob(allocation->buffer, {num_bytes}, [allocation, device, offsets = buffer_offsets](void*) {
            // Wait for device work before the last owner returns the lease to the pool
            const c10::DeviceGuard guard(device);
            DJ_ACL_CHECK(aclrtSynchronizeDevice());
        }, torch::TensorOptions().dtype(torch::kInt8).device(device));
    }

    layout::Workspace get_workspace(layout::Config config) {
        const layout::Workspace workspace{config, num_max_progress_blocks};
        DJ_HOST_ASSERT(workspace.num_max_progress_blocks >= config.get_num_max_progress_blocks(),
                       "The view requires more progress blocks than its base reserves");
        DJ_HOST_ASSERT(buffer.nbytes() >= workspace.num_aligned_bytes);
        num_max_progress_blocks = workspace.num_max_progress_blocks;
        return workspace;
    }

private:
    uint32_t num_max_progress_blocks = 0;
};

static torch::Tensor slice_buffer(const torch::Tensor& buffer, uint64_t offset,
                                  torch::IntArrayRef shape, torch::ScalarType dtype) {
    const auto num_bytes = c10::multiply_integers(shape) * c10::elementSize(dtype);
    DJ_HOST_ASSERT(offset <= buffer.nbytes() and num_bytes <= buffer.nbytes() - offset);
    return torch::from_blob(static_cast<uint8_t*>(buffer.data_ptr()) + offset, shape, buffer.options().dtype(dtype));
}

static auto get_symm_buffer_size_for_mega_moe(
    uint32_t num_ranks, uint32_t num_experts, uint32_t num_max_tokens_per_rank, uint32_t num_topk,
    uint32_t hidden, uint32_t intermediate_hidden, const std::string& mma_type,
    const std::string& activation, uint32_t num_shared_experts = 0, bool shared_w8a8 = false, bool m2_projected = false) {
    DJ_HOST_ASSERT(activation == "swiglu" or activation == "situglu");
    const auto workspace = get_workspace(num_ranks, num_experts, num_max_tokens_per_rank, num_topk,
                                         hidden, intermediate_hidden, num_shared_experts, mma_type, shared_w8a8, m2_projected);
    auto slice_input_buffers = [config = workspace.config](SymmBuffer& handle) {
        const auto workspace = handle.get_workspace(config);
        const auto& buffer = handle.buffer;
        DJ_HOST_ASSERT(buffer.dim() == 1 and buffer.scalar_type() == torch::kInt8 and buffer.is_contiguous());
        const int64_t num_tokens = config.num_max_tokens_per_rank;
        const int64_t hidden = config.hidden, intermediate_hidden = config.intermediate_hidden;
        const int64_t num_ring_tokens = config.num_ring_rows;
        const int64_t shared_intermediate_hidden = config.shared_intermediate_hidden;
        auto slice_acts = [&](uint64_t offset, int64_t rows, int64_t cols, bool packed) {
            return slice_buffer(buffer, offset, {rows, cols / (packed ? 2 : 1)},
                                packed ? torch::kInt8 : torch::kFloat8_e4m3fn);
        };
        auto x = slice_acts(workspace.input.acts.data.offset, num_tokens, hidden, config.linear1_fp4);
        auto x_sf = slice_buffer(buffer, workspace.input.acts.sf.offset, {num_tokens, config.num_input_sf_pairs}, torch::kInt16);
        auto topk_idx = slice_buffer(buffer, workspace.input.topk_idx.offset, {num_tokens, config.num_topk}, torch::kInt64);
        auto topk_weights = slice_buffer(buffer, workspace.input.topk_weights.offset, {num_tokens, config.num_topk}, torch::kFloat32);

        const bool separate_input = config.shared_w8a8 or config.m2_projected;
        auto shared_x = separate_input ? slice_acts(workspace.shared_l1_acts.data.offset, num_tokens, config.shared_hidden, false) : x;
        auto shared_l1_acts_sf = separate_input ?
            slice_buffer(buffer, workspace.shared_l1_acts.sf.offset, {num_tokens, config.shared_hidden / MX_SF_DIVISOR}, torch::kInt16) :
            (config.num_shared_experts > 0 ? x_sf : torch::Tensor());
        auto shared_l2_acts = config.num_shared_experts > 0 ? slice_acts(
            workspace.shared_l2_acts.data.offset, num_tokens, shared_intermediate_hidden, config.shared_l2_fp4()) : torch::Tensor();
        // Linear2 SFs are physical storage: [M-block, K-pair, M] with fixed BLOCK_M
        auto shared_l2_acts_sf = config.num_shared_experts > 0 ? slice_buffer(buffer, workspace.shared_l2_acts.sf.offset,
            {config.num_padded_shared_rows * (shared_intermediate_hidden / MX_SF_DIVISOR)}, torch::kInt16) : torch::Tensor();
        auto l1_acts = slice_acts(workspace.routed.l1_acts.data.offset, num_ring_tokens, hidden, config.linear1_fp4);
        auto l1_acts_sf = slice_buffer(buffer, workspace.routed.l1_acts.sf.offset, {num_ring_tokens, config.num_input_sf_pairs}, torch::kInt16);
        auto l2_acts = slice_acts(workspace.routed.l2_acts.data.offset, num_ring_tokens, intermediate_hidden, config.linear2_fp4);
        auto l2_acts_sf = slice_buffer(buffer, workspace.routed.l2_acts.sf.offset,
            {num_ring_tokens * (intermediate_hidden / MX_SF_DIVISOR)}, torch::kInt16);
        auto expert_recv_count = slice_buffer(buffer, workspace.expert_recv_stats.offset,
            {config.num_ranks, config.num_experts / config.num_ranks}, torch::kInt32);
        return std::make_tuple(x, x_sf, topk_idx, topk_weights,
                               shared_x, shared_l1_acts_sf, shared_l2_acts, shared_l2_acts_sf,
                               l1_acts, l1_acts_sf, l2_acts, l2_acts_sf, expert_recv_count);
    };
    return std::make_tuple(workspace.num_aligned_bytes, std::function(slice_input_buffers));
}

static layout::LinearWeights check_weights(const std::tuple<torch::Tensor, torch::Tensor>& weights_tuple, uint32_t num_n_blocks,
                                           uint32_t num_k, uint32_t num_experts_per_rank, bool packed_fp4) {
    const auto& [weights, weights_sf] = weights_tuple;
    const bool is_shared = num_experts_per_rank == 0;
    DJ_HOST_ASSERT(weights.scalar_type() == (packed_fp4 ? torch::kInt8 : torch::kFloat8_e4m3fn) and weights.is_contiguous());
    DJ_HOST_ASSERT(weights_sf.scalar_type() == torch::kInt16 and weights_sf.is_contiguous());
    DJ_HOST_ASSERT(weights.device().type() == c10::DeviceType::PrivateUse1 and
                   weights_sf.device().type() == c10::DeviceType::PrivateUse1);
    // Shared weights omit the expert dimension.
    const int64_t weight_shape[]{num_experts_per_rank, num_n_blocks, layout::BLOCK_N, num_k / (packed_fp4 ? 2 : 1)};
    const int64_t sf_shape[]{num_experts_per_rank, num_n_blocks, num_k / MX_SF_DIVISOR, layout::BLOCK_N};
    DJ_HOST_ASSERT(weights.sizes() == torch::IntArrayRef(weight_shape + is_shared, 4 - is_shared));
    DJ_HOST_ASSERT(weights_sf.sizes() == torch::IntArrayRef(sf_shape + is_shared, 4 - is_shared));
    return {static_cast<const uint8_t*>(weights.data_ptr()), static_cast<const int16_t*>(weights_sf.data_ptr())};
}

static std::optional<torch::Tensor> fp8_fp4_mega_moe(
    const torch::Tensor& y,
    const std::tuple<torch::Tensor, torch::Tensor>& l1_weights_tuple,
    const std::tuple<torch::Tensor, torch::Tensor>& l2_weights_tuple,
    const std::optional<std::tuple<torch::Tensor, torch::Tensor>>& shared_l1_weights_tuple_opt,
    const std::optional<std::tuple<torch::Tensor, torch::Tensor>>& shared_l2_weights_tuple_opt,
    const std::optional<torch::Tensor>& cumulative_local_expert_recv_stats,
    SymmBuffer& handle,
    const std::vector<int64_t>& sym_buffer_ptrs, const int& rank_idx,
    const int& num_max_tokens_per_rank,
    const int& num_experts, const int& num_topk,
    const int& hidden, const int& intermediate_hidden, const int& num_shared_experts,
    const std::tuple<int, int, int>& recipe,
    const std::string& activation,
    const std::optional<float>& activation_clamp_opt,
    const bool& fast_math,
    const std::optional<torch::Tensor>& rms_weight,
    const std::optional<float>& rms_eps,
    const std::optional<bool>& low_latency,
    const std::string& mma_type, bool shared_w8a8, float gate_beta, float up_beta, bool m2_projected
) {
    // Config checks
    const auto [rm, rn, rk] = recipe;
    DJ_HOST_ASSERT(rm == 1 and rn == 1 and rk == 32);
    const bool situglu = activation == "situglu";
    DJ_HOST_ASSERT((activation == "swiglu" or situglu) and fast_math);
    if (situglu) {
        DJ_HOST_ASSERT(std::isfinite(gate_beta) and gate_beta > 0 and std::isfinite(up_beta) and up_beta > 0);
        DJ_HOST_ASSERT(not activation_clamp_opt.has_value(), "SiTUGLU uses its two beta parameters");
    }
    DJ_HOST_ASSERT(num_max_tokens_per_rank > 0 and num_experts > 0 and num_topk > 0);
    DJ_HOST_ASSERT(hidden > 0 and intermediate_hidden > 0 and num_shared_experts >= 0);
    const auto num_ranks = static_cast<uint32_t>(sym_buffer_ptrs.size());
    // Use the registered layout dimensions, then validate tensors against them
    const auto workspace = handle.get_workspace(get_workspace(num_ranks, num_experts, num_max_tokens_per_rank, num_topk,
                                                              hidden, intermediate_hidden, num_shared_experts, mma_type, shared_w8a8, m2_projected).config);
    const auto& sym_buffer = handle.buffer;
    DJ_HOST_ASSERT(y.dim() == 2 and y.size(0) <= num_max_tokens_per_rank and y.size(1) == hidden);
    DJ_HOST_ASSERT(shared_l1_weights_tuple_opt.has_value() == (num_shared_experts > 0) and
                   shared_l2_weights_tuple_opt.has_value() == (num_shared_experts > 0));
    const auto num_tokens = static_cast<uint32_t>(y.size(0));
    DJ_HOST_ASSERT(runtime->get_num_sms() == kNumAICores);

    // Registered allocations must remain valid until completion
    DJ_HOST_ASSERT(rank_idx >= 0 and rank_idx < num_ranks);
    DJ_HOST_ASSERT(sym_buffer.dim() == 1 and sym_buffer.scalar_type() == torch::kInt8 and sym_buffer.is_contiguous());
    DJ_HOST_ASSERT(sym_buffer.nbytes() >= workspace.num_aligned_bytes);
    DJ_HOST_ASSERT(sym_buffer.device() == y.device());
    DJ_HOST_ASSERT(sym_buffer_ptrs == handle.buffer_ptrs and
                   sym_buffer_ptrs[rank_idx] == reinterpret_cast<int64_t>(sym_buffer.data_ptr()));
    DJ_HOST_ASSERT((y.scalar_type() == torch::kBFloat16 or y.scalar_type() == torch::kFloat32) and y.is_contiguous());
    DJ_HOST_ASSERT(y.device().type() == c10::DeviceType::PrivateUse1);

    if (rms_weight.has_value()) {
        DJ_HOST_ASSERT(rms_weight->dim() == 1 and rms_weight->size(0) == hidden);
        DJ_HOST_ASSERT(rms_weight->scalar_type() == y.scalar_type() and rms_weight->is_contiguous());
        DJ_HOST_ASSERT(rms_weight->device() == y.device());
        DJ_HOST_ASSERT(rms_eps.has_value() and std::isfinite(rms_eps.value()) and rms_eps.value() > 0);
    }

    // Check stats counter
    const uint32_t num_experts_per_rank = num_experts / num_ranks;
    if (cumulative_local_expert_recv_stats.has_value()) {
        DJ_HOST_ASSERT(cumulative_local_expert_recv_stats->scalar_type() == torch::kInt32);
        DJ_HOST_ASSERT(cumulative_local_expert_recv_stats->numel() == num_experts_per_rank);
        DJ_HOST_ASSERT(cumulative_local_expert_recv_stats->is_contiguous());
        DJ_HOST_ASSERT(cumulative_local_expert_recv_stats->device() == y.device());
    }

    // Check transformed weights and scales
    const auto l1 = check_weights(l1_weights_tuple, intermediate_hidden / (layout::BLOCK_N / 2), hidden, num_experts_per_rank, not workspace.config.routed_w8a8);
    const auto l2 = check_weights(l2_weights_tuple, hidden / layout::BLOCK_N, intermediate_hidden, num_experts_per_rank, not workspace.config.routed_w8a8);
    layout::LinearWeights shared_l1{}, shared_l2{};
    if (num_shared_experts > 0) {
        shared_l1 = check_weights(shared_l1_weights_tuple_opt.value(),
                                  workspace.config.shared_intermediate_hidden / (layout::BLOCK_N / 2), workspace.config.shared_hidden, 0, workspace.config.shared_l1_fp4());
        shared_l2 = check_weights(shared_l2_weights_tuple_opt.value(),
                                  workspace.config.get_num_shared_linear2_n_blocks(), workspace.config.shared_intermediate_hidden, 0, workspace.config.shared_l1_fp4());
    }
    // NOTES: All weights/SFs must be on the current device, like y and sym_buffer
    const auto activation_clamp = activation_clamp_opt.value_or(std::numeric_limits<float>::infinity());
    DJ_HOST_ASSERT(activation_clamp >= 0);
    launch_mega_moe({
        .workspace = workspace,
        .sym_buffer = {sym_buffer_ptrs[rank_idx], static_cast<uint32_t>(rank_idx), handle.buffer_offsets.data_ptr<int64_t>()},
        .y = y,
        .cumulative_local_expert_recv_stats = cumulative_local_expert_recv_stats.has_value() ?
            cumulative_local_expert_recv_stats->data_ptr<int32_t>() : nullptr,
        .weights = {l1, l2, shared_l1, shared_l2},
        .num_tokens = num_tokens,
        .activation_clamp = static_cast<float>(c10::BFloat16(activation_clamp)),
        .situglu = situglu, .gate_beta = gate_beta, .up_beta = up_beta,
        .rms_weight = rms_weight.has_value() ? rms_weight->data_ptr() : nullptr,
        .rms_eps = rms_eps.value_or(0.0f),
        .low_latency = low_latency,
    });
    if (m2_projected) {
        const auto shared_offset = workspace.combine_input.offset +
            workspace.config.get_combine_m_idx(num_topk, 0) * hidden * sizeof(uint16_t);
        // Keep the symmetric allocation alive while the caller consumes this view.
        return sym_buffer.narrow(0, shared_offset, static_cast<int64_t>(num_tokens) * workspace.config.shared_hidden * sizeof(uint16_t))
            .view(torch::kBFloat16).reshape({num_tokens, workspace.config.shared_hidden});
    }
    return std::nullopt;
}

// The projected tensor is fresh storage owned by this invocation.
static void m2_shared_sum_(const torch::Tensor& projected, const torch::Tensor& shared, const torch::Tensor& gate) {
    DJ_HOST_ASSERT(projected.device().type() == c10::DeviceType::PrivateUse1 and shared.device() == projected.device() and
                   gate.device() == projected.device());
    DJ_HOST_ASSERT(projected.dim() == 2 and projected.size(1) == 3072 and projected.scalar_type() == at::kBFloat16 and
                   shared.sizes() == projected.sizes() and shared.scalar_type() == at::kBFloat16 and
                   projected.is_contiguous() and shared.is_contiguous());
    DJ_HOST_ASSERT(gate.dim() == 1 and gate.size(0) == projected.size(0) and
                   (gate.scalar_type() == at::kFloat or gate.scalar_type() == at::kBFloat16));
    DJ_HOST_ASSERT(projected.size(0) <= UINT32_MAX / 3072);
    const uint32_t rows = projected.size(0);
    if (rows == 0)
        return;
    const c10::DeviceGuard guard(projected.device());
    const auto code = std::format(R"(
#include <deep_gemm/m2_shared_sum.hpp>
namespace deep_gemm::mega_moe {{
static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&m2_shared_sum<{}>);
}}
}}
)", gate.scalar_type() == at::kFloat ? "float" : "bfloat16_t");
    if (runtime->get_dry_run()) {
        jit->compile_without_load("m2_shared_sum", code);
        return;
    }
    const auto kernel = jit->compile("m2_shared_sum", code);
    const uint32_t cores = std::min(rows * 12, 2 * static_cast<uint32_t>(runtime->get_num_sms()));
    jit->launch(kernel, {.num_blocks = static_cast<int>(cores)}, projected.data_ptr(), shared.data_ptr(),
                gate.data_ptr(), static_cast<uint64_t>(gate.stride(0)), rows, cores);
}

static bool has_plain_storage(const torch::Tensor& tensor) {
    try {
        const auto format = at_npu::native::get_npu_format(tensor);
        return format == ACL_FORMAT_ND or format == ACL_FORMAT_NCHW;
    } catch (const c10::Error&) {
        // External storage such as from_blob can lack torch_npu format metadata.
        return false;
    }
}

// Return an empty optional for weights or devices that need the framework matmul.
static std::optional<torch::Tensor> m2_project_and_add_shared(const torch::Tensor& routed, const torch::Tensor& weight,
                                                             const torch::Tensor& shared, const torch::Tensor& gate) {
    const auto rows = routed.size(0);
    const bool prefill = rows >= 4096 and rows <= 32768;
    DJ_HOST_ASSERT(routed.dim() == 2 and routed.size(1) == 1536 and ((rows > 0 and rows <= 64) or (rows > 128 and rows < 1024) or prefill));
    DJ_HOST_ASSERT(weight.dim() == 2 and weight.size(0) == 3072 and weight.size(1) == 1536);
    DJ_HOST_ASSERT(shared.dim() == 2 and shared.size(0) == rows and shared.size(1) == 3072);
    DJ_HOST_ASSERT(gate.dim() == 1 and gate.size(0) == rows and
                   (gate.scalar_type() == at::kFloat or gate.scalar_type() == at::kBFloat16));
    DJ_HOST_ASSERT(routed.scalar_type() == at::kBFloat16 and weight.scalar_type() == at::kBFloat16 and shared.scalar_type() == at::kBFloat16);
    DJ_HOST_ASSERT(routed.device().type() == c10::DeviceType::PrivateUse1 and weight.device() == routed.device() and
                   shared.device() == routed.device() and gate.device() == routed.device());
    const c10::DeviceGuard guard(routed.device());
    if (runtime->get_num_sms() != 32 or not routed.is_contiguous() or not weight.is_contiguous() or not shared.is_contiguous())
        return std::nullopt;
    // The main kernel writes routed and shared in ND order. Its symmetric
    // shared view is backed by from_blob and has no torch_npu format metadata.
    if (not has_plain_storage(weight) or not has_plain_storage(gate))
        return std::nullopt;

    const auto result = torch::empty_like(shared);
    if (prefill or rows > 128) {
        // The 3072-column up projection uses eight N tiles at the upper decode sizes.
        const auto tile = prefill ? "256, 256, 256, 128, 128, 128" :
                          rows >= 768 ? "128, 384, 256, 128, 128, 128" : "128, 256, 256, 128, 128, 128";
        const auto code = std::format(R"(
#include <deep_gemm/m2_prefill_output.hpp>
namespace deep_gemm {{
static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&bf16_gemm_impl<Major::K, Major::K, 0, 3072, 1536,
        {}, 2, 2, 2, 32,
        asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
        asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, false, GemmType::Normal, bfloat16_t,
        mega_moe::{}, 16>);
}}
}}
)", tile, gate.scalar_type() == at::kFloat ? "SharedGateFP32" : "SharedGateBF16");
        if (runtime->get_dry_run()) {
            jit->compile_without_load("m2_prefill_output", code);
            return result;
        }
        const auto kernel = jit->compile("m2_prefill_output", code);
        const auto ptr = [](const torch::Tensor& x) { return reinterpret_cast<uintptr_t>(x.data_ptr()); };
        // Use the existing epilogue ABI for the per-row gate and the shared matrix.
        epilogue::Args args{};
        args.sfd = ptr(gate);
        args.sfd_stride = gate.stride(0);
        args.bias = ptr(shared);
        jit->launch(kernel, {.num_blocks = 32}, gm_ptr<uint8_t>{1536, ptr(routed)}, gm_ptr<uint8_t>{1536, ptr(weight)},
                    gm_ptr<uint8_t>{3072, ptr(result)}, static_cast<uint32_t>(rows), 3072u, 1536u,
                    static_cast<int32_t*>(nullptr), 1u, args);
        return result;
    }
    const auto code = std::format(R"(
#include <deep_gemm/m2_project_output.hpp>
namespace deep_gemm::mega_moe {{
static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&m2_project_output<{}>);
}}
}}
)", gate.scalar_type() == at::kFloat ? "float" : "bfloat16_t");
    if (runtime->get_dry_run()) {
        jit->compile_without_load("m2_project_output", code);
        return result;
    }
    auto kernel = jit->compile("m2_project_output", code);
    jit->launch(kernel, {.num_blocks = 32}, routed.data_ptr(), weight.data_ptr(), shared.data_ptr(), gate.data_ptr(),
                result.data_ptr(), static_cast<uint64_t>(gate.stride(0)), static_cast<uint32_t>(rows));
    return result;
}

static void m2_prepare_inputs(const torch::Tensor& x, const torch::Tensor& down, const torch::Tensor& routed,
                              const torch::Tensor& routed_sf, const torch::Tensor& shared, const torch::Tensor& shared_sf,
                              const std::optional<torch::Tensor>& scratch,
                              const std::optional<std::array<torch::Tensor, 4>>& routes, bool decode) {
    DJ_HOST_ASSERT(x.dim() == 2 and x.size(1) == 3072 and x.device().type() == c10::DeviceType::PrivateUse1);
    const auto rows = x.size(0);
    const auto check = [&](const torch::Tensor& t, at::ScalarType dtype, int64_t m, int64_t n) {
        DJ_HOST_ASSERT(t.device() == x.device() and t.scalar_type() == dtype and t.is_contiguous() and
                       t.dim() == 2 and t.size(0) == m and t.size(1) == n);
    };
    check(x, at::kBFloat16, rows, 3072);
    check(down, at::kBFloat16, 3072, 1536);
    check(routed, at::kFloat8_e4m3fn, rows, 1536);
    check(routed_sf, at::kShort, rows, 24);
    check(shared, at::kFloat8_e4m3fn, rows, 3072);
    check(shared_sf, at::kShort, rows, 48);
    if (scratch) check(*scratch, at::kBFloat16, rows, 1536);
    if (rows == 0) return;
    const c10::DeviceGuard guard(x.device());
    const auto projected = scratch ? *scratch : torch::empty({rows, 1536}, x.options());
    const auto cores = runtime->get_num_sms();
    const auto ptr = [](const torch::Tensor& t) { return reinterpret_cast<uintptr_t>(t.data_ptr()); };
    std::array<uintptr_t, 6> route_args{};
    std::string route_task;
    if (routes) {
        const auto& [ids, gates, dst_ids, dst_weights] = *routes;
        check(dst_ids, at::kLong, rows, 12);
        check(dst_weights, at::kFloat, rows, 12);
        DJ_HOST_ASSERT(ids.device() == x.device() and ids.sizes() == dst_ids.sizes() and
                       (ids.scalar_type() == at::kInt or ids.scalar_type() == at::kLong));
        DJ_HOST_ASSERT(gates.device() == x.device() and gates.dim() == 2 and gates.size(0) == rows and
                       gates.size(1) == 13 and (gates.scalar_type() == at::kBFloat16 or gates.scalar_type() == at::kFloat));
        if (rows * 4 <= 2 * cores and ids.stride(1) == 1 and gates.stride(1) == 1 and
            has_plain_storage(ids) and has_plain_storage(gates)) {
            route_task = std::format("m2_prepare::CopyRoutes<{}, {}>, ",
                                     ids.scalar_type() == at::kInt ? "int32_t" : "int64_t",
                                     gates.scalar_type() == at::kFloat ? "float" : "uint16_t");
            route_args = {ptr(ids), ptr(gates), ptr(dst_ids), ptr(dst_weights),
                          static_cast<uintptr_t>(ids.stride(0)), static_cast<uintptr_t>(gates.stride(0))};
        } else {
            dst_ids.copy_(ids);
            dst_weights.copy_(gates.narrow(1, 0, 12));
        }
    }
    const bool prefill = rows >= 4096;
    const bool medium = decode and rows >= 384 and rows < 1024;
    // For 897-1023 rows, four N tiles give each of the 32 Cube cores one down-projection tile.
    const auto tile = prefill ? "256, 256, 256, 128, 128, 128" :
                      medium and rows >= 768 ? "128, 384, 256, 128, 128, 128" :
                      medium ? "128, 256, 256, 128, 128, 128" : "128, 64, 512, 128, 64, 128";
    const auto code = std::format(R"(
#include <deep_gemm/{}>
{}namespace deep_gemm {{
static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&bf16_gemm_impl<Major::K, Major::MN, 0, 1536, 3072,
        {}, 2, 2, 2, {},
        asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
        false, GemmType::Normal, bfloat16_t, epilogue::operators::Identity, 16,
        true, false, false, {}m2_prepare::{}>);
}}
}}
)", (prefill or medium) ? "m2_prepare_prefill.hpp" : "m2_prepare.hpp",
        route_task.empty() ? "" : "#include <deep_gemm/m2_routes.hpp>\n",
        tile,
        cores, route_task, prefill ? "PreparePrefillInputs" :
                           (medium ? "PrepareGroupedInputs<12288>" : (rows >= 32 ? "PrepareInputs<true>" : "PrepareInputs<false>")));
    // Allow the vector quantizer's scalar spills without changing other JIT kernels.
    const deep_jit::Ascend::CompilerOptions options{.extra_bisheng_flags = {"-mllvm", "-cce-vf-stack-size=1024"}};
    if (runtime->get_dry_run()) {
        jit->compile_without_load("m2_prepare", code, options);
        return;
    }
    const std::array<uintptr_t, 4> outputs{ptr(shared), ptr(shared_sf), ptr(routed), ptr(routed_sf)};
    auto kernel = jit->compile("m2_prepare", code, options);
    const auto launch = [&](const auto&... tasks) {
        jit->launch(kernel, {.num_blocks = cores}, gm_ptr<uint8_t>{3072, ptr(x)}, gm_ptr<uint8_t>{1536, ptr(down)},
                    gm_ptr<uint8_t>{1536, ptr(projected)}, static_cast<uint32_t>(rows), 1536u, 3072u,
                    static_cast<int32_t*>(nullptr), 1u, epilogue::Args{}, tasks..., outputs);
    };
    if (route_task.empty())
        launch();
    else
        launch(route_args);
}

static bool try_prepare_w4_inputs(const torch::Tensor& x, const torch::Tensor& ids, const torch::Tensor& weights,
                              const torch::Tensor& dst_ids, const torch::Tensor& dst_weights,
                              const torch::Tensor& routed, const torch::Tensor& routed_sf,
                              const torch::Tensor& shared, const torch::Tensor& shared_sf) {
    DJ_HOST_ASSERT(x.device().type() == c10::DeviceType::PrivateUse1 and x.dim() == 2);
    const int64_t rows = x.size(0);
    DJ_HOST_ASSERT(rows > 0 and rows <= 1024);
    const auto check = [&](const torch::Tensor& t, at::ScalarType dtype, int64_t cols) {
        DJ_HOST_ASSERT(t.device() == x.device() and t.scalar_type() == dtype and t.is_contiguous() and
                       t.dim() == 2 and t.size(0) == rows and t.size(1) == cols);
    };
    const bool dual = routed.scalar_type() == at::kChar;
    const auto hidden = x.size(1);
    DJ_HOST_ASSERT(hidden == 1536 or (dual and hidden == 5120 and rows <= 128));
    const int64_t topk = hidden == 5120 ? 6 : 12;
    check(x, at::kBFloat16, hidden);
    check(ids, at::kLong, topk);
    check(weights, at::kFloat, topk);
    check(dst_ids, at::kLong, topk);
    check(dst_weights, at::kFloat, topk);
    check(routed, dual ? at::kChar : at::kFloat8_e4m3fn, dual ? hidden / 2 : hidden);
    check(routed_sf, at::kShort, hidden / 64);
    check(shared, at::kFloat8_e4m3fn, hidden);
    check(shared_sf, at::kShort, hidden / 64);
    // Up to eight lanes copy routes. Leave at least one lane for each MX format.
    const auto cores = 2 * static_cast<uint32_t>(runtime->get_num_sms());
    // Raw DMA expects plain input storage. The outputs are views of SymmBuffer.
    if (cores < 10 or not has_plain_storage(x) or not has_plain_storage(ids) or not has_plain_storage(weights))
        return false;
    const c10::DeviceGuard guard(x.device());
    const auto code = std::format(R"(
#include <deep_gemm/regular_prepare.hpp>
static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::mega_moe::regular_prepare<{}, {}, {}>);
}}
)", dual, hidden, topk);
    if (runtime->get_dry_run()) {
        jit->compile_without_load("regular_prepare", code);
        return true;
    }
    const auto kernel = jit->compile("regular_prepare", code);
    jit->launch(kernel, {.stream = get_current_npu_stream(), .num_blocks = static_cast<int>(cores)},
                x.data_ptr(), ids.data_ptr(), weights.data_ptr(), dst_ids.data_ptr(), dst_weights.data_ptr(),
                routed.data_ptr(), routed_sf.data_ptr(), shared.data_ptr(), shared_sf.data_ptr(),
                static_cast<uint32_t>(rows), cores);
    return true;
}

static void register_apis(py::module_& m) {
    m.def("_prepare_w4_inputs", &try_prepare_w4_inputs);
    m.def("_m2_prepare_inputs", &m2_prepare_inputs, py::arg("x"), py::arg("down"), py::arg("routed"),
          py::arg("routed_sf"), py::arg("shared"), py::arg("shared_sf"), py::arg("scratch") = py::none(),
          py::arg("routes") = py::none(), py::arg("decode") = false);
    m.def("_m2_shared_sum_", &m2_shared_sum_);
    m.def("_m2_project_and_add_shared", &m2_project_and_add_shared);
    m.attr("_mega_moe_block_n") = layout::BLOCK_N;
    py::class_<SymmBuffer>(m, "SymmBuffer")
        .def(py::init<uint32_t, uint32_t, const std::string&, int64_t>(),
             py::arg("rank_idx"), py::arg("num_ranks"), py::arg("hccl_group_name"), py::arg("num_bytes"))
        .def_readonly("buffer", &SymmBuffer::buffer)
        .def_readonly("buffer_ptrs", &SymmBuffer::buffer_ptrs);
    m.def("get_symm_buffer_size_for_mega_moe", &get_symm_buffer_size_for_mega_moe,
          py::arg("num_ranks"), py::arg("num_experts"), py::arg("num_max_tokens_per_rank"), py::arg("num_topk"),
          py::arg("hidden"), py::arg("intermediate_hidden"), py::arg("mma_type"), py::arg("activation"),
          py::arg("num_shared_experts") = 0, py::arg("shared_w8a8") = false, py::arg("m2_projected") = false);
    m.def("fp8_fp4_mega_moe", &fp8_fp4_mega_moe,
          py::arg("y"), py::arg("l1_weights_tuple"), py::arg("l2_weights_tuple"),
          py::arg("shared_l1_weights_tuple_opt"), py::arg("shared_l2_weights_tuple_opt"),
          py::arg("cumulative_local_expert_recv_stats"), py::arg("sym_buffer"),
          py::arg("sym_buffer_ptrs"), py::arg("rank_idx"), py::arg("num_max_tokens_per_rank"),
          py::arg("num_experts"), py::arg("num_topk"), py::arg("hidden"),
          py::arg("intermediate_hidden"), py::arg("num_shared_experts"), py::arg("recipe"),
          py::arg("activation"), py::arg("activation_clamp_opt"), py::arg("fast_math"),
          py::arg("rms_weight") = py::none(), py::arg("rms_eps") = py::none(), py::arg("low_latency") = py::none(),
          py::arg("mma_type") = "fp8xfp4", py::arg("shared_w8a8") = false,
          py::arg("gate_beta") = 10.0f, py::arg("up_beta") = 10.0f, py::arg("m2_projected") = false);
}

} // namespace deep_gemm::mega_moe
