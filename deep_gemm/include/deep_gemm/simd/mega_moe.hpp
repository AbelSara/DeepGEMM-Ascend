#pragma once

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/layout/mega_moe.hpp>

#include <c_api/asc_simd.h>

namespace deep_gemm::mega_moe {

// Expand FP4 to FP8 divided by 64, preserving element order; weight SFs compensate with +6
template <uint32_t kNumElements>
__simd_vf__ inline void vf_cast_fp4_to_fp8_scaled(__ubuf__ uint8_t* src, __ubuf__ uint8_t* dst) {
    constexpr uint32_t kNumPackedBytesPerVector = sizeof(vector_int8_t) / 2;
    constexpr uint32_t kNumVectors = 8;
    static_assert(kNumElements / 2 % (kNumVectors * kNumPackedBytesPerVector) == 0);
    const auto mask = asc_create_mask_b8(PAT_ALL);
    vector_int8_t shift_right, shift_left, fp8_mask;
    asc_duplicate_scalar(shift_right, static_cast<int8_t>(2));
    asc_duplicate_scalar(reinterpret_cast<vector_uint16_t&>(shift_left), uint16_t{4});  // Alternating byte shifts: 4, 0
    asc_duplicate_scalar(fp8_mask, static_cast<int8_t>(0x9c));  // Sign and shifted FP4 payload

    auto src_ptr = reinterpret_cast<__ubuf__ int8_t*>(src);
    auto dst_ptr = dst;

    for (uint32_t packed_byte_idx = 0; packed_byte_idx < kNumElements / 2; packed_byte_idx += kNumVectors * kNumPackedBytesPerVector) {
        #pragma unroll
        for (uint32_t vector_idx = 0; vector_idx < kNumVectors; ++ vector_idx) {
            vector_int8_t value;
            asc_loadalign_upsample_postupdate(value, src_ptr, kNumPackedBytesPerVector);
            asc_shiftleft(value, value, shift_left, mask);
            asc_shiftright(value, value, shift_right, mask);
            asc_and(value, value, fp8_mask, mask);
            asc_storealign_postupdate(dst_ptr, reinterpret_cast<vector_uint8_t&>(value), sizeof(vector_uint8_t), mask);
        }
    }
}

// Match the Ascend FP32 tanh used in the M2 reference. Near zero an odd
// polynomial avoids cancellation. Above the split, tanh(a) = 1 - 2/(1+exp(2a)).
template <bool kCustomBetas = false>
__simd_callee__ inline void scaled_tanh(vector_float& x, float beta, vector_bool mask) {
    vector_float z, magnitude, square, polynomial, tail, one;
    vector_bool small, below_saturation, negative;
    // A rounded reciprocal can cross an E4M3 midpoint after route weighting.
    vector_float divisor;
    asc_duplicate_scalar(divisor, beta);
    asc_div(z, x, divisor, mask);
    if constexpr (kCustomBetas) {
        // For some betas (e.g. 7), vector division can miss by one ULP.
        // Recover the remainder before applying tanh and rounding to FP8.
        vector_float negative_divisor, remainder = x;
        asc_mul_scalar(negative_divisor, divisor, -1.0f, mask);
        asc_mula(remainder, z, negative_divisor, mask);
        asc_div(remainder, remainder, divisor, mask);
        asc_add(z, z, remainder, mask);
    }
    asc_lt_scalar(negative, reinterpret_cast<vector_int32_t&>(x), 0, mask);
    asc_abs(magnitude, z, mask);
    asc_mul(square, magnitude, magnitude, mask);
    asc_mul_scalar(polynomial, square, 0.0157396831f, mask);
    asc_add_scalar(polynomial, polynomial, -0.0523039624f, mask);
    asc_mul(polynomial, polynomial, square, mask);
    asc_add_scalar(polynomial, polynomial, 0.133152977f, mask);
    // Fuse the last Horner step and the odd correction to match the
    // reference rounding without extending the live ranges of all coefficients.
    vector_float c1;
    asc_duplicate_scalar(c1, -0.333327681f);
    asc_mula(c1, polynomial, square, mask);
    asc_mul(c1, c1, square, mask);
    polynomial = magnitude;
    asc_mula(polynomial, c1, magnitude, mask);

    asc_duplicate_scalar(one, 1.0f);
    asc_mul_scalar(tail, magnitude, 2.0f, mask);
    asc_exp(tail, tail, mask);
    asc_add_scalar(tail, tail, 1.0f, mask);
    asc_div(tail, one, tail, mask);
    asc_mul_scalar(tail, tail, -2.0f, mask);
    asc_add_scalar(tail, tail, 1.0f, mask);
    asc_lt_scalar(below_saturation, magnitude, 9.01091385f, mask);
    asc_select(tail, tail, one, below_saturation);
    asc_lt_scalar(small, magnitude, 0.6f, mask);
    asc_select(tail, polynomial, tail, small);
    asc_mul_scalar(one, tail, -1.0f, mask);
    asc_select(tail, one, tail, negative);
    asc_mul_scalar(x, tail, beta, mask);
}

// M2 with both betas equal to 10. FIX has already rounded gate and up to
// BF16. Tabulate their FP32 factors separately to preserve the multiply
// order, with positive and negative values in consecutive halves.
// Magnitudes in [2^-27, 128) have BF16 encodings [0x3200, 0x4300).
// The last vector of each half is reserved for NaNs.
constexpr uint32_t kActFirst = 0x3200;
constexpr uint32_t kActLimit = 0x4300;
constexpr uint32_t kActLanes = sizeof(vector_float) / sizeof(float);
constexpr uint32_t kActSpan = kActLimit - kActFirst + kActLanes;
static_assert(kActSpan % kActLanes == 0);
constexpr uint32_t kActSize = 2 * kActSpan;
__simd_vf__ inline void vf_init_situglu(__ubuf__ float* table, float gate_beta, float up_beta) {
    const auto mask = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lane;
    asc_arange(lane, 0);
    vector_float zero, one;
    asc_duplicate_scalar(zero, 0.0f);
    asc_duplicate_scalar(one, 1.0f);
    for (uint32_t i = 0; i < kActSize; i += kActLanes) {
        vector_uint32_t index;
        vector_float x, y, sigmoid;
        const uint32_t local = i < kActSpan ? i : i - kActSpan;
        const uint32_t first = local >= kActLimit - kActFirst ? 0x7fc0u :
            (i < kActSpan ? kActFirst : 0x8000u + kActFirst) + local;
        asc_add_scalar(index, reinterpret_cast<vector_uint32_t&>(lane), first, mask);
        asc_shiftleft_scalar(index, index, 16, mask);
        x = reinterpret_cast<vector_float&>(index);
        y = x;
        asc_exp_sub(sigmoid, zero, x, mask);
        scaled_tanh(x, gate_beta, mask);
        scaled_tanh(y, up_beta, mask);
        asc_add_scalar(sigmoid, sigmoid, 1.0f, mask);
        asc_div(sigmoid, one, sigmoid, mask);
        asc_mul(x, x, sigmoid, mask);
        asc_storealign(table + i, x, mask);
        asc_storealign(table + kActSize + i, y, mask);
    }
    asc_mem_bar(VST_VLD);
}

// Compute both sets of 64 gather indices together in the original BF16 encoding.
template <bool kGate>
__simd_callee__ inline void lookup_situglu_pair(vector_bfloat16_t bits, vector_float& a, vector_float& b,
                                                __ubuf__ float* table) {
    const auto mask = asc_create_mask_b16(PAT_ALL);
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_uint16_t index, zero, abs_mask, nan_index, negative_index;
    vector_bool negative, exceptional;
    asc_duplicate_scalar(zero, uint16_t(0));
    asc_duplicate_scalar(abs_mask, uint16_t(0x7fff));
    asc_duplicate_scalar(nan_index, uint16_t(kActLimit));
    auto& raw = reinterpret_cast<vector_uint16_t&>(bits);
    asc_ge_scalar(negative, raw, uint16_t(0x8000), mask);
    asc_and(index, raw, abs_mask, mask);
    asc_ge_scalar(exceptional, index, uint16_t(0x7f81), mask);
    asc_min_scalar(index, index, uint16_t(kActLimit - 1), mask);
    asc_select(index, nan_index, index, exceptional);
    asc_max_scalar(index, index, uint16_t(kActFirst), mask);
    asc_add_scalar(negative_index, index, uint16_t(kActSpan - kActFirst), mask);
    asc_add_scalar(index, index, uint16_t(-kActFirst), mask);
    asc_select(index, negative_index, index, negative);

    vector_uint32_t idx[2];
    asc_intlv(reinterpret_cast<vector_uint16_t&>(idx[0]), reinterpret_cast<vector_uint16_t&>(idx[1]), index, zero);
    vector_float x[2], result[2];
    asc_intlv(reinterpret_cast<vector_uint16_t&>(x[0]), reinterpret_cast<vector_uint16_t&>(x[1]), zero, raw);
    #pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        vector_float sample, mag, small;
        vector_bool tiny;
        asc_gather(sample, table + (kGate ? 0 : kActSize), idx[i], all);
        asc_abs(mag, x[i], all);
        asc_lt_scalar(tiny, reinterpret_cast<vector_uint32_t&>(mag), kActFirst << 16, all);
        // Preserve the two FP32 roundings for tiny inputs and signed zero.
        vector_float ten;
        asc_duplicate_scalar(ten, 10.0f);
        asc_div(small, x[i], ten, all);
        asc_mul_scalar(small, small, 10.0f, all);
        if constexpr (kGate)
            asc_mul_scalar(small, small, 0.5f, all);
        asc_select(result[i], small, sample, tiny);
    }
    a = result[0];
    b = result[1];
}

// Linear1 epilogue: gated activation, route weighting and MX quantization
template <bool kApplyRouteWeight, uint32_t STORE_BLOCK_M, bool kNativeFP4 = false, bool kSiTUGLU = false,
          bool kLookup = false, bool kCustomBetas = false>
__simd_vf__ inline void vf_swiglu_quant(__ubuf__ bfloat16_t* input, __ubuf__ float8_e4m3_t* output,
                                        __ubuf__ int16_t* output_sf, __ubuf__ float* route_weights,
                                        uint32_t valid_m, float activation_clamp, float gate_beta, float up_beta, __ubuf__ float* table) {
    // Lookup produces FP32 activation factors before the independent FP4/FP8 rounding step.
    static_assert(not kLookup or kSiTUGLU);
    static_assert(not kCustomBetas or (kSiTUGLU and not kLookup));
    // The division correction needs extra registers. Keep two rows on the default path.
    constexpr uint32_t kNumRowsPerIteration = kCustomBetas ? 1 : 2;
    constexpr uint32_t kNumPairsPerRow = (layout::BLOCK_N / 2) / MX_SF_DIVISOR;
    constexpr uint32_t kNumPairs = kNumRowsPerIteration * kNumPairsPerRow;
    static_assert(layout::BLOCK_N == 256);

    const vector_bool group_mask_b32 = asc_create_mask_b32(PAT_VL32);
    const vector_bool pair_mask_b32 = asc_create_mask_b32(PAT_VL64);
    const auto high_group_mask_b32 = asc_not(group_mask_b32, pair_mask_b32);
    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, 0);
    vector_int32_t arange_b32;
    vector_uint32_t high_group_idx;
    asc_arange(arange_b32, 0);
    asc_add_scalar(high_group_idx, reinterpret_cast<vector_uint32_t&>(arange_b32), MX_SF_DIVISOR / 2, group_mask_b32);
    vector_uint32_t exponent_mask, inv_scale_bias;
    asc_duplicate_scalar(exponent_mask, 0x7f800000u);
    asc_duplicate_scalar(inv_scale_bias, 0x7f000000u);  // (2 * 127) << 23

    auto gate_ptr = input;
    auto up_ptr = input + layout::BLOCK_N / 2;
    auto output_ptr = reinterpret_cast<__ubuf__ uint8_t*>(output);

    for (uint32_t m_idx = 0; m_idx < valid_m; m_idx += kNumRowsPerIteration) {
        // Load gate/up as FP32
        vector_float gate[kNumPairs], up[kNumPairs], value[kNumPairs];
        #pragma unroll
        for (uint32_t m_offset = 0; m_offset < kNumRowsPerIteration; ++ m_offset) {
            const uint32_t pair_idx = m_offset * kNumPairsPerRow;
            vector_bfloat16_t gate_bf16, up_bf16;
            asc_loadalign_postupdate(gate_bf16, gate_ptr, layout::BLOCK_N);
            asc_loadalign_postupdate(up_bf16, up_ptr, layout::BLOCK_N);
            if constexpr (kLookup) {
                lookup_situglu_pair<true>(gate_bf16, gate[pair_idx], gate[pair_idx + 1], table);
                lookup_situglu_pair<false>(up_bf16, up[pair_idx], up[pair_idx + 1], table);
            } else {
                asc_intlv(reinterpret_cast<vector_bfloat16_t&>(gate[pair_idx]),
                          reinterpret_cast<vector_bfloat16_t&>(gate[pair_idx + 1]), zero_bf16, gate_bf16);
                asc_intlv(reinterpret_cast<vector_bfloat16_t&>(up[pair_idx]),
                          reinterpret_cast<vector_bfloat16_t&>(up[pair_idx + 1]), zero_bf16, up_bf16);
            }
        }

        // Load route weights; odd tails use the allocated padding row
        vector_float route_weight[kNumRowsPerIteration];
        if constexpr (kApplyRouteWeight) {
            #pragma unroll
            for (uint32_t i = 0; i < kNumRowsPerIteration; ++i)
                asc_loadalign_brc_postupdate(route_weight[i], route_weights, 1);
        }

        if constexpr (kLookup) {
            #pragma unroll
            for (uint32_t i = 0; i < kNumPairs; ++i) {
                asc_mul(value[i], gate[i], up[i], pair_mask_b32);
                if constexpr (kApplyRouteWeight)
                    asc_mul(value[i], value[i], route_weight[i / kNumPairsPerRow], pair_mask_b32);
            }
        } else {
            // Clamp gate above and up on both sides
            #pragma unroll
            for (uint32_t pair_idx = 0; pair_idx < kNumPairs; ++ pair_idx) {
                if constexpr (not kSiTUGLU) {
                    asc_min_scalar(gate[pair_idx], gate[pair_idx], activation_clamp, pair_mask_b32);
                    asc_min_scalar(up[pair_idx], up[pair_idx], activation_clamp, pair_mask_b32);
                    asc_max_scalar(up[pair_idx], up[pair_idx], -activation_clamp, pair_mask_b32);
                }
                asc_exp_sub(value[pair_idx], reinterpret_cast<vector_float&>(zero_bf16), gate[pair_idx], pair_mask_b32);
            }

            // SwiGLU: gate * up / (1 + exp(-gate))
            #pragma unroll
            for (uint32_t pair_idx = 0; pair_idx < kNumPairs; ++ pair_idx) {
                if constexpr (kSiTUGLU) {
                    scaled_tanh<kCustomBetas>(gate[pair_idx], gate_beta, pair_mask_b32);
                    scaled_tanh<kCustomBetas>(up[pair_idx], up_beta, pair_mask_b32);
                }
                asc_add_scalar(value[pair_idx], value[pair_idx], 1.0f, pair_mask_b32);
                if constexpr (kSiTUGLU) {
                    vector_float one;
                    asc_duplicate_scalar(one, 1.0f);
                    asc_div(value[pair_idx], one, value[pair_idx], pair_mask_b32);
                    asc_mul(value[pair_idx], gate[pair_idx], value[pair_idx], pair_mask_b32);
                } else {
                    asc_div(value[pair_idx], gate[pair_idx], value[pair_idx], pair_mask_b32);
                }
                asc_mul(value[pair_idx], value[pair_idx], up[pair_idx], pair_mask_b32);
                if constexpr (kApplyRouteWeight)
                    asc_mul(value[pair_idx], value[pair_idx], route_weight[pair_idx / kNumPairsPerRow], pair_mask_b32);
            }
        }

        // Reduce amax for both 32-channel groups in each SF pair
        #pragma unroll
        for (uint32_t pair_idx = 0; pair_idx < kNumPairs; ++ pair_idx) {
            const uint32_t m_offset = pair_idx / kNumPairsPerRow;
            const uint32_t sf_pair_idx = pair_idx % kNumPairsPerRow;
            vector_uint32_t bits[2];
            asc_abs(reinterpret_cast<vector_float&>(bits[0]), value[pair_idx], pair_mask_b32);
            asc_reduce_max(bits[1], bits[0], high_group_mask_b32);
            asc_reduce_max(bits[0], bits[0], group_mask_b32);
            asc_duplicate(bits[0], bits[0], pair_mask_b32);
            asc_duplicate(bits[1], bits[1], pair_mask_b32);

            // Round max(amax, 1e-4) / (6 for E2M1, 448 for E4M3) up to a power of two
            asc_select(bits[0], bits[0], bits[1], group_mask_b32);
            asc_max_scalar(bits[0], bits[0], 0x38d1b717u, pair_mask_b32);  // FP32 bits of 1e-4
            asc_add_scalar(bits[0], bits[0], kNativeFP4 ? 0x003fffffu : 0x001fffffu, pair_mask_b32);
            asc_and(bits[0], bits[0], exponent_mask, pair_mask_b32);
            asc_add_scalar(reinterpret_cast<vector_int32_t&>(bits[0]),
                           reinterpret_cast<vector_int32_t&>(bits[0]), kNativeFP4 ? -0x01000000 : -0x04000000, pair_mask_b32);
            asc_min_scalar(bits[0], bits[0], 0x7f000000u, pair_mask_b32);
            vector_uint32_t inv_scale_bits;
            asc_sub(inv_scale_bits, inv_scale_bias, bits[0], pair_mask_b32);
            asc_mul(value[pair_idx], value[pair_idx], reinterpret_cast<vector_float&>(inv_scale_bits), pair_mask_b32);

            if constexpr (kNativeFP4) {
                vector_bfloat16_t bf16;
                vector_uint16_t compact;
                vector_fp4x2_e2m1_t fp4;
                asc_float2bfloat16_rn(bf16, value[pair_idx], pair_mask_b32, ASC_POSITION_EVEN);
                asc_pack_to_low(compact, reinterpret_cast<vector_uint32_t&>(bf16));
                asc_bfloat162e2m1x2_rn(fp4, reinterpret_cast<vector_bfloat16_t&>(compact),
                                       pair_mask_b32, ASC_DISPERSE_FIRST_QUARTER);
                asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(output_ptr),
                                            reinterpret_cast<vector_uint32_t&>(fp4), group_mask_b32);
                output_ptr += MX_SF_DIVISOR / 2;
            } else {
                vector_fp8_e4m3fn_t value_fp8;
                asc_float2e4m3_rn_sat(value_fp8, value[pair_idx], pair_mask_b32, ASC_DISPERSE_FIRST_QUARTER);
                asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(output_ptr),
                                            reinterpret_cast<vector_uint32_t&>(value_fp8), pair_mask_b32);
                output_ptr += MX_SF_DIVISOR;
            }

            // Pack both group scales into int16 entries indexed by SF pair and row
            asc_shiftright_scalar(bits[0], bits[0], 23, pair_mask_b32);
            asc_gather(bits[1], bits[0], high_group_idx);
            vector_uint8_t packed_sf_half, unused_sf_half;
            asc_intlv(packed_sf_half, unused_sf_half, reinterpret_cast<vector_uint8_t&>(bits[0]),
                      reinterpret_cast<vector_uint8_t&>(bits[1]));
            asc_storealign_1st(output_sf + sf_pair_idx * STORE_BLOCK_M,
                               reinterpret_cast<vector_int16_t&>(packed_sf_half), m_idx + m_offset);
        }
    }
}

template <typename rmsnorm_type>
__simd_callee__ inline void load_as_float(vector_float& value, __ubuf__ rmsnorm_type* ptr) {
    static_assert(std::is_same_v<rmsnorm_type, float> or std::is_same_v<rmsnorm_type, bfloat16_t>);
    if constexpr (std::is_same_v<rmsnorm_type, float>)
        asc_loadalign(value, ptr);
    else {
        asc_loadalign_unpack(reinterpret_cast<vector_bfloat16_t&>(value), ptr);
        asc_bfloat162float(value, reinterpret_cast<vector_bfloat16_t&>(value), asc_create_mask_b16(PAT_ALL), ASC_POSITION_EVEN);
    }
}

// Combine BF16 inputs in their fixed route order; input stride is num_channels
template <bool kRMSNorm, typename rmsnorm_type>
__simd_vf__ inline void vf_combine_reduce(__ubuf__ bfloat16_t* inputs, __ubuf__ rmsnorm_type* output,
                                          uint32_t num_inputs, uint32_t num_channels, __ubuf__ float* row_square_sum, bool is_first_chunk) {
    constexpr uint32_t kNumChannelsPerVector = sizeof(vector_bfloat16_t) / sizeof(bfloat16_t);
    const auto mask_b16 = asc_create_mask_b16(PAT_ALL);
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, 0);
    auto output_ptr = output;

    vector_float square_sum;
    if constexpr (kRMSNorm) {
        if (is_first_chunk)
            asc_duplicate_scalar(square_sum, 0.0f);
        else
            asc_loadalign(square_sum, row_square_sum);
    }

    for (uint32_t channel_idx = 0; channel_idx < num_channels; channel_idx += kNumChannelsPerVector) {
        vector_float sum0, sum1;
        asc_duplicate_scalar(sum0, 0.0f);
        asc_duplicate_scalar(sum1, 0.0f);
        auto input_ptr = inputs + channel_idx;
        for (uint32_t input_idx = 0; input_idx < num_inputs; ++ input_idx) {
            vector_bfloat16_t value;
            vector_float value0, value1;
            asc_loadalign_postupdate(value, input_ptr, num_channels);

            // Widen BF16 exactly with zero low bits
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(value0), reinterpret_cast<vector_bfloat16_t&>(value1), zero_bf16, value);
            asc_add(sum0, sum0, value0, mask_b32);
            asc_add(sum1, sum1, value1, mask_b32);
        }

        // Store output; RMS uses the rounded BF16 values
        if constexpr (std::is_same_v<rmsnorm_type, bfloat16_t>) {
            vector_bfloat16_t output0, output1;
            asc_float2bfloat16_rn(output0, sum0, mask_b32, ASC_POSITION_EVEN);
            asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(output_ptr), reinterpret_cast<vector_float&>(output0), mask_b32);
            output_ptr += kNumChannelsPerVector / 2;
            asc_float2bfloat16_rn(output1, sum1, mask_b32, ASC_POSITION_EVEN);
            asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(output_ptr), reinterpret_cast<vector_float&>(output1), mask_b32);
            output_ptr += kNumChannelsPerVector / 2;
            if constexpr (kRMSNorm) {
                asc_bfloat162float(sum0, output0, mask_b16, ASC_POSITION_EVEN);
                asc_bfloat162float(sum1, output1, mask_b16, ASC_POSITION_EVEN);
            }
        } else {
            asc_storealign_postupdate(output_ptr, sum0, kNumChannelsPerVector / 2, mask_b32);
            asc_storealign_postupdate(output_ptr, sum1, kNumChannelsPerVector / 2, mask_b32);
        }

        // Accumulate square sums in ascending 64-channel order
        if constexpr (kRMSNorm) {
            asc_mul(sum0, sum0, sum0, mask_b32);
            asc_add(square_sum, square_sum, sum0, mask_b32);
            asc_mul(sum1, sum1, sum1, mask_b32);
            asc_add(square_sum, square_sum, sum1, mask_b32);
        }
    }
    if constexpr (kRMSNorm)
        asc_storealign(row_square_sum, square_sum, mask_b32);
}

// Normalize the combined output in FP32.
template <uint32_t kHidden, typename rmsnorm_type>
__simd_vf__ inline void vf_rms_norm(__ubuf__ rmsnorm_type* row, __ubuf__ rmsnorm_type* weight,
                                    float rms_eps, __ubuf__ float* row_square_sum) {
    constexpr uint32_t kNumChannelsPerVector = sizeof(vector_float) / sizeof(float);
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    vector_float inv_rms, value, weight_value, one;
    asc_loadalign(inv_rms, row_square_sum);
    asc_reduce_sum(inv_rms, inv_rms, mask_b32);
    asc_duplicate(inv_rms, inv_rms, mask_b32);
    asc_duplicate_scalar(one, 1.0f, mask_b32);
    asc_mul_scalar(inv_rms, inv_rms, 1.0f / kHidden, mask_b32);
    asc_add_scalar(inv_rms, inv_rms, rms_eps, mask_b32);
    asc_sqrt(inv_rms, inv_rms, mask_b32);
    asc_div(inv_rms, one, inv_rms, mask_b32);
    for (uint32_t channel_idx = 0; channel_idx < kHidden; channel_idx += kNumChannelsPerVector) {
        load_as_float(value, row + channel_idx);
        load_as_float(weight_value, weight + channel_idx);
        asc_mul(value, value, inv_rms, mask_b32);
        asc_mul(value, value, weight_value, mask_b32);
        if constexpr (std::is_same_v<rmsnorm_type, float>) {
            asc_storealign(row + channel_idx, value, mask_b32);
        } else {
            vector_bfloat16_t packed;
            asc_float2bfloat16_rn(packed, value, mask_b32, ASC_POSITION_EVEN);
            asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(row + channel_idx), reinterpret_cast<vector_float&>(packed), mask_b32);
        }
    }
}

} // namespace deep_gemm::mega_moe
