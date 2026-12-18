#pragma once

#include <deep_gemm/experimental/v41f_qkv_lora.hpp>

namespace deep_gemm::experimental::swa {

// Pack Phase 1 (AIC + AIV) and shared scalars into Line 0 (0..63B), Phase 2 AIC + AIV0 into Line 1, then AIV1.
struct QKVLoRAArgs {
    DG_GM_PTR(float8_e4m3_t) x; DG_GM_PTR(int16_t) x_sf; DG_GM_PTR(float8_e4m3_t) wa; DG_GM_PTR(int16_t) wa_sf;
    DG_GM_PTR(bfloat16_t) qkv; DG_GM_PTR(float8_e4m3_t) wb;
    uint32_t shape_m; float eps;
    DG_GM_PTR(float8_e4m3_t) qa; DG_GM_PTR(int16_t) qa_sf; DG_GM_PTR(int16_t) wb_sf;
    DG_GM_PTR(bfloat16_t) q; DG_GM_PTR(bfloat16_t) qw; DG_GM_PTR(bfloat16_t) kw;
    DG_GM_PTR(float) cos_sin; DG_GM_PTR(int64_t) positions; DG_GM_PTR(int64_t) slots; DG_GM_PTR(uint8_t) cache;
    uint32_t num_positions, num_slots, cache_block_size, cache_page_stride_bytes;
};

} // namespace deep_gemm::experimental::swa

#ifdef DG_DEVICE_CODE
namespace deep_gemm::experimental::swa {

inline constexpr uint32_t kKVCacheSlotBytes = kKVLatentDim + kKVLatentDim / (MX_SF_DIVISOR / 2) * sizeof(uint16_t);

// Pack per-core Q/KV normalization, RoPE and quantization buffers in UB
template <bool kIsQ>
struct TransformLayout {
    static constexpr uint32_t kNumRows = 16, kLatentDim = kIsQ ? kQLoraDim : kKVLatentDim;
    static constexpr uint32_t kVectorLenB32 = sizeof(vector_float) / sizeof(float);
    static constexpr uint32_t kOutputStride = kIsQ ? kQLoraDim : aligned(kKVCacheSlotBytes, kDataBlockBytes);
    static constexpr ub_ptr<bfloat16_t> kInput{kNumRows, kLatentDim};
    static constexpr ub_ptr<bfloat16_t> kNormWeight{1, kLatentDim, kInput.offset(1)};
    static constexpr ub_ptr<float> kRMSScale{kNumRows, kVectorLenB32, kNormWeight.offset(1)};
    static constexpr ub_ptr<float8_e4m3_t> kOutput{kIsQ ? kNumRows + 1 : kNumRows, kOutputStride, kRMSScale.offset(1)};
    static constexpr ub_ptr<uint16_t> kSF{kLatentDim / MX_SF_DIVISOR, kNumRows, kOutput.offset(1)};
    static constexpr ub_ptr<float> kCosSin{kNumRows, kRopeDim, kOutput.offset(1)};
    static constexpr ub_ptr<int64_t> kPositions{1, kNumRows, kCosSin.offset(1)};
    static constexpr ub_ptr<int64_t> kSlots{1, kNumRows, kPositions.offset(1)};
    static constexpr uint32_t kEnd = kIsQ ? kSF.offset(1) : kSlots.offset(1);
};

// Apply RoPE to the last 64 KV channels [448..511] within the 128-element tail vector [384..511]
__simd_callee__ inline void rope(__ubuf__ bfloat16_t* input, __ubuf__ float* cos_sin) {
    constexpr uint32_t kVectorLenB16 = sizeof(vector_bfloat16_t) / sizeof(bfloat16_t);
    constexpr uint32_t kTailOffset = kKVLatentDim - kVectorLenB16, kNumRopePairs = kRopeDim / 2;
    const auto mask = asc_create_mask_b32(PAT_ALL);
    const auto mask_b16 = asc_create_mask_b16(PAT_ALL);

    // Unpack 64 pairs: even[i] = x_{2i}, odd[i] = x_{2i+1} for i in [0, 64)
    vector_bfloat16_t source;
    vector_uint16_t result_low, result_high;
    vector_float even, odd, angles, cosine, sine, negative_sine, rotated_even, rotated_odd;
    asc_loadalign(source, input + kTailOffset);
    asc_bfloat162float(even, source, mask_b16);
    asc_bfloat162float_v2(odd, source, mask_b16);

    // Rotate pair i (p = i % 32): (x_{2i} * cos_p - x_{2i+1} * sin_p, x_{2i+1} * cos_p + x_{2i} * sin_p)
    asc_loadalign(angles, cos_sin);
    vector_int32_t lane;
    vector_uint32_t index, index_mask;
    asc_arange(lane, int32_t(0));
    asc_duplicate_scalar(index_mask, uint32_t(kNumRopePairs - 1), mask);
    asc_and(index, reinterpret_cast<vector_uint32_t&>(lane), index_mask, mask);
    asc_gather(cosine, angles, index);
    asc_add_scalar(index, index, uint32_t(kNumRopePairs), mask);
    asc_gather(sine, angles, index);
    asc_mul_scalar(negative_sine, sine, -1.0f, mask);
    // Match the split RoPE's separate FP32 products and add before BF16 rounding.
    vector_float product;
    asc_mul(rotated_even, odd, negative_sine, mask);
    asc_mul(product, even, cosine, mask);
    asc_add(rotated_even, product, rotated_even, mask);
    asc_mul(rotated_odd, odd, cosine, mask);
    asc_mul(product, even, sine, mask);
    asc_add(rotated_odd, rotated_odd, product, mask);

    // Keep unrotated prefix pairs i < 32 (channels [384..447]) and pack back to BF16
    const auto prefix_mask = asc_create_mask_b32(PAT_VL32);
    asc_select(rotated_even, even, rotated_even, prefix_mask);
    asc_select(rotated_odd, odd, rotated_odd, prefix_mask);
    asc_float2bfloat16_rn_sat(reinterpret_cast<vector_bfloat16_t&>(result_low), rotated_even, mask_b16);
    asc_float2bfloat16_rn_sat_v2(reinterpret_cast<vector_bfloat16_t&>(result_high), rotated_odd, mask_b16);
    asc_or(reinterpret_cast<vector_uint16_t&>(source), result_low, result_high, mask_b16);
    asc_storealign(input + kTailOffset, source, mask_b16);
}

// Normalize a BF16 row slice, apply KV RoPE and quantize to FP8
template <uint32_t BLOCK_H>
__simd_callee__ inline void norm_quant_row(
    __ubuf__ bfloat16_t* input, __ubuf__ float* rms_scale_ptr, __ubuf__ bfloat16_t* weight,
    __ubuf__ float8_e4m3_t* output, __ubuf__ uint16_t* output_sf, uint16_t sf_offset,
    __ubuf__ float* cos_sin, uint16_t pitch_rows = 1
) {
    constexpr uint32_t kVectorLenB16 = sizeof(vector_bfloat16_t) / sizeof(bfloat16_t);
    constexpr uint32_t kQuantBlockH = MX_SF_DIVISOR / 2;
    constexpr uint32_t kNumQuantBlocksPerPair = 2 * kVectorLenB16 / kQuantBlockH;

    const auto mask_b8 = asc_create_mask_b8(PAT_ALL);
    const auto mask_b16 = asc_create_mask_b16(PAT_ALL);
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);

    vector_float rms_scale;
    asc_loadalign_brc(rms_scale, rms_scale_ptr);

    // Map lane g in [0, BLOCK_H / 32) to MX32 group g: h_pair_idx = g / 8, quant_block_idx_in_pair = g % 8
    vector_uint16_t lane_idx, quant_block_idx_in_pair, h_pair_idx, index_mask, abs_bits_mask, quant_abs_max;
    asc_arange(reinterpret_cast<vector_int16_t&>(lane_idx), int16_t(0));
    asc_duplicate_scalar(index_mask, uint16_t(kNumQuantBlocksPerPair - 1), mask_b16);
    asc_and(quant_block_idx_in_pair, lane_idx, index_mask, mask_b16);
    asc_shiftright_scalar(h_pair_idx, lane_idx, uint16_t(__builtin_ctz(kNumQuantBlocksPerPair)), mask_b16);
    asc_duplicate_scalar(abs_bits_mask, uint16_t(0x7fff), mask_b16);
    asc_duplicate_scalar(quant_abs_max, uint16_t(0), mask_b16);

    // Deinterleave [0] = x_{2k}, [1] = x_{2k+1} and compute normalized = bf16(fp32(x) * rms_scale * fp32(w))
    vector_bfloat16_t normalized_bf16[BLOCK_H / (2 * kVectorLenB16)][2];
    #pragma unroll
    for (uint32_t h_idx = 0; h_idx < BLOCK_H; h_idx += 2 * kVectorLenB16) {
        auto& normalized = normalized_bf16[h_idx / (2 * kVectorLenB16)];
        auto& normalized_u16 = reinterpret_cast<vector_uint16_t(&)[2]>(normalized);
        vector_bfloat16_t input_pair[2], weight_pair[2];
        asc_loadalign_deintlv(input_pair[0], input_pair[1], input + h_idx);
        asc_loadalign_deintlv(weight_pair[0], weight_pair[1], weight + h_idx);
        #pragma unroll
        for (uint32_t parity_idx = 0; parity_idx < 2; ++ parity_idx) {
            vector_float val_low, val_high, weight_low, weight_high;
            vector_uint16_t result_low, result_high;
            asc_bfloat162float(val_low, input_pair[parity_idx], mask_b16);
            asc_bfloat162float_v2(val_high, input_pair[parity_idx], mask_b16);
            asc_bfloat162float(weight_low, weight_pair[parity_idx], mask_b16);
            asc_bfloat162float_v2(weight_high, weight_pair[parity_idx], mask_b16);

            asc_mul(val_low, val_low, rms_scale, mask_b32);
            asc_mul(val_low, val_low, weight_low, mask_b32);
            asc_mul(val_high, val_high, rms_scale, mask_b32);
            asc_mul(val_high, val_high, weight_high, mask_b32);
            asc_float2bfloat16_rn_sat(reinterpret_cast<vector_bfloat16_t&>(result_low), val_low, mask_b16);
            asc_float2bfloat16_rn_sat_v2(reinterpret_cast<vector_bfloat16_t&>(result_high), val_high, mask_b16);
            asc_or(normalized_u16[parity_idx], result_low, result_high, mask_b16);
        }

        // Round to BF16 before RoPE, preserving the original tail layout and arithmetic
        if constexpr (BLOCK_H == kKVLatentDim) {
            if (h_idx == kKVLatentDim - 2 * kVectorLenB16) {
                asc_storealign_intlv(input + h_idx, normalized[0], normalized[1]);
                asc_mem_bar(VST_VLD);
                rope(input, cos_sin);
                asc_mem_bar(VST_VLD);
                asc_loadalign_deintlv(normalized[0], normalized[1], input + h_idx);
            }
        }

        // Reduce datablock b in [0, 8) to max_{j < 32} |normalized_{32g+j}| at lane g = h_idx / 32 + b
        vector_uint16_t abs_even, abs_odd, pair_abs_max, pair_abs_max_broadcast;
        asc_and(abs_even, normalized_u16[0], abs_bits_mask, mask_b16);
        asc_and(abs_odd, normalized_u16[1], abs_bits_mask, mask_b16);
        asc_max(pair_abs_max, abs_even, abs_odd, mask_b16);
        asc_reduce_max_datablock(pair_abs_max, pair_abs_max, mask_b16);
        asc_gather(pair_abs_max_broadcast, pair_abs_max, quant_block_idx_in_pair);
        vector_bool h_pair_mask_b16;
        asc_eq_scalar(h_pair_mask_b16, h_pair_idx, uint16_t(h_idx / (2 * kVectorLenB16)), mask_b16);
        asc_select(quant_abs_max, pair_abs_max_broadcast, quant_abs_max, h_pair_mask_b16);
    }

    // SWA rounds up at 448. Q-A uses DynamicMxQuant scale_alg=0 (exponent only).
    vector_uint16_t scale_exponent = quant_abs_max;
    vector_bfloat16_t inverse_scale_table;
    if constexpr (BLOCK_H != kKVLatentDim) {
        vector_uint16_t exponent_mask;
        asc_duplicate_scalar(exponent_mask, uint16_t(0x7f80), mask_b16);
        asc_and(scale_exponent, quant_abs_max, exponent_mask, mask_b16);
    }
    math::get_ue8m0_sf_exp<float8_e4m3_t>(scale_exponent);
    math::get_ue8m0_sf_inv(inverse_scale_table, scale_exponent);

    vector_int16_t sf_idx;
    asc_arange(sf_idx, int16_t(0));
    if constexpr (BLOCK_H == kKVLatentDim) {
        // The vLLM SWA row stores one BF16 scale per MX32 group.
        vector_uint16_t bits;
        asc_shiftleft_scalar(bits, scale_exponent, uint16_t(7), mask_b16);
        // get_ue8m0_sf_exp clamps FP8 exponents to at least 105.
        uint32_t num_scales = BLOCK_H / kQuantBlockH;
        asc_scatter(output_sf, bits, reinterpret_cast<vector_uint16_t&>(sf_idx),
                    asc_update_mask_b16(num_scales));
    } else {
        // Q matmul consumes two adjacent UE8M0 exponent bytes per uint16.
        vector_uint8_t packed_sf;
        asc_pack_to_low(packed_sf, scale_exponent);
        asc_add_scalar(sf_idx, sf_idx, int16_t(sf_offset), mask_b16);
        uint32_t num_sf_pairs = BLOCK_H / MX_SF_DIVISOR;
        asc_scatter(output_sf, reinterpret_cast<vector_uint16_t&>(packed_sf),
                    reinterpret_cast<vector_uint16_t&>(sf_idx), asc_update_mask_b16(num_sf_pairs));
    }

    // Map lane l to its MX32 group: g = h_idx / 32 + l / 16
    vector_uint16_t inverse_scale_base_idx;
    asc_shiftright_scalar(inverse_scale_base_idx, lane_idx, uint16_t(__builtin_ctz(kQuantBlockH / 2)), mask_b16);

    // Quantize out = fp8_e4m3(bf16(normalized * 2^(127 - E_g))) and pack 4-way (4m..4m+3) into uint32 bytes
    #pragma unroll
    for (uint32_t h_idx = 0; h_idx < BLOCK_H; h_idx += 2 * kVectorLenB16) {
        auto& normalized = normalized_bf16[h_idx / (2 * kVectorLenB16)];
        vector_bfloat16_t inverse_scale, scaled_even, scaled_odd;
        vector_uint16_t inverse_scale_idx;
        asc_add_scalar(inverse_scale_idx, inverse_scale_base_idx, uint16_t(h_idx / kQuantBlockH), mask_b16);
        asc_gather(inverse_scale, inverse_scale_table, inverse_scale_idx);
        vector_float y[4];
        asc_mul(scaled_even, normalized[0], inverse_scale, mask_b16);
        asc_mul(scaled_odd, normalized[1], inverse_scale, mask_b16);
        asc_bfloat162float(y[0], scaled_even, mask_b16);
        asc_bfloat162float(y[1], scaled_odd, mask_b16);
        asc_bfloat162float_v2(y[2], scaled_even, mask_b16);
        asc_bfloat162float_v2(y[3], scaled_odd, mask_b16);

        // Exponent-only scaling can yield magnitudes up to 510. Explicitly
        // saturate before conversion so out-of-range E4M3 cannot become NaN.
        if constexpr (BLOCK_H != kKVLatentDim) {
            #pragma unroll
            for (uint32_t j = 0; j < 4; ++j) {
                asc_max_scalar(y[j], y[j], -448.0f, mask_b32);
                asc_min_scalar(y[j], y[j], 448.0f, mask_b32);
            }
        }
        vector_fp8_e4m3fn_t fp8[4];
        auto& fp8_u8 = reinterpret_cast<vector_uint8_t(&)[4]>(fp8);
        vector_uint8_t packed;
        asc_float2e4m3_rn_sat(fp8[0], y[0], mask_b8);
        asc_float2e4m3_rn_sat_v2(fp8[1], y[1], mask_b8);
        asc_float2e4m3_rn_sat_v3(fp8[2], y[2], mask_b8);
        asc_float2e4m3_rn_sat_v4(fp8[3], y[3], mask_b8);
        asc_or(packed, fp8_u8[0], fp8_u8[1], mask_b8);
        asc_or(packed, packed, fp8_u8[2], mask_b8);
        asc_or(packed, packed, fp8_u8[3], mask_b8);
        if constexpr (BLOCK_H != kKVLatentDim)
            asc_storealign(reinterpret_cast<__ubuf__ uint8_t*>(output + h_idx * pitch_rows), packed, pitch_rows, 0, mask_b8);
        else
            asc_storealign(reinterpret_cast<__ubuf__ uint8_t*>(output + h_idx), packed, mask_b8);
    }
}

// Match the A5 RMSNorm reduction order. Fold the tail onto the first power
// of two, then reduce contiguous 64-element vectors and finally their sums.
template <uint32_t kHidden>
__simd_callee__ inline vector_float square_sum(__ubuf__ bfloat16_t* input) {
    static_assert(kHidden == 512 || kHidden == 1280);
    constexpr uint32_t fold = kHidden == 512 ? 256 : 1024;
    const auto mask = asc_create_mask_b32(PAT_ALL);
    const auto bf16_mask = asc_create_mask_b16(PAT_ALL);
    vector_float partials;
    asc_duplicate_scalar(partials, 0.f, mask);
    for (uint16_t group = fold / 64; group > 0; --group) {
        const uint32_t offset = (group - 1) * 64;
        vector_bfloat16_t raw;
        vector_float x, squares, subtotal;
        asc_loadalign_unpack(raw, input + offset);
        asc_bfloat162float(x, raw, bf16_mask);
        asc_mul(squares, x, x, mask);
        if (offset < kHidden - fold) {
            asc_loadalign_unpack(raw, input + offset + fold);
            asc_bfloat162float(x, raw, bf16_mask);
            asc_mula(squares, x, x, mask);
        }
        asc_reduce_sum(subtotal, squares, mask);
        asc_duplicate(subtotal, subtotal, mask);
        uint32_t count = group;
        asc_select(partials, subtotal, partials, asc_update_mask_b32(count));
    }
    vector_float sum;
    asc_reduce_sum(sum, partials, mask);
    return sum;
}

// Round the mean and epsilon addition separately, before refining rsqrt.
template <uint32_t kHidden>
__simd_callee__ inline vector_float rstd_from_sum(vector_float sum, float eps) {
    const auto mask = asc_create_mask_b32(PAT_ALL);
    vector_float var, reciprocal, y, correction, residual, tmp, half_value;
    asc_mul_scalar(var, sum, 1.f / kHidden, mask);
    asc_add_scalar(var, var, eps, mask);
    asc_duplicate_scalar(residual, 1.f, mask);
    asc_div(reciprocal, residual, var, mask);
    asc_sqrt(y, reciprocal, mask);
    asc_mul_scalar(tmp, var, -0.5f, mask);
    asc_mul(tmp, tmp, y, mask);
    asc_duplicate_scalar(correction, 1.5f, mask);
    asc_mula(correction, tmp, y, mask);
    asc_mul(y, y, correction, mask);
    asc_mul_scalar(tmp, var, -1.f, mask);
    asc_mula(residual, tmp, reciprocal, mask);
    asc_mul_scalar(tmp, y, -1.f, mask);
    asc_mula(reciprocal, tmp, y, mask);
    asc_mula(residual, var, reciprocal, mask);
    asc_mul(residual, residual, y, mask);
    asc_duplicate_scalar(half_value, 0.5f, mask);
    asc_mula(y, residual, half_value, mask);
    return y;
}

// Normalize and quantize Q/KV rows, supporting sliced Q K-block handoff
template <bool kIsQ, uint32_t H_BEGIN = 0, uint32_t BLOCK_H = TransformLayout<kIsQ>::kLatentDim - H_BEGIN>
__simd_vf__ inline void vf_transform(uint16_t num_rows, float eps) {
    using Layout = TransformLayout<kIsQ>;
    auto input = reinterpret_cast<__ubuf__ bfloat16_t*>(Layout::kInput.addr);
    auto weight = reinterpret_cast<__ubuf__ bfloat16_t*>(Layout::kNormWeight.addr);
    auto rms_scale = reinterpret_cast<__ubuf__ float*>(Layout::kRMSScale.addr);
    auto output = reinterpret_cast<__ubuf__ float8_e4m3_t*>(Layout::kOutput.addr);
    constexpr uint32_t kVectorLenB32 = sizeof(vector_float) / sizeof(float);

    // Batch square-sum reductions across rows on the initial pass
    if constexpr (H_BEGIN == 0) {
        const auto mask = asc_create_mask_b32(PAT_ALL);
        uint32_t num_lanes = 1;
        const auto one_lane = asc_update_mask_b32(num_lanes);
        for (uint16_t row_idx = 0; row_idx < num_rows; ++ row_idx) {
            const auto sum = square_sum<Layout::kLatentDim>(input + row_idx * Layout::kLatentDim);
            vector_uint32_t index;
            asc_duplicate_scalar(index, uint32_t(row_idx), mask);
            asc_scatter(rms_scale, sum, index, one_lane);
        }
        asc_mem_bar(VST_VLD);
        vector_float sums;
        asc_loadalign(sums, rms_scale);
        auto scales = rstd_from_sum<Layout::kLatentDim>(sums, eps);
        if constexpr (kIsQ)
            asc_mul_scalar(scales, scales, 2.0f, mask);
        vector_int32_t lane;
        vector_uint32_t index;
        asc_arange(lane, int32_t(0));
        asc_mul_scalar(index, reinterpret_cast<vector_uint32_t&>(lane), uint32_t(kVectorLenB32), mask);
        num_lanes = num_rows;
        asc_scatter(rms_scale, scales, index, asc_update_mask_b32(num_lanes));
        asc_mem_bar(VST_VLD);
    }

    // Normalize and quantize each row; KV applies RoPE before quantization
    const uint16_t pitch_rows = num_rows | 1;
    for (uint16_t row_idx = 0; row_idx < num_rows; ++ row_idx) {
        auto row_input = input + row_idx * Layout::kLatentDim + H_BEGIN;
        auto row_scale = rms_scale + row_idx * kVectorLenB32;
        if constexpr (kIsQ) {
            auto sf = reinterpret_cast<__ubuf__ uint16_t*>(Layout::kSF.addr);
            constexpr uint32_t kSFBase = Layout::kNumRows * (H_BEGIN / MX_SF_DIVISOR);
            norm_quant_row<BLOCK_H>(
                row_input, row_scale, weight + H_BEGIN, output + H_BEGIN * pitch_rows + row_idx * kDataBlockBytes,
                sf, kSFBase + row_idx * (BLOCK_H / MX_SF_DIVISOR), nullptr, pitch_rows);
        } else {
            auto cos_sin = reinterpret_cast<__ubuf__ float*>(Layout::kCosSin.addr);
            auto row_output = output + row_idx * Layout::kOutputStride;
            auto row_sf = reinterpret_cast<__ubuf__ uint16_t*>(row_output + kKVLatentDim);
            norm_quant_row<kKVLatentDim>(row_input, row_scale, weight, row_output, row_sf, 0, cos_sin + row_idx * kRopeDim);
        }
    }
}

// Project the normalized and quantized Q latent representation
template <uint32_t SHAPE_N, uint32_t BLOCK_M, bool kSingleMBlock>
__aicore__ __forceinline__ void q_projection(
    __gm__ float8_e4m3_t* qa, __gm__ float8_e4m3_t* wb,
    __gm__ int16_t* qa_sf, __gm__ int16_t* wb_sf,
    __gm__ bfloat16_t* q, uint32_t shape_m,
    __gm__ bfloat16_t* qkv, __gm__ bfloat16_t* qw, __gm__ bfloat16_t* kw,
    __gm__ float* cos_sin, __gm__ int64_t* positions, __gm__ int64_t* slots, __gm__ uint8_t* cache,
    uint32_t num_positions, uint32_t num_slots, uint32_t cache_block_size, uint32_t cache_page_stride_bytes,
    float eps
) {
    static_assert(kSingleMBlock or BLOCK_M == 256);
    const gm_ptr<float8_e4m3_t, Major::K> gm_a(shape_m, reinterpret_cast<uintptr_t>(qa));
    const gm_ptr<float8_e4m3_t, Major::K> gm_b(kQLoraDim, reinterpret_cast<uintptr_t>(wb));
    // Partition the output by projection, not by row. Complete Q waves
    // precede the optional Index Q wave, so no tile spans both regions.
    constexpr uint32_t kQWidth = 32768;
    constexpr uint32_t BLOCK_N = BLOCK_M <= 128 ? 512 : 256;
    static_assert(kQWidth % (kNumAICores * BLOCK_N) == 0);
    constexpr uint32_t kTailN = SHAPE_N % (kNumAICores * BLOCK_N) / kNumAICores;
    constexpr bool kHasTailWave = kTailN != 0;
    constexpr uint32_t BLOCK_K = 256, SHAPE_K = kQLoraDim, MAD_K = BLOCK_K / 2, kNumKBlocks = SHAPE_K / BLOCK_K;
    constexpr uint32_t MAD_M = BLOCK_M;
    constexpr uint32_t MAD_N = BLOCK_N / 2;
    constexpr uint32_t kNumL0Stages = 2, kNumL1SFStages = 2;
    constexpr uint32_t kNumSFAStages = kSingleMBlock ? 1 : kNumL1SFStages;
    constexpr uint32_t kShapeSFK = SHAPE_K / MX_SF_DIVISOR;

    // Fit resident A and B tiles in L1
    constexpr uint32_t kNumMaxL1Stages = (L1SizeBytes - BLOCK_M * SHAPE_K - (BLOCK_M * kNumSFAStages + BLOCK_N * kNumL1SFStages) * kShapeSFK * sizeof(int16_t)) / (BLOCK_N * BLOCK_K);
    constexpr uint32_t kNumL1Stages = kNumMaxL1Stages < 4 ? kNumMaxL1Stages : 4;
    constexpr auto kL2CtrlA = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    constexpr auto kL2CtrlB = kSingleMBlock ? asc_load_l2_cache_mode::NOTALLOC_KEEP : asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    constexpr auto kL2CtrlStoreCd = asc_store_l2_cache_mode::NOTALLOC_CLEAN;

    constexpr uint32_t kBlockSFK = BLOCK_K / MX_SF_DIVISOR, kRemainingSFK = kShapeSFK - kBlockSFK;
    const gm_ptr<int16_t, Major::K> gm_sfa_first(kBlockSFK, reinterpret_cast<uintptr_t>(qa_sf));
    const gm_ptr<int16_t, Major::K> gm_sfa_remaining(kRemainingSFK, reinterpret_cast<uintptr_t>(qa_sf + uint64_t(shape_m) * kBlockSFK));
    const gm_ptr<int16_t, Major::MN> gm_sfb(SHAPE_N, reinterpret_cast<uintptr_t>(wb_sf), uint64_t(SHAPE_N) * kShapeSFK);

    constexpr uint32_t kNumCDStages = ceil_div(BLOCK_M, MAD_M) * (BLOCK_N / MAD_N);

    // Partition L1 and L0 buffers for data, scales and accumulators
    constexpr l1_ptr<float8_e4m3_t, Major::K> l1a(BLOCK_M, BLOCK_K, 0);
    constexpr l1_ptr<float8_e4m3_t, Major::K> l1b(BLOCK_N, BLOCK_K, l1a.offset(kNumKBlocks));
    constexpr l1_ptr<int16_t> l1_sfa(BLOCK_M, kShapeSFK, l1b.offset(kNumL1Stages));
    constexpr l1_ptr<int16_t> l1_sfb(BLOCK_N, kShapeSFK, l1_sfa.offset(kNumSFAStages));
    constexpr l0a_ptr<float8_e4m3_t> l0a(MAD_M, MAD_K);
    constexpr l0b_ptr<float8_e4m3_t> l0b(MAD_N, MAD_K);
    constexpr l0c_ptr<float> l0c(MAD_M, MAD_N);
    static_assert(l1_sfb.offset(kNumL1SFStages) <= L1SizeBytes, "L1 overflow");
    static_assert(l0a.offset(kNumL0Stages) <= L0ASizeBytes and l0b.offset(kNumL0Stages) <= L0BSizeBytes and l0c.offset(kNumCDStages) <= L0CSizeBytes);

    const uint32_t core_idx = block_idx;

    if ASCEND_IS_AIC {
        asc_set_mmad_direction_n();

        static_assert(kNumL1Stages + kNumL1SFStages < kNumPipeEvents);
        constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> kL1Full{0}, kSFFull{kNumL1Stages}, kRemainingSFFull{kNumL1Stages + kNumL1SFStages};
        constexpr PipeEvent<PIPE_MTE1, PIPE_MTE2> kL1Empty{0}, kSFEmpty{kNumL1Stages};
        constexpr PipeEvent<PIPE_MTE1, PIPE_M> kL0Full{0};
        constexpr PipeEvent<PIPE_M, PIPE_MTE1> kL0Empty{0};
        notify<PIPE_M, PIPE_MTE1, kNumL0Stages>(kL0Empty);
        notify<PIPE_MTE1, PIPE_MTE2, kNumL1Stages>(kL1Empty);
        notify<PIPE_MTE1, PIPE_MTE2, kNumL1SFStages>(kSFEmpty);

        set_intra_blocks<PIPE_MTE1, kNumL1Stages - 1, kWeightFreeEventBase + 1>(0);
        set_intra_blocks<PIPE_MTE1, kNumL1Stages - 1, kWeightFreeEventBase + 1>(1);

        // Preload the first B scales while arriving on idle PIPE_FIX as each Q slice finishes
        copy_gm_to_l1_mx(l1_sfb[0], gm_sfb.index(core_idx * BLOCK_N, 0), BLOCK_N, kShapeSFK, kL2CtrlB);
        wait_intra_block(PIPE_FIX, 0, kQFirstReadyEvent);
        asc_sync_inter_arrive(PIPE_FIX, 1);
        wait_intra_block(PIPE_FIX, 0, kQReadyEvent);
        asc_sync_inter_arrive(PIPE_FIX, 2);
        asc_sync_inter_wait(PIPE_MTE2, 1);

        uint32_t l1_stage_idx = 0, sf_stage_idx = 0;

        for (uint32_t m_idx = 0; m_idx < (kSingleMBlock ? BLOCK_M : shape_m); m_idx += BLOCK_M) {
            const uint32_t actual_m = kSingleMBlock ? shape_m : min(shape_m - m_idx, BLOCK_M), m_sf_stage_idx = m_idx / BLOCK_M % kNumSFAStages;
            for (uint32_t n_base = 0; n_base < SHAPE_N; n_base += kNumAICores * BLOCK_N, sf_stage_idx = (sf_stage_idx + 1) % kNumL1SFStages) {
                const uint32_t tile_n = kHasTailWave and n_base + kNumAICores * BLOCK_N > SHAPE_N ? kTailN : BLOCK_N;
                const uint32_t n_idx = n_base + core_idx * tile_n;
                const bool first_n = n_base == 0;
                const bool index_q = SHAPE_N > kQWidth and n_base >= kQWidth;
                const uint32_t stride = index_q ? SHAPE_N - kQWidth : kQWidth;
                const uint32_t col = index_q ? n_idx - kQWidth : n_idx;
                auto dst = q + (index_q ? uint64_t(shape_m) * kQWidth : 0) + uint64_t(m_idx) * stride + col;

                for (uint32_t k_block_idx = 0; k_block_idx < kNumKBlocks; ++ k_block_idx) {
                    const uint32_t k_idx = k_block_idx * BLOCK_K;
                    if (m_idx == 0 and first_n and k_block_idx == 1)
                        asc_sync_inter_wait(PIPE_MTE2, 2);

                    // Load data from GM to L1
                    wait<PIPE_MTE1, PIPE_MTE2>(kL1Empty, l1_stage_idx);
                    if (first_n)
                        copy_gm_to_l1<true>(l1a[k_block_idx], gm_a.index(k_idx, uint64_t(m_idx) * kDataBlockBytes), actual_m, BLOCK_K, kL2CtrlA, 1, shape_m);
                    notify<PIPE_MTE2, PIPE_MTE1>(kL1Full, l1_stage_idx);

                    // Load first-block and remaining Q scales separately on the initial N tile
                    if (k_block_idx == 0) {
                        wait<PIPE_MTE1, PIPE_MTE2>(kSFEmpty, sf_stage_idx);
                        if (first_n)
                            copy_gm_to_l1_mx(l1_sfa[m_sf_stage_idx], gm_sfa_first.index(m_idx, 0), actual_m, kBlockSFK, kL2CtrlA);
                        if (m_idx > 0 or not first_n)
                            copy_gm_to_l1_mx(l1_sfb[sf_stage_idx], gm_sfb.index(n_idx, 0), tile_n, kShapeSFK, kL2CtrlB);
                        notify<PIPE_MTE2, PIPE_MTE1>(kSFFull, sf_stage_idx);
                    }
                    if (first_n and k_block_idx == 1) {
                        copy_gm_to_l1_mx(l1_sfa[m_sf_stage_idx].offset_bytes(kBlockSFK * kDataBlockBytes), gm_sfa_remaining.index(m_idx, 0), actual_m, kRemainingSFK, kL2CtrlA);
                        notify<PIPE_MTE2, PIPE_MTE1>(kRemainingSFFull);
                    }

                    if (MAD_N == BLOCK_N or tile_n < BLOCK_N) {
                        wait_intra_block(PIPE_MTE1, 0, kWeightReadyEventBase + l1_stage_idx);
                        wait_intra_block(PIPE_MTE1, 1, kWeightReadyEventBase + l1_stage_idx);
                    }
                    wait<PIPE_MTE2, PIPE_MTE1>(kL1Full, l1_stage_idx);

                    for (uint32_t m_mad_idx = 0, cd_stage_idx = 0; m_mad_idx < actual_m; m_mad_idx += MAD_M) {
                        for (uint32_t n_mad_idx = 0; n_mad_idx < tile_n; n_mad_idx += MAD_N, ++ cd_stage_idx) {
                            // Wait for each subblock's weight half before its MAD
                            if (MAD_N < BLOCK_N and tile_n == BLOCK_N)
                                wait_intra_block(PIPE_MTE1, n_mad_idx / MAD_N, kWeightReadyEventBase + l1_stage_idx);
                            const auto mad_m = min(actual_m - m_mad_idx, MAD_M), mad_n = min(tile_n, MAD_N);
                            auto l0c_tile = l0c[cd_stage_idx].as_mad_aligned(mad_m, mad_n);

                            for (uint32_t k_mad_idx = 0, l0_stage_idx = 0; k_mad_idx < BLOCK_K; k_mad_idx += MAD_K, ++ l0_stage_idx) {
                                const auto sf_pair_idx = uint16_t((k_idx + k_mad_idx) / MX_SF_DIVISOR);
                                auto l0a_tile = l0a[l0_stage_idx].as_mad_aligned(mad_m, MAD_K);
                                auto l0b_tile = l0b[l0_stage_idx].as_mad_aligned(mad_n, MAD_K);

                                wait<PIPE_M, PIPE_MTE1>(kL0Empty, l0_stage_idx);
                                if (n_mad_idx == 0)
                                    copy_l1_to_l0a(l0a_tile, l1a[k_block_idx], m_mad_idx, k_mad_idx);
                                if (m_mad_idx == 0)
                                    copy_l1_to_l0b(l0b_tile, l1b[l1_stage_idx], n_mad_idx, k_mad_idx);

                                // Wait for scales only after issuing L0 data copies
                                if (k_block_idx == 0 and m_mad_idx == 0 and n_mad_idx == 0 and k_mad_idx == 0)
                                    wait<PIPE_MTE2, PIPE_MTE1>(kSFFull, sf_stage_idx);
                                if (first_n and k_block_idx == 1 and m_mad_idx == 0 and n_mad_idx == 0 and k_mad_idx == 0)
                                    wait<PIPE_MTE2, PIPE_MTE1>(kRemainingSFFull);
                                if (n_mad_idx == 0)
                                    copy_l1_to_l0a_mx(l0a_tile, l1_sfa[m_sf_stage_idx], m_mad_idx, sf_pair_idx, MAD_K);
                                if (m_mad_idx == 0)
                                    copy_l1_to_l0b_mx(l0b_tile, l1_sfb[sf_stage_idx], n_mad_idx, sf_pair_idx, MAD_K);
                                notify<PIPE_MTE1, PIPE_M>(kL0Full, l0_stage_idx);

                                wait<PIPE_MTE1, PIPE_M>(kL0Full, l0_stage_idx);
                                mad(l0c_tile, l0a_tile, l0b_tile, mad_m, mad_n, MAD_K,
                                    (k_block_idx == kNumKBlocks - 1 and k_mad_idx + MAD_K >= BLOCK_K) ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP,
                                    k_block_idx == 0 and k_mad_idx == 0);
                                notify<PIPE_M, PIPE_MTE1>(kL0Empty, l0_stage_idx);
                            }

                            // Store the final accumulated tile directly from L0C to GM
                            if (k_block_idx == kNumKBlocks - 1)
                                copy_l0c_to_gm(dst + m_mad_idx * stride + n_mad_idx,
                                               l0c_tile, mad_m, mad_n, stride, kL2CtrlStoreCd);
                        }
                    }

                    // Advance the L1 data ring cursor
                    set_intra_block(PIPE_MTE1, 0, kWeightFreeEventBase + l1_stage_idx);
                    set_intra_block(PIPE_MTE1, 1, kWeightFreeEventBase + l1_stage_idx);
                    notify<PIPE_MTE1, PIPE_MTE2>(kL1Empty, l1_stage_idx);
                    l1_stage_idx = (l1_stage_idx + 1) % kNumL1Stages;
                }
                notify<PIPE_MTE1, PIPE_MTE2>(kSFEmpty, sf_stage_idx);
            }
        }
        wait_intra_block(PIPE_MTE1, 0, kWeightDrainEvent);
        wait_intra_block(PIPE_MTE1, 1, kWeightDrainEvent);
        wait<PIPE_M, PIPE_MTE1, kNumL0Stages>(kL0Empty);
        wait<PIPE_MTE1, PIPE_MTE2, kNumL1Stages>(kL1Empty);
        wait<PIPE_MTE1, PIPE_MTE2, kNumL1SFStages>(kSFEmpty);
    } else {
        // Split Q and KV normalization across the two AIV subblocks
        const uint32_t subblock_idx = asc_get_sub_block_id();
        const auto run_transform = [&]<bool kIsQ>() __aicore__ {
            using Layout = TransformLayout<kIsQ>;
            constexpr uint32_t kNumRows = Layout::kNumRows, kLatentDim = Layout::kLatentDim, kOutputStride = Layout::kOutputStride;
            static_assert(Layout::kEnd <= UBSizeBytes);

            const auto position_ids = Layout::kPositions.ptr();
            const auto slot_ids = Layout::kSlots.ptr();
            const auto load_rope = [&](uint32_t row_base, uint32_t num_rows) __aicore__ {
                if constexpr (not kIsQ) {
                    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ int32_t*>(position_ids),
                                         reinterpret_cast<__gm__ int32_t*>(positions + row_base),
                                         num_rows * sizeof(int64_t));
                    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ int32_t*>(slot_ids),
                                         reinterpret_cast<__gm__ int32_t*>(slots + row_base),
                                         num_rows * sizeof(int64_t));
                    notify<PIPE_MTE2, PIPE_S>(kMetadataFull);
                    wait<PIPE_MTE2, PIPE_S>(kMetadataFull);
                    for (uint32_t row_idx = 0; row_idx < num_rows; ++ row_idx) {
                        const uint64_t position = position_ids[row_idx];
                        const bool valid = uint64_t(slot_ids[row_idx]) < num_slots and position < num_positions;
                        asc_copy_gm2ub_align(Layout::kCosSin.ptr() + row_idx * kRopeDim,
                                            cos_sin + (valid ? position : 0) * kRopeDim,
                                            kRopeDim * sizeof(float));
                    }
                }
            };

            // Preload normalization weights, RoPE tables and first Q weight block before QKV arrives
            const uint32_t num_rows_per_core = ceil_div(kSingleMBlock ? shape_m : BLOCK_M, kNumAICores);
            const uint32_t first_row = core_idx * num_rows_per_core;
            if (first_row < shape_m) {
                asc_copy_gm2ub_align(Layout::kNormWeight.ptr(), kIsQ ? qw : kw, kLatentDim * sizeof(bfloat16_t));
                load_rope(first_row, min(num_rows_per_core, shape_m - first_row));
            }
            prestage_q_weight<BLOCK_M, BLOCK_N, kL2CtrlB>(gm_b.ptr(), core_idx, subblock_idx);

            // Transform QKV activations once every AIC finishes its stores
            wait_intra_block(PIPE_MTE2, subblock_idx, kQKVReadyEvent);
            if (first_row >= shape_m) {
                if constexpr (kIsQ)
                    set_intra_block(PIPE_MTE3, subblock_idx, kQFirstReadyEvent);
                prefetch_q_weight<BLOCK_N, kL2CtrlB>(gm_b.ptr(), core_idx, subblock_idx);
            }

            for (uint32_t row_base = first_row; row_base < shape_m; row_base += kNumAICores * num_rows_per_core) {
                const uint32_t num_rows = min(num_rows_per_core, shape_m - row_base);
                if (not kSingleMBlock and row_base > first_row)
                    load_rope(row_base, num_rows);

                // Load QKV activations and overlap second-block weight prefetch
                copy_gm_to_ub(Layout::kInput, qkv + uint64_t(row_base) * kQKVDim + (kIsQ ? 0 : kQLoraDim), num_rows,
                              kLatentDim * sizeof(bfloat16_t), kQKVDim * sizeof(bfloat16_t), kLatentDim * sizeof(bfloat16_t));
                notify<PIPE_MTE2, PIPE_V>(kTransformFull);
                if (row_base == first_row)
                    prefetch_q_weight<BLOCK_N, kL2CtrlB>(gm_b.ptr(), core_idx, subblock_idx);
                wait<PIPE_MTE2, PIPE_V>(kTransformFull);

                // Publish the first Q K-block immediately so AIC overlaps L1A startup with remaining quantization
                if constexpr (kIsQ) {
                    const auto store_q_slice = [&](uint32_t h_begin, uint32_t block_h) __aicore__ {
                        const uint32_t slice_sf_k = block_h / MX_SF_DIVISOR, sf_begin = h_begin / MX_SF_DIVISOR;
                        notify<PIPE_V, PIPE_MTE3>(kTransformDone);
                        wait<PIPE_V, PIPE_MTE3>(kTransformDone);
                        asc_copy_ub2gm_align(qa + uint64_t(h_begin) * shape_m + uint64_t(row_base) * kDataBlockBytes,
                                             Layout::kOutput.ptr() + h_begin * (num_rows | 1),
                                             block_h / kDataBlockBytes, num_rows * kDataBlockBytes,
                                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                             uint64_t(shape_m) * kDataBlockBytes, (num_rows | 1) * kDataBlockBytes);
                        asc_copy_ub2gm_align(qa_sf + uint64_t(sf_begin) * shape_m + uint64_t(row_base) * slice_sf_k,
                                             reinterpret_cast<__ubuf__ int16_t*>(Layout::kSF.ptr() + kNumRows * sf_begin), 1,
                                             num_rows * slice_sf_k * sizeof(int16_t), asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 0, 0);
                    };
                    vf_transform<true, 0, BLOCK_K>(num_rows, eps);
                    store_q_slice(0, BLOCK_K);
                    if (row_base == first_row)
                        set_intra_block(PIPE_MTE3, subblock_idx, kQFirstReadyEvent);
                    vf_transform<true, BLOCK_K>(num_rows, eps);
                    store_q_slice(BLOCK_K, kQLoraDim - BLOCK_K);
                } else {
                    vf_transform<false>(num_rows, eps);
                    notify<PIPE_V, PIPE_MTE3>(kTransformDone);
                    wait<PIPE_V, PIPE_MTE3>(kTransformDone);
                    for (uint32_t row_idx = 0; row_idx < num_rows; ++ row_idx) {
                        const uint64_t slot_idx = slot_ids[row_idx];
                        if (slot_idx < num_slots and uint64_t(position_ids[row_idx]) < num_positions) {
                            const uint64_t offset_bytes = uint64_t(slot_idx / cache_block_size) * cache_page_stride_bytes +
                                                          uint64_t(slot_idx % cache_block_size) * kKVCacheSlotBytes;
                            copy_ub_to_gm(cache + offset_bytes, reinterpret_cast<__ubuf__ uint8_t*>(Layout::kOutput.ptr() + row_idx * kOutputStride),
                                          1, kKVCacheSlotBytes, kKVCacheSlotBytes);
                        }
                    }
                }
                notify<PIPE_MTE3, PIPE_MTE2>(kStoresDone);
                wait<PIPE_MTE3, PIPE_MTE2>(kStoresDone);
            }

            if constexpr (kIsQ)
                set_intra_block(PIPE_MTE3, subblock_idx, kQReadyEvent);
            stage_q_weight<SHAPE_N, BLOCK_M, BLOCK_N, kNumL1Stages, kSingleMBlock, kL2CtrlB>(gm_b.ptr(), shape_m);
        };
        if (subblock_idx == 0)
            run_transform.template operator()<true>();
        else
            run_transform.template operator()<false>();
    }
}

template <uint32_t SHAPE_N, uint32_t BLOCK_M, bool kSingleMBlock>
__global__ __mix__(1, 2) void v41f_qkv_lora_kernel_swa_bf16(QKVLoRAArgs) {
    asc_init();
    const auto& [x, x_sf, wa, wa_sf, qkv, wb, shape_m, eps,
                 qa, qa_sf, wb_sf, q, qw, kw, cos_sin, positions, slots, cache,
                 num_positions, num_slots, cache_block_size, cache_page_stride_bytes] = get_replicated_args<QKVLoRAArgs>();

    // Run QKV down projection and publish intermediate activations
    qkv_projection<BLOCK_M, kSingleMBlock, Major::K>(x, wa, x_sf, wa_sf, qkv, shape_m, kHidden / MX_SF_DIVISOR);

    // Normalize Q/KV, update the cache and run Q up projection
    q_projection<SHAPE_N, BLOCK_M, kSingleMBlock>(
        qa, wb, qa_sf, wb_sf, q, shape_m, qkv, qw, kw, cos_sin, positions, slots, cache,
        num_positions, num_slots, cache_block_size, cache_page_stride_bytes, eps);
}

} // namespace deep_gemm::experimental::swa
#endif
