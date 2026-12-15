#pragma once

#include <deep_gemm/bf16_gemm.hpp>

namespace deep_gemm::m2_prepare {

template <uint32_t kCols, bool kFP4 = false>
__simd_vf__ inline void quantize_rows(__ubuf__ bfloat16_t* input, __ubuf__ uint8_t* output,
                                     __ubuf__ uint16_t* scales) {
    static_assert(kCols % 256 == 0);
    const auto mask = asc_create_mask_b16(PAT_ALL);
    const auto bytes = asc_create_mask_b8(PAT_ALL);
    vector_uint16_t lane, group, zero, nan_exp, magnitude_mask;
    asc_arange(reinterpret_cast<vector_int16_t&>(lane), 0);
    asc_shiftright_scalar(group, lane, 4, mask);
    asc_duplicate_scalar(zero, uint16_t(0));
    asc_duplicate_scalar(nan_exp, uint16_t(255));
    asc_duplicate_scalar(magnitude_mask, uint16_t(0x7fff));
    // Eight independent MX32 groups per vector. Packed exponent bytes stay in token order.
    #pragma unroll 1
    for (uint32_t offset = 0; offset < kCols; offset += 256) {
        vector_bfloat16_t even, odd, inverse, inv_table;
        vector_uint16_t lo, hi, maxima, exponents, sf_index;
        vector_bool exceptional;
        asc_loadalign_deintlv(even, odd, input + offset);
        asc_and(lo, reinterpret_cast<vector_uint16_t&>(even), magnitude_mask, mask);
        asc_and(hi, reinterpret_cast<vector_uint16_t&>(odd), magnitude_mask, mask);
        asc_max(maxima, lo, hi, mask);
        asc_reduce_max_datablock(maxima, maxima, mask);
        // CANN scale_alg=0 for E2M1, scale_alg=1 for E4M3.
        constexpr uint16_t bias = kFP4 ? (2 << 7) : (8 << 7) - 31;
        asc_max_scalar(exponents, maxima, bias, mask);
        asc_add_scalar(exponents, exponents, uint16_t(-bias), mask);
        asc_shiftright_scalar(exponents, exponents, 7, mask);
        asc_ge_scalar(exceptional, maxima, uint16_t(0x7f80), mask);
        asc_select(exponents, nan_exp, exponents, exceptional);
        vector_uint8_t sf;
        asc_pack_to_low(sf, exponents);
        asc_add_scalar(sf_index, lane, uint16_t(offset / 64), mask);
        asc_scatter(scales, reinterpret_cast<vector_uint16_t&>(sf), sf_index, asc_create_mask_b16(PAT_VL4));
        math::get_ue8m0_sf_inv(inv_table, exponents);
        if constexpr (kFP4) {
            // DynamicMxQuantV3 scale_alg=0 flushes MX groups below the E2M1 range.
            asc_eq_scalar(exceptional, exponents, uint16_t(0), mask);
            auto& inverse_bits = reinterpret_cast<vector_uint16_t&>(inv_table);
            asc_select(inverse_bits, zero, inverse_bits, exceptional);
        }
        asc_gather(inverse, inv_table, group);
        asc_mul(even, even, inverse, mask);
        asc_mul(odd, odd, inverse, mask);
        vector_uint16_t selected;
        asc_gather(selected, exponents, group);
        asc_eq_scalar(exceptional, selected, uint16_t(255), mask);
        asc_select(lo, zero, reinterpret_cast<vector_uint16_t&>(even), exceptional);
        asc_select(hi, zero, reinterpret_cast<vector_uint16_t&>(odd), exceptional);
        if constexpr (kFP4) {
            // Undo the deinterleaved load before packing adjacent low/high nibbles.
            vector_uint16_t halves[2];
            asc_intlv(halves[0], halves[1], lo, hi);
            const auto pairs = asc_create_mask_b32(PAT_ALL);
            #pragma unroll
            for (uint32_t part = 0; part < 2; ++part) {
                vector_fp4x2_e2m1_t packed;
                asc_bfloat162e2m1x2_rn(packed, reinterpret_cast<vector_bfloat16_t&>(halves[part]),
                                       pairs, ASC_DISPERSE_FIRST_QUARTER);
                asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(output + offset / 2 + part * 64),
                                            reinterpret_cast<vector_uint32_t&>(packed), pairs);
            }
        } else {
            vector_float y[4];
            asc_bfloat162float(y[0], reinterpret_cast<vector_bfloat16_t&>(lo), mask);
            asc_bfloat162float(y[1], reinterpret_cast<vector_bfloat16_t&>(hi), mask);
            asc_bfloat162float_v2(y[2], reinterpret_cast<vector_bfloat16_t&>(lo), mask);
            asc_bfloat162float_v2(y[3], reinterpret_cast<vector_bfloat16_t&>(hi), mask);
            vector_fp8_e4m3fn_t fp8[4];
            asc_float2e4m3_rn_sat(fp8[0], y[0], bytes);
            asc_float2e4m3_rn_sat_v2(fp8[1], y[1], bytes);
            asc_float2e4m3_rn_sat_v3(fp8[2], y[2], bytes);
            asc_float2e4m3_rn_sat_v4(fp8[3], y[3], bytes);
            auto& packed = reinterpret_cast<vector_uint8_t(&)[4]>(fp8);
            vector_uint8_t result;
            asc_or(result, packed[0], packed[1], bytes);
            asc_or(result, result, packed[2], bytes);
            asc_or(result, result, packed[3], bytes);
            asc_storealign(output + offset, result, bytes);
        }
    }
}


// Cube writes the BF16 projection into the storage later used by combine.
template <bool kFullRow>
struct PrepareInputs {
    uintptr_t shared, shared_sf, routed, routed_sf;

    __aicore__ void publish_cube_output() const {
        asc_sync_inter_arrive(PIPE_FIX, 0);
        asc_sync_inter_wait(PIPE_FIX, 0);
        set_intra_block(PIPE_FIX, 0, 0);
        set_intra_block(PIPE_FIX, 1, 0);
    }

    template <uint32_t kWidth, uint32_t kCols, bool kFP4 = false>
    static __aicore__ void quantize_input(gm_ptr<bfloat16_t> x, uintptr_t data, uintptr_t sf,
                                         uint32_t rows, uint32_t aiv, uint32_t num_aivs) {
        static_assert(kWidth % kCols == 0);
        constexpr uint32_t buffers = kFullRow ? 2 : 1;
        constexpr ub_ptr<bfloat16_t> input(1, kCols);
        constexpr uint32_t kBytes = kFP4 ? kCols / 2 : kCols;
        constexpr ub_ptr<uint8_t> output(1, kBytes, input.offset(buffers));
        constexpr ub_ptr<uint16_t> scales(1, aligned(kCols / 64, 16u), output.offset(buffers));
        static_assert(scales.offset(buffers) + 1024 <= UBSizeBytes);
        uint32_t iteration = 0;
        for (uint32_t tile = aiv; tile < rows * (kWidth / kCols); tile += num_aivs, ++iteration) {
            const auto slot = iteration % buffers;
            const auto event = kFullRow ? static_cast<event_t>(4 + slot) : EVENT_ID7;
            // Wait for the preceding store only when its UB slot is about to be reused.
            if constexpr (kFullRow) {
                if (iteration >= buffers) asc_sync_wait(PIPE_MTE3, PIPE_MTE2, event);
            }
            copy_gm_to_ub(input[slot], x.ptr() + tile * kCols, 1, kCols * 2, kCols * 2, kCols * 2);
            asc_sync_notify(PIPE_MTE2, PIPE_V, event);
            asc_sync_wait(PIPE_MTE2, PIPE_V, event);
            quantize_rows<kCols, kFP4>(input[slot].ptr(), output[slot].ptr(), scales[slot].ptr());
            asc_sync_notify(PIPE_V, PIPE_MTE3, event);
            asc_sync_wait(PIPE_V, PIPE_MTE3, event);
            copy_ub_to_gm(reinterpret_cast<__gm__ uint8_t*>(data) + tile * kBytes, output[slot].ptr(), 1, kBytes, kBytes);
            copy_ub_to_gm(reinterpret_cast<__gm__ uint16_t*>(sf) + tile * (kCols / 64), scales[slot].ptr(), 1, kCols / 64, kCols / 32);
            asc_sync_notify(PIPE_MTE3, PIPE_MTE2, event);
            if constexpr (!kFullRow) asc_sync_wait(PIPE_MTE3, PIPE_MTE2, event);
        }
        if constexpr (kFullRow) {
            if (iteration) asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
            if (iteration > 1) asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
        }
    }

    __aicore__ void prepare_inputs(gm_ptr<bfloat16_t> x, gm_ptr<bfloat16_t> projected,
                                   uint32_t rows, uint32_t core, uint32_t cores) const {
        const uint32_t sub = asc_get_sub_block_id(), aiv = core * 2 + sub;
        quantize_input<3072, kFullRow ? 3072 : 1024>(x, shared, shared_sf, rows, aiv, 2 * cores);
        wait_intra_block(PIPE_MTE2, sub, 0);
        quantize_input<1536, kFullRow ? 1536 : 768>(projected, routed, routed_sf, rows, aiv, 2 * cores);
    }
};

} // namespace deep_gemm::m2_prepare
