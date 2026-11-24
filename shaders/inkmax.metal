// ============================================================================
// inkmax.metal — Fused Metal 3.2 / Metal 4 Kernels for Inkling 2 Mini & DSpark
// Target: Apple M5 Ultra (64 GPU cores, native bfloat16 & simdgroup_bfloat8x8)
// ============================================================================
//
// Kernel Catalog & Buffer ABI Summary:
//
// 1. ink_embed_lookup_norm      [0] token_ids(i32*) [1] embed_w(u32*) [2] scales(bf16*)
//                               [3] biases(bf16*) [4] norm_w(bf16*) [5] out_h(bf16*) [6] InkEmbedParams
//                               Grid: (L, 1, 1), TG: (256, 1, 1)
//
// 2. ink_unit_rms               [0] x_in(bf16*|f32*) [1] out_f32(f32*) [2] InkRmsNormParams
//                               Grid: (rows, 1, 1), TG: (256, 1, 1)
//
// 3. ink_rms_norm_bf16          [0] x_in(bf16*|f32*) [1] norm_w(bf16*) [2] out_bf16(bf16*) [3] InkRmsNormParams
//                               Grid: (rows, 1, 1), TG: (256, 1, 1) (or 32/128 for dim=128)
//
// 4. ink_attn_res_mix           [0] blocks_buf(f32* [n_blocks, block_stride]) [1] partial_n(f32* [L, 2304])
//                               [2] query(f32* [Q, 2304]) [3] out_mix(f32* [L, Q, 2304]) [4] InkAttnResParams
//                               Grid: (L, 1, 1), TG: (256, 1, 1)
//
// 5. ink_loop_gate              [0] x_in(f32* [L, 1, 2304] if params._pad0==1 (in_is_shared), else [L, count, 2304])
//                               [1] messages(f32* [L, 4, 2304])
//                               [2] loop_down(f32* [4, 2, 2304, 64])
//                               [3] loop_gain_forget(f32* [4, 64, 4608])
//                               [4] out(f32* [L, count, 2304])
//                               [5] InkLoopGateParams (_pad0 = in_is_shared: 1 for sliding Q=1->3, 0 otherwise)
//                               Grid: (L, count, 1) or (L * count, 1, 1), TG: (256, 1, 1)
//
// 6. ink_qmm                    [0] x(bf16* [M, K]) [1] w(void*) [2] scales(void*) [3] biases(void*)
//                               [4] y(bf16* [M, N]) [5] InkGemmParams (modes: 0=bf16, 1=f32, 2=q8_gs64, 3=q4_gs64, 4=nvfp4_gs16)
//                               Decode/Verify (rows<=8): Grid ((N+31)/32, 1, 1), TG (128 or 256, 1, 1)
//                               Prefill (rows>8):        Grid ((N+31)/32, (M+31)/32, 1), TG (128, 1, 1)
//                               (Adaptive to any grid_tgs via [[threadgroups_per_grid]]!)
//
// 7. ink_window_pack            [0] x_in(void*) [1] state_in(f32* [3, C]) [2] window_out(f32* [L+3, C]) [3] InkConvParams
//                               (params._pad1 == 1 if x_in is f32*, else bf16*; also ink_window_pack_f32)
//                               Grid: ((C+255)/256, L+3, 1), TG: (256, 1, 1)
//    ink_short_conv             [0] x_in(bf16*) [1] conv_w(bf16* [C, 4]) [2] conv_state_inout(f32* [3, C])
//    ink_short_conv_f32         [3] residual_in(bf16* for short_conv unless _pad0==1; f32* for short_conv_f32)
//    ink_dynamic_conv           [4] out(bf16*|f32*) [5] verify_window(f32* [L+3, C]) [6] InkConvParams
//                               L<=16 fused 1-launch: Grid ((C+255)/256, 1, 1), TG (256, 1, 1)
//                               L>16 2-step prefill:  ink_window_pack then Grid ((C+255)/256, L, 1), TG (256, 1, 1)
//
// 8. ink_qkv_prep               [0] q_src(bf16*) [1] k_conv_out(bf16* [L, 1024]) [2] v_conv_out(f32* [L, 1024])
//                               [3] q_scale(bf16* [24, 128]) [4] r_scale(bf16* [24, 16])
//                               [5] q_out(bf16* [L, 24, 128]) [6] r_out(bf16* [L, 24, 16])
//                               [7] k_cache(void*) [8] v_cache(void*) [9] kv_scales(bf16*) [10] InkQkvPrepParams
//                               kv_scales layout: kv_mode==1 (Q8): [kv_cap, 16] bf16 (0..7 K, 8..15 V);
//                                                 kv_mode==2 (Q4): [kv_cap, 64] bf16 (0..31 K gs32, 32..63 V gs32)
//                               Grid: (3, L, 1) or (L, 1, 1), TG: (256, 1, 1)
//
// 9. ink_banded_attention       [0] q(bf16* [L, 24, 128]) [1] r(bf16* [L, 24, 16]) [2] rel_proj(bf16* [16, 1024])
//                               [3] gate_sink_src(bf16*) [4] k_cache(void*) [5] v_cache(void*)
//                               [6] kv_scales(bf16*) [7] attn_out(bf16* [L, 3072]) [8] InkAttnParams
//                               Decode/Verify: Grid (24, L, 1) or (L, 24, 1), TG (256, 1, 1)
//                               Prefill (BF16): Grid ((L+31)/32, 24, 1), TG (128, 1, 1) (or (24, L, 1))
//
// 10. ink_moe_route             [0] x_norm(bf16* [L, 2304]) [1] router_w(f32* [128, 2304]) [2] router_bias(f32* [128])
//                               [3] topk_idx(u32* [L, 8]) [4] topk_weights(f32* [L, 8]) [5] InkMoeParams
//                               Grid: (L, 1, 1), TG: (256, 1, 1)
//     ink_moe_w13_act           [0] x_norm(bf16* [L, 2304]) [1] topk_idx(u32* [L, 8]) [2] w13_weight(u32* [128, 2304, 288])
//                               [3] w13_scales(void*) [4] w13_biases(bf16*) [5] w13_global_scale(f32* [128])
//                               [6] act_out(bf16* [L, 8, 1152]) [7] InkMoeParams
//                               Grid: (36, L * 8, 1), TG: (256, 1, 1) (auto-coalesces shared experts across L<=8!)
//     ink_moe_w2_reduce         [0] act_in(bf16* [L, 8, 1152]) [1] topk_idx(u32* [L, 8]) [2] topk_weights(f32* [L, 8])
//                               [3] w2_weight(u32* [128, 2304, 144]) [4] w2_scales(void*) [5] w2_biases(bf16*)
//                               [6] w2_global_scale(f32* [128]) [7] mlp_out_f32(f32* [L, 2304]) [8] InkMoeParams
//                               Grid: (36, 1, 1) for L<=8 (or (36, L, 1)), TG: (256, 1, 1)
//
// 11. ink_logit_softcap         [0] raw_logits(bf16* [L, V]) [1] out_logits_f32(f32* [L, V]) [2] InkLogitParams
//     ink_argmax_rows           [0] logits_f32(f32* [L, V]) [1] out_tokens(u32* [L]) [2] InkLogitParams
//     ink_logit_softcap_argmax  [0] raw_logits(bf16* [L, V]) [1] out_tokens(u32* [L]) [2] InkLogitParams
//
// 12. DSpark Helper Kernels:
//     ink_dspark_mix_rmsnorm, ink_rope_qk / ink_rope_inplace, ink_swiglu_bf16 / ink_swiglu_mul,
//     ink_dspark_attention, ink_dspark_embed_block, ink_residual_add_bf16,
//     ink_dspark_markov_7steps, ink_dspark_markov_step,
//     ink_dspark_markov_rnn, ink_dspark_markov_gate, ink_dspark_markov_score_tile, ink_dspark_markov_select
// ============================================================================

#include "../src/kernel_abi.h"
#include <metal_simdgroup_matrix>

using namespace metal;

// ----------------------------------------------------------------------------
// Constants & Numerics Helpers
// ----------------------------------------------------------------------------

constant float k_nvfp4_lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline float decode_nvfp4_e2m1(uint nib) {
    const uint m2 = (0xC8643210u >> ((nib & 7u) * 4u)) & 0xFu;
    const float mag = float(m2) * 0.5f;
    return (nib & 8u) ? -mag : mag;
}

inline float safe_tanh(float x) {
    if (metal::abs(x) >= 12.0f) {
        return metal::copysign(1.0f, x);
    }
    return precise::tanh(x);
}

inline float safe_sigmoid(float x) {
    if (x >= 20.0f) return 1.0f;
    if (x <= -90.0f) return 0.0f;
    return 1.0f / (1.0f + metal::exp(-x));
}

// Pure bitwise IEEE-754 FP8 E4M3 -> FP32 decoder (replaces 2x metal::ldexp calls!):
inline float decode_fp8_e4m3(uint8_t u) {
    const uint32_t ub = uint32_t(u);
    const uint32_t mag7 = ub & 0x7Fu;
    if (mag7 == 0x7Fu) return 0.0f;
    const uint32_t sign_bit = (ub & 0x80u) << 24;
    const float mag = ((mag7 >> 3) == 0u)
        ? (float(mag7) * 0.001953125f)
        : as_type<float>((mag7 + (120u << 3)) << 20);
    return as_type<float>(as_type<uint32_t>(mag) | sign_bit);
}

inline float tg_reduce_sum(
    float val,
    uint lane,
    uint sg,
    uint num_sgs,
    threadgroup float* s_red
) {
    float s = simd_sum(val);
    if (num_sgs <= 1u) {
        return s;
    }
    if (lane == 0u) {
        s_red[sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = (lane < num_sgs) ? s_red[lane] : 0.0f;
    total = simd_sum(total);
    return total;
}

// ============================================================================
// 1. ink_embed_lookup_norm
// ============================================================================

kernel void ink_embed_lookup_norm(
    const device int32_t* token_ids    [[buffer(0)]],
    const device uint32_t* embed_w     [[buffer(1)]],
    const device bfloat* embed_scales  [[buffer(2)]],
    const device bfloat* embed_biases  [[buffer(3)]],
    const device bfloat* norm_w        [[buffer(4)]],
    device bfloat* out_h               [[buffer(5)]],
    constant InkEmbedParams& params    [[buffer(6)]],
    uint3 tg_pos                       [[threadgroup_position_in_grid]],
    uint3 tid_vec                      [[thread_position_in_threadgroup]],
    uint3 tg_size                      [[threads_per_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_pos.x;
    if (row >= params.L) return;

    const uint tid = tid_vec.x;
    const uint nt = tg_size.x;
    const uint num_sgs = (nt + 31u) >> 5;
    const uint H = params.hidden;
    const uint tok = uint(token_ids[row]);

    const size_t w_row_base = size_t(tok) * size_t(H >> 2);
    const size_t sb_row_base = size_t(tok) * size_t(H >> 6);
    const size_t out_row_base = size_t(row) * size_t(H);

    threadgroup float s_red[32];

    if (H == 2304u && nt == 256u) {
        bfloat vals[9];
        float sum_sq = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            const uint c = tid + 256u * j;
            const uint32_t packed = embed_w[w_row_base + (c >> 2)];
            const uint32_t code = (packed >> ((c & 3u) * 8u)) & 0xFFu;
            const uint g = c >> 6;
            const float sc = float(embed_scales[sb_row_base + g]);
            const float bi = float(embed_biases[sb_row_base + g]);
            const bfloat v_bf = bfloat(sc * float(code) + bi);
            vals[j] = v_bf;
            const float vf = float(v_bf);
            sum_sq += vf * vf;
        }
        const float total_sq = tg_reduce_sum(sum_sq, lane, sg, num_sgs, s_red);
        const float inv_rms = metal::rsqrt(total_sq * (1.0f / 2304.0f) + params.eps);
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            const uint c = tid + 256u * j;
            out_h[out_row_base + c] = bfloat(float(vals[j]) * inv_rms) * norm_w[c];
        }
    } else {
        float sum_sq = 0.0f;
        for (uint c = tid; c < H; c += nt) {
            const uint32_t packed = embed_w[w_row_base + (c >> 2)];
            const uint32_t code = (packed >> ((c & 3u) * 8u)) & 0xFFu;
            const uint g = c >> 6;
            const float sc = float(embed_scales[sb_row_base + g]);
            const float bi = float(embed_biases[sb_row_base + g]);
            const float vf = float(bfloat(sc * float(code) + bi));
            sum_sq += vf * vf;
        }
        const float total_sq = tg_reduce_sum(sum_sq, lane, sg, num_sgs, s_red);
        const float inv_rms = metal::rsqrt(total_sq / float(H) + params.eps);
        for (uint c = tid; c < H; c += nt) {
            const uint32_t packed = embed_w[w_row_base + (c >> 2)];
            const uint32_t code = (packed >> ((c & 3u) * 8u)) & 0xFFu;
            const uint g = c >> 6;
            const float sc = float(embed_scales[sb_row_base + g]);
            const float bi = float(embed_biases[sb_row_base + g]);
            const bfloat v_bf = bfloat(sc * float(code) + bi);
            out_h[out_row_base + c] = bfloat(float(v_bf) * inv_rms) * norm_w[c];
        }
    }
}

// ============================================================================
// 2. ink_unit_rms
// ============================================================================

kernel void ink_unit_rms(
    const device void* x_in            [[buffer(0)]],
    device float* out_f32              [[buffer(1)]],
    constant InkRmsNormParams& params  [[buffer(2)]],
    uint3 tg_pos                       [[threadgroup_position_in_grid]],
    uint3 tid_vec                      [[thread_position_in_threadgroup]],
    uint3 tg_size                      [[threads_per_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_pos.x;
    if (row >= params.rows) return;

    const uint tid = tid_vec.x;
    const uint nt = tg_size.x;
    const uint num_sgs = (nt + 31u) >> 5;
    const uint D = params.dim;
    const size_t base = size_t(row) * size_t(D);

    threadgroup float s_red[32];

    if (D == 2304u && nt == 256u) {
        float xr[9];
        float sum_sq = 0.0f;
        if (params.input_is_f32 != 0u) {
            const device float* xp = (const device float*)x_in + base;
            #pragma unroll
            for (uint j = 0; j < 9u; ++j) {
                const float v = xp[tid + 256u * j];
                xr[j] = v;
                sum_sq += v * v;
            }
        } else {
            const device bfloat* xp = (const device bfloat*)x_in + base;
            #pragma unroll
            for (uint j = 0; j < 9u; ++j) {
                const float v = float(xp[tid + 256u * j]);
                xr[j] = v;
                sum_sq += v * v;
            }
        }
        const float total_sq = tg_reduce_sum(sum_sq, lane, sg, num_sgs, s_red);
        const float inv_rms = metal::rsqrt(total_sq * (1.0f / 2304.0f) + params.eps);
        device float* op = out_f32 + base;
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            op[tid + 256u * j] = xr[j] * inv_rms;
        }
    } else {
        float sum_sq = 0.0f;
        if (params.input_is_f32 != 0u) {
            const device float* xp = (const device float*)x_in + base;
            for (uint d = tid; d < D; d += nt) {
                const float v = xp[d];
                sum_sq += v * v;
            }
            const float total_sq = tg_reduce_sum(sum_sq, lane, sg, num_sgs, s_red);
            const float inv_rms = metal::rsqrt(total_sq / float(D) + params.eps);
            for (uint d = tid; d < D; d += nt) {
                out_f32[base + d] = xp[d] * inv_rms;
            }
        } else {
            const device bfloat* xp = (const device bfloat*)x_in + base;
            for (uint d = tid; d < D; d += nt) {
                const float v = float(xp[d]);
                sum_sq += v * v;
            }
            const float total_sq = tg_reduce_sum(sum_sq, lane, sg, num_sgs, s_red);
            const float inv_rms = metal::rsqrt(total_sq / float(D) + params.eps);
            for (uint d = tid; d < D; d += nt) {
                out_f32[base + d] = float(xp[d]) * inv_rms;
            }
        }
    }
}

// ============================================================================
// 3. ink_rms_norm_bf16
// ============================================================================

kernel void ink_rms_norm_bf16(
    const device void* x_in            [[buffer(0)]],
    const device bfloat* norm_w        [[buffer(1)]],
    device bfloat* out_bf16            [[buffer(2)]],
    constant InkRmsNormParams& params  [[buffer(3)]],
    uint3 tg_pos                       [[threadgroup_position_in_grid]],
    uint3 tid_vec                      [[thread_position_in_threadgroup]],
    uint3 tg_size                      [[threads_per_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_pos.x;
    if (row >= params.rows) return;

    const uint tid = tid_vec.x;
    const uint nt = tg_size.x;
    const uint num_sgs = (nt + 31u) >> 5;
    const uint D = params.dim;
    const uint in_st = (params.in_stride > 0u) ? params.in_stride : D;
    const size_t in_base = size_t(row) * size_t(in_st) + size_t(params.in_offset);
    const size_t out_base = size_t(row) * size_t(D);

    threadgroup float s_red[32];

    if (D == 2304u && nt == 256u) {
        float xr[9];
        float sum_sq = 0.0f;
        if (params.input_is_f32 != 0u) {
            const device float* xp = (const device float*)x_in + in_base;
            #pragma unroll
            for (uint j = 0; j < 9u; ++j) {
                const float v = xp[tid + 256u * j];
                xr[j] = v;
                sum_sq += v * v;
            }
            const float total_sq = tg_reduce_sum(sum_sq, lane, sg, num_sgs, s_red);
            const float inv_rms = metal::rsqrt(total_sq * (1.0f / 2304.0f) + params.eps);
            device bfloat* op = out_bf16 + out_base;
            #pragma unroll
            for (uint j = 0; j < 9u; ++j) {
                const uint c = tid + 256u * j;
                op[c] = bfloat(xr[j] * inv_rms * float(norm_w[c]));
            }
        } else {
            const device bfloat* xp = (const device bfloat*)x_in + in_base;
            #pragma unroll
            for (uint j = 0; j < 9u; ++j) {
                const float v = float(xp[tid + 256u * j]);
                xr[j] = v;
                sum_sq += v * v;
            }
            const float total_sq = tg_reduce_sum(sum_sq, lane, sg, num_sgs, s_red);
            const float inv_rms = metal::rsqrt(total_sq * (1.0f / 2304.0f) + params.eps);
            device bfloat* op = out_bf16 + out_base;
            #pragma unroll
            for (uint j = 0; j < 9u; ++j) {
                const uint c = tid + 256u * j;
                op[c] = bfloat(xr[j] * inv_rms) * norm_w[c];
            }
        }
    } else {
        float sum_sq = 0.0f;
        if (params.input_is_f32 != 0u) {
            const device float* xp = (const device float*)x_in + in_base;
            for (uint d = tid; d < D; d += nt) {
                const float v = xp[d];
                sum_sq += v * v;
            }
            const float total_sq = tg_reduce_sum(sum_sq, lane, sg, num_sgs, s_red);
            const float inv_rms = metal::rsqrt(total_sq / float(D) + params.eps);
            for (uint d = tid; d < D; d += nt) {
                out_bf16[out_base + d] = bfloat(xp[d] * inv_rms * float(norm_w[d]));
            }
        } else {
            const device bfloat* xp = (const device bfloat*)x_in + in_base;
            for (uint d = tid; d < D; d += nt) {
                const float v = float(xp[d]);
                sum_sq += v * v;
            }
            const float total_sq = tg_reduce_sum(sum_sq, lane, sg, num_sgs, s_red);
            const float inv_rms = metal::rsqrt(total_sq / float(D) + params.eps);
            for (uint d = tid; d < D; d += nt) {
                out_bf16[out_base + d] = bfloat(float(xp[d]) * inv_rms) * norm_w[d];
            }
        }
    }
}

// ============================================================================
// 4. ink_attn_res_mix — Single-Pass Register-Cached Depth Attention
// ============================================================================

kernel void ink_attn_res_mix(
    const device float* blocks_buf     [[buffer(0)]],
    const device float* partial_n      [[buffer(1)]],
    const device float* query          [[buffer(2)]],
    device float* out_mix              [[buffer(3)]],
    constant InkAttnResParams& params  [[buffer(4)]],
    uint3 tg_pos                       [[threadgroup_position_in_grid]],
    uint3 tid_vec                      [[thread_position_in_threadgroup]],
    uint3 tg_size                      [[threads_per_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_pos.x;
    if (row >= params.rows) return;

    const uint tid = tid_vec.x;
    const uint nt = tg_size.x;
    const uint num_sgs = (nt + 31u) >> 5;
    const uint H = params.hidden;
    const uint NB = params.n_blocks;
    const uint NS = NB + 1u; // up to 7..8 sources
    const uint Q = params.n_queries; // 1, 3, or 4
    const size_t row_off = size_t(row) * size_t(H);

    // Fast path for NB == 0 (only partial_n -> softmax weight is identically 1.0f)
    if (NB == 0u) {
        const device float* pp = partial_n + row_off;
        for (uint h = tid; h < H; h += nt) {
            const float pv = pp[h];
            for (uint qi = 0; qi < Q; ++qi) {
                out_mix[(size_t(row) * size_t(Q) + qi) * size_t(H) + h] = pv;
            }
        }
        return;
    }

    threadgroup float red[32][32]; // [NS*Q <= 32][num_sgs <= 32]
    float acc[32];
    const uint nsq = NS * Q;
    for (uint i = 0; i < nsq; ++i) {
        acc[i] = 0.0f;
    }

    if (H == 2304u && nt == 256u && NS <= 8u && Q <= 4u) {
        float s_reg[8][9];
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            const uint h = tid + 256u * j;
            for (uint b = 0; b < NB; ++b) {
                s_reg[b][j] = blocks_buf[size_t(b) * size_t(params.block_stride) + row_off + h];
            }
            s_reg[NB][j] = partial_n[row_off + h];

            for (uint qi = 0; qi < Q; ++qi) {
                const float qv = query[qi * 2304u + h];
                for (uint n = 0; n < NS; ++n) {
                    acc[n * Q + qi] += s_reg[n][j] * qv;
                }
            }
        }

        for (uint i = 0; i < nsq; ++i) {
            const float v = simd_sum(acc[i]);
            if (lane == 0u) {
                red[i][sg] = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float w[32];
        for (uint i = 0; i < nsq; ++i) {
            float t = 0.0f;
            #pragma unroll
            for (uint j = 0; j < 8u; ++j) {
                t += red[i][j];
            }
            w[i] = t * params.scale;
        }

        for (uint qi = 0; qi < Q; ++qi) {
            float m = -INFINITY;
            for (uint n = 0; n < NS; ++n) {
                m = max(m, w[n * Q + qi]);
            }
            float z = 0.0f;
            for (uint n = 0; n < NS; ++n) {
                const float e = metal::exp(w[n * Q + qi] - m);
                w[n * Q + qi] = e;
                z += e;
            }
            const float inv_z = 1.0f / z;
            for (uint n = 0; n < NS; ++n) {
                w[n * Q + qi] *= inv_z;
            }
        }

        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            const uint h = tid + 256u * j;
            for (uint qi = 0; qi < Q; ++qi) {
                float mix_val = 0.0f;
                for (uint n = 0; n < NS; ++n) {
                    mix_val += w[n * Q + qi] * s_reg[n][j];
                }
                out_mix[(size_t(row) * size_t(Q) + qi) * 2304ul + h] = mix_val;
            }
        }
    } else {
        for (uint h = tid; h < H; h += nt) {
            float sv[8];
            for (uint b = 0; b < NB; ++b) {
                sv[b] = blocks_buf[size_t(b) * size_t(params.block_stride) + row_off + h];
            }
            sv[NB] = partial_n[row_off + h];
            for (uint qi = 0; qi < Q; ++qi) {
                const float qv = query[qi * H + h];
                for (uint n = 0; n < NS; ++n) {
                    acc[n * Q + qi] += sv[n] * qv;
                }
            }
        }

        for (uint i = 0; i < nsq; ++i) {
            const float v = simd_sum(acc[i]);
            if (lane == 0u) red[i][sg] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float w[32];
        for (uint i = 0; i < nsq; ++i) {
            float t = 0.0f;
            for (uint j = 0; j < num_sgs; ++j) t += red[i][j];
            w[i] = t * params.scale;
        }
        for (uint qi = 0; qi < Q; ++qi) {
            float m = -INFINITY;
            for (uint n = 0; n < NS; ++n) m = max(m, w[n * Q + qi]);
            float z = 0.0f;
            for (uint n = 0; n < NS; ++n) {
                w[n * Q + qi] = metal::exp(w[n * Q + qi] - m);
                z += w[n * Q + qi];
            }
            for (uint n = 0; n < NS; ++n) w[n * Q + qi] /= z;
        }
        for (uint h = tid; h < H; h += nt) {
            float sv[8];
            for (uint b = 0; b < NB; ++b) {
                sv[b] = blocks_buf[size_t(b) * size_t(params.block_stride) + row_off + h];
            }
            sv[NB] = partial_n[row_off + h];
            for (uint qi = 0; qi < Q; ++qi) {
                float mix_val = 0.0f;
                for (uint n = 0; n < NS; ++n) mix_val += w[n * Q + qi] * sv[n];
                out_mix[(size_t(row) * size_t(Q) + qi) * size_t(H) + h] = mix_val;
            }
        }
    }
}

// ============================================================================
// 5. ink_loop_gate — 100% SRAM-Fused Loop Message Controller
//    x_in: [L, 1, 2304] if params._pad0 == 1 (in_is_shared), else [L, count, 2304]
//    messages: [L, 4, 2304]
//    loop_down: [4, 2, 2304, 64]
//    loop_gain_forget: [4, 64, 4608]
//    out: [L, count, 2304]
// ============================================================================

kernel void ink_loop_gate(
    const device float* x_in            [[buffer(0)]],
    const device float* messages        [[buffer(1)]],
    const device float* loop_down       [[buffer(2)]],
    const device float* loop_gain_forget[[buffer(3)]],
    device float* out                   [[buffer(4)]],
    constant InkLoopGateParams& params  [[buffer(5)]],
    uint3 tg_pos                        [[threadgroup_position_in_grid]],
    uint3 tgs_per_grid                  [[threadgroups_per_grid]],
    uint3 tid_vec                       [[thread_position_in_threadgroup]],
    uint3 tg_size                       [[threads_per_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]],
    uint sg                             [[simdgroup_index_in_threadgroup]]
) {
    uint row = 0u;
    uint m = 0u;
    if (params.count > 1u && tgs_per_grid.y == params.count) {
        row = tg_pos.x;
        m = tg_pos.y;
    } else {
        row = tg_pos.x / params.count;
        m = tg_pos.x % params.count;
    }
    if (row >= params.rows || m >= params.count) return;

    const uint tid = tid_vec.x;
    const uint nt = tg_size.x;
    const uint num_sgs = (nt + 31u) >> 5;
    const uint H = params.hidden;   // 2304
    const uint R = params.rank;     // 64
    const uint ctrl = params.ctrl_offset + m;
    const uint msg_slot = params.msg_offset + m;

    const bool in_shared = (params._pad0 == 1u);
    const size_t x_base = in_shared
        ? (size_t(row) * size_t(H))
        : ((size_t(row) * size_t(params.count) + size_t(m)) * size_t(H));
    const size_t msg_base = (size_t(row) * 4ul + size_t(msg_slot)) * size_t(H);
    const size_t out_base = (size_t(row) * size_t(params.count) + size_t(m)) * size_t(H);

    // 18 KB SRAM for normalized BF16-rounded inputs + reduction scratch
    threadgroup float s_ux[2304];
    threadgroup float s_um[2304];
    threadgroup float s_part[4][64];
    threadgroup float s_low[64];

    if (H == 2304u && R == 64u && nt == 256u) {
        float x_orig[9];
        float m_orig[9];
        float sq_x = 0.0f;
        float sq_m = 0.0f;

        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            const uint d = tid + 256u * j;
            const float xv = x_in[x_base + d];
            const float mv = messages[msg_base + d];
            x_orig[j] = xv;
            m_orig[j] = mv;
            sq_x += xv * xv;
            sq_m += mv * mv;
        }

        const float sx_sg = simd_sum(sq_x);
        const float sm_sg = simd_sum(sq_m);
        if (lane == 0u) {
            s_part[0][sg] = sx_sg;
            s_part[1][sg] = sm_sg;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float tot_x = (lane < 8u) ? s_part[0][lane] : 0.0f;
        float tot_m = (lane < 8u) ? s_part[1][lane] : 0.0f;
        tot_x = simd_sum(tot_x);
        tot_m = simd_sum(tot_m);
        const float inv_x = metal::rsqrt(tot_x * (1.0f / 2304.0f) + params.eps);
        const float inv_m = metal::rsqrt(tot_m * (1.0f / 2304.0f) + params.eps);

        // Round unit_rms(x) and unit_rms(msg) to bfloat then float, stage into SRAM
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            const uint d = tid + 256u * j;
            s_ux[d] = float(bfloat(x_orig[j] * inv_x));
            s_um[d] = float(bfloat(m_orig[j] * inv_m));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Stage 2: Coalesced [2304] @ [2304, 64] across 4 groups of 64 threads
        const uint col = tid & 63u;
        const uint k_grp = tid >> 6; // 0..3, each handles 576 rows
        const uint k_start = k_grp * 576u;
        const uint k_end = k_start + 576u;

        const device float* down_x = loop_down + (size_t(ctrl) * 2ul + 0ul) * 2304ul * 64ul + col;
        const device float* down_m = loop_down + (size_t(ctrl) * 2ul + 1ul) * 2304ul * 64ul + col;

        float acc_x = 0.0f;
        float acc_m = 0.0f;
        for (uint k = k_start; k < k_end; k += 4u) {
            acc_x += s_ux[k + 0u] * down_x[(k + 0u) * 64u]
                   + s_ux[k + 1u] * down_x[(k + 1u) * 64u]
                   + s_ux[k + 2u] * down_x[(k + 2u) * 64u]
                   + s_ux[k + 3u] * down_x[(k + 3u) * 64u];
            acc_m += s_um[k + 0u] * down_m[(k + 0u) * 64u]
                   + s_um[k + 1u] * down_m[(k + 1u) * 64u]
                   + s_um[k + 2u] * down_m[(k + 2u) * 64u]
                   + s_um[k + 3u] * down_m[(k + 3u) * 64u];
        }
        s_part[k_grp][col] = acc_x + acc_m;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 64u) {
            const float sum64 = s_part[0][tid] + s_part[1][tid] + s_part[2][tid] + s_part[3][tid];
            s_low[tid] = float(bfloat(sum64));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Stage 3: Coalesced [64] @ [64, 4608] -> gain & forget -> gated mix from registers!
        const device float* gf_base = loop_gain_forget + size_t(ctrl) * 64ul * 4608ul;
        float g_acc[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float f_acc[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (uint r = 0; r < 64u; ++r) {
            const float lv = s_low[r];
            const device float* gf_row = gf_base + size_t(r) * 4608ul;
            #pragma unroll
            for (uint j = 0; j < 9u; ++j) {
                const uint d = tid + 256u * j;
                g_acc[j] += lv * gf_row[d];
                f_acc[j] += lv * gf_row[2304u + d];
            }
        }

        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            const uint d = tid + 256u * j;
            const float gain = safe_tanh(g_acc[j]);
            const float forget = safe_tanh(f_acc[j]);
            out[out_base + d] = (1.0f - forget) * x_orig[j] + gain * m_orig[j];
        }
    } else {
        // General fallback for arbitrary TG size
        float sq_x = 0.0f, sq_m = 0.0f;
        for (uint d = tid; d < H; d += nt) {
            const float xv = x_in[x_base + d];
            const float mv = messages[msg_base + d];
            sq_x += xv * xv;
            sq_m += mv * mv;
        }
        const float tot_x = tg_reduce_sum(sq_x, lane, sg, num_sgs, s_part[0]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot_m = tg_reduce_sum(sq_m, lane, sg, num_sgs, s_part[1]);
        const float inv_x = metal::rsqrt(tot_x / float(H) + params.eps);
        const float inv_m = metal::rsqrt(tot_m / float(H) + params.eps);

        for (uint d = tid; d < H; d += nt) {
            s_ux[d] = float(bfloat(x_in[x_base + d] * inv_x));
            s_um[d] = float(bfloat(messages[msg_base + d] * inv_m));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const device float* down_x = loop_down + (size_t(ctrl) * 2ul + 0ul) * size_t(H) * size_t(R);
        const device float* down_m = loop_down + (size_t(ctrl) * 2ul + 1ul) * size_t(H) * size_t(R);
        for (uint r = tid; r < R; r += nt) {
            float sum = 0.0f;
            for (uint k = 0; k < H; ++k) {
                sum += s_ux[k] * down_x[k * R + r] + s_um[k] * down_m[k * R + r];
            }
            s_low[r] = float(bfloat(sum));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const device float* gf_base = loop_gain_forget + size_t(ctrl) * size_t(R) * size_t(2u * H);
        for (uint d = tid; d < H; d += nt) {
            float ga = 0.0f, fa = 0.0f;
            for (uint r = 0; r < R; ++r) {
                const float lv = s_low[r];
                ga += lv * gf_base[size_t(r) * size_t(2u * H) + d];
                fa += lv * gf_base[size_t(r) * size_t(2u * H) + H + d];
            }
            out[out_base + d] = (1.0f - safe_tanh(fa)) * x_in[x_base + d] + safe_tanh(ga) * messages[msg_base + d];
        }
    }
}

// ============================================================================
// 6. ink_qmm — High-Bandwidth Multi-Row GEMV (L<=8) & Tensor-Unit GEMM (L>8)
//    y[rows, out_dim] = x[rows, in_dim] @ W[out_dim, in_dim]^T
// ============================================================================

inline float dot_q8_u4(
    const uint4 qw,
    const float4 x0,
    const float4 x1,
    const float4 x2,
    const float4 x3
) {
    const float4 c0 = float4(float(qw.x & 0xFFu), float((qw.x >> 8) & 0xFFu), float((qw.x >> 16) & 0xFFu), float(qw.x >> 24));
    const float4 c1 = float4(float(qw.y & 0xFFu), float((qw.y >> 8) & 0xFFu), float((qw.y >> 16) & 0xFFu), float(qw.y >> 24));
    const float4 c2 = float4(float(qw.z & 0xFFu), float((qw.z >> 8) & 0xFFu), float((qw.z >> 16) & 0xFFu), float(qw.z >> 24));
    const float4 c3 = float4(float(qw.w & 0xFFu), float((qw.w >> 8) & 0xFFu), float((qw.w >> 16) & 0xFFu), float(qw.w >> 24));
    return dot(x0, c0) + dot(x1, c1) + dot(x2, c2) + dot(x3, c3);
}

// Strict IEEE-754 `metal::precise::fma` Q8 16-element dot+bias step: immune to `-ffast-math`
// reassociation so M==1 (zero-barrier) == M=2..8 (SRAM) 200/200 bit-exactly at full FMA speed!
inline float q8_accum_step(
    const float acc_in,
    const float sc,
    const float bi,
    const uint4 qw,
    const uint4 u0,
    const uint4 u1
) {
    const float4 x0 = float4(as_type<bfloat4>(u0.xy));
    const float4 x1 = float4(as_type<bfloat4>(u0.zw));
    const float4 x2 = float4(as_type<bfloat4>(u1.xy));
    const float4 x3 = float4(as_type<bfloat4>(u1.zw));

    const float sx0 = metal::precise::fma(1.0f, metal::precise::fma(1.0f, x0.x, x0.y), metal::precise::fma(1.0f, x0.z, x0.w));
    const float sx1 = metal::precise::fma(1.0f, metal::precise::fma(1.0f, x1.x, x1.y), metal::precise::fma(1.0f, x1.z, x1.w));
    const float sx2 = metal::precise::fma(1.0f, metal::precise::fma(1.0f, x2.x, x2.y), metal::precise::fma(1.0f, x2.z, x2.w));
    const float sx3 = metal::precise::fma(1.0f, metal::precise::fma(1.0f, x3.x, x3.y), metal::precise::fma(1.0f, x3.z, x3.w));
    const float xsum = metal::precise::fma(1.0f, metal::precise::fma(1.0f, sx0, sx1), metal::precise::fma(1.0f, sx2, sx3));

    const float d0 = metal::precise::fma(x0.w, float(qw.x >> 24),
                     metal::precise::fma(x0.z, float((qw.x >> 16) & 0xFFu),
                     metal::precise::fma(x0.y, float((qw.x >> 8) & 0xFFu), metal::precise::fma(x0.x, float(qw.x & 0xFFu), 0.0f))));
    const float d1 = metal::precise::fma(x1.w, float(qw.y >> 24),
                     metal::precise::fma(x1.z, float((qw.y >> 16) & 0xFFu),
                     metal::precise::fma(x1.y, float((qw.y >> 8) & 0xFFu), metal::precise::fma(x1.x, float(qw.y & 0xFFu), 0.0f))));
    const float d2 = metal::precise::fma(x2.w, float(qw.z >> 24),
                     metal::precise::fma(x2.z, float((qw.z >> 16) & 0xFFu),
                     metal::precise::fma(x2.y, float((qw.z >> 8) & 0xFFu), metal::precise::fma(x2.x, float(qw.z & 0xFFu), 0.0f))));
    const float d3 = metal::precise::fma(x3.w, float(qw.w >> 24),
                     metal::precise::fma(x3.z, float((qw.w >> 16) & 0xFFu),
                     metal::precise::fma(x3.y, float((qw.w >> 8) & 0xFFu), metal::precise::fma(x3.x, float(qw.w & 0xFFu), 0.0f))));

    const float dot16 = metal::precise::fma(1.0f, metal::precise::fma(1.0f, d0, d1), metal::precise::fma(1.0f, d2, d3));
    const float sb = metal::precise::fma(sc, dot16, metal::precise::fma(bi, xsum, 0.0f));
    return metal::precise::fma(1.0f, acc_in, sb);
}

inline float dot_q4_u2(
    const uint2 qw,
    const float4 x0,
    const float4 x1,
    const float4 x2,
    const float4 x3
) {
    const float4 c0 = float4(float(qw.x & 0xFu), float((qw.x >> 4) & 0xFu), float((qw.x >> 8) & 0xFu), float((qw.x >> 12) & 0xFu));
    const float4 c1 = float4(float((qw.x >> 16) & 0xFu), float((qw.x >> 20) & 0xFu), float((qw.x >> 24) & 0xFu), float((qw.x >> 28) & 0xFu));
    const float4 c2 = float4(float(qw.y & 0xFu), float((qw.y >> 4) & 0xFu), float((qw.y >> 8) & 0xFu), float((qw.y >> 12) & 0xFu));
    const float4 c3 = float4(float((qw.y >> 16) & 0xFu), float((qw.y >> 20) & 0xFu), float((qw.y >> 24) & 0xFu), float((qw.y >> 28) & 0xFu));
    return dot(x0, c0) + dot(x1, c1) + dot(x2, c2) + dot(x3, c3);
}

inline float dot_nvfp4_u2(
    const uint2 qw,
    const float4 x0,
    const float4 x1,
    const float4 x2,
    const float4 x3
) {
    const float4 c0 = float4(k_nvfp4_lut[qw.x & 0xFu], k_nvfp4_lut[(qw.x >> 4) & 0xFu], k_nvfp4_lut[(qw.x >> 8) & 0xFu], k_nvfp4_lut[(qw.x >> 12) & 0xFu]);
    const float4 c1 = float4(k_nvfp4_lut[(qw.x >> 16) & 0xFu], k_nvfp4_lut[(qw.x >> 20) & 0xFu], k_nvfp4_lut[(qw.x >> 24) & 0xFu], k_nvfp4_lut[(qw.x >> 28) & 0xFu]);
    const float4 c2 = float4(k_nvfp4_lut[qw.y & 0xFu], k_nvfp4_lut[(qw.y >> 4) & 0xFu], k_nvfp4_lut[(qw.y >> 8) & 0xFu], k_nvfp4_lut[(qw.y >> 12) & 0xFu]);
    const float4 c3 = float4(k_nvfp4_lut[(qw.y >> 16) & 0xFu], k_nvfp4_lut[(qw.y >> 20) & 0xFu], k_nvfp4_lut[(qw.y >> 24) & 0xFu], k_nvfp4_lut[(qw.y >> 28) & 0xFu]);
    return dot(x0, c0) + dot(x1, c1) + dot(x2, c2) + dot(x3, c3);
}

template <uint BN>
inline void qmm_multirow_sg(
    const device bfloat* x,
    const device void* w,
    const device void* scales,
    const device void* biases,
    device bfloat* y,
    const uint M_count,
    const uint m_base,
    const uint N,
    const uint K,
    const uint mode,
    const uint n0,
    const uint lane
) {
    // Ultra-high-bandwidth zero-spill 128-bit uint4 sub-simdgroup paths for K % 128 == 0:
    if (mode == 2u && (K & 127u) == 0u) {
        // 8 lanes per output column (8 * 16B = 128B cache line), 4 columns per pass
        constexpr uint COLS_PER_PASS = 4u;
        constexpr uint PASSES = BN / COLS_PER_PASS;
        const uint sub = lane & 7u;   // 0..7
        const uint r_sub = lane >> 3; // 0..3
        const uint w_stride = K >> 2;
        const uint sb_stride = K >> 6;
        const device uint32_t* wp = (const device uint32_t*)w;
        const device bfloat* sp = (const device bfloat*)scales;
        const device bfloat* bp = (const device bfloat*)biases;

        if (M_count == 1u) {
            float acc0[PASSES];
            #pragma unroll
            for (uint p = 0; p < PASSES; ++p) acc0[p] = 0.0f;
            const device bfloat* xrow0 = x + size_t(m_base) * size_t(K);

            for (uint k_base = 0u; k_base < K; k_base += 128u) {
                const uint k_col = k_base + sub * 16u;
                const uint w_idx = k_col >> 2;
                const uint grp = k_col >> 6;

                const device uint4* xp = (const device uint4*)(xrow0 + k_col);
                const uint4 u0 = xp[0];
                const uint4 u1 = xp[1];

                #pragma unroll
                for (uint p = 0; p < PASSES; ++p) {
                    const uint col_n = n0 + p * 4u + r_sub;
                    if (col_n < N) {
                        const uint4 qw = *(const device uint4*)(wp + size_t(col_n) * size_t(w_stride) + w_idx);
                        const float sc = float(sp[size_t(col_n) * size_t(sb_stride) + grp]);
                        const float bi = float(bp[size_t(col_n) * size_t(sb_stride) + grp]);
                        acc0[p] = q8_accum_step(acc0[p], sc, bi, qw, u0, u1);
                    }
                }
            }

            #pragma unroll
            for (uint p = 0; p < PASSES; ++p) {
                const uint col_n = n0 + p * 4u + r_sub;
                float sum = acc0[p];
                sum += simd_shuffle_xor(sum, 1u);
                sum += simd_shuffle_xor(sum, 2u);
                sum += simd_shuffle_xor(sum, 4u);
                if (sub == 0u && col_n < N) {
                    y[size_t(m_base) * size_t(N) + col_n] = bfloat(sum);
                }
            }
            return;
        }

        // Multi-row verify (M_count = 2..8): pure scalar accumulators -> ZERO stack spill!
        if (PASSES == 1u) {
            const uint col_n = n0 + r_sub;
            const bool active_col = (col_n < N);
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;

            for (uint k_base = 0u; k_base < K; k_base += 128u) {
                const uint k_col = k_base + sub * 16u;
                const uint w_idx = k_col >> 2;
                const uint grp = k_col >> 6;

                uint4 qw = uint4(0u);
                float sc = 0.0f, bi = 0.0f;
                if (active_col) {
                    qw = *(const device uint4*)(wp + size_t(col_n) * size_t(w_stride) + w_idx);
                    sc = float(sp[size_t(col_n) * size_t(sb_stride) + grp]);
                    bi = float(bp[size_t(col_n) * size_t(sb_stride) + grp]);
                }

                #define Q8_ROW_ACC(IDX, ACC_VAR) \
                    if (M_count > (IDX)) { \
                        const device uint4* xp = (const device uint4*)(x + size_t(m_base + (IDX)) * size_t(K) + k_col); \
                        const uint4 u0 = xp[0], u1 = xp[1]; \
                        const float4 x0 = float4(as_type<bfloat4>(u0.xy)), x1 = float4(as_type<bfloat4>(u0.zw)); \
                        const float4 x2 = float4(as_type<bfloat4>(u1.xy)), x3 = float4(as_type<bfloat4>(u1.zw)); \
                        const float4 s4 = (x0 + x1) + (x2 + x3); \
                        const float xsum = (s4.x + s4.y) + (s4.z + s4.w); \
                        if (active_col) ACC_VAR += sc * dot_q8_u4(qw, x0, x1, x2, x3) + bi * xsum; \
                    }
                Q8_ROW_ACC(0u, a0)
                Q8_ROW_ACC(1u, a1)
                Q8_ROW_ACC(2u, a2)
                Q8_ROW_ACC(3u, a3)
                Q8_ROW_ACC(4u, a4)
                Q8_ROW_ACC(5u, a5)
                Q8_ROW_ACC(6u, a6)
                Q8_ROW_ACC(7u, a7)
                #undef Q8_ROW_ACC
            }

            #define Q8_ROW_OUT(IDX, ACC_VAR) \
                if (M_count > (IDX)) { \
                    float sum = ACC_VAR; \
                    sum += simd_shuffle_xor(sum, 1u); \
                    sum += simd_shuffle_xor(sum, 2u); \
                    sum += simd_shuffle_xor(sum, 4u); \
                    if (sub == 0u && active_col) y[size_t(m_base + (IDX)) * size_t(N) + col_n] = bfloat(sum); \
                }
            Q8_ROW_OUT(0u, a0)
            Q8_ROW_OUT(1u, a1)
            Q8_ROW_OUT(2u, a2)
            Q8_ROW_OUT(3u, a3)
            Q8_ROW_OUT(4u, a4)
            Q8_ROW_OUT(5u, a5)
            Q8_ROW_OUT(6u, a6)
            Q8_ROW_OUT(7u, a7)
            #undef Q8_ROW_OUT
            return;
        }

        float acc[8][PASSES];
        #pragma unroll
        for (uint m = 0; m < 8u; ++m) {
            #pragma unroll
            for (uint p = 0; p < PASSES; ++p) acc[m][p] = 0.0f;
        }

        for (uint k_base = 0u; k_base < K; k_base += 128u) {
            const uint k_col = k_base + sub * 16u;
            const uint w_idx = k_col >> 2;
            const uint grp = k_col >> 6;

            uint4 qw_p[PASSES];
            float sc_p[PASSES], bi_p[PASSES];
            #pragma unroll
            for (uint p = 0; p < PASSES; ++p) {
                const uint col_n = n0 + p * 4u + r_sub;
                if (col_n < N) {
                    qw_p[p] = *(const device uint4*)(wp + size_t(col_n) * size_t(w_stride) + w_idx);
                    sc_p[p] = float(sp[size_t(col_n) * size_t(sb_stride) + grp]);
                    bi_p[p] = float(bp[size_t(col_n) * size_t(sb_stride) + grp]);
                } else {
                    qw_p[p] = uint4(0u);
                    sc_p[p] = 0.0f;
                    bi_p[p] = 0.0f;
                }
            }

            for (uint m = 0; m < M_count; ++m) {
                const device uint4* xp = (const device uint4*)(x + size_t(m_base + m) * size_t(K) + k_col);
                const uint4 u0 = xp[0];
                const uint4 u1 = xp[1];
                const float4 x0 = float4(as_type<bfloat4>(u0.xy));
                const float4 x1 = float4(as_type<bfloat4>(u0.zw));
                const float4 x2 = float4(as_type<bfloat4>(u1.xy));
                const float4 x3 = float4(as_type<bfloat4>(u1.zw));
                const float4 s4 = (x0 + x1) + (x2 + x3);
                const float xsum = (s4.x + s4.y) + (s4.z + s4.w);
                #pragma unroll
                for (uint p = 0; p < PASSES; ++p) {
                    acc[m][p] += sc_p[p] * dot_q8_u4(qw_p[p], x0, x1, x2, x3) + bi_p[p] * xsum;
                }
            }
        }

        #pragma unroll
        for (uint p = 0; p < PASSES; ++p) {
            const uint col_n = n0 + p * 4u + r_sub;
            for (uint m = 0; m < M_count; ++m) {
                float sum = acc[m][p];
                sum += simd_shuffle_xor(sum, 1u);
                sum += simd_shuffle_xor(sum, 2u);
                sum += simd_shuffle_xor(sum, 4u);
                if (sub == 0u && col_n < N) {
                    y[size_t(m_base + m) * size_t(N) + col_n] = bfloat(sum);
                }
            }
        }
        return;
    }

    if (mode == 3u && (K & 127u) == 0u) {
        const uint sub = lane & 3u;   // 0..3
        const uint r_sub = lane >> 2; // 0..7
        const uint w_stride = K >> 3;
        const uint sb_stride = K >> 6;
        const device uint32_t* wp = (const device uint32_t*)w;
        const device bfloat* sp = (const device bfloat*)scales;
        const device bfloat* bp = (const device bfloat*)biases;
        const uint col_n = n0 + r_sub;
        const bool active_col = (r_sub < BN) && (col_n < N);

        if (M_count == 1u) {
            float acc0 = 0.0f;
            const device bfloat* xrow0 = x + size_t(m_base) * size_t(K);
            for (uint k_base = 0u; k_base < K; k_base += 128u) {
                const uint k_col = k_base + sub * 32u;
                const device uint4* xp = (const device uint4*)(xrow0 + k_col);
                const uint4 u0 = xp[0], u1 = xp[1], u2 = xp[2], u3 = xp[3];
                const float4 x0 = float4(as_type<bfloat4>(u0.xy)), x1 = float4(as_type<bfloat4>(u0.zw));
                const float4 x2 = float4(as_type<bfloat4>(u1.xy)), x3 = float4(as_type<bfloat4>(u1.zw));
                const float4 x4 = float4(as_type<bfloat4>(u2.xy)), x5 = float4(as_type<bfloat4>(u2.zw));
                const float4 x6 = float4(as_type<bfloat4>(u3.xy)), x7 = float4(as_type<bfloat4>(u3.zw));
                if (active_col) {
                    const uint w_idx = k_col >> 3;
                    const uint grp = k_col >> 6;
                    const uint4 qw = *(const device uint4*)(wp + size_t(col_n) * size_t(w_stride) + w_idx);
                    const float sc = float(sp[size_t(col_n) * size_t(sb_stride) + grp]);
                    const float bi = float(bp[size_t(col_n) * size_t(sb_stride) + grp]);
                    const float4 s4 = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);
                    const float xsum = (s4.x + s4.y) + (s4.z + s4.w);
                    acc0 += sc * (dot_q4_u2(qw.xy, x0, x1, x2, x3) + dot_q4_u2(qw.zw, x4, x5, x6, x7)) + bi * xsum;
                }
            }
            acc0 += simd_shuffle_xor(acc0, 1u);
            acc0 += simd_shuffle_xor(acc0, 2u);
            if (sub == 0u && active_col) {
                y[size_t(m_base) * size_t(N) + col_n] = bfloat(acc0);
            }
            return;
        }

        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
        for (uint k_base = 0u; k_base < K; k_base += 128u) {
            const uint k_col = k_base + sub * 32u;
            const uint w_idx = k_col >> 3;
            const uint grp = k_col >> 6;

            uint4 qw = uint4(0u);
            float sc = 0.0f, bi = 0.0f;
            if (active_col) {
                qw = *(const device uint4*)(wp + size_t(col_n) * size_t(w_stride) + w_idx);
                sc = float(sp[size_t(col_n) * size_t(sb_stride) + grp]);
                bi = float(bp[size_t(col_n) * size_t(sb_stride) + grp]);
            }

            #define Q4_ROW_ACC(IDX, ACC_VAR) \
                if (M_count > (IDX)) { \
                    const device uint4* xp = (const device uint4*)(x + size_t(m_base + (IDX)) * size_t(K) + k_col); \
                    const uint4 u0 = xp[0], u1 = xp[1], u2 = xp[2], u3 = xp[3]; \
                    const float4 x0 = float4(as_type<bfloat4>(u0.xy)), x1 = float4(as_type<bfloat4>(u0.zw)); \
                    const float4 x2 = float4(as_type<bfloat4>(u1.xy)), x3 = float4(as_type<bfloat4>(u1.zw)); \
                    const float4 x4 = float4(as_type<bfloat4>(u2.xy)), x5 = float4(as_type<bfloat4>(u2.zw)); \
                    const float4 x6 = float4(as_type<bfloat4>(u3.xy)), x7 = float4(as_type<bfloat4>(u3.zw)); \
                    const float4 s4 = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7); \
                    const float xsum = (s4.x + s4.y) + (s4.z + s4.w); \
                    if (active_col) ACC_VAR += sc * (dot_q4_u2(qw.xy, x0, x1, x2, x3) + dot_q4_u2(qw.zw, x4, x5, x6, x7)) + bi * xsum; \
                }
            Q4_ROW_ACC(0u, a0)
            Q4_ROW_ACC(1u, a1)
            Q4_ROW_ACC(2u, a2)
            Q4_ROW_ACC(3u, a3)
            Q4_ROW_ACC(4u, a4)
            Q4_ROW_ACC(5u, a5)
            Q4_ROW_ACC(6u, a6)
            Q4_ROW_ACC(7u, a7)
            #undef Q4_ROW_ACC
        }

        #define Q4_ROW_OUT(IDX, ACC_VAR) \
            if (M_count > (IDX)) { \
                float sum = ACC_VAR; \
                sum += simd_shuffle_xor(sum, 1u); \
                sum += simd_shuffle_xor(sum, 2u); \
                if (sub == 0u && active_col) y[size_t(m_base + (IDX)) * size_t(N) + col_n] = bfloat(sum); \
            }
        Q4_ROW_OUT(0u, a0)
        Q4_ROW_OUT(1u, a1)
        Q4_ROW_OUT(2u, a2)
        Q4_ROW_OUT(3u, a3)
        Q4_ROW_OUT(4u, a4)
        Q4_ROW_OUT(5u, a5)
        Q4_ROW_OUT(6u, a6)
        Q4_ROW_OUT(7u, a7)
        #undef Q4_ROW_OUT
        return;
    }

    float acc[8][BN];
    #pragma unroll
    for (uint m = 0; m < 8u; ++m) {
        #pragma unroll
        for (uint b = 0; b < BN; ++b) {
            acc[m][b] = 0.0f;
        }
    }

    if (mode == 2u) {
        // Affine Q8, group_size = 64: 1 uint32 (4 bytes = 4 weights) per lane -> 128 weights (2 groups) per step!
        const uint w_stride = K >> 2;
        const uint sb_stride = K >> 6;
        const device uint32_t* wp = (const device uint32_t*)w;
        const device bfloat* sp = (const device bfloat*)scales;
        const device bfloat* bp = (const device bfloat*)biases;

        for (uint k_base = 0u; k_base < K; k_base += 128u) {
            const uint k_col = k_base + lane * 4u;
            if (k_col < K) {
                const uint w_idx = k_col >> 2;
                const uint grp = k_col >> 6;

                float4 xv[8];
                float xsum[8];
                for (uint m = 0; m < M_count; ++m) {
                    const device bfloat* xrow = x + size_t(m_base + m) * size_t(K) + k_col;
                    const float x0 = float(xrow[0]);
                    const float x1 = float(xrow[1]);
                    const float x2 = float(xrow[2]);
                    const float x3 = float(xrow[3]);
                    xv[m] = float4(x0, x1, x2, x3);
                    xsum[m] = x0 + x1 + x2 + x3;
                }

                #pragma unroll
                for (uint b = 0; b < BN; ++b) {
                    const uint col_n = n0 + b;
                    if (col_n < N) {
                        const uint32_t packed = wp[size_t(col_n) * size_t(w_stride) + w_idx];
                        const float sc = float(sp[size_t(col_n) * size_t(sb_stride) + grp]);
                        const float bi = float(bp[size_t(col_n) * size_t(sb_stride) + grp]);
                        const float4 codes = float4(
                            float(packed & 0xFFu),
                            float((packed >> 8) & 0xFFu),
                            float((packed >> 16) & 0xFFu),
                            float(packed >> 24)
                        );
                        for (uint m = 0; m < M_count; ++m) {
                            acc[m][b] += sc * dot(xv[m], codes) + bi * xsum[m];
                        }
                    }
                }
            }
        }
    } else if (mode == 3u) {
        // Affine Q4, group_size = 64: 1 uint32 (8 nibbles = 8 weights) per lane -> 256 weights (4 groups) per step!
        const uint w_stride = K >> 3;
        const uint sb_stride = K >> 6;
        const device uint32_t* wp = (const device uint32_t*)w;
        const device bfloat* sp = (const device bfloat*)scales;
        const device bfloat* bp = (const device bfloat*)biases;

        for (uint k_base = 0u; k_base < K; k_base += 256u) {
            const uint k_col = k_base + lane * 8u;
            if (k_col < K) {
                const uint w_idx = k_col >> 3;
                const uint grp = k_col >> 6;

                float4 xv_lo[8];
                float4 xv_hi[8];
                float xsum[8];
                for (uint m = 0; m < M_count; ++m) {
                    const uint4 raw = *(const device uint4*)(x + size_t(m_base + m) * size_t(K) + k_col);
                    const bfloat4 bf_lo = as_type<bfloat4>(raw.xy);
                    const bfloat4 bf_hi = as_type<bfloat4>(raw.zw);
                    const float4 f_lo = float4(bf_lo);
                    const float4 f_hi = float4(bf_hi);
                    xv_lo[m] = f_lo;
                    xv_hi[m] = f_hi;
                    xsum[m] = (f_lo.x + f_lo.y + f_lo.z + f_lo.w) + (f_hi.x + f_hi.y + f_hi.z + f_hi.w);
                }

                #pragma unroll
                for (uint b = 0; b < BN; ++b) {
                    const uint col_n = n0 + b;
                    if (col_n < N) {
                        const uint32_t packed = wp[size_t(col_n) * size_t(w_stride) + w_idx];
                        const float sc = float(sp[size_t(col_n) * size_t(sb_stride) + grp]);
                        const float bi = float(bp[size_t(col_n) * size_t(sb_stride) + grp]);
                        const float4 c_lo = float4(
                            float(packed & 0xFu),
                            float((packed >> 4) & 0xFu),
                            float((packed >> 8) & 0xFu),
                            float((packed >> 12) & 0xFu)
                        );
                        const float4 c_hi = float4(
                            float((packed >> 16) & 0xFu),
                            float((packed >> 20) & 0xFu),
                            float((packed >> 24) & 0xFu),
                            float((packed >> 28) & 0xFu)
                        );
                        for (uint m = 0; m < M_count; ++m) {
                            acc[m][b] += sc * (dot(xv_lo[m], c_lo) + dot(xv_hi[m], c_hi)) + bi * xsum[m];
                        }
                    }
                }
            }
        }
    } else if (mode == 0u) {
        // Dense BF16: 4 bfloats (uint2) per lane -> 128 elements per step
        const device bfloat* wp = (const device bfloat*)w;
        for (uint k_base = 0u; k_base < K; k_base += 128u) {
            const uint k_col = k_base + lane * 4u;
            if (k_col + 3u < K) {
                float4 xv[8];
                for (uint m = 0; m < M_count; ++m) {
                    const uint2 xraw = *(const device uint2*)(x + size_t(m_base + m) * size_t(K) + k_col);
                    xv[m] = float4(as_type<bfloat4>(xraw));
                }
                #pragma unroll
                for (uint b = 0; b < BN; ++b) {
                    const uint col_n = n0 + b;
                    if (col_n < N) {
                        const uint2 wraw = *(const device uint2*)(wp + size_t(col_n) * size_t(K) + k_col);
                        const float4 wv = float4(as_type<bfloat4>(wraw));
                        for (uint m = 0; m < M_count; ++m) {
                            acc[m][b] += dot(xv[m], wv);
                        }
                    }
                }
            } else {
                for (uint k = k_col; k < K; ++k) {
                    for (uint b = 0; b < BN; ++b) {
                        const uint col_n = n0 + b;
                        if (col_n < N) {
                            const float wv = float(wp[size_t(col_n) * size_t(K) + k]);
                            for (uint m = 0; m < M_count; ++m) {
                                acc[m][b] += float(x[size_t(m_base + m) * size_t(K) + k]) * wv;
                            }
                        }
                    }
                }
            }
        }
    } else if (mode == 1u) {
        // Dense F32: 4 floats per lane -> 128 elements per step
        const device float* wp = (const device float*)w;
        for (uint k_base = 0u; k_base < K; k_base += 128u) {
            const uint k_col = k_base + lane * 4u;
            if (k_col + 3u < K) {
                float4 xv[8];
                for (uint m = 0; m < M_count; ++m) {
                    const uint2 xraw = *(const device uint2*)(x + size_t(m_base + m) * size_t(K) + k_col);
                    xv[m] = float4(as_type<bfloat4>(xraw));
                }
                #pragma unroll
                for (uint b = 0; b < BN; ++b) {
                    const uint col_n = n0 + b;
                    if (col_n < N) {
                        const float4 wv = *(const device float4*)(wp + size_t(col_n) * size_t(K) + k_col);
                        for (uint m = 0; m < M_count; ++m) {
                            acc[m][b] += dot(xv[m], wv);
                        }
                    }
                }
            }
        }
    } else if (mode == 4u) {
        // NVFP4 gs=16 (with optional float global_scale in biases if non-null)
        const uint w_stride = K >> 3;
        const uint s_stride = K >> 4;
        const device uint32_t* wp = (const device uint32_t*)w;
        const device uint8_t* sp = (const device uint8_t*)scales;

        for (uint k_base = 0u; k_base < K; k_base += 256u) {
            const uint k_col = k_base + lane * 8u;
            if (k_col < K) {
                const uint w_idx = k_col >> 3;
                const uint grp = k_col >> 4;
                float4 xv_lo[8], xv_hi[8];
                for (uint m = 0; m < M_count; ++m) {
                    const uint4 raw = *(const device uint4*)(x + size_t(m_base + m) * size_t(K) + k_col);
                    xv_lo[m] = float4(as_type<bfloat4>(raw.xy));
                    xv_hi[m] = float4(as_type<bfloat4>(raw.zw));
                }
                #pragma unroll
                for (uint b = 0; b < BN; ++b) {
                    const uint col_n = n0 + b;
                    if (col_n < N) {
                        const uint32_t packed = wp[size_t(col_n) * size_t(w_stride) + w_idx];
                        const float sc = decode_fp8_e4m3(sp[size_t(col_n) * size_t(s_stride) + grp]);
                        const float4 c_lo = float4(
                            decode_nvfp4_e2m1(packed),
                            decode_nvfp4_e2m1(packed >> 4),
                            decode_nvfp4_e2m1(packed >> 8),
                            decode_nvfp4_e2m1(packed >> 12)
                        );
                        const float4 c_hi = float4(
                            decode_nvfp4_e2m1(packed >> 16),
                            decode_nvfp4_e2m1(packed >> 20),
                            decode_nvfp4_e2m1(packed >> 24),
                            decode_nvfp4_e2m1(packed >> 28)
                        );
                        for (uint m = 0; m < M_count; ++m) {
                            acc[m][b] += sc * (dot(xv_lo[m], c_lo) + dot(xv_hi[m], c_hi));
                        }
                    }
                }
            }
        }
    }

    #pragma unroll
    for (uint b = 0; b < BN; ++b) {
        const uint col_n = n0 + b;
        for (uint m = 0; m < M_count; ++m) {
            const float sum = simd_sum(acc[m][b]);
            if (lane == 0u && col_n < N) {
                y[size_t(m_base + m) * size_t(N) + col_n] = bfloat(sum);
            }
        }
    }
}

kernel void ink_qmm(
    const device bfloat* x        [[buffer(0)]],
    const device void* w          [[buffer(1)]],
    const device void* scales     [[buffer(2)]],
    const device void* biases     [[buffer(3)]],
    device bfloat* y              [[buffer(4)]],
    constant InkGemmParams& params[[buffer(5)]],
    uint3 tg_pos                  [[threadgroup_position_in_grid]],
    uint3 tgs_per_grid            [[threadgroups_per_grid]],
    uint3 tid_vec                 [[thread_position_in_threadgroup]],
    uint3 tg_size                 [[threads_per_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]]
) {
    const uint M = params.rows;
    const uint N = params.out_dim;
    const uint K = params.in_dim;
    if (M == 0u || N == 0u || K == 0u) return;

    const uint tid = tid_vec.x;
    const uint nt = tg_size.x;
    const uint nsg = nt >> 5;

    // ------------------------------------------------------------------------
    // Path A: Decode & Speculative Verify (M <= 8), OR small TG (< 128)
    // Shared-weight multi-row register accumulation (reads W ONCE for all M!)
    // ------------------------------------------------------------------------
    if (M <= 8u || nt < 128u || (K & 63u) != 0u) {
        const uint global_sg = tg_pos.x * nsg + sg;
        const uint total_sgs = tgs_per_grid.x * nsg;

        // Fast SRAM-broadcast multi-row path (M = 2..8, nt = 128, K % 128 == 0):
        // M == 1 skips SRAM barriers completely and executes bit-identical q8_accum_step!
        if (M >= 2u && M <= 8u && nt == 128u && tgs_per_grid.y == 1u && (K & 127u) == 0u) {
            threadgroup uint4 sx_u4[128];

            if (params.mode == 2u && total_sgs * 4u >= N) {
                const uint sub = lane & 7u;
                const uint r_sub = lane >> 3;
                const uint col_n = global_sg * 4u + r_sub;
                const bool active_col = (col_n < N);
                const uint w_stride = K >> 2;
                const uint sb_stride = K >> 6;
                const device uint32_t* wp = (const device uint32_t*)w;
                const device bfloat* sp = (const device bfloat*)scales;
                const device bfloat* bp = (const device bfloat*)biases;

                float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
                const uint rm_load = tid >> 4;
                const uint ru_load = tid & 15u;

                for (uint k_base = 0u; k_base < K; k_base += 128u) {
                    sx_u4[tid] = (rm_load < M)
                        ? *(const device uint4*)(x + size_t(rm_load) * size_t(K) + k_base + ru_load * 8u)
                        : uint4(0u);
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    uint4 qw = uint4(0u);
                    float sc = 0.0f, bi = 0.0f;
                    if (active_col) {
                        const uint k_col = k_base + sub * 16u;
                        qw = *(const device uint4*)(wp + size_t(col_n) * size_t(w_stride) + (k_col >> 2));
                        const uint grp = k_col >> 6;
                        sc = float(sp[size_t(col_n) * size_t(sb_stride) + grp]);
                        bi = float(bp[size_t(col_n) * size_t(sb_stride) + grp]);
                    }

                    #define Q8_SRAM_ACC(IDX, ACC_V) \
                        if (M > (IDX)) { \
                            const uint4 u0 = sx_u4[(IDX) * 16u + sub * 2u]; \
                            const uint4 u1 = sx_u4[(IDX) * 16u + sub * 2u + 1u]; \
                            if (active_col) ACC_V = q8_accum_step(ACC_V, sc, bi, qw, u0, u1); \
                        }
                    Q8_SRAM_ACC(0u, a0)
                    Q8_SRAM_ACC(1u, a1)
                    Q8_SRAM_ACC(2u, a2)
                    Q8_SRAM_ACC(3u, a3)
                    Q8_SRAM_ACC(4u, a4)
                    Q8_SRAM_ACC(5u, a5)
                    Q8_SRAM_ACC(6u, a6)
                    Q8_SRAM_ACC(7u, a7)
                    #undef Q8_SRAM_ACC
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                #define Q8_SRAM_OUT(IDX, ACC_V) \
                    if (M > (IDX)) { \
                        float sum = ACC_V; \
                        sum += simd_shuffle_xor(sum, 1u); \
                        sum += simd_shuffle_xor(sum, 2u); \
                        sum += simd_shuffle_xor(sum, 4u); \
                        if (sub == 0u && active_col) y[size_t(IDX) * size_t(N) + col_n] = bfloat(sum); \
                    }
                Q8_SRAM_OUT(0u, a0)
                Q8_SRAM_OUT(1u, a1)
                Q8_SRAM_OUT(2u, a2)
                Q8_SRAM_OUT(3u, a3)
                Q8_SRAM_OUT(4u, a4)
                Q8_SRAM_OUT(5u, a5)
                Q8_SRAM_OUT(6u, a6)
                Q8_SRAM_OUT(7u, a7)
                #undef Q8_SRAM_OUT
                return;
            }

            if (params.mode == 3u && total_sgs * 8u >= N) {
                const uint sub = lane & 3u;
                const uint r_sub = lane >> 2;
                const uint col_n = global_sg * 8u + r_sub;
                const bool active_col = (col_n < N);
                const uint w_stride = K >> 3;
                const uint sb_stride = K >> 6;
                const device uint32_t* wp = (const device uint32_t*)w;
                const device bfloat* sp = (const device bfloat*)scales;
                const device bfloat* bp = (const device bfloat*)biases;

                float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
                const uint rm_load = tid >> 4;
                const uint ru_load = tid & 15u;

                for (uint k_base = 0u; k_base < K; k_base += 128u) {
                    sx_u4[tid] = (rm_load < M)
                        ? *(const device uint4*)(x + size_t(rm_load) * size_t(K) + k_base + ru_load * 8u)
                        : uint4(0u);
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    uint4 qw = uint4(0u);
                    float sc = 0.0f, bi = 0.0f;
                    if (active_col) {
                        const uint k_col = k_base + sub * 32u;
                        qw = *(const device uint4*)(wp + size_t(col_n) * size_t(w_stride) + (k_col >> 3));
                        const uint grp = k_col >> 6;
                        sc = float(sp[size_t(col_n) * size_t(sb_stride) + grp]);
                        bi = float(bp[size_t(col_n) * size_t(sb_stride) + grp]);
                    }

                    #define Q4_SRAM_ACC(IDX, ACC_V) \
                        if (M > (IDX)) { \
                            const uint base_u = (IDX) * 16u + sub * 4u; \
                            const uint4 u0 = sx_u4[base_u], u1 = sx_u4[base_u + 1u], u2 = sx_u4[base_u + 2u], u3 = sx_u4[base_u + 3u]; \
                            const float4 x0 = float4(as_type<bfloat4>(u0.xy)), x1 = float4(as_type<bfloat4>(u0.zw)); \
                            const float4 x2 = float4(as_type<bfloat4>(u1.xy)), x3 = float4(as_type<bfloat4>(u1.zw)); \
                            const float4 x4 = float4(as_type<bfloat4>(u2.xy)), x5 = float4(as_type<bfloat4>(u2.zw)); \
                            const float4 x6 = float4(as_type<bfloat4>(u3.xy)), x7 = float4(as_type<bfloat4>(u3.zw)); \
                            const float4 s4 = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7); \
                            const float xsum = (s4.x + s4.y) + (s4.z + s4.w); \
                            if (active_col) ACC_V += sc * (dot_q4_u2(qw.xy, x0, x1, x2, x3) + dot_q4_u2(qw.zw, x4, x5, x6, x7)) + bi * xsum; \
                        }
                    Q4_SRAM_ACC(0u, a0)
                    Q4_SRAM_ACC(1u, a1)
                    Q4_SRAM_ACC(2u, a2)
                    Q4_SRAM_ACC(3u, a3)
                    Q4_SRAM_ACC(4u, a4)
                    Q4_SRAM_ACC(5u, a5)
                    Q4_SRAM_ACC(6u, a6)
                    Q4_SRAM_ACC(7u, a7)
                    #undef Q4_SRAM_ACC
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                #define Q4_SRAM_OUT(IDX, ACC_V) \
                    if (M > (IDX)) { \
                        float sum = ACC_V; \
                        sum += simd_shuffle_xor(sum, 1u); \
                        sum += simd_shuffle_xor(sum, 2u); \
                        if (sub == 0u && active_col) y[size_t(IDX) * size_t(N) + col_n] = bfloat(sum); \
                    }
                Q4_SRAM_OUT(0u, a0)
                Q4_SRAM_OUT(1u, a1)
                Q4_SRAM_OUT(2u, a2)
                Q4_SRAM_OUT(3u, a3)
                Q4_SRAM_OUT(4u, a4)
                Q4_SRAM_OUT(5u, a5)
                Q4_SRAM_OUT(6u, a6)
                Q4_SRAM_OUT(7u, a7)
                #undef Q4_SRAM_OUT
                return;
            }
        }

        // Determine row slice owned by tg_pos.y (normally tgs_per_grid.y == 1 -> all M rows!)
        const uint rows_per_gy = (M + tgs_per_grid.y - 1u) / tgs_per_grid.y;
        const uint m_start = tg_pos.y * rows_per_gy;
        if (m_start >= M) return;
        const uint m_end = min(M, m_start + rows_per_gy);

        for (uint mb = m_start; mb < m_end; mb += 8u) {
            const uint mc = min(8u, m_end - mb);
            if (total_sgs * 4u >= N) {
                const uint n0 = global_sg * 4u;
                if (n0 < N) {
                    qmm_multirow_sg<4u>(x, w, scales, biases, y, mc, mb, N, K, params.mode, n0, lane);
                }
            } else {
                for (uint n0 = global_sg * 8u; n0 < N; n0 += total_sgs * 8u) {
                    qmm_multirow_sg<8u>(x, w, scales, biases, y, mc, mb, N, K, params.mode, n0, lane);
                }
            }
        }
        return;
    }

    // ------------------------------------------------------------------------
    // Path B: Prefill Tiled Matrix-Engine GEMM (M > 8, BM=32, BN=64, BK=64)
    // Zero-spill acc[2][4] (8 tiles/warp) + native bfloat2 SIMD dequantization +
    // contiguous Bs[64, 72] with hardware simdgroup_load(..., transpose=true)!
    // ------------------------------------------------------------------------
    constexpr uint BM = 32u;
    constexpr uint BN = 64u;
    constexpr uint BK = 64u;
    constexpr uint LDA = BK + 8u; // 72 bfloats
    constexpr uint LDB = BK + 8u; // 72 bfloats
    constexpr uint LDC = 68u;     // 68 floats

    threadgroup uint4 raw_sram[864];  // 13,824 bytes (As 4608B + Bs 9216B; reused for Cs 8704B!)
    threadgroup bfloat2 s_lut_pair[256]; // 1,024 bytes (256 byte->bfloat2 table!)
    threadgroup bfloat* As = (threadgroup bfloat*)raw_sram;
    threadgroup bfloat* Bs = As + (BM * LDA);
    threadgroup float* Cs = (threadgroup float*)raw_sram;

    if (params.mode == 3u || params.mode == 4u) {
        for (uint b = tid; b < 256u; b += nt) {
            if (params.mode == 4u) {
                s_lut_pair[b] = bfloat2(bfloat(decode_nvfp4_e2m1(b)), bfloat(decode_nvfp4_e2m1(b >> 4)));
            } else {
                s_lut_pair[b] = bfloat2(bfloat(float(b & 0xFu)), bfloat(float(b >> 4)));
            }
        }
    }

    const uint m_tiles = (M + BM - 1u) / BM;
    const uint n_tiles = (N + BN - 1u) / BN;

    // 4 simdgroups (128 threads) form a 2x2 grid of 16x32 tiles = 32x64 output tile!
    const uint sg_m = (sg & 3u) >> 1; // 0..1 (16 rows each)
    const uint sg_n = (sg & 1u);      // 0..1 (32 cols each)

    for (uint mt = tg_pos.y; mt < m_tiles; mt += tgs_per_grid.y) {
        const uint m0 = mt * BM;
        for (uint nt_idx = tg_pos.x; nt_idx < n_tiles; nt_idx += tgs_per_grid.x) {
            const uint n0 = nt_idx * BN;

            simdgroup_float8x8 acc[2][4];
            #pragma unroll
            for (uint mi = 0; mi < 2u; ++mi) {
                #pragma unroll
                for (uint ni = 0; ni < 4u; ++ni) {
                    acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                }
            }

            for (uint k0 = 0u; k0 < K; k0 += BK) {
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // 1) Cooperative 128-bit vectorized load of A tile [32, 64] (256 uint4s = 2/thread)
                for (uint idx = tid; idx < 256u; idx += nt) {
                    const uint rm = idx >> 3;         // 0..31
                    const uint rk = (idx & 7u) << 3;  // 0..56
                    const uint gm = m0 + rm;
                    const uint4 av = (gm < M)
                        ? *(const device uint4*)(x + size_t(gm) * size_t(K) + k0 + rk)
                        : uint4(0u);
                    *(threadgroup uint4*)(As + rm * LDA + rk) = av;
                }

                // 2) Fast native bfloat2 SIMD dequantize & contiguous store to Bs[64, 72]
                for (uint idx = tid; idx < 128u; idx += nt) {
                    const uint rn = idx >> 1;          // 0..63
                    const uint rk = (idx & 1u) << 5;   // 0 or 32
                    const uint gn = n0 + rn;
                    threadgroup bfloat2* b_dst2 = (threadgroup bfloat2*)(Bs + rn * LDB + rk);

                    if (gn < N) {
                        if (params.mode == 2u) {
                            const uint grp = k0 >> 6;
                            const bfloat2 sc2 = bfloat2(((const device bfloat*)scales)[size_t(gn) * (K >> 6) + grp]);
                            const bfloat2 bi2 = bfloat2(((const device bfloat*)biases)[size_t(gn) * (K >> 6) + grp]);
                            const device uint4* qwp = (const device uint4*)(((const device uint32_t*)w) + size_t(gn) * (K >> 2) + ((k0 + rk) >> 2));
                            const uint4 qw0 = qwp[0], qw1 = qwp[1];
                            const uint32_t words[8] = { qw0.x, qw0.y, qw0.z, qw0.w, qw1.x, qw1.y, qw1.z, qw1.w };
                            #pragma unroll
                            for (uint j = 0; j < 8u; ++j) {
                                const uint32_t word = words[j];
                                b_dst2[j * 2u + 0u] = bfloat2(bfloat(ushort(word & 0xFFu)), bfloat(ushort((word >> 8) & 0xFFu))) * sc2 + bi2;
                                b_dst2[j * 2u + 1u] = bfloat2(bfloat(ushort((word >> 16) & 0xFFu)), bfloat(ushort(word >> 24))) * sc2 + bi2;
                            }
                        } else if (params.mode == 3u) {
                            const uint grp = k0 >> 6;
                            const bfloat2 sc2 = bfloat2(((const device bfloat*)scales)[size_t(gn) * (K >> 6) + grp]);
                            const bfloat2 bi2 = bfloat2(((const device bfloat*)biases)[size_t(gn) * (K >> 6) + grp]);
                            const uint4 qw = *(const device uint4*)(((const device uint32_t*)w) + size_t(gn) * (K >> 3) + ((k0 + rk) >> 3));
                            const uint32_t words[4] = { qw.x, qw.y, qw.z, qw.w };
                            #pragma unroll
                            for (uint j = 0; j < 4u; ++j) {
                                const uint32_t word = words[j];
                                b_dst2[j * 4u + 0u] = s_lut_pair[word & 0xFFu] * sc2 + bi2;
                                b_dst2[j * 4u + 1u] = s_lut_pair[(word >> 8) & 0xFFu] * sc2 + bi2;
                                b_dst2[j * 4u + 2u] = s_lut_pair[(word >> 16) & 0xFFu] * sc2 + bi2;
                                b_dst2[j * 4u + 3u] = s_lut_pair[word >> 24] * sc2 + bi2;
                            }
                        } else if (params.mode == 4u) {
                            const uint grp0 = (k0 + rk) >> 4;
                            const device uint8_t* sp_row = (const device uint8_t*)scales + size_t(gn) * (K >> 4) + grp0;
                            const bfloat2 sc0 = bfloat2(bfloat(decode_fp8_e4m3(sp_row[0])));
                            const bfloat2 sc1 = bfloat2(bfloat(decode_fp8_e4m3(sp_row[1])));
                            const uint4 qw = *(const device uint4*)(((const device uint32_t*)w) + size_t(gn) * (K >> 3) + ((k0 + rk) >> 3));
                            const uint32_t words[4] = { qw.x, qw.y, qw.z, qw.w };
                            #pragma unroll
                            for (uint j = 0; j < 4u; ++j) {
                                const uint32_t word = words[j];
                                const bfloat2 sc2 = (j < 2u) ? sc0 : sc1;
                                b_dst2[j * 4u + 0u] = s_lut_pair[word & 0xFFu] * sc2;
                                b_dst2[j * 4u + 1u] = s_lut_pair[(word >> 8) & 0xFFu] * sc2;
                                b_dst2[j * 4u + 2u] = s_lut_pair[(word >> 16) & 0xFFu] * sc2;
                                b_dst2[j * 4u + 3u] = s_lut_pair[word >> 24] * sc2;
                            }
                        } else if (params.mode == 0u) {
                            const device uint4* wp = (const device uint4*)((const device bfloat*)w + size_t(gn) * size_t(K) + k0 + rk);
                            #pragma unroll
                            for (uint j = 0; j < 4u; ++j) ((threadgroup uint4*)b_dst2)[j] = wp[j];
                        } else if (params.mode == 1u) {
                            const device float4* wp = (const device float4*)((const device float*)w + size_t(gn) * size_t(K) + k0 + rk);
                            #pragma unroll
                            for (uint j = 0; j < 8u; ++j) {
                                ((threadgroup uint2*)b_dst2)[j] = as_type<uint2>(bfloat4(wp[j]));
                            }
                        }
                    } else {
                        #pragma unroll
                        for (uint j = 0; j < 4u; ++j) ((threadgroup uint4*)b_dst2)[j] = uint4(0u);
                    }
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (sg < 4u) {
                    for (uint kk = 0u; kk < BK; kk += 8u) {
                        simdgroup_bfloat8x8 a_frag[2];
                        simdgroup_bfloat8x8 b_frag[4];
                        simdgroup_load(a_frag[0], As + (sg_m * 16u + 0u) * LDA + kk, LDA);
                        simdgroup_load(a_frag[1], As + (sg_m * 16u + 8u) * LDA + kk, LDA);
                        #pragma unroll
                        for (uint ni = 0; ni < 4u; ++ni) {
                            simdgroup_load(b_frag[ni], Bs + (sg_n * 32u + ni * 8u) * LDB + kk, LDB, ulong2(0, 0), true);
                        }
                        #pragma unroll
                        for (uint mi = 0; mi < 2u; ++mi) {
                            #pragma unroll
                            for (uint ni = 0; ni < 4u; ++ni) {
                                simdgroup_multiply_accumulate(acc[mi][ni], a_frag[mi], b_frag[ni], acc[mi][ni]);
                            }
                        }
                    }
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg < 4u) {
                #pragma unroll
                for (uint mi = 0; mi < 2u; ++mi) {
                    #pragma unroll
                    for (uint ni = 0; ni < 4u; ++ni) {
                        simdgroup_store(acc[mi][ni], Cs + (sg_m * 16u + mi * 8u) * LDC + (sg_n * 32u + ni * 8u), LDC);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint idx = tid; idx < BM * BN; idx += nt) {
                const uint rm = idx >> 6;
                const uint rn = idx & 63u;
                const uint gm = m0 + rm;
                const uint gn = n0 + rn;
                if (gm < M && gn < N) {
                    y[size_t(gm) * size_t(N) + gn] = bfloat(Cs[rm * LDC + rn]);
                }
            }
        }
    }
}

// ============================================================================
// 7. Causal 4-Tap Convolutions: ink_window_pack, ink_short_conv,
//    ink_short_conv_f32, ink_dynamic_conv, ink_conv_rollback
// ============================================================================

kernel void ink_window_pack(
    const device void* x_in            [[buffer(0)]],
    const device float* conv_state_in  [[buffer(1)]],
    device float* window_out           [[buffer(2)]],
    constant InkConvParams& params     [[buffer(3)]],
    uint3 gid                          [[thread_position_in_grid]],
    uint3 tgs_per_grid                 [[threadgroups_per_grid]]
) {
    const uint c = gid.x;
    const uint C = params.channels;
    const uint L = params.rows;
    if (c >= C) return;

    const bool x_is_f32 = (params._pad1 != 0u);
    const uint stride = params.in_stride > 0u ? params.in_stride : C;

    if (tgs_per_grid.y <= 1u) {
        for (uint y = 0; y < L + 3u; ++y) {
            float val;
            if (y < 3u) {
                val = conv_state_in[size_t(y) * size_t(C) + c];
            } else {
                const size_t idx = size_t(y - 3u) * size_t(stride) + size_t(params.in_offset) + c;
                val = x_is_f32
                    ? float(bfloat(((const device float*)x_in)[idx]))
                    : float(((const device bfloat*)x_in)[idx]);
            }
            window_out[size_t(y) * size_t(C) + c] = val;
        }
    } else {
        const uint y = gid.y;
        if (y >= L + 3u) return;
        float val;
        if (y < 3u) {
            val = conv_state_in[size_t(y) * size_t(C) + c];
        } else {
            const size_t idx = size_t(y - 3u) * size_t(stride) + size_t(params.in_offset) + c;
            val = x_is_f32
                ? float(bfloat(((const device float*)x_in)[idx]))
                : float(((const device bfloat*)x_in)[idx]);
        }
        window_out[size_t(y) * size_t(C) + c] = val;
    }
}

inline void short_conv_impl(
    const device void* x_in,
    const bool x_is_f32,
    const device bfloat* conv_w,
    device float* conv_state_inout,
    const device void* residual_in,
    const bool res_is_f32,
    device void* out,
    device float* verify_window,
    constant InkConvParams& params,
    uint3 gid,
    uint3 tgs_per_grid
) {
    #pragma clang fp contract(off)
    const uint c = gid.x;
    const uint C = params.channels;
    const uint L = params.rows;
    if (c >= C || L == 0u) return;

    const uint stride = params.in_stride > 0u ? params.in_stride : C;
    const float tap0 = float(conv_w[c * 4u + 0u]);
    const float tap1 = float(conv_w[c * 4u + 1u]);
    const float tap2 = float(conv_w[c * 4u + 2u]);
    const float tap3 = float(conv_w[c * 4u + 3u]);

    // 1D per-channel register-pipeline mode (default for L <= 16, or any L if tgs_per_grid.y == 1):
    // 100% race-free in-place state update!
    if (tgs_per_grid.y == 1u) {
        float w0 = conv_state_inout[0ul * C + c];
        float w1 = conv_state_inout[1ul * C + c];
        float w2 = conv_state_inout[2ul * C + c];

        if (params.save_window != 0u && verify_window != nullptr) {
            verify_window[0ul * C + c] = w0;
            verify_window[1ul * C + c] = w1;
            verify_window[2ul * C + c] = w2;
        }

        for (uint t = 0u; t < L; ++t) {
            const size_t x_idx = size_t(t) * size_t(stride) + size_t(params.in_offset) + c;
            const float own = x_is_f32
                ? float(bfloat(((const device float*)x_in)[x_idx]))
                : float(((const device bfloat*)x_in)[x_idx]);

            if (params.save_window != 0u && verify_window != nullptr) {
                verify_window[size_t(t + 3u) * size_t(C) + c] = own;
            }

            float acc = tap0 * w0;
            acc = acc + (tap1 * w1);
            acc = acc + (tap2 * w2);
            acc = acc + (tap3 * own);

            const float conv = float(bfloat(acc));
            const float res = conv + own;
            const float o = res * params.scale;
            float v = float(bfloat(o));

            if (params.has_residual != 0u) {
                const size_t r_idx = size_t(t) * size_t(C) + c;
                const float rv = res_is_f32
                    ? ((const device float*)residual_in)[r_idx]
                    : float(((const device bfloat*)residual_in)[r_idx]);
                v = rv + v;
            }

            const size_t out_idx = size_t(t) * size_t(C) + c;
            if (params.out_is_f32 != 0u) {
                ((device float*)out)[out_idx] = v;
            } else {
                ((device bfloat*)out)[out_idx] = bfloat(v);
            }

            w0 = w1;
            w1 = w2;
            w2 = own;
        }

        conv_state_inout[0ul * C + c] = w0;
        conv_state_inout[1ul * C + c] = w1;
        conv_state_inout[2ul * C + c] = w2;
    } else {
        // 2D prefill mode (after ink_window_pack populated verify_window [L+3, C]):
        const uint t = gid.y;
        if (t >= L) return;

        const float w0 = verify_window[size_t(t + 0u) * size_t(C) + c];
        const float w1 = verify_window[size_t(t + 1u) * size_t(C) + c];
        const float w2 = verify_window[size_t(t + 2u) * size_t(C) + c];
        const float own = verify_window[size_t(t + 3u) * size_t(C) + c];

        float acc = tap0 * w0;
        acc = acc + (tap1 * w1);
        acc = acc + (tap2 * w2);
        acc = acc + (tap3 * own);

        const float conv = float(bfloat(acc));
        const float res = conv + own;
        const float o = res * params.scale;
        float v = float(bfloat(o));

        if (params.has_residual != 0u) {
            const size_t r_idx = size_t(t) * size_t(C) + c;
            const float rv = res_is_f32
                ? ((const device float*)residual_in)[r_idx]
                : float(((const device bfloat*)residual_in)[r_idx]);
            v = rv + v;
        }

        const size_t out_idx = size_t(t) * size_t(C) + c;
        if (params.out_is_f32 != 0u) {
            ((device float*)out)[out_idx] = v;
        } else {
            ((device bfloat*)out)[out_idx] = bfloat(v);
        }

        if (t == L - 1u) {
            conv_state_inout[0ul * C + c] = verify_window[size_t(L + 0u) * size_t(C) + c];
            conv_state_inout[1ul * C + c] = verify_window[size_t(L + 1u) * size_t(C) + c];
            conv_state_inout[2ul * C + c] = verify_window[size_t(L + 2u) * size_t(C) + c];
        }
    }
}

kernel void ink_short_conv(
    const device bfloat* x_in          [[buffer(0)]],
    const device bfloat* conv_w        [[buffer(1)]],
    device float* conv_state_inout     [[buffer(2)]],
    const device void* residual_in     [[buffer(3)]],
    device void* out                   [[buffer(4)]],
    device float* verify_window_out    [[buffer(5)]],
    constant InkConvParams& params     [[buffer(6)]],
    uint3 gid                          [[thread_position_in_grid]],
    uint3 tgs_per_grid                 [[threadgroups_per_grid]]
) {
    short_conv_impl(
        x_in, false, conv_w, conv_state_inout,
        residual_in, (params._pad0 != 0u),
        out, verify_window_out, params, gid, tgs_per_grid
    );
}

kernel void ink_short_conv_f32(
    const device float* x_in           [[buffer(0)]],
    const device bfloat* conv_w        [[buffer(1)]],
    device float* conv_state_inout     [[buffer(2)]],
    const device float* residual_in    [[buffer(3)]],
    device void* out                   [[buffer(4)]],
    device float* verify_window_out    [[buffer(5)]],
    constant InkConvParams& params     [[buffer(6)]],
    uint3 gid                          [[thread_position_in_grid]],
    uint3 tgs_per_grid                 [[threadgroups_per_grid]]
) {
    short_conv_impl(
        x_in, true, conv_w, conv_state_inout,
        residual_in, true,
        out, verify_window_out, params, gid, tgs_per_grid
    );
}

kernel void ink_dynamic_conv(
    const device bfloat* x_in          [[buffer(0)]],
    const device bfloat* static_w      [[buffer(1)]],
    device float* conv_state_inout     [[buffer(2)]],
    const device void* residual_unused [[buffer(3)]],
    device void* out                   [[buffer(4)]],
    device float* verify_window_out    [[buffer(5)]],
    constant InkConvParams& params     [[buffer(6)]],
    uint3 gid                          [[thread_position_in_grid]],
    uint3 tgs_per_grid                 [[threadgroups_per_grid]]
) {
    #pragma clang fp contract(off)
    (void)residual_unused;
    const uint c = gid.x;
    const uint C = params.channels; // 1024
    const uint L = params.rows;
    if (c >= C || L == 0u) return;

    const uint H = params.n_heads > 0u ? params.n_heads : 8u;
    const uint head = c / (C / H);
    const uint stride = params.in_stride > 0u ? params.in_stride : (C + H * 4u);

    // static_w has shape [4, C]: lag 0 = newest (own), lag 3 = oldest (w0)
    const float sw0 = float(static_w[0ul * C + c]);
    const float sw1 = float(static_w[1ul * C + c]);
    const float sw2 = float(static_w[2ul * C + c]);
    const float sw3 = float(static_w[3ul * C + c]);

    if (tgs_per_grid.y == 1u) {
        float w0 = conv_state_inout[0ul * C + c];
        float w1 = conv_state_inout[1ul * C + c];
        float w2 = conv_state_inout[2ul * C + c];

        if (params.save_window != 0u && verify_window_out != nullptr) {
            verify_window_out[0ul * C + c] = w0;
            verify_window_out[1ul * C + c] = w1;
            verify_window_out[2ul * C + c] = w2;
        }

        for (uint t = 0u; t < L; ++t) {
            const device bfloat* row_ptr = x_in + size_t(t) * size_t(stride);
            const float own = float(row_ptr[params.in_offset + c]);
            if (params.save_window != 0u && verify_window_out != nullptr) {
                verify_window_out[size_t(t + 3u) * size_t(C) + c] = own;
            }

            const device bfloat* drow = row_ptr + params.dyn_offset + head * 4u;
            const float t_lag0 = sw0 + float(drow[0]);
            const float t_lag1 = sw1 + float(drow[1]);
            const float t_lag2 = sw2 + float(drow[2]);
            const float t_lag3 = sw3 + float(drow[3]);

            // Sum over lags newest first, no intermediate bf16 rounding before + own!
            float acc = own * t_lag0;
            acc = acc + (w2 * t_lag1);
            acc = acc + (w1 * t_lag2);
            acc = acc + (w0 * t_lag3);

            const float res = acc + own;
            const float o = res * params.scale;
            const bfloat v_bf = bfloat(o);

            const size_t out_idx = size_t(t) * size_t(C) + c;
            if (params.out_is_f32 != 0u) {
                ((device float*)out)[out_idx] = float(v_bf);
            } else {
                ((device bfloat*)out)[out_idx] = v_bf;
            }

            w0 = w1;
            w1 = w2;
            w2 = own;
        }

        conv_state_inout[0ul * C + c] = w0;
        conv_state_inout[1ul * C + c] = w1;
        conv_state_inout[2ul * C + c] = w2;
    } else {
        const uint t = gid.y;
        if (t >= L) return;

        const float w0 = verify_window_out[size_t(t + 0u) * size_t(C) + c];
        const float w1 = verify_window_out[size_t(t + 1u) * size_t(C) + c];
        const float w2 = verify_window_out[size_t(t + 2u) * size_t(C) + c];
        const float own = verify_window_out[size_t(t + 3u) * size_t(C) + c];

        const device bfloat* drow = x_in + size_t(t) * size_t(stride) + params.dyn_offset + head * 4u;
        float acc = own * (sw0 + float(drow[0]));
        acc = acc + (w2 * (sw1 + float(drow[1])));
        acc = acc + (w1 * (sw2 + float(drow[2])));
        acc = acc + (w0 * (sw3 + float(drow[3])));

        const float o = (acc + own) * params.scale;
        const bfloat v_bf = bfloat(o);

        const size_t out_idx = size_t(t) * size_t(C) + c;
        if (params.out_is_f32 != 0u) {
            ((device float*)out)[out_idx] = float(v_bf);
        } else {
            ((device bfloat*)out)[out_idx] = v_bf;
        }

        if (t == L - 1u) {
            conv_state_inout[0ul * C + c] = verify_window_out[size_t(L + 0u) * size_t(C) + c];
            conv_state_inout[1ul * C + c] = verify_window_out[size_t(L + 1u) * size_t(C) + c];
            conv_state_inout[2ul * C + c] = verify_window_out[size_t(L + 2u) * size_t(C) + c];
        }
    }
}

typedef struct {
    u32_t keep_offset; // accepted + 1
    u32_t channels;    // 1024 or 2304
} InkConvRollbackParams;

kernel void ink_conv_rollback(
    const device float* verify_window      [[buffer(0)]],
    device float* conv_state_out           [[buffer(1)]],
    constant InkConvRollbackParams& params [[buffer(2)]],
    uint c                                 [[thread_position_in_grid]]
) {
    if (c >= params.channels) return;
    const uint C = params.channels;
    const uint k = params.keep_offset;
    conv_state_out[0ul * C + c] = verify_window[size_t(k + 0u) * size_t(C) + c];
    conv_state_out[1ul * C + c] = verify_window[size_t(k + 1u) * size_t(C) + c];
    conv_state_out[2ul * C + c] = verify_window[size_t(k + 2u) * size_t(C) + c];
}

// ============================================================================
// 8. ink_qkv_prep — Fused L2-Clip (Q, K, R), Unit-RMS (V), Log-Tau & KV Write
// ============================================================================

inline void write_kv_head_128(
    const float4 vals_f32, // 4 elems owned by lane (lane * 4 .. lane * 4 + 3)
    const uint lane,
    const uint slot,
    const uint hk,
    const bool is_v,
    const uint kv_mode,
    device void* cache_buf,
    device bfloat* kv_scales
) {
    const bfloat4 bf = bfloat4(vals_f32);
    if (kv_mode == 0u) {
        device bfloat* dst = (device bfloat*)cache_buf + (size_t(slot) * 8ul + hk) * 128ul + lane * 4u;
        *(device uint2*)dst = as_type<uint2>(bf);
    } else if (kv_mode == 1u) {
        // Symmetric Q8 per-head: kv_scales layout [kv_cap, 16] bf16 (0..7 K, 8..15 V)
        const float4 rf = float4(bf);
        float amax = max(max(metal::abs(rf.x), metal::abs(rf.y)),
                         max(metal::abs(rf.z), metal::abs(rf.w)));
        amax = simd_max(amax);
        const bfloat sc_bf = bfloat(amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f);
        if (lane == 0u) {
            kv_scales[size_t(slot) * 16ul + (is_v ? (8u + hk) : hk)] = sc_bf;
        }
        const float sc = float(sc_bf);
        const float inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        const char4 q4 = char4(
            int8_t(clamp(rint(rf.x * inv_s), -127.0f, 127.0f)),
            int8_t(clamp(rint(rf.y * inv_s), -127.0f, 127.0f)),
            int8_t(clamp(rint(rf.z * inv_s), -127.0f, 127.0f)),
            int8_t(clamp(rint(rf.w * inv_s), -127.0f, 127.0f))
        );
        device char4* dst = (device char4*)((device int8_t*)cache_buf + (size_t(slot) * 8ul + hk) * 128ul + lane * 4u);
        *dst = q4;
    } else if (kv_mode == 2u) {
        // Symmetric Q4 group_size=32 (8 lanes = 32 elems per group -> 4 groups per head):
        // kv_scales layout [kv_cap, 64] bf16 (0..31 K, 32..63 V); cache_buf uint8 [kv_cap, 8, 64]
        const float4 rf = float4(bf);
        float amax = max(max(metal::abs(rf.x), metal::abs(rf.y)),
                         max(metal::abs(rf.z), metal::abs(rf.w)));
        // Reduce across 8-lane sub-warp (32 elements = 1 group)
        amax = max(amax, simd_shuffle_xor(amax, 1u));
        amax = max(amax, simd_shuffle_xor(amax, 2u));
        amax = max(amax, simd_shuffle_xor(amax, 4u));
        const uint grp = lane >> 3; // 0..3
        const bfloat sc_bf = bfloat(amax > 0.0f ? (amax * (1.0f / 7.0f)) : 0.0f);
        if ((lane & 7u) == 0u) {
            kv_scales[size_t(slot) * 64ul + (is_v ? 32u : 0u) + hk * 4u + grp] = sc_bf;
        }
        const float sc = float(sc_bf);
        const float inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        const uint8_t n0 = uint8_t(int(clamp(rint(rf.x * inv_s), -8.0f, 7.0f)) + 8);
        const uint8_t n1 = uint8_t(int(clamp(rint(rf.y * inv_s), -8.0f, 7.0f)) + 8);
        const uint8_t n2 = uint8_t(int(clamp(rint(rf.z * inv_s), -8.0f, 7.0f)) + 8);
        const uint8_t n3 = uint8_t(int(clamp(rint(rf.w * inv_s), -8.0f, 7.0f)) + 8);
        device uint8_t* dst = (device uint8_t*)cache_buf + (size_t(slot) * 8ul + hk) * 64ul + lane * 2u;
        dst[0] = uint8_t(n0 | (n1 << 4));
        dst[1] = uint8_t(n2 | (n3 << 4));
    }
}

kernel void ink_qkv_prep(
    const device bfloat* q_src          [[buffer(0)]],
    const device bfloat* k_conv_out     [[buffer(1)]],
    const device float* v_conv_out      [[buffer(2)]],
    const device bfloat* q_scale        [[buffer(3)]],
    const device bfloat* r_scale        [[buffer(4)]],
    device bfloat* q_out                [[buffer(5)]],
    device bfloat* r_out                [[buffer(6)]],
    device void* k_cache                [[buffer(7)]],
    device void* v_cache                [[buffer(8)]],
    device bfloat* kv_scales            [[buffer(9)]],
    constant InkQkvPrepParams& params   [[buffer(10)]],
    uint3 tg_pos                        [[threadgroup_position_in_grid]],
    uint3 tgs_per_grid                  [[threadgroups_per_grid]],
    uint3 tg_size                       [[threads_per_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]],
    uint sg                             [[simdgroup_index_in_threadgroup]]
) {
    const uint nsg = tg_size.x >> 5;
    uint row = 0u;
    uint sg_in_row = 0u;
    uint sgs_per_row = nsg;

    if (tgs_per_grid.y > 1u || (params.rows == 1u && tgs_per_grid.x > 1u)) {
        row = tg_pos.y;
        sg_in_row = tg_pos.x * nsg + sg;
        sgs_per_row = tgs_per_grid.x * nsg;
    } else {
        row = tg_pos.x;
        sg_in_row = sg;
        sgs_per_row = nsg;
    }
    if (row >= params.rows || sgs_per_row == 0u) return;

    const uint pos = params.pos_offset + row;
    float tau = 1.0f;
    if (params.is_sliding == 0u) {
        const float ratio = max(float(pos + 1u) / params.log_floor, 1.0f);
        tau = 1.0f + params.log_alpha * metal::log(ratio);
    }

    const uint slot = (params.kv_write_pos + row) % params.kv_cap;
    const device bfloat* q_row = q_src + size_t(row) * size_t(params.q_in_stride);

    for (uint w = sg_in_row; w < 24u; w += sgs_per_row) {
        // 1) Q head w: [128] L2 clip + tau
        const uint d0 = lane * 4u;
        const uint2 q_raw = *(const device uint2*)(q_row + w * 128u + d0);
        const uint2 qs_raw = *(const device uint2*)(q_scale + w * 128u + d0);
        const float4 qf = float4(as_type<bfloat4>(q_raw)) * float4(as_type<bfloat4>(qs_raw));
        const float q_sq = simd_sum(dot(qf, qf));
        const float q_fac = min(params.qk_clip / (metal::sqrt(q_sq) + 1e-6f), 1.0f);
        bfloat4 q_bf = bfloat4(qf * q_fac);
        if (params.is_sliding == 0u) {
            q_bf = bfloat4(float4(q_bf) * tau);
        }
        *(device uint2*)(q_out + (size_t(row) * 24ul + w) * 128ul + d0) = as_type<uint2>(q_bf);

        // 2) R head w: [16] L2 clip + tau (lanes 0..15)
        float rf = 0.0f;
        if (lane < 16u) {
            rf = float(q_row[params.r_in_offset + w * 16u + lane]) * float(r_scale[w * 16u + lane]);
        }
        const float r_sq = simd_sum(rf * rf);
        const float r_fac = min(params.r_clip / (metal::sqrt(r_sq) + 1e-6f), 1.0f);
        if (lane < 16u) {
            bfloat r_bf = bfloat(rf * r_fac);
            if (params.is_sliding == 0u) {
                r_bf = bfloat(float(r_bf) * tau);
            }
            r_out[(size_t(row) * 24ul + w) * 16ul + lane] = r_bf;
        }

        // 3) K head (w in 0..7): [128] L2 clip -> write k_cache
        if (w < 8u) {
            const uint2 k_raw = *(const device uint2*)(k_conv_out + (size_t(row) * 8ul + w) * 128ul + d0);
            const float4 kf = float4(as_type<bfloat4>(k_raw));
            const float k_sq = simd_sum(dot(kf, kf));
            const float k_fac = min(params.qk_clip / (metal::sqrt(k_sq) + 1e-6f), 1.0f);
            write_kv_head_128(kf * k_fac, lane, slot, w, false, params.kv_mode, k_cache, kv_scales);
        } else if (w < 16u) {
            // 4) V head (w - 8 in 0..7): [128] unit_rms -> write v_cache
            const uint hk = w - 8u;
            const float4 vf = *(const device float4*)(v_conv_out + (size_t(row) * 8ul + hk) * 128ul + d0);
            const float v_sq = simd_sum(dot(vf, vf));
            const float v_inv = metal::rsqrt(v_sq * (1.0f / 128.0f) + 1e-6f);
            write_kv_head_128(vf * v_inv, lane, slot, hk, true, params.kv_mode, v_cache, kv_scales);
        }
    }
}

// ============================================================================
// 9. ink_banded_attention — Fused Rel-Bias + Sink + Causal/Sliding Ring + Gate
//    Includes Multi-Simdgroup Flash-Decoding (L=1..16) & Matrix Flash-Prefill!
// ============================================================================

inline float4 read_kv_head_128(
    const uint lane,
    const uint slot,
    const uint hk,
    const bool is_v,
    const uint kv_mode,
    const device void* cache_buf,
    const device bfloat* kv_scales
) {
    if (kv_mode == 0u) {
        const device bfloat* src = (const device bfloat*)cache_buf + (size_t(slot) * 8ul + hk) * 128ul + lane * 4u;
        return float4(as_type<bfloat4>(*(const device uint2*)src));
    } else if (kv_mode == 1u) {
        const float sc = float(kv_scales[size_t(slot) * 16ul + (is_v ? (8u + hk) : hk)]);
        const device char4* src = (const device char4*)((const device int8_t*)cache_buf + (size_t(slot) * 8ul + hk) * 128ul + lane * 4u);
        const char4 q4 = *src;
        return float4(float(q4.x), float(q4.y), float(q4.z), float(q4.w)) * sc;
    } else {
        const uint grp = lane >> 3;
        const float sc = float(kv_scales[size_t(slot) * 64ul + (is_v ? 32u : 0u) + hk * 4u + grp]);
        const device uint8_t* src = (const device uint8_t*)cache_buf + (size_t(slot) * 8ul + hk) * 64ul + lane * 2u;
        const uint8_t b0 = src[0];
        const uint8_t b1 = src[1];
        return float4(
            float(int(b0 & 0xFu) - 8),
            float(int(b0 >> 4) - 8),
            float(int(b1 & 0xFu) - 8),
            float(int(b1 >> 4) - 8)
        ) * sc;
    }
}

inline void banded_attn_single_row_head(
    const uint row,
    const uint h,
    const device bfloat* q,
    const device bfloat* r,
    const device bfloat* rel_proj,
    const device bfloat* gate_sink_src,
    const device void* k_cache,
    const device void* v_cache,
    const device bfloat* kv_scales,
    device bfloat* attn_out,
    constant InkAttnParams& params,
    const uint tid,
    const uint nt,
    const uint lane,
    const uint sg,
    threadgroup float* sram // >= 1024 + 32 floats
) {
    const uint nsg = nt >> 5;
    const uint hk = h / 3u;
    const int L = int(params.rows);
    const int S = int(params.total_seq);
    const int a_row = S - L + int(row);
    const int k_lo = (params.is_sliding != 0u) ? max(0, a_row - 1023) : 0;
    const int max_dist = min(1024, a_row - k_lo + 1);

    // 1) Coalesced precomputation of rel_bias[0 .. max_dist-1] into SRAM (<= 4 KB)
    const device bfloat* rp = r + (size_t(row) * 24ul + h) * 16ul;
    float r_vec[16];
    #pragma unroll
    for (uint i = 0; i < 16u; ++i) {
        r_vec[i] = float(rp[i]);
    }
    for (int d = int(tid); d < max_dist; d += int(nt)) {
        float acc = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 16u; ++i) {
            acc += r_vec[i] * float(rel_proj[i * 1024u + uint(d)]);
        }
        sram[d] = float(bfloat(acc));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2) Multi-simdgroup Flash-Decoding split over keys [k_lo .. a_row]
    const uint2 q_raw = *(const device uint2*)(q + (size_t(row) * 24ul + h) * 128ul + lane * 4u);
    const float4 qv = float4(as_type<bfloat4>(q_raw));

    float m_sg = -INFINITY;
    float l_sg = 0.0f;
    float4 o_sg = float4(0.0f);

    int pos_k = k_lo + int(sg);
    const int step2 = int(nsg) * 2;
    for (; pos_k + int(nsg) <= a_row; pos_k += step2) {
        const int pos_k1 = pos_k + int(nsg);
        const uint slot0 = (params.is_sliding != 0u) ? (uint(pos_k) % params.kv_cap) : uint(pos_k);
        const uint slot1 = (params.is_sliding != 0u) ? (uint(pos_k1) % params.kv_cap) : uint(pos_k1);

        // Pipeline both KV key loads before simd_sum/exp to hide memory latency!
        const float4 kv0 = read_kv_head_128(lane, slot0, hk, false, params.kv_mode, k_cache, kv_scales);
        const float4 kv1 = read_kv_head_128(lane, slot1, hk, false, params.kv_mode, k_cache, kv_scales);
        const float4 vv0 = read_kv_head_128(lane, slot0, hk, true, params.kv_mode, v_cache, kv_scales);
        const float4 vv1 = read_kv_head_128(lane, slot1, hk, true, params.kv_mode, v_cache, kv_scales);

        const int dist0 = a_row - pos_k;
        float s0 = simd_sum(dot(qv, kv0)) * params.scale + ((dist0 < 1024) ? sram[dist0] : 0.0f);
        const float m_mid = max(m_sg, s0);
        const float alpha0 = (m_sg == -INFINITY) ? 0.0f : metal::exp(m_sg - m_mid);
        const float p0 = metal::exp(s0 - m_mid);
        l_sg = l_sg * alpha0 + p0;
        o_sg = o_sg * alpha0 + p0 * vv0;
        m_sg = m_mid;

        const int dist1 = a_row - pos_k1;
        float s1 = simd_sum(dot(qv, kv1)) * params.scale + ((dist1 < 1024) ? sram[dist1] : 0.0f);
        const float m_new = max(m_sg, s1);
        const float alpha1 = metal::exp(m_sg - m_new);
        const float p1 = metal::exp(s1 - m_new);
        l_sg = l_sg * alpha1 + p1;
        o_sg = o_sg * alpha1 + p1 * vv1;
        m_sg = m_new;
    }
    if (pos_k <= a_row) {
        const uint slot = (params.is_sliding != 0u) ? (uint(pos_k) % params.kv_cap) : uint(pos_k);
        const float4 kv = read_kv_head_128(lane, slot, hk, false, params.kv_mode, k_cache, kv_scales);
        const int dist = a_row - pos_k;
        float s = simd_sum(dot(qv, kv)) * params.scale + ((dist < 1024) ? sram[dist] : 0.0f);
        const float m_new = max(m_sg, s);
        const float alpha = (m_sg == -INFINITY) ? 0.0f : metal::exp(m_sg - m_new);
        const float p = metal::exp(s - m_new);
        const float4 vv = read_kv_head_128(lane, slot, hk, true, params.kv_mode, v_cache, kv_scales);
        l_sg = l_sg * alpha + p;
        o_sg = o_sg * alpha + p * vv;
        m_sg = m_new;
    }

    const float sink_logit = float(gate_sink_src[size_t(row) * size_t(params.gate_stride) + params.sink_offset + h]);

    if (nsg == 1u) {
        const float m_glob = max(sink_logit, m_sg);
        const float w_sg = (m_sg == -INFINITY) ? 0.0f : metal::exp(m_sg - m_glob);
        const float l_glob = metal::exp(sink_logit - m_glob) + l_sg * w_sg;
        const float inv_l = 1.0f / l_glob;
        const bfloat4 attn_bf = bfloat4(o_sg * (w_sg * inv_l));
        const uint2 g_raw = *(const device uint2*)(gate_sink_src + size_t(row) * size_t(params.gate_stride) + params.gate_offset + h * 128u + lane * 4u);
        const float4 gf = float4(as_type<bfloat4>(g_raw));
        const float4 sig_g = float4(safe_sigmoid(gf.x), safe_sigmoid(gf.y), safe_sigmoid(gf.z), safe_sigmoid(gf.w));
        const bfloat4 out_bf = bfloat4(float4(attn_bf) * sig_g);
        *(device uint2*)(attn_out + size_t(row) * 3072ul + h * 128u + lane * 4u) = as_type<uint2>(out_bf);
        return;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Reuse sram: [0 .. nsg*128 - 1] (<= 2048) for o_sg, [2048 .. 2063] for m_sg, [2064 .. 2079] for l_sg
    *(threadgroup float4*)(sram + sg * 128u + lane * 4u) = o_sg;
    if (lane == 0u) {
        sram[2048u + sg] = m_sg;
        sram[2064u + sg] = l_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float m_glob = sink_logit;
        for (uint s = 0; s < nsg; ++s) {
            m_glob = max(m_glob, sram[2048u + s]);
        }
        float l_glob = metal::exp(sink_logit - m_glob);
        float4 o_glob = float4(0.0f);
        for (uint s = 0; s < nsg; ++s) {
            const float ms = sram[2048u + s];
            if (ms > -INFINITY) {
                const float ws = metal::exp(ms - m_glob);
                l_glob += sram[2064u + s] * ws;
                o_glob += (*(threadgroup float4*)(sram + s * 128u + lane * 4u)) * ws;
            }
        }
        const float inv_l = 1.0f / l_glob;
        const bfloat4 attn_bf = bfloat4(o_glob * inv_l);
        const uint2 g_raw = *(const device uint2*)(gate_sink_src + size_t(row) * size_t(params.gate_stride) + params.gate_offset + h * 128u + lane * 4u);
        const float4 gf = float4(as_type<bfloat4>(g_raw));
        const float4 sig_g = float4(safe_sigmoid(gf.x), safe_sigmoid(gf.y), safe_sigmoid(gf.z), safe_sigmoid(gf.w));
        const bfloat4 out_bf = bfloat4(float4(attn_bf) * sig_g);
        *(device uint2*)(attn_out + size_t(row) * 3072ul + h * 128u + lane * 4u) = as_type<uint2>(out_bf);
    }
}

kernel void ink_banded_attention(
    const device bfloat* q             [[buffer(0)]],
    const device bfloat* r             [[buffer(1)]],
    const device bfloat* rel_proj      [[buffer(2)]],
    const device bfloat* gate_sink_src [[buffer(3)]],
    const device void* k_cache         [[buffer(4)]],
    const device void* v_cache         [[buffer(5)]],
    const device bfloat* kv_scales     [[buffer(6)]],
    device bfloat* attn_out            [[buffer(7)]],
    constant InkAttnParams& params     [[buffer(8)]],
    uint3 tg_pos                       [[threadgroup_position_in_grid]],
    uint3 tgs_per_grid                 [[threadgroups_per_grid]],
    uint3 tid_vec                      [[thread_position_in_threadgroup]],
    uint3 tg_size                      [[threads_per_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]]
) {
    const uint L = params.rows;
    if (L == 0u) return;

    const uint tid = tid_vec.x;
    const uint nt = tg_size.x;

    // ------------------------------------------------------------------------
    // Flash Banded Prefill Path: Grid ((L+31)/32, 24, 1), TG=128, BF16/Q8/Q4 KV!
    // Uses simdgroup_bfloat8x8 (BQ=32, BK=16) on Apple GPU matrix units!
    // ------------------------------------------------------------------------
    const uint q_tiles_32 = (L + 31u) >> 5;
    if (L >= 32u && nt == 128u &&
        tgs_per_grid.y == 24u && tgs_per_grid.x == q_tiles_32 && L != 24u) {
        constexpr int BQ = 32;
        constexpr int BK = 16;
        constexpr int D = 128;
        constexpr int LDK = BK + 8; // 24
        constexpr int LDV = D + 8;  // 136
        constexpr float LOG2E = 1.4426950408889634f;

        threadgroup bfloat Ks[D * LDK];  // 6,144 bytes
        threadgroup bfloat Vs[BK * LDV]; // 4,352 bytes

        const int qt = int(tg_pos.x);
        const uint h = tg_pos.y;
        const uint hk = h / 3u;
        const int q0 = qt * BQ;
        const int S = int(params.total_seq);

        const short qid = short(lane >> 2);
        const short fm = (qid & 4) + short((lane >> 1) & 3u);
        const short fn = (qid & 2) * 2 + short(lane & 1u) * 2;
        const int row = q0 + int(sg) * 8 + int(fm);
        const bool row_ok = (row < int(L));
        const int a_row = S - int(L) + row;
        const float qscale = params.scale * LOG2E;

        simdgroup_bfloat8x8 Qf[D / 8];
        for (int db = 0; db < D / 8; ++db) {
            bfloat2 qv = bfloat2(bfloat(0.0f));
            if (row_ok) {
                const device bfloat* qp = q + (size_t(row) * 24ul + h) * 128ul + db * 8 + fn;
                qv = bfloat2(qp[0], qp[1]);
            }
            Qf[db].thread_elements()[0] = qv.x;
            Qf[db].thread_elements()[1] = qv.y;
        }

        float r_reg[16];
        if (row_ok) {
            const device bfloat* rp = r + (size_t(row) * 24ul + h) * 16ul;
            #pragma unroll
            for (int i = 0; i < 16; ++i) r_reg[i] = float(rp[i]);
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) r_reg[i] = 0.0f;
        }

        simdgroup_float8x8 Of[D / 8];
        for (int db = 0; db < D / 8; ++db) {
            Of[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        float m = row_ok
            ? float(gate_sink_src[size_t(row) * size_t(params.gate_stride) + params.sink_offset + h]) * LOG2E
            : 0.0f;
        float l = 1.0f;

        const int a_first = S - int(L) + q0;
        const int a_last = S - int(L) + min(q0 + BQ, int(L)) - 1;
        const int lo = (params.is_sliding != 0u) ? max(0, a_first - 1023) : 0;
        const int k_begin = (lo / BK) * BK;

        const device bfloat* k_base_ptr = (const device bfloat*)k_cache;
        const device bfloat* v_base_ptr = (const device bfloat*)v_cache;

        for (int k0 = k_begin; k0 <= a_last; k0 += BK) {
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int c = int(tid); c < (BK * D) / 8; c += 128) {
                const int rk = c / (D / 8);
                const int col = (c % (D / 8)) * 8;
                const int key = k0 + rk;
                bfloat4 k_lo4 = bfloat4(bfloat(0.0f));
                bfloat4 k_hi4 = bfloat4(bfloat(0.0f));
                bfloat4 v_lo4 = bfloat4(bfloat(0.0f));
                bfloat4 v_hi4 = bfloat4(bfloat(0.0f));
                if (key < S) {
                    const uint slot = (params.is_sliding != 0u)
                        ? (uint(key) % params.kv_cap)
                        : uint(key);
                    if (params.kv_mode == 0u) {
                        const size_t kv_off = (size_t(slot) * 8ul + hk) * 128ul + uint(col);
                        const uint4 kw = *(const device uint4*)(k_base_ptr + kv_off);
                        const uint4 vw = *(const device uint4*)(v_base_ptr + kv_off);
                        k_lo4 = as_type<bfloat4>(kw.xy);
                        k_hi4 = as_type<bfloat4>(kw.zw);
                        v_lo4 = as_type<bfloat4>(vw.xy);
                        v_hi4 = as_type<bfloat4>(vw.zw);
                    } else {
                        const uint lp0 = uint(col) >> 2;
                        k_lo4 = bfloat4(read_kv_head_128(lp0, slot, hk, false, params.kv_mode, k_cache, kv_scales));
                        k_hi4 = bfloat4(read_kv_head_128(lp0 + 1u, slot, hk, false, params.kv_mode, k_cache, kv_scales));
                        v_lo4 = bfloat4(read_kv_head_128(lp0, slot, hk, true, params.kv_mode, v_cache, kv_scales));
                        v_hi4 = bfloat4(read_kv_head_128(lp0 + 1u, slot, hk, true, params.kv_mode, v_cache, kv_scales));
                    }
                }

                threadgroup bfloat* kd = Ks + col * LDK + rk;
                kd[0 * LDK] = k_lo4.x; kd[1 * LDK] = k_lo4.y; kd[2 * LDK] = k_lo4.z; kd[3 * LDK] = k_lo4.w;
                kd[4 * LDK] = k_hi4.x; kd[5 * LDK] = k_hi4.y; kd[6 * LDK] = k_hi4.z; kd[7 * LDK] = k_hi4.w;

                threadgroup bfloat* vd = Vs + rk * LDV + col;
                vd[0] = v_lo4.x; vd[1] = v_lo4.y; vd[2] = v_lo4.z; vd[3] = v_lo4.w;
                vd[4] = v_hi4.x; vd[5] = v_hi4.y; vd[6] = v_hi4.z; vd[7] = v_hi4.w;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (q0 + int(sg) * 8 >= int(L)) {
                continue;
            }

            simdgroup_float8x8 Sf[BK / 8];
            for (int kb = 0; kb < BK / 8; ++kb) {
                Sf[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                for (int db = 0; db < D / 8; ++db) {
                    simdgroup_bfloat8x8 Kt;
                    simdgroup_load(Kt, Ks + db * 8 * LDK + kb * 8, LDK);
                    simdgroup_multiply_accumulate(Sf[kb], Qf[db], Kt, Sf[kb]);
                }
            }

            float rmax = -INFINITY;
            for (int kb = 0; kb < BK / 8; ++kb) {
                for (int e = 0; e < 2; ++e) {
                    const int key = k0 + kb * 8 + fn + e;
                    const int dist = a_row - key;
                    const bool vis = row_ok && (dist >= 0) && (key >= 0) &&
                                     (params.is_sliding == 0u || dist < 1024);
                    float s = Sf[kb].thread_elements()[e] * qscale;
                    if (vis) {
                        if (dist < 1024) {
                            float racc = 0.0f;
                            #pragma unroll
                            for (int i = 0; i < 16; ++i) {
                                racc += r_reg[i] * float(rel_proj[i * 1024 + dist]);
                            }
                            s += float(bfloat(racc)) * LOG2E;
                        }
                    } else {
                        s = -INFINITY;
                    }
                    Sf[kb].thread_elements()[e] = s;
                    rmax = max(rmax, s);
                }
            }

            rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
            rmax = max(rmax, simd_shuffle_xor(rmax, 8u));
            const float m_new = max(m, rmax);
            const float factor = fast::exp2(m - m_new);
            float rsum = 0.0f;
            simdgroup_bfloat8x8 Pf[BK / 8];
            for (int kb = 0; kb < BK / 8; ++kb) {
                for (int e = 0; e < 2; ++e) {
                    const float p = fast::exp2(Sf[kb].thread_elements()[e] - m_new);
                    Pf[kb].thread_elements()[e] = bfloat(p);
                    rsum += p;
                }
            }
            rsum += simd_shuffle_xor(rsum, 1u);
            rsum += simd_shuffle_xor(rsum, 8u);
            l = l * factor + rsum;
            m = m_new;

            for (int db = 0; db < D / 8; ++db) {
                Of[db].thread_elements()[0] *= factor;
                Of[db].thread_elements()[1] *= factor;
                for (int kb = 0; kb < BK / 8; ++kb) {
                    simdgroup_bfloat8x8 Vm;
                    simdgroup_load(Vm, Vs + kb * 8 * LDV + db * 8, LDV);
                    simdgroup_multiply_accumulate(Of[db], Pf[kb], Vm, Of[db]);
                }
            }
        }

        if (row_ok) {
            const float inv = 1.0f / l;
            device bfloat* op = attn_out + size_t(row) * 3072ul + h * 128u;
            const device bfloat* gp = gate_sink_src + size_t(row) * size_t(params.gate_stride) + params.gate_offset + h * 128u;
            for (int db = 0; db < D / 8; ++db) {
                const int c0 = db * 8 + fn;
                const bfloat a0 = bfloat(Of[db].thread_elements()[0] * inv);
                const bfloat a1 = bfloat(Of[db].thread_elements()[1] * inv);
                op[c0 + 0] = bfloat(float(a0) * safe_sigmoid(float(gp[c0 + 0])));
                op[c0 + 1] = bfloat(float(a1) * safe_sigmoid(float(gp[c0 + 1])));
            }
        }
        return;
    }

    // ------------------------------------------------------------------------
    // Multi-Simdgroup Flash-Decoding Path (TG = 512 -> 16 SGs, 8.3 KB SRAM!)
    // ------------------------------------------------------------------------
    threadgroup float sram[2080]; // 16*128 + 32 floats = 8.3 KB (3+ TGs/core!)

    if (tgs_per_grid.x == 24u && tgs_per_grid.y >= 1u) {
        const uint h = tg_pos.x;
        for (uint row = tg_pos.y; row < L; row += tgs_per_grid.y) {
            banded_attn_single_row_head(
                row, h, q, r, rel_proj, gate_sink_src,
                k_cache, v_cache, kv_scales, attn_out, params,
                tid, nt, lane, sg, sram
            );
            if (row + tgs_per_grid.y < L) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else if (tgs_per_grid.y == 24u) {
        const uint h = tg_pos.y;
        for (uint row = tg_pos.x; row < L; row += tgs_per_grid.x) {
            banded_attn_single_row_head(
                row, h, q, r, rel_proj, gate_sink_src,
                k_cache, v_cache, kv_scales, attn_out, params,
                tid, nt, lane, sg, sram
            );
            if (row + tgs_per_grid.x < L) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        const uint total_rh = L * 24u;
        for (uint rh = tg_pos.x; rh < total_rh; rh += tgs_per_grid.x) {
            const uint row = rh / 24u;
            const uint h = rh % 24u;
            banded_attn_single_row_head(
                row, h, q, r, rel_proj, gate_sink_src,
                k_cache, v_cache, kv_scales, attn_out, params,
                tid, nt, lane, sg, sram
            );
            if (rh + tgs_per_grid.x < total_rh) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

// ============================================================================
// 10A. ink_moe_route — Fused 128-Expert Dot + Sigmoid + Biased Top-8 Selection
// ============================================================================

kernel void ink_moe_route(
    const device bfloat* x_norm        [[buffer(0)]],
    const device float* router_w       [[buffer(1)]],
    const device float* router_bias    [[buffer(2)]],
    device uint32_t* topk_idx          [[buffer(3)]],
    device float* topk_weights         [[buffer(4)]],
    constant InkMoeParams& params      [[buffer(5)]],
    uint3 tg_pos                       [[threadgroup_position_in_grid]],
    uint3 tid_vec                      [[thread_position_in_threadgroup]],
    uint3 tg_size                      [[threads_per_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_pos.x;
    if (row >= params.rows) return;

    const uint tid = tid_vec.x;
    const uint nt = tg_size.x;
    const uint nsg = nt >> 5;
    const uint H = params.hidden;    // 2304
    const uint E = params.n_experts; // 128
    const uint K = params.top_k;     // 8

    threadgroup float sx[2304];
    threadgroup float s_logits[128];

    const device bfloat* xp = x_norm + size_t(row) * size_t(H);
    for (uint d = tid; d < H; d += nt) {
        sx[d] = float(xp[d]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Compute 128 expert logits with coalesced float4 loads across 32 lanes
    if (H == 2304u && E == 128u && nsg >= 4u) {
        // Each simdgroup processes 4 experts per step (e0..e0+3), reusing sx[d..d+3]!
        for (uint e0 = sg * 4u; e0 < 128u; e0 += nsg * 4u) {
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            const device float* rw0 = router_w + size_t(e0 + 0u) * 2304ul;
            const device float* rw1 = router_w + size_t(e0 + 1u) * 2304ul;
            const device float* rw2 = router_w + size_t(e0 + 2u) * 2304ul;
            const device float* rw3 = router_w + size_t(e0 + 3u) * 2304ul;

            for (uint d_base = 0u; d_base < 2304u; d_base += 128u) {
                const uint d = d_base + lane * 4u;
                const float4 xv = float4(sx[d + 0u], sx[d + 1u], sx[d + 2u], sx[d + 3u]);
                acc0 += dot(xv, *(const device float4*)(rw0 + d));
                acc1 += dot(xv, *(const device float4*)(rw1 + d));
                acc2 += dot(xv, *(const device float4*)(rw2 + d));
                acc3 += dot(xv, *(const device float4*)(rw3 + d));
            }
            const float s0 = simd_sum(acc0);
            const float s1 = simd_sum(acc1);
            const float s2 = simd_sum(acc2);
            const float s3 = simd_sum(acc3);
            if (lane == 0u) {
                s_logits[e0 + 0u] = s0;
                s_logits[e0 + 1u] = s1;
                s_logits[e0 + 2u] = s2;
                s_logits[e0 + 3u] = s3;
            }
        }
    } else {
        for (uint e = sg; e < E; e += max(nsg, 1u)) {
            float acc = 0.0f;
            const device float* rw = router_w + size_t(e) * size_t(H);
            for (uint d = lane; d < H; d += 32u) {
                acc += sx[d] * rw[d];
            }
            const float s = simd_sum(acc);
            if (lane == 0u) s_logits[e] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Exact Inkling 2 Top-8 selection in simdgroup 0 (matches _ROUTER_SOURCE)
    if (sg == 0u) {
        float sc[4];
        float key[4];
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) {
            const uint e = lane + 32u * j;
            if (e < E) {
                const float s = safe_sigmoid(s_logits[e]);
                sc[j] = s;
                key[j] = s + router_bias[e];
            } else {
                sc[j] = 0.0f;
                key[j] = -INFINITY;
            }
        }

        float picked[8];
        uint chosen[8];
        float total = 0.0f;

        for (uint k = 0; k < K; ++k) {
            float best = -INFINITY;
            uint bj = 0u;
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                if (key[j] > best) {
                    best = key[j];
                    bj = j;
                }
            }
            const float top = simd_max(best);
            const uint mine = (best == top) ? (lane + 32u * bj) : 0xFFFFFFFFu;
            const uint win = simd_min(mine);
            float s = (lane == (win & 31u)) ? sc[win >> 5] : 0.0f;
            s = simd_sum(s);
            if (lane == (win & 31u)) {
                key[win >> 5] = -INFINITY;
            }
            picked[k] = s;
            chosen[k] = win;
            total += s;
        }

        if (lane == 0u) {
            const float norm = params.route_scale / (total + 1e-20f);
            for (uint k = 0; k < K; ++k) {
                topk_idx[row * K + k] = chosen[k];
                topk_weights[row * K + k] = picked[k] * norm;
            }
        }
    }
}

// ============================================================================
// 10B. ink_moe_w13_act — 128-bit uint4 Expert-Coalesced NVFP4 / Q4 Gate+Up
//      4 lanes per row -> 8 rows (4 gate+up pairs!) per SG, 100% uint4 loads!
// ============================================================================

inline void moe_w13_pairs4_sg(
    const device bfloat* x_norm,
    const uint expert_e,
    const uint m_cnt,
    const thread uint* match_rows,
    const thread uint* match_slots,
    const device uint32_t* w13_weight,
    const device void* w13_scales,
    const device bfloat* w13_biases,
    const bfloat post_scale_bf,
    device bfloat* act_out,
    constant InkMoeParams& params,
    const uint i0, // base pair index (processes i0 + 0..3)
    const uint lane
) {
    const uint H = params.hidden; // 2304
    const uint sub = lane & 3u;   // 0..3 (4 lanes * 32 weights = 128 weights per step!)
    const uint r_sub = lane >> 2; // 0..7 (8 rows: gate0, up0, gate1, up1, gate2, up2, gate3, up3)
    const uint pair_idx = i0 + (r_sub >> 1);
    const uint w_row = 2u * i0 + r_sub;
    const bool valid_row = (pair_idx < params.inter);

    // Fast scalar-accumulator decode path when m_cnt == 1 (zero stack indexing, max occupancy!):
    if (m_cnt == 1u) {
        float acc0 = 0.0f;
        const device bfloat* xrow0 = x_norm + size_t(match_rows[0]) * size_t(H);
        if (params.mode == 4u) {
            const uint w_stride = H >> 3;
            const uint s_stride = H >> 4;
            const size_t row_w_off = (size_t(expert_e) * size_t(2u * params.inter) + size_t(w_row)) * size_t(w_stride);
            const size_t row_s_off = (size_t(expert_e) * size_t(2u * params.inter) + size_t(w_row)) * size_t(s_stride);
            for (uint k_base = 0u; k_base < H; k_base += 128u) {
                const uint k_col = k_base + sub * 32u;
                const device uint4* xp = (const device uint4*)(xrow0 + k_col);
                const uint4 u0 = xp[0], u1 = xp[1], u2 = xp[2], u3 = xp[3];
                const float4 x0 = float4(as_type<bfloat4>(u0.xy)), x1 = float4(as_type<bfloat4>(u0.zw));
                const float4 x2 = float4(as_type<bfloat4>(u1.xy)), x3 = float4(as_type<bfloat4>(u1.zw));
                const float4 x4 = float4(as_type<bfloat4>(u2.xy)), x5 = float4(as_type<bfloat4>(u2.zw));
                const float4 x6 = float4(as_type<bfloat4>(u3.xy)), x7 = float4(as_type<bfloat4>(u3.zw));
                if (valid_row) {
                    const uint4 qw = *(const device uint4*)(w13_weight + row_w_off + (k_col >> 3));
                    const device uint8_t* sp = (const device uint8_t*)w13_scales + row_s_off + (k_col >> 4);
                    acc0 += decode_fp8_e4m3(sp[0]) * dot_nvfp4_u2(qw.xy, x0, x1, x2, x3)
                          + decode_fp8_e4m3(sp[1]) * dot_nvfp4_u2(qw.zw, x4, x5, x6, x7);
                }
            }
            acc0 += simd_shuffle_xor(acc0, 1u);
            acc0 += simd_shuffle_xor(acc0, 2u);
            const float up_sum = simd_shuffle_down(acc0, 4u);
            if ((lane & 7u) == 0u && pair_idx < params.inter) {
                const float gf = float(bfloat(acc0) * post_scale_bf);
                const float uf = float(bfloat(up_sum) * post_scale_bf);
                const float sg_val = safe_tanh(gf / params.gate_cap) * params.gate_cap * safe_sigmoid(gf);
                const float su_val = safe_tanh(uf / params.up_cap) * params.up_cap;
                act_out[(size_t(match_rows[0]) * size_t(params.top_k) + match_slots[0]) * size_t(params.inter) + pair_idx] =
                    bfloat(sg_val * su_val);
            }
        } else {
            const uint w_stride = H >> 3;
            const uint sb_stride = H >> 6;
            const size_t row_w_off = (size_t(expert_e) * size_t(2u * params.inter) + size_t(w_row)) * size_t(w_stride);
            const size_t row_sb_off = (size_t(expert_e) * size_t(2u * params.inter) + size_t(w_row)) * size_t(sb_stride);
            for (uint k_base = 0u; k_base < H; k_base += 128u) {
                const uint k_col = k_base + sub * 32u;
                const device uint4* xp = (const device uint4*)(xrow0 + k_col);
                const uint4 u0 = xp[0], u1 = xp[1], u2 = xp[2], u3 = xp[3];
                const float4 x0 = float4(as_type<bfloat4>(u0.xy)), x1 = float4(as_type<bfloat4>(u0.zw));
                const float4 x2 = float4(as_type<bfloat4>(u1.xy)), x3 = float4(as_type<bfloat4>(u1.zw));
                const float4 x4 = float4(as_type<bfloat4>(u2.xy)), x5 = float4(as_type<bfloat4>(u2.zw));
                const float4 x6 = float4(as_type<bfloat4>(u3.xy)), x7 = float4(as_type<bfloat4>(u3.zw));
                if (valid_row) {
                    const uint4 qw = *(const device uint4*)(w13_weight + row_w_off + (k_col >> 3));
                    const uint grp = k_col >> 6;
                    const float sc = float(((const device bfloat*)w13_scales)[row_sb_off + grp]);
                    const float bi = float(w13_biases[row_sb_off + grp]);
                    const float4 s4 = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);
                    const float xsum = (s4.x + s4.y) + (s4.z + s4.w);
                    acc0 += sc * (dot_q4_u2(qw.xy, x0, x1, x2, x3) + dot_q4_u2(qw.zw, x4, x5, x6, x7)) + bi * xsum;
                }
            }
            acc0 += simd_shuffle_xor(acc0, 1u);
            acc0 += simd_shuffle_xor(acc0, 2u);
            const float up_sum = simd_shuffle_down(acc0, 4u);
            if ((lane & 7u) == 0u && pair_idx < params.inter) {
                const float gf = float(bfloat(acc0));
                const float uf = float(bfloat(up_sum));
                const float sg_val = safe_tanh(gf / params.gate_cap) * params.gate_cap * safe_sigmoid(gf);
                const float su_val = safe_tanh(uf / params.up_cap) * params.up_cap;
                act_out[(size_t(match_rows[0]) * size_t(params.top_k) + match_slots[0]) * size_t(params.inter) + pair_idx] =
                    bfloat(sg_val * su_val);
            }
        }
        return;
    }

    // Zero-spill scalar accumulators for coalesced m_cnt = 2..8!
    const uint mr0 = match_rows[0], ms0 = match_slots[0];
    const uint mr1 = (m_cnt > 1u) ? match_rows[1] : 0u, ms1 = (m_cnt > 1u) ? match_slots[1] : 0u;
    const uint mr2 = (m_cnt > 2u) ? match_rows[2] : 0u, ms2 = (m_cnt > 2u) ? match_slots[2] : 0u;
    const uint mr3 = (m_cnt > 3u) ? match_rows[3] : 0u, ms3 = (m_cnt > 3u) ? match_slots[3] : 0u;
    const uint mr4 = (m_cnt > 4u) ? match_rows[4] : 0u, ms4 = (m_cnt > 4u) ? match_slots[4] : 0u;
    const uint mr5 = (m_cnt > 5u) ? match_rows[5] : 0u, ms5 = (m_cnt > 5u) ? match_slots[5] : 0u;
    const uint mr6 = (m_cnt > 6u) ? match_rows[6] : 0u, ms6 = (m_cnt > 6u) ? match_slots[6] : 0u;
    const uint mr7 = (m_cnt > 7u) ? match_rows[7] : 0u, ms7 = (m_cnt > 7u) ? match_slots[7] : 0u;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;

    if (params.mode == 4u) {
        const uint w_stride = H >> 3;
        const uint s_stride = H >> 4;
        const size_t row_w_off = (size_t(expert_e) * size_t(2u * params.inter) + size_t(w_row)) * size_t(w_stride);
        const size_t row_s_off = (size_t(expert_e) * size_t(2u * params.inter) + size_t(w_row)) * size_t(s_stride);

        for (uint k_base = 0u; k_base < H; k_base += 128u) {
            const uint k_col = k_base + sub * 32u;
            uint4 qw = uint4(0u);
            float sc0 = 0.0f, sc1 = 0.0f;
            if (valid_row) {
                qw = *(const device uint4*)(w13_weight + row_w_off + (k_col >> 3));
                const device uint8_t* sp = (const device uint8_t*)w13_scales + row_s_off + (k_col >> 4);
                sc0 = decode_fp8_e4m3(sp[0]);
                sc1 = decode_fp8_e4m3(sp[1]);
            }

            #define W13_NV_ACC(IDX, MR, ACC_V) \
                if (m_cnt > (IDX)) { \
                    const device uint4* xp = (const device uint4*)(x_norm + size_t(MR) * size_t(H) + k_col); \
                    const uint4 u0 = xp[0], u1 = xp[1], u2 = xp[2], u3 = xp[3]; \
                    const float4 x0 = float4(as_type<bfloat4>(u0.xy)), x1 = float4(as_type<bfloat4>(u0.zw)); \
                    const float4 x2 = float4(as_type<bfloat4>(u1.xy)), x3 = float4(as_type<bfloat4>(u1.zw)); \
                    const float4 x4 = float4(as_type<bfloat4>(u2.xy)), x5 = float4(as_type<bfloat4>(u2.zw)); \
                    const float4 x6 = float4(as_type<bfloat4>(u3.xy)), x7 = float4(as_type<bfloat4>(u3.zw)); \
                    if (valid_row) ACC_V += sc0 * dot_nvfp4_u2(qw.xy, x0, x1, x2, x3) + sc1 * dot_nvfp4_u2(qw.zw, x4, x5, x6, x7); \
                }
            W13_NV_ACC(0u, mr0, a0)
            W13_NV_ACC(1u, mr1, a1)
            W13_NV_ACC(2u, mr2, a2)
            W13_NV_ACC(3u, mr3, a3)
            W13_NV_ACC(4u, mr4, a4)
            W13_NV_ACC(5u, mr5, a5)
            W13_NV_ACC(6u, mr6, a6)
            W13_NV_ACC(7u, mr7, a7)
            #undef W13_NV_ACC
        }

        #define W13_NV_OUT(IDX, MR, MS, ACC_V) \
            if (m_cnt > (IDX)) { \
                float sum = ACC_V; \
                sum += simd_shuffle_xor(sum, 1u); \
                sum += simd_shuffle_xor(sum, 2u); \
                const float up_sum = simd_shuffle_down(sum, 4u); \
                if ((lane & 7u) == 0u && pair_idx < params.inter) { \
                    const float gf = float(bfloat(sum) * post_scale_bf); \
                    const float uf = float(bfloat(up_sum) * post_scale_bf); \
                    const float sg_val = safe_tanh(gf / params.gate_cap) * params.gate_cap * safe_sigmoid(gf); \
                    const float su_val = safe_tanh(uf / params.up_cap) * params.up_cap; \
                    act_out[(size_t(MR) * size_t(params.top_k) + (MS)) * size_t(params.inter) + pair_idx] = bfloat(sg_val * su_val); \
                } \
            }
        W13_NV_OUT(0u, mr0, ms0, a0)
        W13_NV_OUT(1u, mr1, ms1, a1)
        W13_NV_OUT(2u, mr2, ms2, a2)
        W13_NV_OUT(3u, mr3, ms3, a3)
        W13_NV_OUT(4u, mr4, ms4, a4)
        W13_NV_OUT(5u, mr5, ms5, a5)
        W13_NV_OUT(6u, mr6, ms6, a6)
        W13_NV_OUT(7u, mr7, ms7, a7)
        #undef W13_NV_OUT
    } else {
        const uint w_stride = H >> 3;
        const uint sb_stride = H >> 6;
        const size_t row_w_off = (size_t(expert_e) * size_t(2u * params.inter) + size_t(w_row)) * size_t(w_stride);
        const size_t row_sb_off = (size_t(expert_e) * size_t(2u * params.inter) + size_t(w_row)) * size_t(sb_stride);

        for (uint k_base = 0u; k_base < H; k_base += 128u) {
            const uint k_col = k_base + sub * 32u;
            uint4 qw = uint4(0u);
            float sc = 0.0f, bi = 0.0f;
            if (valid_row) {
                qw = *(const device uint4*)(w13_weight + row_w_off + (k_col >> 3));
                const uint grp = k_col >> 6;
                sc = float(((const device bfloat*)w13_scales)[row_sb_off + grp]);
                bi = float(w13_biases[row_sb_off + grp]);
            }

            #define W13_Q4_ACC(IDX, MR, ACC_V) \
                if (m_cnt > (IDX)) { \
                    const device uint4* xp = (const device uint4*)(x_norm + size_t(MR) * size_t(H) + k_col); \
                    const uint4 u0 = xp[0], u1 = xp[1], u2 = xp[2], u3 = xp[3]; \
                    const float4 x0 = float4(as_type<bfloat4>(u0.xy)), x1 = float4(as_type<bfloat4>(u0.zw)); \
                    const float4 x2 = float4(as_type<bfloat4>(u1.xy)), x3 = float4(as_type<bfloat4>(u1.zw)); \
                    const float4 x4 = float4(as_type<bfloat4>(u2.xy)), x5 = float4(as_type<bfloat4>(u2.zw)); \
                    const float4 x6 = float4(as_type<bfloat4>(u3.xy)), x7 = float4(as_type<bfloat4>(u3.zw)); \
                    const float4 s4 = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7); \
                    const float xsum = (s4.x + s4.y) + (s4.z + s4.w); \
                    if (valid_row) ACC_V += sc * (dot_q4_u2(qw.xy, x0, x1, x2, x3) + dot_q4_u2(qw.zw, x4, x5, x6, x7)) + bi * xsum; \
                }
            W13_Q4_ACC(0u, mr0, a0)
            W13_Q4_ACC(1u, mr1, a1)
            W13_Q4_ACC(2u, mr2, a2)
            W13_Q4_ACC(3u, mr3, a3)
            W13_Q4_ACC(4u, mr4, a4)
            W13_Q4_ACC(5u, mr5, a5)
            W13_Q4_ACC(6u, mr6, a6)
            W13_Q4_ACC(7u, mr7, a7)
            #undef W13_Q4_ACC
        }

        #define W13_Q4_OUT(IDX, MR, MS, ACC_V) \
            if (m_cnt > (IDX)) { \
                float sum = ACC_V; \
                sum += simd_shuffle_xor(sum, 1u); \
                sum += simd_shuffle_xor(sum, 2u); \
                const float up_sum = simd_shuffle_down(sum, 4u); \
                if ((lane & 7u) == 0u && pair_idx < params.inter) { \
                    const float gf = float(bfloat(sum)); \
                    const float uf = float(bfloat(up_sum)); \
                    const float sg_val = safe_tanh(gf / params.gate_cap) * params.gate_cap * safe_sigmoid(gf); \
                    const float su_val = safe_tanh(uf / params.up_cap) * params.up_cap; \
                    act_out[(size_t(MR) * size_t(params.top_k) + (MS)) * size_t(params.inter) + pair_idx] = bfloat(sg_val * su_val); \
                } \
            }
        W13_Q4_OUT(0u, mr0, ms0, a0)
        W13_Q4_OUT(1u, mr1, ms1, a1)
        W13_Q4_OUT(2u, mr2, ms2, a2)
        W13_Q4_OUT(3u, mr3, ms3, a3)
        W13_Q4_OUT(4u, mr4, ms4, a4)
        W13_Q4_OUT(5u, mr5, ms5, a5)
        W13_Q4_OUT(6u, mr6, ms6, a6)
        W13_Q4_OUT(7u, mr7, ms7, a7)
        #undef W13_Q4_OUT
    }
}

kernel void ink_moe_w13_act(
    const device bfloat* x_norm          [[buffer(0)]],
    const device uint32_t* topk_idx      [[buffer(1)]],
    const device uint32_t* w13_weight    [[buffer(2)]],
    const device void* w13_scales        [[buffer(3)]],
    const device bfloat* w13_biases      [[buffer(4)]],
    const device float* w13_global_scale [[buffer(5)]],
    device bfloat* act_out               [[buffer(6)]],
    constant InkMoeParams& params        [[buffer(7)]],
    uint3 tg_pos                         [[threadgroup_position_in_grid]],
    uint3 tgs_per_grid                   [[threadgroups_per_grid]],
    uint3 tg_size                        [[threads_per_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]],
    uint sg                              [[simdgroup_index_in_threadgroup]]
) {
    const uint L = params.rows;
    const uint K = params.top_k;
    const uint total_rs = L * K;
    if (total_rs == 0u) return;

    const uint nsg = tg_size.x >> 5;
    uint pair_tg = tg_pos.x;
    uint pair_tgs = tgs_per_grid.x;
    uint rs_start = 0u;
    uint rs_stride = 1u;

    if (tgs_per_grid.z > 1u) {
        rs_start = tg_pos.y * K + tg_pos.z;
        rs_stride = tgs_per_grid.y * K;
    } else if (tgs_per_grid.y > 1u || total_rs == 1u) {
        rs_start = tg_pos.y;
        rs_stride = tgs_per_grid.y;
    } else {
        rs_start = 0u;
        rs_stride = 1u;
    }

    for (uint rs = rs_start; rs < total_rs; rs += rs_stride) {
        const uint32_t expert_e = topk_idx[rs];
        uint match_rows[8];
        uint match_slots[8];
        uint m_cnt = 0u;

        if (L > 1u && L <= 8u && rs_stride >= total_rs) {
            bool earlier = false;
            for (uint q = 0u; q < rs; ++q) {
                if (topk_idx[q] == expert_e) {
                    earlier = true;
                    break;
                }
            }
            if (earlier) continue;
            for (uint q = rs; q < total_rs && m_cnt < 8u; ++q) {
                if (topk_idx[q] == expert_e) {
                    match_rows[m_cnt] = q / K;
                    match_slots[m_cnt] = q % K;
                    m_cnt += 1u;
                }
            }
        } else {
            match_rows[0] = rs / K;
            match_slots[0] = rs % K;
            m_cnt = 1u;
        }

        bfloat post_s = bfloat(1.0f);
        if (params.mode == 4u && w13_global_scale != nullptr) {
            const float gs = (params._pad0 == 1u)
                ? w13_global_scale[expert_e]
                : (w13_global_scale[expert_e] * (1.0f / 2688.0f));
            post_s = bfloat(gs);
        }

        const uint total_sgs = pair_tgs * nsg;
        for (uint i0 = (pair_tg * nsg + sg) * 4u; i0 < params.inter; i0 += total_sgs * 4u) {
            moe_w13_pairs4_sg(
                x_norm, expert_e, m_cnt, match_rows, match_slots,
                w13_weight, w13_scales, w13_biases, post_s,
                act_out, params, i0, lane
            );
        }
    }
}

// ============================================================================
// 10C. ink_moe_w2_reduce — 128-bit uint4 Expert-Coalesced W2 + FP32 Reduce
//      4 lanes per col -> 8 output cols per SG, only 16 float acc VGPRs!
// ============================================================================

inline void moe_w2_accum_expert_cols8(
    const device bfloat* act_in,
    const uint expert_e,
    const uint m_cnt,
    const thread uint* match_rows,
    const thread uint* match_slots,
    const thread float* match_weights,
    const device uint32_t* w2_weight,
    const device void* w2_scales,
    const device bfloat* w2_biases,
    constant InkMoeParams& params,
    const uint c0,
    const uint lane,
    thread float out_acc[8]
) {
    const uint H = params.hidden; // 2304
    const uint I = params.inter;  // 1152
    const uint sub = lane & 3u;   // 0..3 (32 weights per lane -> 128 weights per step!)
    const uint r_sub = lane >> 2; // 0..7 (8 output cols per SG!)
    const uint col_c = c0 + r_sub;
    const bool valid_col = (col_c < H);

    float dot_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    if (params.mode == 4u) {
        const uint w_stride = I >> 3; // 144 u32s
        const uint s_stride = I >> 4; // 72 u8s
        const size_t row_w_off = (size_t(expert_e) * size_t(H) + size_t(col_c)) * size_t(w_stride);
        const size_t row_s_off = (size_t(expert_e) * size_t(H) + size_t(col_c)) * size_t(s_stride);

        for (uint k_base = 0u; k_base < I; k_base += 128u) {
            const uint k_col = k_base + sub * 32u;
            const uint w_idx = k_col >> 3;
            const uint grp0 = k_col >> 4;

            uint4 qw = uint4(0u);
            float sc0 = 0.0f, sc1 = 0.0f;
            if (valid_col) {
                qw = *(const device uint4*)(w2_weight + row_w_off + w_idx);
                const device uint8_t* sp = (const device uint8_t*)w2_scales + row_s_off + grp0;
                sc0 = decode_fp8_e4m3(sp[0]);
                sc1 = decode_fp8_e4m3(sp[1]);
            }

            for (uint m = 0; m < m_cnt; ++m) {
                const size_t a_off = (size_t(match_rows[m]) * size_t(params.top_k) + match_slots[m]) * size_t(I) + k_col;
                const device uint4* xp = (const device uint4*)(act_in + a_off);
                const uint4 u0 = xp[0], u1 = xp[1], u2 = xp[2], u3 = xp[3];
                const float4 x0 = float4(as_type<bfloat4>(u0.xy)), x1 = float4(as_type<bfloat4>(u0.zw));
                const float4 x2 = float4(as_type<bfloat4>(u1.xy)), x3 = float4(as_type<bfloat4>(u1.zw));
                const float4 x4 = float4(as_type<bfloat4>(u2.xy)), x5 = float4(as_type<bfloat4>(u2.zw));
                const float4 x6 = float4(as_type<bfloat4>(u3.xy)), x7 = float4(as_type<bfloat4>(u3.zw));
                if (valid_col) {
                    dot_acc[m] += sc0 * dot_nvfp4_u2(qw.xy, x0, x1, x2, x3)
                                + sc1 * dot_nvfp4_u2(qw.zw, x4, x5, x6, x7);
                }
            }
        }
    } else {
        const uint w_stride = I >> 3;  // 144
        const uint sb_stride = I >> 6; // 18
        const size_t row_w_off = (size_t(expert_e) * size_t(H) + size_t(col_c)) * size_t(w_stride);
        const size_t row_sb_off = (size_t(expert_e) * size_t(H) + size_t(col_c)) * size_t(sb_stride);

        for (uint k_base = 0u; k_base < I; k_base += 128u) {
            const uint k_col = k_base + sub * 32u;
            const uint w_idx = k_col >> 3;
            const uint grp = k_col >> 6;

            uint4 qw = uint4(0u);
            float sc = 0.0f, bi = 0.0f;
            if (valid_col) {
                qw = *(const device uint4*)(w2_weight + row_w_off + w_idx);
                sc = float(((const device bfloat*)w2_scales)[row_sb_off + grp]);
                bi = float(w2_biases[row_sb_off + grp]);
            }

            for (uint m = 0; m < m_cnt; ++m) {
                const size_t a_off = (size_t(match_rows[m]) * size_t(params.top_k) + match_slots[m]) * size_t(I) + k_col;
                const device uint4* xp = (const device uint4*)(act_in + a_off);
                const uint4 u0 = xp[0], u1 = xp[1], u2 = xp[2], u3 = xp[3];
                const float4 x0 = float4(as_type<bfloat4>(u0.xy)), x1 = float4(as_type<bfloat4>(u0.zw));
                const float4 x2 = float4(as_type<bfloat4>(u1.xy)), x3 = float4(as_type<bfloat4>(u1.zw));
                const float4 x4 = float4(as_type<bfloat4>(u2.xy)), x5 = float4(as_type<bfloat4>(u2.zw));
                const float4 x6 = float4(as_type<bfloat4>(u3.xy)), x7 = float4(as_type<bfloat4>(u3.zw));
                const float4 s4 = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);
                const float xsum = (s4.x + s4.y) + (s4.z + s4.w);
                if (valid_col) {
                    const float qd = dot_q4_u2(qw.xy, x0, x1, x2, x3) + dot_q4_u2(qw.zw, x4, x5, x6, x7);
                    dot_acc[m] += sc * qd + bi * xsum;
                }
            }
        }
    }

    for (uint m = 0; m < m_cnt; ++m) {
        float z_sum = dot_acc[m];
        z_sum += simd_shuffle_xor(z_sum, 1u);
        z_sum += simd_shuffle_xor(z_sum, 2u);
        if (sub == 0u && valid_col) {
            out_acc[match_rows[m]] += float(bfloat(z_sum)) * match_weights[m];
        }
    }
}

kernel void ink_moe_w2_reduce(
    const device bfloat* act_in          [[buffer(0)]],
    const device uint32_t* topk_idx      [[buffer(1)]],
    const device float* topk_weights     [[buffer(2)]],
    const device uint32_t* w2_weight     [[buffer(3)]],
    const device void* w2_scales         [[buffer(4)]],
    const device bfloat* w2_biases       [[buffer(5)]],
    const device float* w2_global_scale  [[buffer(6)]],
    device float* mlp_out_f32            [[buffer(7)]],
    constant InkMoeParams& params        [[buffer(8)]],
    uint3 tg_pos                         [[threadgroup_position_in_grid]],
    uint3 tgs_per_grid                   [[threadgroups_per_grid]],
    uint3 tg_size                        [[threads_per_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]],
    uint sg                              [[simdgroup_index_in_threadgroup]]
) {
    const uint L = params.rows;
    const uint K = params.top_k;
    const uint H = params.hidden;
    if (L == 0u || H == 0u) return;

    const uint nsg = tg_size.x >> 5;
    const uint total_sgs = tgs_per_grid.x * nsg;
    const uint sub = lane & 3u;
    const uint r_sub = lane >> 2;

    // Unified zero-spill scalar-accumulator path for ALL L >= 1 (100% bit-exact k=0..7 reduction order!):
    for (uint r = tg_pos.y; r < L; r += max(tgs_per_grid.y, 1u)) {
        for (uint c0 = (tg_pos.x * nsg + sg) * 8u; c0 < H; c0 += total_sgs * 8u) {
            const uint col_c = c0 + r_sub;
            const bool valid_col = (col_c < H);
            float sum_col = 0.0f;

            for (uint k = 0; k < K; ++k) {
                const uint32_t expert_e = topk_idx[r * K + k];
                float post_s = 1.0f;
                if (params.mode == 4u && w2_global_scale != nullptr) {
                    post_s = (params._pad0 == 1u)
                        ? w2_global_scale[expert_e]
                        : (w2_global_scale[expert_e] * (1.0f / 2688.0f));
                }
                const float wt = topk_weights[r * K + k] * post_s;
                const device bfloat* arow = act_in + (size_t(r) * size_t(K) + size_t(k)) * size_t(params.inter);
                float dacc = 0.0f;

                if (params.mode == 4u) {
                    const uint w_stride = params.inter >> 3;
                    const uint s_stride = params.inter >> 4;
                    const size_t row_w_off = (size_t(expert_e) * size_t(H) + size_t(col_c)) * size_t(w_stride);
                    const size_t row_s_off = (size_t(expert_e) * size_t(H) + size_t(col_c)) * size_t(s_stride);
                    for (uint k_base = 0u; k_base < params.inter; k_base += 128u) {
                        const uint k_col = k_base + sub * 32u;
                        const device uint4* xp = (const device uint4*)(arow + k_col);
                        const uint4 u0 = xp[0], u1 = xp[1], u2 = xp[2], u3 = xp[3];
                        const float4 x0 = float4(as_type<bfloat4>(u0.xy)), x1 = float4(as_type<bfloat4>(u0.zw));
                        const float4 x2 = float4(as_type<bfloat4>(u1.xy)), x3 = float4(as_type<bfloat4>(u1.zw));
                        const float4 x4 = float4(as_type<bfloat4>(u2.xy)), x5 = float4(as_type<bfloat4>(u2.zw));
                        const float4 x6 = float4(as_type<bfloat4>(u3.xy)), x7 = float4(as_type<bfloat4>(u3.zw));
                        if (valid_col) {
                            const uint4 qw = *(const device uint4*)(w2_weight + row_w_off + (k_col >> 3));
                            const device uint8_t* sp = (const device uint8_t*)w2_scales + row_s_off + (k_col >> 4);
                            dacc += decode_fp8_e4m3(sp[0]) * dot_nvfp4_u2(qw.xy, x0, x1, x2, x3)
                                  + decode_fp8_e4m3(sp[1]) * dot_nvfp4_u2(qw.zw, x4, x5, x6, x7);
                        }
                    }
                } else {
                    const uint w_stride = params.inter >> 3;
                    const uint sb_stride = params.inter >> 6;
                    const size_t row_w_off = (size_t(expert_e) * size_t(H) + size_t(col_c)) * size_t(w_stride);
                    const size_t row_sb_off = (size_t(expert_e) * size_t(H) + size_t(col_c)) * size_t(sb_stride);
                    for (uint k_base = 0u; k_base < params.inter; k_base += 128u) {
                        const uint k_col = k_base + sub * 32u;
                        const device uint4* xp = (const device uint4*)(arow + k_col);
                        const uint4 u0 = xp[0], u1 = xp[1], u2 = xp[2], u3 = xp[3];
                        const float4 x0 = float4(as_type<bfloat4>(u0.xy)), x1 = float4(as_type<bfloat4>(u0.zw));
                        const float4 x2 = float4(as_type<bfloat4>(u1.xy)), x3 = float4(as_type<bfloat4>(u1.zw));
                        const float4 x4 = float4(as_type<bfloat4>(u2.xy)), x5 = float4(as_type<bfloat4>(u2.zw));
                        const float4 x6 = float4(as_type<bfloat4>(u3.xy)), x7 = float4(as_type<bfloat4>(u3.zw));
                        if (valid_col) {
                            const uint4 qw = *(const device uint4*)(w2_weight + row_w_off + (k_col >> 3));
                            const uint grp = k_col >> 6;
                            const float sc = float(((const device bfloat*)w2_scales)[row_sb_off + grp]);
                            const float bi = float(w2_biases[row_sb_off + grp]);
                            const float4 s4 = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);
                            const float xsum = (s4.x + s4.y) + (s4.z + s4.w);
                            dacc += sc * (dot_q4_u2(qw.xy, x0, x1, x2, x3) + dot_q4_u2(qw.zw, x4, x5, x6, x7)) + bi * xsum;
                        }
                    }
                }

                dacc += simd_shuffle_xor(dacc, 1u);
                dacc += simd_shuffle_xor(dacc, 2u);
                if (sub == 0u && valid_col) {
                    sum_col += float(bfloat(dacc)) * wt;
                }
            }

            if (sub == 0u && valid_col) {
                mlp_out_f32[size_t(r) * size_t(H) + col_c] = sum_col;
            }
        }
    }
}

// ============================================================================
// 11. Logit Softcapping & GPU Argmax:
//     ink_logit_softcap, ink_argmax_rows, ink_logit_softcap_argmax
// ============================================================================

kernel void ink_logit_softcap(
    const device bfloat* raw_logits     [[buffer(0)]],
    device float* out_logits_f32        [[buffer(1)]],
    constant InkLogitParams& params     [[buffer(2)]],
    uint3 tg_pos                        [[threadgroup_position_in_grid]],
    uint3 tgs_per_grid                  [[threadgroups_per_grid]],
    uint3 tid_vec                       [[thread_position_in_threadgroup]],
    uint3 tg_size                       [[threads_per_threadgroup]]
) {
    const uint V = params.vocab_size;
    const uint UV = params.unpadded_vocab;
    const float cap = params.softcap;
    const float inv_cap = 1.0f / cap;

    if (tgs_per_grid.y > 1u) {
        const uint stride_v = tgs_per_grid.x * tg_size.x;
        for (uint r = tg_pos.y; r < params.rows; r += tgs_per_grid.y) {
            const size_t base = size_t(r) * size_t(V);
            for (uint v = tg_pos.x * tg_size.x + tid_vec.x; v < V; v += stride_v) {
                out_logits_f32[base + v] = (v >= UV)
                    ? -INFINITY
                    : (safe_tanh(float(raw_logits[base + v]) * inv_cap) * cap);
            }
        }
    } else {
        const size_t total = size_t(params.rows) * size_t(V);
        const size_t stride = size_t(tgs_per_grid.x) * size_t(tg_size.x);
        const size_t start = size_t(tg_pos.x) * size_t(tg_size.x) + size_t(tid_vec.x);
        for (size_t idx = start; idx < total; idx += stride) {
            const uint v = uint(idx % size_t(V));
            out_logits_f32[idx] = (v >= UV)
                ? -INFINITY
                : (safe_tanh(float(raw_logits[idx]) * inv_cap) * cap);
        }
    }
}

kernel void ink_argmax_rows(
    const device float* logits_f32      [[buffer(0)]],
    device uint32_t* out_tokens         [[buffer(1)]],
    constant InkLogitParams& params     [[buffer(2)]],
    uint3 tg_pos                        [[threadgroup_position_in_grid]],
    uint3 tid_vec                       [[thread_position_in_threadgroup]],
    uint3 tg_size                       [[threads_per_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]],
    uint sg                             [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_pos.x;
    if (row >= params.rows) return;

    const uint tid = tid_vec.x;
    const uint nt = tg_size.x;
    const uint nsg = (nt + 31u) >> 5;
    const uint UV = min(params.unpadded_vocab, params.vocab_size);
    const device float* row_ptr = logits_f32 + size_t(row) * size_t(params.vocab_size);

    float best_val = -INFINITY;
    uint best_idx = 0u;
    for (uint v = tid; v < UV; v += nt) {
        const float val = row_ptr[v];
        if (val > best_val) {
            best_val = val;
            best_idx = v;
        }
    }

    const float sg_best = simd_max(best_val);
    const uint sg_idx = simd_min((best_val == sg_best) ? best_idx : 0xFFFFFFFFu);

    threadgroup float s_val[32];
    threadgroup uint s_idx[32];
    if (lane == 0u) {
        s_val[sg] = sg_best;
        s_idx[sg] = sg_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const float v = (lane < nsg) ? s_val[lane] : -INFINITY;
        const uint idx = (lane < nsg) ? s_idx[lane] : 0xFFFFFFFFu;
        const float top = simd_max(v);
        const uint win = simd_min((v == top) ? idx : 0xFFFFFFFFu);
        if (lane == 0u) {
            out_tokens[row] = win;
        }
    }
}

kernel void ink_logit_softcap_argmax(
    const device bfloat* raw_logits     [[buffer(0)]],
    device uint32_t* out_tokens         [[buffer(1)]],
    constant InkLogitParams& params     [[buffer(2)]],
    uint3 tg_pos                        [[threadgroup_position_in_grid]],
    uint3 tid_vec                       [[thread_position_in_threadgroup]],
    uint3 tg_size                       [[threads_per_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]],
    uint sg                             [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_pos.x;
    if (row >= params.rows) return;

    const uint tid = tid_vec.x;
    const uint nt = tg_size.x;
    const uint nsg = (nt + 31u) >> 5;
    const uint UV = min(params.unpadded_vocab, params.vocab_size);
    const float cap = params.softcap;
    const float inv_cap = 1.0f / cap;
    const device bfloat* row_ptr = raw_logits + size_t(row) * size_t(params.vocab_size);

    float best_val = -INFINITY;
    uint best_idx = 0u;
    for (uint v = tid; v < UV; v += nt) {
        const float val = safe_tanh(float(row_ptr[v]) * inv_cap) * cap;
        if (val > best_val) {
            best_val = val;
            best_idx = v;
        }
    }

    const float sg_best = simd_max(best_val);
    const uint sg_idx = simd_min((best_val == sg_best) ? best_idx : 0xFFFFFFFFu);

    threadgroup float s_val[32];
    threadgroup uint s_idx[32];
    if (lane == 0u) {
        s_val[sg] = sg_best;
        s_idx[sg] = sg_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const float v = (lane < nsg) ? s_val[lane] : -INFINITY;
        const uint idx = (lane < nsg) ? s_idx[lane] : 0xFFFFFFFFu;
        const float top = simd_max(v);
        const uint win = simd_min((v == top) ? idx : 0xFFFFFFFFu);
        if (lane == 0u) {
            out_tokens[row] = win;
        }
    }
}

// ============================================================================
// 12. DSpark Bundled Block Drafter Helper Kernels
// ============================================================================

typedef struct {
    u32_t rows;    // L
    u32_t hidden;  // 2304
    f32_t eps;     // 1e-6
    u32_t n_taps;  // 4
} InkDsparkMixParams;

kernel void ink_dspark_mix_rmsnorm(
    const device bfloat* captures          [[buffer(0)]], // [rows, n_taps=4, hidden=2304]
    const device float* alpha              [[buffer(1)]], // [4] softmax tap weights
    const device bfloat* norm_w            [[buffer(2)]], // [2304] dflare_norm.weight
    device bfloat* out                     [[buffer(3)]], // [rows, 2304]
    constant InkDsparkMixParams& params    [[buffer(4)]],
    uint3 tg_pos                           [[threadgroup_position_in_grid]],
    uint3 tid_vec                          [[thread_position_in_threadgroup]],
    uint3 tg_size                          [[threads_per_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]],
    uint sg                                [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_pos.x;
    if (row >= params.rows) return;

    const uint tid = tid_vec.x;
    const uint nt = tg_size.x;
    const uint nsg = (nt + 31u) >> 5;
    const uint H = params.hidden > 0u ? params.hidden : 2304u;
    const uint T = params.n_taps > 0u ? params.n_taps : 4u;
    const size_t row_base = size_t(row) * size_t(T) * size_t(H);
    const size_t out_base = size_t(row) * size_t(H);

    threadgroup float s_red[32];

    if (H == 2304u && T == 4u && nt == 256u) {
        const float a0 = alpha[0], a1 = alpha[1], a2 = alpha[2], a3 = alpha[3];
        float mixed[9];
        float sum_sq = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            const uint d = tid + 256u * j;
            const float v = float(captures[row_base + 0ul * 2304ul + d]) * a0
                          + float(captures[row_base + 1ul * 2304ul + d]) * a1
                          + float(captures[row_base + 2ul * 2304ul + d]) * a2
                          + float(captures[row_base + 3ul * 2304ul + d]) * a3;
            mixed[j] = v;
            sum_sq += v * v;
        }
        const float tot_sq = tg_reduce_sum(sum_sq, lane, sg, nsg, s_red);
        const float inv_rms = metal::rsqrt(tot_sq * (1.0f / 2304.0f) + params.eps);
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            const uint d = tid + 256u * j;
            out[out_base + d] = bfloat(mixed[j] * inv_rms * float(norm_w[d]));
        }
    } else {
        float sum_sq = 0.0f;
        for (uint d = tid; d < H; d += nt) {
            float v = 0.0f;
            for (uint t = 0; t < T; ++t) {
                v += float(captures[row_base + size_t(t) * size_t(H) + d]) * alpha[t];
            }
            sum_sq += v * v;
        }
        const float tot_sq = tg_reduce_sum(sum_sq, lane, sg, nsg, s_red);
        const float inv_rms = metal::rsqrt(tot_sq / float(H) + params.eps);
        for (uint d = tid; d < H; d += nt) {
            float v = 0.0f;
            for (uint t = 0; t < T; ++t) {
                v += float(captures[row_base + size_t(t) * size_t(H) + d]) * alpha[t];
            }
            out[out_base + d] = bfloat(v * inv_rms * float(norm_w[d]));
        }
    }
}

typedef struct {
    u32_t rows;           // L
    u32_t n_heads;        // 24 for Q, 8 for K
    u32_t pos_offset;     // starting sequence position for row 0
    f32_t eps;            // 1e-6
    f32_t theta;          // 1000000.0f
    u32_t apply_norm;     // 1 to apply per-head RMSNorm(128) before RoPE, 0 for RoPE only
    u32_t out_cap;        // if > 0, writes to ring slot = (ring_write_pos + row) % out_cap
    u32_t ring_write_pos;
} InkRopeParams;

inline void rope_qk_core(
    const device bfloat* x_in,
    const device bfloat* norm_w,
    device bfloat* x_out,
    constant InkRopeParams& params,
    uint3 tg_pos,
    uint3 tgs_per_grid,
    uint3 tg_size,
    uint lane,
    uint sg
) {
    const uint nsg = tg_size.x >> 5;
    const uint total_rh = params.rows * params.n_heads;
    if (total_rh == 0u || nsg == 0u) return;

    const float theta = params.theta > 0.0f ? params.theta : 1000000.0f;
    const float log_theta = metal::log(theta);

    const uint global_sg = (tg_pos.y * tgs_per_grid.x + tg_pos.x) * nsg + sg;
    const uint stride_sg = tgs_per_grid.x * tgs_per_grid.y * nsg;

    for (uint rh = global_sg; rh < total_rh; rh += stride_sg) {
        const uint row = rh / params.n_heads;
        const uint h = rh % params.n_heads;
        const size_t in_base = (size_t(row) * size_t(params.n_heads) + h) * 128ul;
        const uint dst_row = (params.out_cap > 0u)
            ? ((params.ring_write_pos + row) % params.out_cap)
            : row;
        const size_t out_base = (size_t(dst_row) * size_t(params.n_heads) + h) * 128ul;

        // Each of the 32 lanes handles 2 half-rotated pairs: i0 = lane (0..31), i1 = lane + 32 (32..63)
        const uint i0 = lane;
        const uint i1 = lane + 32u;

        bfloat x0_a = x_in[in_base + i0];
        bfloat x0_b = x_in[in_base + i0 + 64u];
        bfloat x1_a = x_in[in_base + i1];
        bfloat x1_b = x_in[in_base + i1 + 64u];

        if (params.apply_norm != 0u && norm_w != nullptr) {
            const float f0a = float(x0_a), f0b = float(x0_b), f1a = float(x1_a), f1b = float(x1_b);
            const float sq = simd_sum(f0a * f0a + f0b * f0b + f1a * f1a + f1b * f1b);
            const float inv = metal::rsqrt(sq * (1.0f / 128.0f) + params.eps);
            x0_a = bfloat(f0a * inv) * norm_w[i0];
            x0_b = bfloat(f0b * inv) * norm_w[i0 + 64u];
            x1_a = bfloat(f1a * inv) * norm_w[i1];
            x1_b = bfloat(f1b * inv) * norm_w[i1 + 64u];
        }

        const float pos_f = float(params.pos_offset + row);
        const float freq0 = metal::exp(-float(2u * i0) * (1.0f / 128.0f) * log_theta);
        const float freq1 = metal::exp(-float(2u * i1) * (1.0f / 128.0f) * log_theta);
        const float ang0 = pos_f * freq0;
        const float ang1 = pos_f * freq1;

        const float c0 = metal::cos(ang0), s0 = metal::sin(ang0);
        const float c1 = metal::cos(ang1), s1 = metal::sin(ang1);

        const float u0a = float(x0_a), u0b = float(x0_b);
        const float u1a = float(x1_a), u1b = float(x1_b);

        x_out[out_base + i0]       = bfloat(u0a * c0 - u0b * s0);
        x_out[out_base + i0 + 64u] = bfloat(u0b * c0 + u0a * s0);
        x_out[out_base + i1]       = bfloat(u1a * c1 - u1b * s1);
        x_out[out_base + i1 + 64u] = bfloat(u1b * c1 + u1a * s1);
    }
}

kernel void ink_rope_qk(
    const device bfloat* x_in      [[buffer(0)]],
    const device bfloat* norm_w    [[buffer(1)]],
    device bfloat* x_out           [[buffer(2)]],
    constant InkRopeParams& params [[buffer(3)]],
    uint3 tg_pos                   [[threadgroup_position_in_grid]],
    uint3 tgs_per_grid             [[threadgroups_per_grid]],
    uint3 tg_size                  [[threads_per_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]]
) {
    rope_qk_core(x_in, norm_w, x_out, params, tg_pos, tgs_per_grid, tg_size, lane, sg);
}

kernel void ink_rope_inplace(
    device bfloat* x_inout         [[buffer(0)]],
    const device bfloat* norm_w    [[buffer(1)]],
    constant InkRopeParams& params [[buffer(2)]],
    uint3 tg_pos                   [[threadgroup_position_in_grid]],
    uint3 tgs_per_grid             [[threadgroups_per_grid]],
    uint3 tg_size                  [[threads_per_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]]
) {
    rope_qk_core(x_inout, norm_w, x_inout, params, tg_pos, tgs_per_grid, tg_size, lane, sg);
}

typedef struct {
    u32_t rows;        // e.g. 8
    u32_t dim;         // e.g. 9216 (if 0, rows is treated as total element count)
    u32_t gate_stride; // 0 or dim if separate gate & up buffers; 2*dim if interleaved/stacked
    u32_t up_offset;   // 0 if separate up buffer; dim if gate & up share one [rows, 2*dim] buffer
} InkSwigluParams;

inline void swiglu_bf16_core(
    const device bfloat* gate,
    const device bfloat* up,
    device bfloat* out,
    constant InkSwigluParams& params,
    uint3 tg_pos,
    uint3 tgs_per_grid,
    uint3 tid_vec,
    uint3 tg_size
) {
    const uint D = params.dim > 0u ? params.dim : params.rows;
    const uint R = params.dim > 0u ? params.rows : 1u;
    const size_t total = size_t(R) * size_t(D);
    const size_t g_stride = params.gate_stride > 0u ? size_t(params.gate_stride) : size_t(D);

    const size_t start = size_t(tg_pos.x) * size_t(tg_size.x) + size_t(tid_vec.x);
    const size_t step = size_t(tgs_per_grid.x) * size_t(tg_size.x);

    for (size_t idx = start; idx < total; idx += step) {
        const size_t r = idx / size_t(D);
        const size_t c = idx % size_t(D);
        const float gf = float(gate[r * g_stride + c]);
        const float uf = float(up[r * g_stride + size_t(params.up_offset) + c]);
        const float silu_g = gf * safe_sigmoid(gf);
        out[idx] = bfloat(silu_g * uf);
    }
}

kernel void ink_swiglu_bf16(
    const device bfloat* gate        [[buffer(0)]],
    const device bfloat* up          [[buffer(1)]],
    device bfloat* out               [[buffer(2)]],
    constant InkSwigluParams& params [[buffer(3)]],
    uint3 tg_pos                     [[threadgroup_position_in_grid]],
    uint3 tgs_per_grid               [[threadgroups_per_grid]],
    uint3 tid_vec                    [[thread_position_in_threadgroup]],
    uint3 tg_size                    [[threads_per_threadgroup]]
) {
    swiglu_bf16_core(gate, up, out, params, tg_pos, tgs_per_grid, tid_vec, tg_size);
}

kernel void ink_swiglu_mul(
    const device bfloat* gate        [[buffer(0)]],
    const device bfloat* up          [[buffer(1)]],
    device bfloat* out               [[buffer(2)]],
    constant InkSwigluParams& params [[buffer(3)]],
    uint3 tg_pos                     [[threadgroup_position_in_grid]],
    uint3 tgs_per_grid               [[threadgroups_per_grid]],
    uint3 tid_vec                    [[thread_position_in_threadgroup]],
    uint3 tg_size                    [[threads_per_threadgroup]]
) {
    swiglu_bf16_core(gate, up, out, params, tg_pos, tgs_per_grid, tid_vec, tg_size);
}

// Residual add & DSpark block embedding helpers
kernel void ink_residual_add_bf16(
    const device bfloat* a     [[buffer(0)]],
    const device bfloat* b     [[buffer(1)]],
    device bfloat* out         [[buffer(2)]],
    constant uint32_t& n_elems [[buffer(3)]],
    uint3 gid                  [[thread_position_in_grid]],
    uint3 tgs_per_grid         [[threadgroups_per_grid]],
    uint3 tg_size              [[threads_per_threadgroup]]
) {
    const uint step = tgs_per_grid.x * tg_size.x;
    for (uint i = gid.x; i < n_elems; i += step) {
        out[i] = a[i] + b[i];
    }
}

typedef struct {
    u32_t block_size; // 8 (row 0 = normalized anchor embedding, rows 1..7 = mask_embed)
    u32_t hidden;     // 2304
    f32_t eps;        // 1e-6
    u32_t _pad;
} InkDsparkEmbedParams;

kernel void ink_dspark_embed_block(
    const device int32_t* anchor_tok       [[buffer(0)]], // [1]
    const device uint32_t* embed_w         [[buffer(1)]], // [201024, 576]
    const device bfloat* embed_scales      [[buffer(2)]], // [201024, 36]
    const device bfloat* embed_biases      [[buffer(3)]], // [201024, 36]
    const device bfloat* embed_norm_w      [[buffer(4)]], // [2304]
    const device bfloat* mask_embed        [[buffer(5)]], // [2304]
    device bfloat* out_block_h             [[buffer(6)]], // [block_size=8, 2304]
    constant InkDsparkEmbedParams& params  [[buffer(7)]],
    uint3 tg_pos                           [[threadgroup_position_in_grid]],
    uint3 tid_vec                          [[thread_position_in_threadgroup]],
    uint3 tg_size                          [[threads_per_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]],
    uint sg                                [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_pos.x;
    if (row >= params.block_size) return;

    const uint tid = tid_vec.x;
    const uint nt = tg_size.x;
    const uint H = params.hidden;

    if (row > 0u) {
        for (uint c = tid; c < H; c += nt) {
            out_block_h[size_t(row) * size_t(H) + c] = mask_embed[c];
        }
        return;
    }

    const uint nsg = (nt + 31u) >> 5;
    const uint tok = uint(anchor_tok[0]);
    const size_t w_base = size_t(tok) * size_t(H >> 2);
    const size_t sb_base = size_t(tok) * size_t(H >> 6);
    threadgroup float s_red[32];

    float sum_sq = 0.0f;
    for (uint c = tid; c < H; c += nt) {
        const uint32_t packed = embed_w[w_base + (c >> 2)];
        const uint32_t code = (packed >> ((c & 3u) * 8u)) & 0xFFu;
        const uint g = c >> 6;
        const float vf = float(bfloat(float(embed_scales[sb_base + g]) * float(code) + float(embed_biases[sb_base + g])));
        sum_sq += vf * vf;
    }
    const float tot_sq = tg_reduce_sum(sum_sq, lane, sg, nsg, s_red);
    const float inv = metal::rsqrt(tot_sq / float(H) + params.eps);
    for (uint c = tid; c < H; c += nt) {
        const uint32_t packed = embed_w[w_base + (c >> 2)];
        const uint32_t code = (packed >> ((c & 3u) * 8u)) & 0xFFu;
        const uint g = c >> 6;
        const bfloat v_bf = bfloat(float(embed_scales[sb_base + g]) * float(code) + float(embed_biases[sb_base + g]));
        out_block_h[c] = bfloat(float(v_bf) * inv) * embed_norm_w[c];
    }
}

typedef struct {
    u32_t rows;          // L_ctx
    u32_t row_elems;     // 1024 (8 * 128)
    u32_t ring_cap;      // 1024 (or 1031)
    u32_t ring_write_pos;// start slot in ring
} InkDsparkKvCopyParams;

kernel void ink_dspark_kv_append(
    const device bfloat* v_ctx              [[buffer(0)]], // [rows, 1024]
    device bfloat* v_ring                   [[buffer(1)]], // [ring_cap, 1024]
    constant InkDsparkKvCopyParams& params  [[buffer(2)]],
    uint2 gid                               [[thread_position_in_grid]]
) {
    if (gid.x >= params.row_elems || gid.y >= params.rows) return;
    const uint slot = (params.ring_write_pos + gid.y) % params.ring_cap;
    v_ring[size_t(slot) * size_t(params.row_elems) + gid.x] =
        v_ctx[size_t(gid.y) * size_t(params.row_elems) + gid.x];
}

typedef struct {
    u32_t block_rows; // 8
    u32_t ctx_total;  // total committed context tokens fed so far
    u32_t ctx_window; // max context tokens attended (e.g. 1023 = sliding_window - 1)
    u32_t ctx_cap;    // ring buffer capacity (e.g. 1024 or 1031)
    f32_t scale;      // 1 / sqrt(128)
    u32_t _pad0;
    u32_t _pad1;
    u32_t _pad2;
} InkDsparkAttnParams;

// Bidirectional Block + Sliding Context Ring Attention for DSpark (Grid: (24, block_rows, 1), TG: (256, 1, 1))
kernel void ink_dspark_attention(
    const device bfloat* q_block           [[buffer(0)]], // [block_rows, 24, 128]
    const device bfloat* k_ctx_ring        [[buffer(1)]], // [ctx_cap, 8, 128]
    const device bfloat* v_ctx_ring        [[buffer(2)]], // [ctx_cap, 8, 128]
    const device bfloat* k_block           [[buffer(3)]], // [block_rows, 8, 128]
    const device bfloat* v_block           [[buffer(4)]], // [block_rows, 8, 128]
    device bfloat* attn_out                [[buffer(5)]], // [block_rows, 3072]
    constant InkDsparkAttnParams& params   [[buffer(6)]],
    uint3 tg_pos                           [[threadgroup_position_in_grid]],
    uint3 tg_size                          [[threads_per_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]],
    uint sg                                [[simdgroup_index_in_threadgroup]]
) {
    const uint h = tg_pos.x;
    const uint row = tg_pos.y;
    if (h >= 24u || row >= params.block_rows) return;

    const uint nsg = tg_size.x >> 5;
    const uint hk = h / 3u;
    const uint d0 = lane * 4u;

    const float4 qv = float4(as_type<bfloat4>(*(const device uint2*)(q_block + (size_t(row) * 24ul + h) * 128ul + d0)));

    const uint ctx_n = min(params.ctx_total, params.ctx_window);
    const uint ctx_start = params.ctx_total - ctx_n;
    const uint total_keys = ctx_n + params.block_rows;

    float m_sg = -INFINITY;
    float l_sg = 0.0f;
    float4 o_sg = float4(0.0f);

    for (uint ki = sg; ki < total_keys; ki += nsg) {
        float4 kv, vv;
        if (ki < ctx_n) {
            const uint slot = (ctx_start + ki) % params.ctx_cap;
            kv = float4(as_type<bfloat4>(*(const device uint2*)(k_ctx_ring + (size_t(slot) * 8ul + hk) * 128ul + d0)));
            vv = float4(as_type<bfloat4>(*(const device uint2*)(v_ctx_ring + (size_t(slot) * 8ul + hk) * 128ul + d0)));
        } else {
            const uint bk = ki - ctx_n;
            kv = float4(as_type<bfloat4>(*(const device uint2*)(k_block + (size_t(bk) * 8ul + hk) * 128ul + d0)));
            vv = float4(as_type<bfloat4>(*(const device uint2*)(v_block + (size_t(bk) * 8ul + hk) * 128ul + d0)));
        }
        const float s = simd_sum(dot(qv, kv)) * params.scale;
        const float m_new = max(m_sg, s);
        const float alpha = (m_sg == -INFINITY) ? 0.0f : metal::exp(m_sg - m_new);
        const float p = metal::exp(s - m_new);
        l_sg = l_sg * alpha + p;
        o_sg = o_sg * alpha + p * vv;
        m_sg = m_new;
    }

    threadgroup float s_o[32 * 128];
    threadgroup float s_m[32];
    threadgroup float s_l[32];

    *(threadgroup float4*)(s_o + sg * 128u + d0) = o_sg;
    if (lane == 0u) {
        s_m[sg] = m_sg;
        s_l[sg] = l_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float m_glob = -INFINITY;
        for (uint s = 0; s < nsg; ++s) m_glob = max(m_glob, s_m[s]);
        float l_glob = 0.0f;
        float4 o_glob = float4(0.0f);
        for (uint s = 0; s < nsg; ++s) {
            if (s_m[s] > -INFINITY) {
                const float ws = metal::exp(s_m[s] - m_glob);
                l_glob += s_l[s] * ws;
                o_glob += (*(threadgroup float4*)(s_o + s * 128u + d0)) * ws;
            }
        }
        const bfloat4 res_bf = bfloat4(o_glob / max(l_glob, 1e-20f));
        *(device uint2*)(attn_out + size_t(row) * 3072ul + h * 128u + d0) = as_type<uint2>(res_bf);
    }
}

// ----------------------------------------------------------------------------
// DSpark Markov RNN Greedy Head Kernels (High-Occupancy 64-Core Pipeline +
// Single-Dispatch Fused Fallback)
// ----------------------------------------------------------------------------

typedef struct {
    u32_t step;           // current step 0..6 (or depth 1..7 for ink_dspark_markov_7steps)
    u32_t hidden;         // 2304
    u32_t rank;           // 256
    u32_t draft_vocab;    // 32768 (pruned) or 200058 / 201024 (full)
    u32_t full_vocab;     // 201024 (row stride of base_logits)
    u32_t unpadded_vocab; // 200058
    u32_t rnn_mode;       // 0=bf16, 2=affine_q8_gs64, 3=affine_q4_gs64
    u32_t fold_mode;      // 0=bf16, 2=affine_q8_gs64, 3=affine_q4_gs64
    u32_t use_vocab_map;  // 1 if vocab_map [draft_vocab] maps pruned row -> full token_id, 0 if identity
    u32_t base_is_pruned; // 1 if base_logits has stride draft_vocab, 0 if stride full_vocab
    f32_t softcap;        // 30.0
    u32_t num_score_tgs;  // number of TGs launched in ink_dspark_markov_score_tile
} InkMarkovParams;

// Step 1: Multi-TG rnn_proj ([768, 5120] + bias [768]) reading prev_token directly on GPU!
// Grid: (24, 1, 1), TG: (256, 1, 1) (8 SGs * 4 rows = 32 rows/TG * 24 TGs = 768 rows)
kernel void ink_dspark_markov_rnn(
    const device uint32_t* anchor_tok      [[buffer(0)]], // [1] anchor token for step == 0
    const device uint32_t* draft_tokens    [[buffer(1)]], // [7] reads draft_tokens[step - 1] for step > 0
    const device bfloat* state_bf16        [[buffer(2)]], // [256] (zeroed before step 0, or auto-zeroed when step == 0!)
    const device bfloat* markov_w1         [[buffer(3)]], // [201024, 256] bf16 token embedding
    const device bfloat* draft_hidden      [[buffer(4)]], // [7, 2304] norm(h)[1..7]
    const device bfloat* rows_f            [[buffer(5)]], // [2304] mix_rmsnorm(last_ctx)
    const device void* rnn_w               [[buffer(6)]], // [768, 5120] (bf16 or q8/q4)
    const device bfloat* rnn_scales        [[buffer(7)]], // optional [768, 80] for q8/q4
    const device bfloat* rnn_biases        [[buffer(8)]], // optional [768, 80] for q8/q4
    const device bfloat* rnn_proj_bias     [[buffer(9)]], // [768] bf16 linear bias
    device float* proj_out                 [[buffer(10)]],// [768] f32 output
    constant InkMarkovParams& params       [[buffer(11)]],
    uint3 tg_pos                           [[threadgroup_position_in_grid]],
    uint3 tgs_per_grid                     [[threadgroups_per_grid]],
    uint3 tg_size                          [[threads_per_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]],
    uint sg                                [[simdgroup_index_in_threadgroup]]
) {
    const uint step = params.step;
    const uint prev_tok = (step == 0u) ? anchor_tok[0] : draft_tokens[step - 1u];
    const device bfloat* w1_row = markov_w1 + size_t(prev_tok) * 256ul;
    const device bfloat* dh_row = draft_hidden + size_t(step) * 2304ul;

    const uint nsg = tg_size.x >> 5;
    const uint total_sgs = tgs_per_grid.x * nsg;
    constexpr uint K = 5120u; // 256 + 256 + 2304 + 2304
    constexpr uint N = 768u;

    for (uint n0 = (tg_pos.x * nsg + sg) * 4u; n0 < N; n0 += total_sgs * 4u) {
        float acc[4] = {0.f, 0.f, 0.f, 0.f};

        for (uint k_base = 0u; k_base < K; k_base += 128u) {
            const uint k_col = k_base + lane * 4u;
            float4 xv;
            if (k_col < 256u) {
                xv = (step == 0u)
                    ? float4(0.0f)
                    : float4(as_type<bfloat4>(*(const device uint2*)(state_bf16 + k_col)));
            } else if (k_col < 512u) {
                xv = float4(as_type<bfloat4>(*(const device uint2*)(w1_row + (k_col - 256u))));
            } else if (k_col < 2816u) {
                xv = float4(as_type<bfloat4>(*(const device uint2*)(dh_row + (k_col - 512u))));
            } else {
                xv = float4(as_type<bfloat4>(*(const device uint2*)(rows_f + (k_col - 2816u))));
            }

            if (params.rnn_mode == 0u) {
                const device bfloat* wp = (const device bfloat*)rnn_w;
                #pragma unroll
                for (uint b = 0; b < 4u; ++b) {
                    if (n0 + b < N) {
                        const float4 wv = float4(as_type<bfloat4>(*(const device uint2*)(wp + size_t(n0 + b) * K + k_col)));
                        acc[b] += dot(xv, wv);
                    }
                }
            } else if (params.rnn_mode == 2u) {
                const device uint32_t* wp = (const device uint32_t*)rnn_w;
                const uint w_idx = k_col >> 2;
                const uint grp = k_col >> 6;
                const float xsum = xv.x + xv.y + xv.z + xv.w;
                #pragma unroll
                for (uint b = 0; b < 4u; ++b) {
                    if (n0 + b < N) {
                        const uint32_t pw = wp[size_t(n0 + b) * (K >> 2) + w_idx];
                        const float sc = float(rnn_scales[size_t(n0 + b) * (K >> 6) + grp]);
                        const float bi = float(rnn_biases[size_t(n0 + b) * (K >> 6) + grp]);
                        const float4 c4 = float4(float(pw & 0xFFu), float((pw >> 8) & 0xFFu), float((pw >> 16) & 0xFFu), float(pw >> 24));
                        acc[b] += sc * dot(xv, c4) + bi * xsum;
                    }
                }
            }
        }

        #pragma unroll
        for (uint b = 0; b < 4u; ++b) {
            const float sum = simd_sum(acc[b]);
            if (lane == 0u && (n0 + b) < N) {
                // Match MLX Linear(bf16): bfloat(dot) + bias_bf16 -> float
                const bfloat lin_bf = bfloat(sum) + rnn_proj_bias[n0 + b];
                proj_out[n0 + b] = float(lin_bf);
            }
        }
    }
}

// Step 2: Update RNN state [256] and write latent [256] (Grid: (1, 1, 1), TG: (256, 1, 1))
kernel void ink_dspark_markov_gate(
    const device float* proj_in        [[buffer(0)]], // [768]
    device bfloat* state_inout         [[buffer(1)]], // [256]
    device bfloat* latent_out          [[buffer(2)]], // [256]
    constant InkMarkovParams& params   [[buffer(3)]],
    uint tid                           [[thread_position_in_grid]]
) {
    if (tid >= 256u) return;
    const bfloat prev_s = (params.step == 0u) ? bfloat(0.0f) : state_inout[tid];
    const bfloat gate = bfloat(safe_sigmoid(proj_in[tid]));
    const bfloat kept = gate * prev_s;
    const bfloat cand = bfloat(safe_tanh(proj_in[256u + tid]));
    const bfloat blend = bfloat((1.0f - float(gate)) * float(cand));
    state_inout[tid] = kept + blend;
    latent_out[tid] = bfloat(safe_tanh(proj_in[512u + tid]));
}

// Step 3: Parallel score + per-TG argmax over draft_vocab (Grid: (num_score_tgs, 1, 1), TG: (256, 1, 1))
kernel void ink_dspark_markov_score_tile(
    const device bfloat* latent_in     [[buffer(0)]], // [256]
    const device void* fold_w          [[buffer(1)]], // [draft_vocab, 256] (bf16, q8, or q4)
    const device bfloat* fold_scales   [[buffer(2)]], // optional [draft_vocab, 4]
    const device bfloat* fold_biases   [[buffer(3)]], // optional [draft_vocab, 4]
    const device float* fold_lin_bias  [[buffer(4)]], // [draft_vocab] f32 _fold_bias
    const device bfloat* base_logits   [[buffer(5)]], // [7, full_vocab] or [7, draft_vocab] bf16
    const device uint32_t* vocab_map   [[buffer(6)]], // optional [draft_vocab] -> full token_id
    device float* tg_best_val          [[buffer(7)]], // [num_score_tgs]
    device uint32_t* tg_best_tok       [[buffer(8)]], // [num_score_tgs]
    constant InkMarkovParams& params   [[buffer(9)]],
    uint3 tg_pos                       [[threadgroup_position_in_grid]],
    uint3 tgs_per_grid                 [[threadgroups_per_grid]],
    uint3 tid_vec                      [[thread_position_in_threadgroup]],
    uint3 tg_size                      [[threads_per_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]]
) {
    const uint tid = tid_vec.x;
    const uint nt = tg_size.x;
    const uint nsg = nt >> 5;

    // Cache latent [256] in registers (both 4-per-lane Q8/BF16 and 8-per-lane Q4 views!)
    const float4 lat0 = float4(as_type<bfloat4>(*(const device uint2*)(latent_in + lane * 4u)));
    const float4 lat1 = float4(as_type<bfloat4>(*(const device uint2*)(latent_in + 128u + lane * 4u)));
    const float lat0_sum = lat0.x + lat0.y + lat0.z + lat0.w;
    const float lat1_sum = lat1.x + lat1.y + lat1.z + lat1.w;
    const uint4 lraw_q4 = *(const device uint4*)(latent_in + lane * 8u);
    const float4 xl_q4 = float4(as_type<bfloat4>(lraw_q4.xy));
    const float4 xh_q4 = float4(as_type<bfloat4>(lraw_q4.zw));
    const float xsum_q4 = (xl_q4.x + xl_q4.y + xl_q4.z + xl_q4.w) + (xh_q4.x + xh_q4.y + xh_q4.z + xh_q4.w);

    const uint DV = params.draft_vocab;
    const uint base_stride = (params.base_is_pruned != 0u) ? DV : params.full_vocab;
    const device bfloat* base_row = base_logits + size_t(params.step) * size_t(base_stride);

    float my_best = -INFINITY;
    uint my_tok = 0xFFFFFFFFu;

    const uint total_sgs = tgs_per_grid.x * nsg;
    for (uint v = tg_pos.x * nsg + sg; v < DV; v += total_sgs) {
        const uint full_tok = (params.use_vocab_map != 0u && vocab_map != nullptr) ? vocab_map[v] : v;
        if (full_tok >= params.unpadded_vocab) continue;

        float acc = 0.0f;
        if (params.fold_mode == 0u) {
            const device bfloat* wp = (const device bfloat*)fold_w + size_t(v) * 256ul;
            const float4 w0 = float4(as_type<bfloat4>(*(const device uint2*)(wp + lane * 4u)));
            const float4 w1 = float4(as_type<bfloat4>(*(const device uint2*)(wp + 128u + lane * 4u)));
            acc = dot(lat0, w0) + dot(lat1, w1);
        } else if (params.fold_mode == 2u) {
            const device uint32_t* wp = (const device uint32_t*)fold_w + size_t(v) * 64ul;
            const device bfloat* sp = fold_scales + size_t(v) * 4ul;
            const device bfloat* bp = fold_biases + size_t(v) * 4ul;
            const uint g0 = lane >> 4;        // 0..1
            const uint g1 = 2u + (lane >> 4); // 2..3
            const uint32_t p0 = wp[lane];
            const uint32_t p1 = wp[32u + lane];
            const float4 c0 = float4(float(p0 & 0xFFu), float((p0 >> 8) & 0xFFu), float((p0 >> 16) & 0xFFu), float(p0 >> 24));
            const float4 c1 = float4(float(p1 & 0xFFu), float((p1 >> 8) & 0xFFu), float((p1 >> 16) & 0xFFu), float(p1 >> 24));
            acc = float(sp[g0]) * dot(lat0, c0) + float(bp[g0]) * lat0_sum
                + float(sp[g1]) * dot(lat1, c1) + float(bp[g1]) * lat1_sum;
        } else if (params.fold_mode == 3u) {
            const device uint32_t* wp = (const device uint32_t*)fold_w + size_t(v) * 32ul;
            const device bfloat* sp = fold_scales + size_t(v) * 4ul;
            const device bfloat* bp = fold_biases + size_t(v) * 4ul;
            const uint32_t pw = wp[lane];
            const uint grp = lane >> 3; // 0..3
            const float sc = float(sp[grp]);
            const float bi = float(bp[grp]);
            const float4 cl = float4(float(pw & 0xFu), float((pw >> 4) & 0xFu), float((pw >> 8) & 0xFu), float((pw >> 12) & 0xFu));
            const float4 ch = float4(float((pw >> 16) & 0xFu), float((pw >> 20) & 0xFu), float((pw >> 24) & 0xFu), float((pw >> 28) & 0xFu));
            acc = sc * (dot(xl_q4, cl) + dot(xh_q4, ch)) + bi * xsum_q4;
        }

        const float dot_sum = simd_sum(acc);
        if (lane == 0u) {
            const float bias_f = float(bfloat(dot_sum)) + fold_lin_bias[v];
            const uint base_idx = (params.base_is_pruned != 0u) ? v : full_tok;
            float logit = float(base_row[base_idx]) + bias_f;
            if (params.softcap > 0.0f) {
                logit = safe_tanh(logit / params.softcap) * params.softcap;
            }
            if (logit > my_best || (logit == my_best && full_tok < my_tok)) {
                my_best = logit;
                my_tok = full_tok;
            }
        }
    }

    threadgroup float s_val[32];
    threadgroup uint s_tok[32];
    if (lane == 0u) {
        s_val[sg] = my_best;
        s_tok[sg] = my_tok;
    } else if (tid < 32u && tid >= nsg) {
        s_val[tid] = -INFINITY;
        s_tok[tid] = 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const float v = (lane < nsg) ? s_val[lane] : -INFINITY;
        const uint tok = (lane < nsg) ? s_tok[lane] : 0xFFFFFFFFu;
        const float top = simd_max(v);
        const uint win = simd_min((v == top) ? tok : 0xFFFFFFFFu);
        if (lane == 0u) {
            tg_best_val[tg_pos.x] = top;
            tg_best_tok[tg_pos.x] = win;
        }
    }
}

// Step 4: Final argmax reduction writing draft_tokens[step] on GPU! (Grid: (1, 1, 1), TG: (256, 1, 1))
kernel void ink_dspark_markov_select(
    const device float* tg_best_val    [[buffer(0)]],
    const device uint32_t* tg_best_tok [[buffer(1)]],
    device uint32_t* draft_tokens_out  [[buffer(2)]],
    constant InkMarkovParams& params   [[buffer(3)]],
    uint3 tid_vec                      [[thread_position_in_threadgroup]],
    uint3 tg_size                      [[threads_per_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]]
) {
    const uint tid = tid_vec.x;
    const uint nt = tg_size.x;
    const uint nsg = (nt + 31u) >> 5;
    const uint N = params.num_score_tgs;

    float best_v = -INFINITY;
    uint best_t = 0xFFFFFFFFu;
    for (uint i = tid; i < N; i += nt) {
        const float v = tg_best_val[i];
        const uint t = tg_best_tok[i];
        if (v > best_v || (v == best_v && t < best_t)) {
            best_v = v;
            best_t = t;
        }
    }

    const float sg_v = simd_max(best_v);
    const uint sg_t = simd_min((best_v == sg_v) ? best_t : 0xFFFFFFFFu);

    threadgroup float s_v[32];
    threadgroup uint s_t[32];
    if (lane == 0u) {
        s_v[sg] = sg_v;
        s_t[sg] = sg_t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const float v = (lane < nsg) ? s_v[lane] : -INFINITY;
        const uint t = (lane < nsg) ? s_t[lane] : 0xFFFFFFFFu;
        const float top = simd_max(v);
        const uint win = simd_min((v == top) ? t : 0xFFFFFFFFu);
        if (lane == 0u) {
            draft_tokens_out[params.step] = win;
        }
    }
}

// Single-Dispatch Fused 7-Step Markov Greedy Kernel (Grid: (1, 1, 1), TG: (1024 or 256, 1, 1))
// Runs `params.step` (depth 1..7) sequential RNN steps inside one single threadgroup!
inline void dspark_markov_multistep_tg(
    const uint depth,
    const device uint32_t* anchor_tok,
    const device bfloat* markov_w1,
    const device bfloat* draft_hidden,
    const device bfloat* rows_f,
    const device void* rnn_w,
    const device bfloat* rnn_scales,
    const device bfloat* rnn_biases,
    const device bfloat* rnn_proj_bias,
    const device void* fold_w,
    const device bfloat* fold_scales,
    const device bfloat* fold_biases,
    const device float* fold_lin_bias,
    const device bfloat* base_logits,
    const device uint32_t* vocab_map,
    device uint32_t* draft_tokens_out,
    constant InkMarkovParams& params,
    uint tid,
    uint nt,
    uint lane,
    uint sg,
    threadgroup bfloat* s_state,
    threadgroup bfloat* s_latent,
    threadgroup float* s_proj,
    threadgroup float* s_val,
    threadgroup uint* s_tok,
    threadgroup uint& s_prev_tok
) {
    const uint nsg = nt >> 5;

    for (uint i = tid; i < 256u; i += nt) {
        s_state[i] = bfloat(0.0f);
    }
    if (tid == 0u) {
        s_prev_tok = anchor_tok[0];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint DV = params.draft_vocab;
    const uint base_stride = (params.base_is_pruned != 0u) ? DV : params.full_vocab;

    for (uint step = 0u; step < depth; ++step) {
        const uint prev_tok = s_prev_tok;
        const device bfloat* w1_row = markov_w1 + size_t(prev_tok) * 256ul;
        const device bfloat* dh_row = draft_hidden + size_t(step) * 2304ul;

        // 1) Compute rnn_proj [768, 5120] across nsg simdgroups
        for (uint n0 = sg; n0 < 768u; n0 += nsg) {
            float acc = 0.0f;
            for (uint k_base = 0u; k_base < 5120u; k_base += 128u) {
                const uint k_col = k_base + lane * 4u;
                float4 xv;
                if (k_col < 256u) {
                    xv = float4(s_state[k_col + 0u], s_state[k_col + 1u], s_state[k_col + 2u], s_state[k_col + 3u]);
                } else if (k_col < 512u) {
                    xv = float4(as_type<bfloat4>(*(const device uint2*)(w1_row + (k_col - 256u))));
                } else if (k_col < 2816u) {
                    xv = float4(as_type<bfloat4>(*(const device uint2*)(dh_row + (k_col - 512u))));
                } else {
                    xv = float4(as_type<bfloat4>(*(const device uint2*)(rows_f + (k_col - 2816u))));
                }

                if (params.rnn_mode == 0u) {
                    const float4 wv = float4(as_type<bfloat4>(*(const device uint2*)(((const device bfloat*)rnn_w) + size_t(n0) * 5120ul + k_col)));
                    acc += dot(xv, wv);
                } else if (params.rnn_mode == 2u) {
                    const uint32_t pw = ((const device uint32_t*)rnn_w)[size_t(n0) * 1280ul + (k_col >> 2)];
                    const uint grp = k_col >> 6;
                    const float sc = float(rnn_scales[size_t(n0) * 80ul + grp]);
                    const float bi = float(rnn_biases[size_t(n0) * 80ul + grp]);
                    const float4 c4 = float4(float(pw & 0xFFu), float((pw >> 8) & 0xFFu), float((pw >> 16) & 0xFFu), float(pw >> 24));
                    acc += sc * dot(xv, c4) + bi * (xv.x + xv.y + xv.z + xv.w);
                }
            }
            const float sum = simd_sum(acc);
            if (lane == 0u) {
                s_proj[n0] = float(bfloat(sum) + rnn_proj_bias[n0]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2) Gate update & latent
        for (uint i = tid; i < 256u; i += nt) {
            const bfloat gate = bfloat(safe_sigmoid(s_proj[i]));
            const bfloat kept = gate * s_state[i];
            const bfloat cand = bfloat(safe_tanh(s_proj[256u + i]));
            s_state[i] = kept + bfloat((1.0f - float(gate)) * float(cand));
            s_latent[i] = bfloat(safe_tanh(s_proj[512u + i]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3) Score draft_vocab & argmax
        const float4 lat0 = float4(s_latent[lane * 4u + 0u], s_latent[lane * 4u + 1u], s_latent[lane * 4u + 2u], s_latent[lane * 4u + 3u]);
        const float4 lat1 = float4(s_latent[128u + lane * 4u + 0u], s_latent[128u + lane * 4u + 1u], s_latent[128u + lane * 4u + 2u], s_latent[128u + lane * 4u + 3u]);
        const float lsum0 = lat0.x + lat0.y + lat0.z + lat0.w;
        const float lsum1 = lat1.x + lat1.y + lat1.z + lat1.w;
        const device bfloat* base_row = base_logits + size_t(step) * size_t(base_stride);

        float my_best = -INFINITY;
        uint my_tok = 0xFFFFFFFFu;

        for (uint v = sg; v < DV; v += nsg) {
            const uint full_tok = (params.use_vocab_map != 0u && vocab_map != nullptr) ? vocab_map[v] : v;
            if (full_tok >= params.unpadded_vocab) continue;

            float acc = 0.0f;
            if (params.fold_mode == 0u) {
                const device bfloat* wp = (const device bfloat*)fold_w + size_t(v) * 256ul;
                const float4 w0 = float4(as_type<bfloat4>(*(const device uint2*)(wp + lane * 4u)));
                const float4 w1 = float4(as_type<bfloat4>(*(const device uint2*)(wp + 128u + lane * 4u)));
                acc = dot(lat0, w0) + dot(lat1, w1);
            } else if (params.fold_mode == 2u) {
                const device uint32_t* wp = (const device uint32_t*)fold_w + size_t(v) * 64ul;
                const device bfloat* sp = fold_scales + size_t(v) * 4ul;
                const device bfloat* bp = fold_biases + size_t(v) * 4ul;
                const uint g0 = lane >> 4;
                const uint g1 = 2u + (lane >> 4);
                const uint32_t p0 = wp[lane];
                const uint32_t p1 = wp[32u + lane];
                const float4 c0 = float4(float(p0 & 0xFFu), float((p0 >> 8) & 0xFFu), float((p0 >> 16) & 0xFFu), float(p0 >> 24));
                const float4 c1 = float4(float(p1 & 0xFFu), float((p1 >> 8) & 0xFFu), float((p1 >> 16) & 0xFFu), float(p1 >> 24));
                acc = float(sp[g0]) * dot(lat0, c0) + float(bp[g0]) * lsum0
                    + float(sp[g1]) * dot(lat1, c1) + float(bp[g1]) * lsum1;
            }
            const float dsum = simd_sum(acc);
            if (lane == 0u) {
                const float bias_f = float(bfloat(dsum)) + fold_lin_bias[v];
                const uint bidx = (params.base_is_pruned != 0u) ? v : full_tok;
                float logit = float(base_row[bidx]) + bias_f;
                if (params.softcap > 0.0f) {
                    logit = safe_tanh(logit / params.softcap) * params.softcap;
                }
                if (logit > my_best || (logit == my_best && full_tok < my_tok)) {
                    my_best = logit;
                    my_tok = full_tok;
                }
            }
        }

        if (lane == 0u) {
            s_val[sg] = my_best;
            s_tok[sg] = my_tok;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            const float v = (lane < nsg) ? s_val[lane] : -INFINITY;
            const uint t = (lane < nsg) ? s_tok[lane] : 0xFFFFFFFFu;
            const float top = simd_max(v);
            const uint win = simd_min((v == top) ? t : 0xFFFFFFFFu);
            if (lane == 0u) {
                draft_tokens_out[step] = win;
                s_prev_tok = win;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void ink_dspark_markov_7steps(
    const device uint32_t* anchor_tok      [[buffer(0)]],
    const device bfloat* markov_w1         [[buffer(1)]],
    const device bfloat* draft_hidden      [[buffer(2)]],
    const device bfloat* rows_f            [[buffer(3)]],
    const device void* rnn_w               [[buffer(4)]],
    const device bfloat* rnn_scales        [[buffer(5)]],
    const device bfloat* rnn_biases        [[buffer(6)]],
    const device bfloat* rnn_proj_bias     [[buffer(7)]],
    const device void* fold_w              [[buffer(8)]],
    const device bfloat* fold_scales       [[buffer(9)]],
    const device bfloat* fold_biases       [[buffer(10)]],
    const device float* fold_lin_bias      [[buffer(11)]],
    const device bfloat* base_logits       [[buffer(12)]],
    const device uint32_t* vocab_map       [[buffer(13)]],
    device uint32_t* draft_tokens_out      [[buffer(14)]],
    constant InkMarkovParams& params       [[buffer(15)]],
    uint3 tid_vec                          [[thread_position_in_threadgroup]],
    uint3 tg_size                          [[threads_per_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]],
    uint sg                                [[simdgroup_index_in_threadgroup]]
) {
    threadgroup bfloat s_state[256];
    threadgroup bfloat s_latent[256];
    threadgroup float s_proj[768];
    threadgroup float s_val[32];
    threadgroup uint s_tok[32];
    threadgroup uint s_prev_tok;
    const uint depth = min(max(params.step, 1u), 7u);
    dspark_markov_multistep_tg(
        depth, anchor_tok, markov_w1, draft_hidden, rows_f,
        rnn_w, rnn_scales, rnn_biases, rnn_proj_bias,
        fold_w, fold_scales, fold_biases, fold_lin_bias,
        base_logits, vocab_map, draft_tokens_out, params,
        tid_vec.x, tg_size.x, lane, sg,
        s_state, s_latent, s_proj, s_val, s_tok, s_prev_tok
    );
}

kernel void ink_dspark_markov_step(
    const device uint32_t* anchor_tok      [[buffer(0)]],
    const device bfloat* markov_w1         [[buffer(1)]],
    const device bfloat* draft_hidden      [[buffer(2)]],
    const device bfloat* rows_f            [[buffer(3)]],
    const device void* rnn_w               [[buffer(4)]],
    const device bfloat* rnn_scales        [[buffer(5)]],
    const device bfloat* rnn_biases        [[buffer(6)]],
    const device bfloat* rnn_proj_bias     [[buffer(7)]],
    const device void* fold_w              [[buffer(8)]],
    const device bfloat* fold_scales       [[buffer(9)]],
    const device bfloat* fold_biases       [[buffer(10)]],
    const device float* fold_lin_bias      [[buffer(11)]],
    const device bfloat* base_logits       [[buffer(12)]],
    const device uint32_t* vocab_map       [[buffer(13)]],
    device uint32_t* draft_tokens_out      [[buffer(14)]],
    constant InkMarkovParams& params       [[buffer(15)]],
    uint3 tid_vec                          [[thread_position_in_threadgroup]],
    uint3 tg_size                          [[threads_per_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]],
    uint sg                                [[simdgroup_index_in_threadgroup]]
) {
    threadgroup bfloat s_state[256];
    threadgroup bfloat s_latent[256];
    threadgroup float s_proj[768];
    threadgroup float s_val[32];
    threadgroup uint s_tok[32];
    threadgroup uint s_prev_tok;
    const uint depth = min(max(params.step, 1u), 7u);
    dspark_markov_multistep_tg(
        depth, anchor_tok, markov_w1, draft_hidden, rows_f,
        rnn_w, rnn_scales, rnn_biases, rnn_proj_bias,
        fold_w, fold_scales, fold_biases, fold_lin_bias,
        base_logits, vocab_map, draft_tokens_out, params,
        tid_vec.x, tg_size.x, lane, sg,
        s_state, s_latent, s_proj, s_val, s_tok, s_prev_tok
    );
}

// ============================================================================
// 13. Zero-Encoder-Switch On-GPU Buffer Copy & Tap Helpers
// ============================================================================

kernel void ink_copy_u32(
    const device uint32_t* src [[buffer(0)]],
    device uint32_t* dst       [[buffer(1)]],
    constant uint32_t& count   [[buffer(2)]],
    uint3 gid                  [[thread_position_in_grid]],
    uint3 tgs_per_grid         [[threadgroups_per_grid]],
    uint3 tg_size              [[threads_per_threadgroup]]
) {
    const uint step = tgs_per_grid.x * tg_size.x;
    for (uint i = gid.x; i < count; i += step) {
        dst[i] = src[i];
    }
}

typedef struct {
    u32_t rows;
    u32_t hidden;    // 2304
    u32_t tap_idx;   // 0..3
    u32_t n_taps;    // 4
} InkTapStoreParams;

kernel void ink_store_tap(
    const device bfloat* src            [[buffer(0)]], // [rows, hidden]
    device bfloat* dst_captures         [[buffer(1)]], // [rows, n_taps, hidden]
    constant InkTapStoreParams& params  [[buffer(2)]],
    uint2 gid                           [[thread_position_in_grid]]
) {
    if (gid.x >= params.hidden || gid.y >= params.rows) return;
    dst_captures[(size_t(gid.y) * size_t(params.n_taps) + params.tap_idx) * size_t(params.hidden) + gid.x] =
        src[size_t(gid.y) * size_t(params.hidden) + gid.x];
}

typedef struct {
    u32_t rows;
    u32_t cols_a;
    u32_t cols_b;
    u32_t _pad;
} InkConcat2dParams;

kernel void ink_concat_2d_bf16(
    const device bfloat* a              [[buffer(0)]], // [rows, cols_a]
    const device bfloat* b              [[buffer(1)]], // [rows, cols_b]
    device bfloat* out                  [[buffer(2)]], // [rows, cols_a + cols_b]
    constant InkConcat2dParams& params  [[buffer(3)]],
    uint2 gid                           [[thread_position_in_grid]]
) {
    const uint total_c = params.cols_a + params.cols_b;
    if (gid.x >= total_c || gid.y >= params.rows) return;
    const size_t r = size_t(gid.y);
    out[r * size_t(total_c) + gid.x] = (gid.x < params.cols_a)
        ? a[r * size_t(params.cols_a) + gid.x]
        : b[r * size_t(params.cols_b) + (gid.x - params.cols_a)];
}

// ============================================================================
// 14. M5 Ultra 64-Core Fused Super-Kernels (Eliminating ~400 Serial Barriers!)
// ============================================================================

// 14A. 32-Core Parallel Router Logits + 1-Warp Top-8 Selection
kernel void ink_moe_route_logits(
    const device bfloat* x_norm        [[buffer(0)]], // [L, 2304]
    const device float* router_w       [[buffer(1)]], // [128, 2304]
    device float* logits_out           [[buffer(2)]], // [L, 128]
    constant InkMoeParams& params      [[buffer(3)]],
    uint3 tg_pos                       [[threadgroup_position_in_grid]],
    uint3 tg_size                      [[threads_per_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_pos.y;
    const uint nsg = tg_size.x >> 5;
    const uint e = tg_pos.x * nsg + sg;
    if (row >= params.rows || e >= params.n_experts) return;

    const device bfloat* xp = x_norm + size_t(row) * 2304ul;
    const device float* rw = router_w + size_t(e) * 2304ul;
    float acc = 0.0f;
    for (uint d_base = 0u; d_base < 2304u; d_base += 128u) {
        const uint d = d_base + lane * 4u;
        const float4 xv = float4(as_type<bfloat4>(*(const device uint2*)(xp + d)));
        acc += dot(xv, *(const device float4*)(rw + d));
    }
    const float s = simd_sum(acc);
    if (lane == 0u) {
        logits_out[size_t(row) * 128ul + e] = s;
    }
}

kernel void ink_moe_route_select(
    const device float* logits_in      [[buffer(0)]], // [L, 128]
    const device float* router_bias    [[buffer(1)]], // [128]
    device uint32_t* topk_idx          [[buffer(2)]], // [L, 8]
    device float* topk_weights         [[buffer(3)]], // [L, 8]
    constant InkMoeParams& params      [[buffer(4)]],
    uint3 tg_pos                       [[threadgroup_position_in_grid]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_pos.x;
    if (row >= params.rows || sg > 0u) return;

    const device float* lp = logits_in + size_t(row) * 128ul;
    float sc[4];
    float key[4];
    #pragma unroll
    for (uint j = 0; j < 4u; ++j) {
        const uint e = lane + 32u * j;
        const float s = safe_sigmoid(lp[e]);
        sc[j] = s;
        key[j] = s + router_bias[e];
    }

    float picked[8];
    uint chosen[8];
    float total = 0.0f;
    for (uint k = 0; k < 8u; ++k) {
        float best = -INFINITY;
        uint bj = 0u;
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) {
            if (key[j] > best) {
                best = key[j];
                bj = j;
            }
        }
        const float top = simd_max(best);
        const uint mine = (best == top) ? (lane + 32u * bj) : 0xFFFFFFFFu;
        const uint win = simd_min(mine);
        float s = (lane == (win & 31u)) ? sc[win >> 5] : 0.0f;
        s = simd_sum(s);
        if (lane == (win & 31u)) {
            key[win >> 5] = -INFINITY;
        }
        picked[k] = s;
        chosen[k] = win;
        total += s;
    }

    if (lane == 0u) {
        const float norm = params.route_scale / (total + 1e-20f);
        for (uint k = 0; k < 8u; ++k) {
            topk_idx[row * 8u + k] = chosen[k];
            topk_weights[row * 8u + k] = picked[k] * norm;
        }
    }
}

// 14B. Fused Unlooped Pre-Attention: unit_rms(h) + [boundary store] + attn_res_mix + RMSNorm(q[,k,v])
//      params._pad0: 1 if boundary layer (writes h_n into blocks_buf[n_blocks]), 0 otherwise
//      params._pad1: 1 if layer_idx == 0 (skips attn_res_mix, norms h directly + writes blocks_buf[0]!)
kernel void ink_pre_attn_unlooped(
    const device bfloat* h_in          [[buffer(0)]], // [L, 2304]
    device float* blocks_buf           [[buffer(1)]], // [6, block_stride]
    const device float* query          [[buffer(2)]], // [Q, 2304]
    const device bfloat* norm_q        [[buffer(3)]], // [2304]
    const device bfloat* norm_k        [[buffer(4)]], // [2304] optional
    const device bfloat* norm_v        [[buffer(5)]], // [2304] optional
    device bfloat* xq_out              [[buffer(6)]], // [L, 2304]
    device bfloat* xk_out              [[buffer(7)]], // [L, 2304] optional
    device bfloat* xv_out              [[buffer(8)]], // [L, 2304] optional
    constant InkAttnResParams& params  [[buffer(9)]],
    uint3 tg_pos                       [[threadgroup_position_in_grid]],
    uint3 tid_vec                      [[thread_position_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_pos.x;
    if (row >= params.rows) return;

    const uint tid = tid_vec.x; // TG = 256
    const size_t row_off = size_t(row) * 2304ul;
    threadgroup float s_red[32];
    threadgroup float red[24][8];

    float h_reg[9];
    float sq_h = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 9u; ++j) {
        const float v = float(h_in[row_off + tid + 256u * j]);
        h_reg[j] = v;
        sq_h += v * v;
    }
    const float tot_h = tg_reduce_sum(sq_h, lane, sg, 8u, s_red);
    const float inv_h = metal::rsqrt(tot_h * (1.0f / 2304.0f) + 1e-6f);

    float hn_reg[9];
    #pragma unroll
    for (uint j = 0; j < 9u; ++j) {
        hn_reg[j] = h_reg[j] * inv_h;
    }

    if (params._pad0 != 0u) {
        device float* bdst = blocks_buf + size_t(params.n_blocks) * size_t(params.block_stride) + row_off;
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            bdst[tid + 256u * j] = hn_reg[j];
        }
    }

    // Layer 0 fast-path: xq = attn_norm(h_in) (uses inv_h directly!)
    if (params._pad1 != 0u) {
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            const uint c = tid + 256u * j;
            xq_out[row_off + c] = bfloat(hn_reg[j] * float(norm_q[c]));
        }
        return;
    }

    const uint NB = params.n_blocks;
    const uint NS = NB + 1u;
    const uint Q = params.n_queries; // 1 or 3
    const uint nsq = NS * Q;

    float s_reg[8][9];
    float acc[24];
    for (uint i = 0; i < nsq; ++i) acc[i] = 0.0f;

    #pragma unroll
    for (uint j = 0; j < 9u; ++j) {
        const uint h = tid + 256u * j;
        for (uint b = 0; b < NB; ++b) {
            s_reg[b][j] = blocks_buf[size_t(b) * size_t(params.block_stride) + row_off + h];
        }
        s_reg[NB][j] = hn_reg[j];
        for (uint qi = 0; qi < Q; ++qi) {
            const float qv = query[qi * 2304u + h];
            for (uint n = 0; n < NS; ++n) {
                acc[n * Q + qi] += s_reg[n][j] * qv;
            }
        }
    }

    for (uint i = 0; i < nsq; ++i) {
        const float v = simd_sum(acc[i]);
        if (lane == 0u) red[i][sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float w[24];
    for (uint i = 0; i < nsq; ++i) {
        float t = 0.0f;
        #pragma unroll
        for (uint k = 0; k < 8u; ++k) t += red[i][k];
        w[i] = t * params.scale;
    }

    for (uint qi = 0; qi < Q; ++qi) {
        float m = -INFINITY;
        for (uint n = 0; n < NS; ++n) m = max(m, w[n * Q + qi]);
        float z = 0.0f;
        for (uint n = 0; n < NS; ++n) {
            const float e = metal::exp(w[n * Q + qi] - m);
            w[n * Q + qi] = e;
            z += e;
        }
        const float inv_z = 1.0f / z;
        for (uint n = 0; n < NS; ++n) w[n * Q + qi] *= inv_z;
    }

    for (uint qi = 0; qi < Q; ++qi) {
        float mix_v[9];
        float m_sq = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            float mv = 0.0f;
            for (uint n = 0; n < NS; ++n) mv += w[n * Q + qi] * s_reg[n][j];
            mix_v[j] = mv;
            m_sq += mv * mv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot_m = tg_reduce_sum(m_sq, lane, sg, 8u, s_red);
        const float inv_m = metal::rsqrt(tot_m * (1.0f / 2304.0f) + 1e-6f);
        const device bfloat* nw = (qi == 0u) ? norm_q : ((qi == 1u) ? norm_k : norm_v);
        device bfloat* od = (qi == 0u) ? xq_out : ((qi == 1u) ? xk_out : xv_out);
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            const uint c = tid + 256u * j;
            od[row_off + c] = bfloat(mix_v[j] * inv_m * float(nw[c]));
        }
    }
}

// 14C. Fused Loop Gate + Immediate Register RMSNorm -> BF16 (xq, xk, xv or mlp_x)
kernel void ink_loop_gate_norm_bf16(
    const device float* x_in            [[buffer(0)]],
    const device float* messages        [[buffer(1)]],
    const device float* loop_down       [[buffer(2)]],
    const device float* loop_gain_forget[[buffer(3)]],
    const device bfloat* norm_0         [[buffer(4)]],
    const device bfloat* norm_1         [[buffer(5)]],
    const device bfloat* norm_2         [[buffer(6)]],
    device bfloat* out_0                [[buffer(7)]],
    device bfloat* out_1                [[buffer(8)]],
    device bfloat* out_2                [[buffer(9)]],
    constant InkLoopGateParams& params  [[buffer(10)]],
    uint3 tg_pos                        [[threadgroup_position_in_grid]],
    uint3 tgs_per_grid                  [[threadgroups_per_grid]],
    uint3 tid_vec                       [[thread_position_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]],
    uint sg                             [[simdgroup_index_in_threadgroup]]
) {
    uint row = 0u;
    uint m = 0u;
    if (params.count > 1u && tgs_per_grid.y == params.count) {
        row = tg_pos.x;
        m = tg_pos.y;
    } else {
        row = tg_pos.x / params.count;
        m = tg_pos.x % params.count;
    }
    if (row >= params.rows || m >= params.count) return;

    const uint tid = tid_vec.x; // TG = 256
    const uint ctrl = params.ctrl_offset + m;
    const uint msg_slot = params.msg_offset + m;
    const bool in_shared = (params._pad0 == 1u);
    const size_t x_base = in_shared
        ? (size_t(row) * 2304ul)
        : ((size_t(row) * size_t(params.count) + size_t(m)) * 2304ul);
    const size_t msg_base = (size_t(row) * 4ul + size_t(msg_slot)) * 2304ul;
    const size_t out_base = size_t(row) * 2304ul;

    threadgroup float s_ux[2304];
    threadgroup float s_um[2304];
    threadgroup float s_part[4][64];
    threadgroup float s_low[64];

    float x_orig[9];
    float m_orig[9];
    float sq_x = 0.0f;
    float sq_m = 0.0f;

    #pragma unroll
    for (uint j = 0; j < 9u; ++j) {
        const uint d = tid + 256u * j;
        const float xv = x_in[x_base + d];
        const float mv = messages[msg_base + d];
        x_orig[j] = xv;
        m_orig[j] = mv;
        sq_x += xv * xv;
        sq_m += mv * mv;
    }

    const float sx_sg = simd_sum(sq_x);
    const float sm_sg = simd_sum(sq_m);
    if (lane == 0u) {
        s_part[0][sg] = sx_sg;
        s_part[1][sg] = sm_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_x = (lane < 8u) ? s_part[0][lane] : 0.0f;
    float tot_m = (lane < 8u) ? s_part[1][lane] : 0.0f;
    tot_x = simd_sum(tot_x);
    tot_m = simd_sum(tot_m);
    const float inv_x = metal::rsqrt(tot_x * (1.0f / 2304.0f) + params.eps);
    const float inv_m = metal::rsqrt(tot_m * (1.0f / 2304.0f) + params.eps);

    #pragma unroll
    for (uint j = 0; j < 9u; ++j) {
        const uint d = tid + 256u * j;
        s_ux[d] = float(bfloat(x_orig[j] * inv_x));
        s_um[d] = float(bfloat(m_orig[j] * inv_m));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint col = tid & 63u;
    const uint k_grp = tid >> 6;
    const uint k_start = k_grp * 576u;
    const uint k_end = k_start + 576u;
    const device float* down_x = loop_down + (size_t(ctrl) * 2ul + 0ul) * 2304ul * 64ul + col;
    const device float* down_m = loop_down + (size_t(ctrl) * 2ul + 1ul) * 2304ul * 64ul + col;

    float acc_x = 0.0f;
    float acc_m = 0.0f;
    for (uint k = k_start; k < k_end; k += 4u) {
        acc_x += s_ux[k + 0u] * down_x[(k + 0u) * 64u]
               + s_ux[k + 1u] * down_x[(k + 1u) * 64u]
               + s_ux[k + 2u] * down_x[(k + 2u) * 64u]
               + s_ux[k + 3u] * down_x[(k + 3u) * 64u];
        acc_m += s_um[k + 0u] * down_m[(k + 0u) * 64u]
               + s_um[k + 1u] * down_m[(k + 1u) * 64u]
               + s_um[k + 2u] * down_m[(k + 2u) * 64u]
               + s_um[k + 3u] * down_m[(k + 3u) * 64u];
    }
    s_part[k_grp][col] = acc_x + acc_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        const float sum64 = s_part[0][tid] + s_part[1][tid] + s_part[2][tid] + s_part[3][tid];
        s_low[tid] = float(bfloat(sum64));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device float* gf_base = loop_gain_forget + size_t(ctrl) * 64ul * 4608ul;
    float g_acc[9] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float f_acc[9] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint r = 0; r < 64u; ++r) {
        const float lv = s_low[r];
        const device float* gf_row = gf_base + size_t(r) * 4608ul;
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            const uint d = tid + 256u * j;
            g_acc[j] += lv * gf_row[d];
            f_acc[j] += lv * gf_row[2304u + d];
        }
    }

    float gated[9];
    float sq_out = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 9u; ++j) {
        const float gain = safe_tanh(g_acc[j]);
        const float forget = safe_tanh(f_acc[j]);
        const float gv = (1.0f - forget) * x_orig[j] + gain * m_orig[j];
        gated[j] = gv;
        sq_out += gv * gv;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot_out = tg_reduce_sum(sq_out, lane, sg, 8u, s_part[0]);
    const float inv_out = metal::rsqrt(tot_out * (1.0f / 2304.0f) + params.eps);

    const device bfloat* nw = (m == 0u) ? norm_0 : ((m == 1u) ? norm_1 : norm_2);
    device bfloat* od = (m == 0u) ? out_0 : ((m == 1u) ? out_1 : out_2);
    #pragma unroll
    for (uint j = 0; j < 9u; ++j) {
        const uint d = tid + 256u * j;
        od[out_base + d] = bfloat(gated[j] * inv_out * float(nw[d]));
    }
}

// 14D. Fused Post-Attention MLP Prep: unit_rms(residual_f32) + attn_res_mix(Q=1) +
//      [unlooped: mlp_norm -> bf16 | looped: mix_f32 + unit_rms(mix, msg[3]) -> ux_out, um_out!]
kernel void ink_mlp_prep_fused(
    const device float* residual_f32   [[buffer(0)]], // [L, 2304]
    const device float* blocks_buf     [[buffer(1)]], // [6, block_stride]
    const device float* query          [[buffer(2)]], // [1, 2304]
    const device bfloat* mlp_norm_w    [[buffer(3)]], // [2304] optional
    device void* out_buf               [[buffer(4)]], // bf16* if _pad0==1, else f32* mix_f32
    const device float* messages_in    [[buffer(5)]], // [L, 4, 2304] optional (for _pad0==0)
    device bfloat* ux_out              [[buffer(6)]], // [1, L, 2304] optional (for _pad0==0)
    device bfloat* um_out              [[buffer(7)]], // [1, L, 2304] optional (for _pad0==0)
    constant InkAttnResParams& params  [[buffer(8)]],
    uint3 tg_pos                       [[threadgroup_position_in_grid]],
    uint3 tid_vec                      [[thread_position_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_pos.x;
    if (row >= params.rows) return;

    const uint tid = tid_vec.x; // TG = 256
    const size_t row_off = size_t(row) * 2304ul;
    threadgroup float s_red[32];
    threadgroup float red[8][8];

    float r_reg[9];
    float sq_r = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 9u; ++j) {
        const float v = residual_f32[row_off + tid + 256u * j];
        r_reg[j] = v;
        sq_r += v * v;
    }
    const float tot_r = tg_reduce_sum(sq_r, lane, sg, 8u, s_red);
    const float inv_r = metal::rsqrt(tot_r * (1.0f / 2304.0f) + 1e-6f);

    const uint NB = params.n_blocks;
    const uint NS = NB + 1u;
    float s_reg[8][9];
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    #pragma unroll
    for (uint j = 0; j < 9u; ++j) {
        const uint h = tid + 256u * j;
        const float qv = query[h];
        for (uint b = 0; b < NB; ++b) {
            const float bv = blocks_buf[size_t(b) * size_t(params.block_stride) + row_off + h];
            s_reg[b][j] = bv;
            acc[b] += bv * qv;
        }
        const float pv = r_reg[j] * inv_r;
        s_reg[NB][j] = pv;
        acc[NB] += pv * qv;
    }

    for (uint n = 0; n < NS; ++n) {
        const float v = simd_sum(acc[n]);
        if (lane == 0u) red[n][sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float w[8];
    float m = -INFINITY;
    for (uint n = 0; n < NS; ++n) {
        float t = 0.0f;
        #pragma unroll
        for (uint k = 0; k < 8u; ++k) t += red[n][k];
        w[n] = t * params.scale;
        m = max(m, w[n]);
    }
    float z = 0.0f;
    for (uint n = 0; n < NS; ++n) {
        w[n] = metal::exp(w[n] - m);
        z += w[n];
    }
    const float inv_z = 1.0f / z;
    for (uint n = 0; n < NS; ++n) w[n] *= inv_z;

    float mix_v[9];
    float sq_m = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 9u; ++j) {
        float mv = 0.0f;
        for (uint n = 0; n < NS; ++n) mv += w[n] * s_reg[n][j];
        mix_v[j] = mv;
        sq_m += mv * mv;
    }

    if (params._pad0 == 0u) {
        device float* out_f = (device float*)out_buf + row_off;
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            out_f[tid + 256u * j] = mix_v[j];
        }
        if (messages_in != nullptr && ux_out != nullptr && um_out != nullptr) {
            const size_t msg_base = (size_t(row) * 4ul + 3ul) * 2304ul;
            float mr[9];
            float sq_msg = 0.0f;
            #pragma unroll
            for (uint j = 0; j < 9u; ++j) {
                const float v = messages_in[msg_base + tid + 256u * j];
                mr[j] = v;
                sq_msg += v * v;
            }
            const float sx = simd_sum(sq_m);
            const float sm = simd_sum(sq_msg);
            if (lane == 0u) {
                s_red[sg] = sx;
                s_red[8u + sg] = sm;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float tot_x = simd_sum((lane < 8u) ? s_red[lane] : 0.0f);
            const float tot_msg = simd_sum((lane < 8u) ? s_red[8u + lane] : 0.0f);
            const float inv_x = metal::rsqrt(tot_x * (1.0f / 2304.0f) + 1e-6f);
            const float inv_msg = metal::rsqrt(tot_msg * (1.0f / 2304.0f) + 1e-6f);
            #pragma unroll
            for (uint j = 0; j < 9u; ++j) {
                const uint d = tid + 256u * j;
                ux_out[row_off + d] = bfloat(mix_v[j] * inv_x);
                um_out[row_off + d] = bfloat(mr[j] * inv_msg);
            }
        }
        return;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot_m = tg_reduce_sum(sq_m, lane, sg, 8u, s_red);
    const float inv_m = metal::rsqrt(tot_m * (1.0f / 2304.0f) + 1e-6f);
    device bfloat* out_bf = (device bfloat*)out_buf + row_off;
    #pragma unroll
    for (uint j = 0; j < 9u; ++j) {
        const uint d = tid + 256u * j;
        out_bf[d] = bfloat(mix_v[j] * inv_m * float(mlp_norm_w[d]));
    }
}

// 14D-2. Super-Fused Looped Pre-Attention:
//        loop_message_mix(4) + unit_rms(h) + [boundary] + attn_input_mix(Q) + loop_gate_prep(3)
//        Replaces 4 serial kernel launches (96 -> 24 dispatches!) with 1 single register-fused launch!
kernel void ink_pre_attn_looped(
    const device bfloat* h_in          [[buffer(0)]], // [L, 2304]
    device float* blocks_buf           [[buffer(1)]], // [6, block_stride]
    const device float* bank_block     [[buffer(2)]], // [L, 2304]
    const device float* bank_partial_n [[buffer(3)]], // [L, 2304]
    const device float* msg_query      [[buffer(4)]], // [4, 2304]
    const device float* attn_query     [[buffer(5)]], // [Q, 2304] (Q=1 sliding, Q=3 full)
    device float* messages_out         [[buffer(6)]], // [L, 4, 2304]
    device float* mix_out              [[buffer(7)]], // [L, Q, 2304]
    device bfloat* ux_out              [[buffer(8)]], // [3, L, 2304]
    device bfloat* um_out              [[buffer(9)]], // [3, L, 2304]
    constant InkAttnResParams& params  [[buffer(10)]],
    uint3 tg_pos                       [[threadgroup_position_in_grid]],
    uint3 tid_vec                      [[thread_position_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_pos.x;
    if (row >= params.rows) return;

    const uint tid = tid_vec.x; // TG = 256
    const size_t row_off = size_t(row) * 2304ul;
    threadgroup float s_red[32];
    threadgroup float red[24][8];

    // Part 1: Loop messages [4, 2304] + unit_rms(msg[0..2]) -> um_out[0..2]
    {
        float b0[9], b1[9];
        float m_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            const uint d = tid + 256u * j;
            const float v0 = bank_block[row_off + d];
            const float v1 = bank_partial_n[row_off + d];
            b0[j] = v0;
            b1[j] = v1;
            #pragma unroll
            for (uint qi = 0; qi < 4u; ++qi) {
                const float qv = msg_query[qi * 2304u + d];
                m_acc[0u * 4u + qi] += v0 * qv;
                m_acc[1u * 4u + qi] += v1 * qv;
            }
        }
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {
            const float sv = simd_sum(m_acc[i]);
            if (lane == 0u) red[i][sg] = sv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float mw0[4], mw1[4];
        #pragma unroll
        for (uint qi = 0; qi < 4u; ++qi) {
            float t0 = 0.0f, t1 = 0.0f;
            #pragma unroll
            for (uint k = 0; k < 8u; ++k) {
                t0 += red[qi][k];
                t1 += red[4u + qi][k];
            }
            t0 *= params.scale;
            t1 *= params.scale;
            const float mx = max(t0, t1);
            const float e0 = metal::exp(t0 - mx);
            const float e1 = metal::exp(t1 - mx);
            const float iz = 1.0f / (e0 + e1);
            mw0[qi] = e0 * iz;
            mw1[qi] = e1 * iz;
        }

        for (uint qi = 0; qi < 4u; ++qi) {
            float mv[9];
            float sq = 0.0f;
            const size_t msg_base = (size_t(row) * 4ul + qi) * 2304ul;
            #pragma unroll
            for (uint j = 0; j < 9u; ++j) {
                const uint d = tid + 256u * j;
                const float val = mw0[qi] * b0[j] + mw1[qi] * b1[j];
                mv[j] = val;
                messages_out[msg_base + d] = val;
                sq += val * val;
            }
            if (qi < 3u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const float tot = tg_reduce_sum(sq, lane, sg, 8u, s_red);
                const float inv = metal::rsqrt(tot * (1.0f / 2304.0f) + 1e-6f);
                const size_t um_base = (size_t(qi) * size_t(params.rows) + size_t(row)) * 2304ul;
                #pragma unroll
                for (uint j = 0; j < 9u; ++j) {
                    const uint d = tid + 256u * j;
                    um_out[um_base + d] = bfloat(mv[j] * inv);
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Part 2: unit_rms(h) + [boundary] + attn_input_mix(Q) + unit_rms(mix) -> ux_out[0..2]
    float hn_reg[9];
    {
        float h_reg[9];
        float sq_h = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            const float v = float(h_in[row_off + tid + 256u * j]);
            h_reg[j] = v;
            sq_h += v * v;
        }
        const float tot_h = tg_reduce_sum(sq_h, lane, sg, 8u, s_red);
        const float inv_h = metal::rsqrt(tot_h * (1.0f / 2304.0f) + 1e-6f);
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            hn_reg[j] = h_reg[j] * inv_h;
        }
        if (params._pad0 != 0u) {
            device float* bdst = blocks_buf + size_t(params.n_blocks) * size_t(params.block_stride) + row_off;
            #pragma unroll
            for (uint j = 0; j < 9u; ++j) {
                bdst[tid + 256u * j] = hn_reg[j];
            }
        }
    }

    const uint NB = params.n_blocks;
    const uint NS = NB + 1u;
    const uint Q = params.n_queries; // 1 or 3
    const uint nsq = NS * Q;

    float s_reg[8][9];
    float acc[24];
    for (uint i = 0; i < nsq; ++i) acc[i] = 0.0f;

    #pragma unroll
    for (uint j = 0; j < 9u; ++j) {
        const uint d = tid + 256u * j;
        for (uint b = 0; b < NB; ++b) {
            s_reg[b][j] = blocks_buf[size_t(b) * size_t(params.block_stride) + row_off + d];
        }
        s_reg[NB][j] = hn_reg[j];
        for (uint qi = 0; qi < Q; ++qi) {
            const float qv = attn_query[qi * 2304u + d];
            for (uint n = 0; n < NS; ++n) {
                acc[n * Q + qi] += s_reg[n][j] * qv;
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < nsq; ++i) {
        const float v = simd_sum(acc[i]);
        if (lane == 0u) red[i][sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float w[24];
    for (uint i = 0; i < nsq; ++i) {
        float t = 0.0f;
        #pragma unroll
        for (uint k = 0; k < 8u; ++k) t += red[i][k];
        w[i] = t * params.scale;
    }

    for (uint qi = 0; qi < Q; ++qi) {
        float mx = -INFINITY;
        for (uint n = 0; n < NS; ++n) mx = max(mx, w[n * Q + qi]);
        float z = 0.0f;
        for (uint n = 0; n < NS; ++n) {
            const float e = metal::exp(w[n * Q + qi] - mx);
            w[n * Q + qi] = e;
            z += e;
        }
        const float iz = 1.0f / z;
        for (uint n = 0; n < NS; ++n) w[n * Q + qi] *= iz;
    }

    for (uint qi = 0; qi < Q; ++qi) {
        float mv[9];
        float sq = 0.0f;
        const size_t mix_base = (size_t(row) * size_t(Q) + qi) * 2304ul;
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            const uint d = tid + 256u * j;
            float val = 0.0f;
            for (uint n = 0; n < NS; ++n) val += w[n * Q + qi] * s_reg[n][j];
            mv[j] = val;
            mix_out[mix_base + d] = val;
            sq += val * val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot = tg_reduce_sum(sq, lane, sg, 8u, s_red);
        const float inv = metal::rsqrt(tot * (1.0f / 2304.0f) + 1e-6f);
        if (Q == 1u) {
            const size_t u0_b = (0ul * size_t(params.rows) + size_t(row)) * 2304ul;
            const size_t u1_b = (1ul * size_t(params.rows) + size_t(row)) * 2304ul;
            const size_t u2_b = (2ul * size_t(params.rows) + size_t(row)) * 2304ul;
            #pragma unroll
            for (uint j = 0; j < 9u; ++j) {
                const uint d = tid + 256u * j;
                const bfloat ubf = bfloat(mv[j] * inv);
                ux_out[u0_b + d] = ubf;
                ux_out[u1_b + d] = ubf;
                ux_out[u2_b + d] = ubf;
            }
        } else {
            const size_t ux_b = (size_t(qi) * size_t(params.rows) + size_t(row)) * 2304ul;
            #pragma unroll
            for (uint j = 0; j < 9u; ++j) {
                const uint d = tid + 256u * j;
                ux_out[ux_b + d] = bfloat(mv[j] * inv);
            }
        }
    }
}

// 14E. Fused Zero-Spill Multi-Row QKV Q8 GEMV (`rows <= 8`, K = 2304):
//      - variant == 1 (looped sliding): single `in_proj` [8600, 2304], writes q_out [L, 6552], k_out [L, 1024], v_out [L, 1024]
//      - variant == 0 (full attention): separate q_proj [6552], k_proj [1056], v_proj [1056] in 1 launch!
typedef struct {
    u32_t rows;    // 1..8
    u32_t variant; // 1 = looped sliding, 0 = full attention
    u32_t _pad0;
    u32_t _pad1;
} InkFusedQkvGemmParams;

kernel void ink_qmm_qkv_fused(
    const device bfloat* xq               [[buffer(0)]], // [rows, 2304]
    const device bfloat* xk               [[buffer(1)]], // [rows, 2304]
    const device bfloat* xv               [[buffer(2)]], // [rows, 2304]
    const device uint32_t* w_q            [[buffer(3)]], // in_proj or q_proj
    const device bfloat* s_q              [[buffer(4)]],
    const device bfloat* b_q              [[buffer(5)]],
    const device uint32_t* w_k            [[buffer(6)]], // null for looped sliding, k_proj for full
    const device bfloat* s_k              [[buffer(7)]],
    const device bfloat* b_k              [[buffer(8)]],
    const device uint32_t* w_v            [[buffer(9)]], // null for looped sliding, v_proj for full
    const device bfloat* s_v              [[buffer(10)]],
    const device bfloat* b_v              [[buffer(11)]],
    device bfloat* q_out                  [[buffer(12)]],// [rows, 6552]
    device bfloat* k_out                  [[buffer(13)]],// [rows, 1024 or 1056]
    device bfloat* v_out                  [[buffer(14)]],// [rows, 1024 or 1056]
    constant InkFusedQkvGemmParams& params[[buffer(15)]],
    uint3 tg_pos                          [[threadgroup_position_in_grid]],
    uint3 tid_vec                         [[thread_position_in_threadgroup]],
    uint3 tg_size                         [[threads_per_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]],
    uint sg                               [[simdgroup_index_in_threadgroup]]
) {
    const uint M_count = params.rows;
    if (M_count == 0u || M_count > 8u) return;

    const uint tid = tid_vec.x;
    const uint nsg = tg_size.x >> 5;
    const uint sub = lane & 7u;   // 0..7 (16 weights per lane -> 128 weights per step!)
    const uint r_sub = lane >> 3; // 0..3 (4 output cols per SG!)
    const uint vcol = (tg_pos.x * nsg + sg) * 4u + r_sub;

    const device bfloat* x_src = xq;
    const device uint32_t* wp = w_q;
    const device bfloat* sp = s_q;
    const device bfloat* bp = b_q;
    device bfloat* y_dst = q_out;
    uint w_row = 0u;
    uint out_col = 0u;
    uint out_stride = 6552u;
    bool active = true;

    if (params.variant == 1u) {
        if (vcol < 3072u) {
            x_src = xq; w_row = vcol; y_dst = q_out; out_col = vcol; out_stride = 6552u;
        } else if (vcol < 6552u) {
            x_src = xq; w_row = vcol + 2048u; y_dst = q_out; out_col = vcol; out_stride = 6552u;
        } else if (vcol < 7576u) {
            x_src = xk; w_row = vcol - 3480u; y_dst = k_out; out_col = vcol - 6552u; out_stride = 1024u;
        } else if (vcol < 8600u) {
            x_src = xv; w_row = vcol - 3480u; y_dst = v_out; out_col = vcol - 7576u; out_stride = 1024u;
        } else {
            active = false;
        }
    } else if (params.variant == 2u) {
        // DSpark shared-input QKV Q8: q_proj [3072], k_proj [1024], v_proj [1024] (320 TGs, zero straddle!)
        if (vcol < 3072u) {
            x_src = xq; wp = w_q; sp = s_q; bp = b_q; w_row = vcol; y_dst = q_out; out_col = vcol; out_stride = 3072u;
        } else if (vcol < 4096u) {
            x_src = xq; wp = w_k; sp = s_k; bp = b_k; w_row = vcol - 3072u; y_dst = k_out; out_col = vcol - 3072u; out_stride = 1024u;
        } else if (vcol < 5120u) {
            x_src = xq; wp = w_v; sp = s_v; bp = b_v; w_row = vcol - 4096u; y_dst = v_out; out_col = vcol - 4096u; out_stride = 1024u;
        } else {
            active = false;
        }
    } else {
        if (vcol < 6552u) {
            x_src = xq; wp = w_q; sp = s_q; bp = b_q; w_row = vcol; y_dst = q_out; out_col = vcol; out_stride = 6552u;
        } else if (vcol < 7608u) {
            x_src = xk; wp = w_k; sp = s_k; bp = b_k; w_row = vcol - 6552u; y_dst = k_out; out_col = vcol - 6552u; out_stride = 1056u;
        } else if (vcol < 8664u) {
            x_src = xv; wp = w_v; sp = s_v; bp = b_v; w_row = vcol - 7608u; y_dst = v_out; out_col = vcol - 7608u; out_stride = 1056u;
        } else {
            active = false;
        }
    }

    constexpr uint K = 2304u;
    constexpr uint w_stride = K >> 2;  // 576
    constexpr uint sb_stride = K >> 6; // 36

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;

    // For M_count >= 2, non-straddling TGs broadcast x via SRAM; M_count == 1 runs zero-barrier q8_accum_step!
    const bool uniform_tg = (tg_size.x == 128u) && (M_count >= 2u) && (
        (params.variant == 2u) ? (tg_pos.x < 320u) :
        ((tg_pos.x != 409u) && ((params.variant == 1u) ? (tg_pos.x != 473u && tg_pos.x < 537u) : (tg_pos.x != 475u && tg_pos.x < 541u)))
    );

    threadgroup uint4 sx_u4[128];

    if (uniform_tg) {
        const uint rm_load = tid >> 4;
        const uint ru_load = tid & 15u;
        for (uint k_base = 0u; k_base < K; k_base += 128u) {
            sx_u4[tid] = (rm_load < M_count)
                ? *(const device uint4*)(x_src + size_t(rm_load) * K + k_base + ru_load * 8u)
                : uint4(0u);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint k_col = k_base + sub * 16u;
            const uint4 qw = *(const device uint4*)(wp + size_t(w_row) * w_stride + (k_col >> 2));
            const uint grp = k_col >> 6;
            const float sc = float(sp[size_t(w_row) * sb_stride + grp]);
            const float bi = float(bp[size_t(w_row) * sb_stride + grp]);

            #define FQKV_SRAM_ACC(IDX, ACC_V) \
                if (M_count > (IDX)) { \
                    const uint4 u0 = sx_u4[(IDX) * 16u + sub * 2u], u1 = sx_u4[(IDX) * 16u + sub * 2u + 1u]; \
                    ACC_V = q8_accum_step(ACC_V, sc, bi, qw, u0, u1); \
                }
            FQKV_SRAM_ACC(0u, a0)
            FQKV_SRAM_ACC(1u, a1)
            FQKV_SRAM_ACC(2u, a2)
            FQKV_SRAM_ACC(3u, a3)
            FQKV_SRAM_ACC(4u, a4)
            FQKV_SRAM_ACC(5u, a5)
            FQKV_SRAM_ACC(6u, a6)
            FQKV_SRAM_ACC(7u, a7)
            #undef FQKV_SRAM_ACC
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (uint k_base = 0u; k_base < K; k_base += 128u) {
            const uint k_col = k_base + sub * 16u;
            uint4 qw = uint4(0u);
            float sc = 0.0f, bi = 0.0f;
            if (active) {
                qw = *(const device uint4*)(wp + size_t(w_row) * w_stride + (k_col >> 2));
                const uint grp = k_col >> 6;
                sc = float(sp[size_t(w_row) * sb_stride + grp]);
                bi = float(bp[size_t(w_row) * sb_stride + grp]);
            }

            #define FQKV_ACC(IDX, ACC_V) \
                if (M_count > (IDX)) { \
                    const device uint4* xp = (const device uint4*)(x_src + size_t(IDX) * K + k_col); \
                    const uint4 u0 = xp[0], u1 = xp[1]; \
                    if (active) ACC_V = q8_accum_step(ACC_V, sc, bi, qw, u0, u1); \
                }
            FQKV_ACC(0u, a0)
            FQKV_ACC(1u, a1)
            FQKV_ACC(2u, a2)
            FQKV_ACC(3u, a3)
            FQKV_ACC(4u, a4)
            FQKV_ACC(5u, a5)
            FQKV_ACC(6u, a6)
            FQKV_ACC(7u, a7)
            #undef FQKV_ACC
        }
    }

    #define FQKV_OUT(IDX, ACC_V) \
        if (M_count > (IDX)) { \
            float sum = ACC_V; \
            sum += simd_shuffle_xor(sum, 1u); \
            sum += simd_shuffle_xor(sum, 2u); \
            sum += simd_shuffle_xor(sum, 4u); \
            if (sub == 0u && active) y_dst[size_t(IDX) * size_t(out_stride) + out_col] = bfloat(sum); \
        }
    FQKV_OUT(0u, a0)
    FQKV_OUT(1u, a1)
    FQKV_OUT(2u, a2)
    FQKV_OUT(3u, a3)
    FQKV_OUT(4u, a4)
    FQKV_OUT(5u, a5)
    FQKV_OUT(6u, a6)
    FQKV_OUT(7u, a7)
    #undef FQKV_OUT
}

// 14F. Fused Dual K+V Causal Conv (`rows <= 16`, C = 1024):
//      Grid: (8, 1, 1), TG: (256, 1, 1) -> tg 0..3 compute K (bf16), tg 4..7 compute V (f32)!
typedef struct {
    u32_t rows;        // 1..16
    u32_t is_dynamic;  // 0 = short_conv, 1 = dynamic_conv
    u32_t save_window; // 1 for verify rollback
    u32_t in_stride;   // 8600 (unlooped sliding), 1024 (looped sliding), or 1056 (full)
    u32_t k_in_offset; // 3072 (unlooped sliding) or 0
    u32_t v_in_offset; // 4096 (unlooped sliding) or 0
    f32_t scale;       // 1/sqrt(5) or 1/3
    u32_t _pad;
} InkDualKvConvParams;

kernel void ink_kv_conv_fused(
    const device bfloat* k_in             [[buffer(0)]],
    const device bfloat* v_in             [[buffer(1)]],
    const device bfloat* k_w              [[buffer(2)]],
    const device bfloat* v_w              [[buffer(3)]],
    device float* k_state                 [[buffer(4)]],
    device float* v_state                 [[buffer(5)]],
    device bfloat* k_out_bf16             [[buffer(6)]],
    device float* v_out_f32               [[buffer(7)]],
    device float* k_verify_win            [[buffer(8)]],
    device float* v_verify_win            [[buffer(9)]],
    constant InkDualKvConvParams& params  [[buffer(10)]],
    uint3 tg_pos                          [[threadgroup_position_in_grid]],
    uint3 tid_vec                         [[thread_position_in_threadgroup]]
) {
    #pragma clang fp contract(off)
    const bool is_v = (tg_pos.x >= 4u);
    const uint c = (is_v ? (tg_pos.x - 4u) : tg_pos.x) * 256u + tid_vec.x;
    if (c >= 1024u || params.rows == 0u) return;

    const device bfloat* xin = is_v ? v_in : k_in;
    const device bfloat* cw = is_v ? v_w : k_w;
    device float* st = is_v ? v_state : k_state;
    device float* vwin = is_v ? v_verify_win : k_verify_win;
    const uint in_off = is_v ? params.v_in_offset : params.k_in_offset;

    float w0 = st[0ul * 1024ul + c];
    float w1 = st[1ul * 1024ul + c];
    float w2 = st[2ul * 1024ul + c];

    if (params.save_window != 0u && vwin != nullptr) {
        vwin[0ul * 1024ul + c] = w0;
        vwin[1ul * 1024ul + c] = w1;
        vwin[2ul * 1024ul + c] = w2;
    }

    if (params.is_dynamic == 0u) {
        const float tap0 = float(cw[c * 4u + 0u]);
        const float tap1 = float(cw[c * 4u + 1u]);
        const float tap2 = float(cw[c * 4u + 2u]);
        const float tap3 = float(cw[c * 4u + 3u]);

        for (uint t = 0u; t < params.rows; ++t) {
            const float own = float(xin[size_t(t) * size_t(params.in_stride) + in_off + c]);
            if (params.save_window != 0u && vwin != nullptr) {
                vwin[size_t(t + 3u) * 1024ul + c] = own;
            }
            float acc = tap0 * w0;
            acc = acc + (tap1 * w1);
            acc = acc + (tap2 * w2);
            acc = acc + (tap3 * own);
            const bfloat v_bf = bfloat((float(bfloat(acc)) + own) * params.scale);
            if (is_v) {
                v_out_f32[size_t(t) * 1024ul + c] = float(v_bf);
            } else {
                k_out_bf16[size_t(t) * 1024ul + c] = v_bf;
            }
            w0 = w1; w1 = w2; w2 = own;
        }
    } else {
        const uint head = c >> 7; // c / 128
        const float sw0 = float(cw[0ul * 1024ul + c]);
        const float sw1 = float(cw[1ul * 1024ul + c]);
        const float sw2 = float(cw[2ul * 1024ul + c]);
        const float sw3 = float(cw[3ul * 1024ul + c]);

        for (uint t = 0u; t < params.rows; ++t) {
            const device bfloat* row_ptr = xin + size_t(t) * size_t(params.in_stride);
            const float own = float(row_ptr[c]);
            if (params.save_window != 0u && vwin != nullptr) {
                vwin[size_t(t + 3u) * 1024ul + c] = own;
            }
            const device bfloat* drow = row_ptr + 1024u + head * 4u;
            float acc = own * (sw0 + float(drow[0]));
            acc = acc + (w2 * (sw1 + float(drow[1])));
            acc = acc + (w1 * (sw2 + float(drow[2])));
            acc = acc + (w0 * (sw3 + float(drow[3])));
            const bfloat v_bf = bfloat((acc + own) * params.scale);
            if (is_v) {
                v_out_f32[size_t(t) * 1024ul + c] = float(v_bf);
            } else {
                k_out_bf16[size_t(t) * 1024ul + c] = v_bf;
            }
            w0 = w1; w1 = w2; w2 = own;
        }
    }

    st[0ul * 1024ul + c] = w0;
    st[1ul * 1024ul + c] = w1;
    st[2ul * 1024ul + c] = w2;
}

// ============================================================================
// 15. M5 Ultra 64-Core Coalesced Loop Gate (Decode/Verify + Tensor-Unit Prefill)
//     & Expert-Bucketed simdgroup_bfloat8x8 MoE Prefill (47x Less DRAM!)
// ============================================================================

// 15A. Loop Gate Prep: unit_rms(x) & unit_rms(msg) -> contiguous [count, rows, 2304] BF16
//      Grid: (rows, count, 1), TG: (256, 1, 1)
kernel void ink_loop_gate_prep(
    const device float* x_in            [[buffer(0)]],
    const device float* messages        [[buffer(1)]],
    device bfloat* ux_out               [[buffer(2)]], // [count, rows, 2304]
    device bfloat* um_out               [[buffer(3)]], // [count, rows, 2304]
    constant InkLoopGateParams& params  [[buffer(4)]],
    uint3 tg_pos                        [[threadgroup_position_in_grid]],
    uint3 tid_vec                       [[thread_position_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]],
    uint sg                             [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_pos.x;
    const uint m = tg_pos.y;
    if (row >= params.rows || m >= params.count) return;

    const uint tid = tid_vec.x;
    const uint msg_slot = params.msg_offset + m;
    const bool in_shared = (params._pad0 == 1u);
    const size_t x_base = in_shared
        ? (size_t(row) * 2304ul)
        : ((size_t(row) * size_t(params.count) + size_t(m)) * 2304ul);
    const size_t msg_base = (size_t(row) * 4ul + size_t(msg_slot)) * 2304ul;
    const size_t out_base = (size_t(m) * size_t(params.rows) + size_t(row)) * 2304ul;

    threadgroup float s_red[2][8];
    float xr[9], mr[9];
    float sq_x = 0.0f, sq_m = 0.0f;

    #pragma unroll
    for (uint j = 0; j < 9u; ++j) {
        const uint d = tid + 256u * j;
        const float xv = x_in[x_base + d];
        const float mv = messages[msg_base + d];
        xr[j] = xv; mr[j] = mv;
        sq_x += xv * xv; sq_m += mv * mv;
    }

    const float sx = simd_sum(sq_x);
    const float sm = simd_sum(sq_m);
    if (lane == 0u) {
        s_red[0][sg] = sx;
        s_red[1][sg] = sm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float tot_x = simd_sum((lane < 8u) ? s_red[0][lane] : 0.0f);
    const float tot_m = simd_sum((lane < 8u) ? s_red[1][lane] : 0.0f);
    const float inv_x = metal::rsqrt(tot_x * (1.0f / 2304.0f) + params.eps);
    const float inv_m = metal::rsqrt(tot_m * (1.0f / 2304.0f) + params.eps);

    #pragma unroll
    for (uint j = 0; j < 9u; ++j) {
        const uint d = tid + 256u * j;
        ux_out[out_base + d] = bfloat(xr[j] * inv_x);
        um_out[out_base + d] = bfloat(mr[j] * inv_m);
    }
}

// 15B. 64-Core Coalesced Loop Down Projection:
//      - rows <= 8: Grid (16, rows * count, 1), TG (256, 1, 1) -> writes part_out [rows*count, 16, 64] f32
//      - rows >  8: Grid (2, (rows+31)/32, count), TG (128, 1, 1) -> writes low_out [count, rows, 64] bf16 via simdgroup_bfloat8x8!
kernel void ink_loop_gate_down_64core(
    const device bfloat* ux_in          [[buffer(0)]], // [count, rows, 2304]
    const device bfloat* um_in          [[buffer(1)]], // [count, rows, 2304]
    const device float* loop_down       [[buffer(2)]], // [4, 2, 2304, 64]
    device float* part_out              [[buffer(3)]], // [rows*count, 16, 64] (used for rows <= 8)
    device bfloat* low_out              [[buffer(4)]], // [count, rows, 64] (used for rows > 8)
    constant InkLoopGateParams& params  [[buffer(5)]],
    uint3 tg_pos                        [[threadgroup_position_in_grid]],
    uint3 tid_vec                       [[thread_position_in_threadgroup]],
    uint3 tg_size                       [[threads_per_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]],
    uint sg                             [[simdgroup_index_in_threadgroup]]
) {
    const uint tid = tid_vec.x;
    if (params.rows <= 8u) {
        const uint kx = tg_pos.x; // 0..15 (144 rows of K each)
        const uint rc = tg_pos.y; // 0..rows*count - 1
        if (kx >= 16u || rc >= params.rows * params.count) return;

        const uint m = rc / params.rows;
        const uint row = rc % params.rows;
        const uint ctrl = params.ctrl_offset + m;
        const uint k_tile = kx * 144u;
        const size_t u_base = (size_t(m) * size_t(params.rows) + size_t(row)) * 2304ul + k_tile;

        threadgroup float s_ux[144];
        threadgroup float s_um[144];
        threadgroup float s_part[4][64];

        if (tid < 144u) {
            s_ux[tid] = float(ux_in[u_base + tid]);
            s_um[tid] = float(um_in[u_base + tid]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint col = tid & 63u;
        const uint sub = tid >> 6; // 0..3 (36 rows each!)
        const uint k_start = sub * 36u;
        const uint k_end = k_start + 36u;
        const device float* dx = loop_down + ((size_t(ctrl) * 2ul + 0ul) * 2304ul + k_tile) * 64ul + col;
        const device float* dm = loop_down + ((size_t(ctrl) * 2ul + 1ul) * 2304ul + k_tile) * 64ul + col;

        float acc = 0.0f;
        for (uint k = k_start; k < k_end; k += 4u) {
            acc += s_ux[k + 0u] * dx[(k + 0u) * 64u] + s_um[k + 0u] * dm[(k + 0u) * 64u]
                 + s_ux[k + 1u] * dx[(k + 1u) * 64u] + s_um[k + 1u] * dm[(k + 1u) * 64u]
                 + s_ux[k + 2u] * dx[(k + 2u) * 64u] + s_um[k + 2u] * dm[(k + 2u) * 64u]
                 + s_ux[k + 3u] * dx[(k + 3u) * 64u] + s_um[k + 3u] * dm[(k + 3u) * 64u];
        }
        s_part[sub][col] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 64u) {
            part_out[(size_t(rc) * 16ul + kx) * 64ul + tid] =
                s_part[0][tid] + s_part[1][tid] + s_part[2][tid] + s_part[3][tid];
        }
        return;
    }

    // Batched Tensor-Unit Prefill (rows > 8, TG = 128): BM=32, BN=32, BK=64!
    constexpr uint BM = 32u, BN = 32u, BK = 64u, LDA = 72u, LDB = 40u;
    threadgroup bfloat Ax[BM * LDA];
    threadgroup bfloat Am[BM * LDA];
    threadgroup bfloat Bx[BK * LDB];
    threadgroup bfloat Bm[BK * LDB];
    threadgroup float Cs[BM * 36u];

    const uint n0 = tg_pos.x * BN; // 0 or 32
    const uint m0 = tg_pos.y * BM;
    const uint m = tg_pos.z;
    if (n0 >= 64u || m0 >= params.rows || m >= params.count || tg_size.x < 128u) return;

    const uint ctrl = params.ctrl_offset + m;
    const device bfloat* ux_m = ux_in + size_t(m) * size_t(params.rows) * 2304ul;
    const device bfloat* um_m = um_in + size_t(m) * size_t(params.rows) * 2304ul;
    const device float* dx_base = loop_down + (size_t(ctrl) * 2ul + 0ul) * 2304ul * 64ul;
    const device float* dm_base = loop_down + (size_t(ctrl) * 2ul + 1ul) * 2304ul * 64ul;

    const uint sg_m = (sg & 3u) >> 1;
    const uint sg_n = (sg & 1u);
    simdgroup_float8x8 acc[2][2];
    #pragma unroll
    for (uint mi = 0; mi < 2u; ++mi) {
        #pragma unroll
        for (uint ni = 0; ni < 2u; ++ni) {
            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint k0 = 0u; k0 < 2304u; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < (BM * BK) / 4u; idx += 128u) {
            const uint rm = idx >> 4;
            const uint rk = (idx & 15u) << 2;
            const uint gm = m0 + rm;
            bfloat4 vx = bfloat4(bfloat(0.0f));
            bfloat4 vm = bfloat4(bfloat(0.0f));
            if (gm < params.rows) {
                vx = as_type<bfloat4>(*(const device uint2*)(ux_m + size_t(gm) * 2304ul + k0 + rk));
                vm = as_type<bfloat4>(*(const device uint2*)(um_m + size_t(gm) * 2304ul + k0 + rk));
            }
            Ax[rm * LDA + rk + 0u] = vx.x; Ax[rm * LDA + rk + 1u] = vx.y; Ax[rm * LDA + rk + 2u] = vx.z; Ax[rm * LDA + rk + 3u] = vx.w;
            Am[rm * LDA + rk + 0u] = vm.x; Am[rm * LDA + rk + 1u] = vm.y; Am[rm * LDA + rk + 2u] = vm.z; Am[rm * LDA + rk + 3u] = vm.w;
        }
        for (uint idx = tid; idx < (BK * BN) / 4u; idx += 128u) {
            const uint rk = idx >> 3;         // 0..63
            const uint rn = (idx & 7u) << 2;  // 0..28
            const float4 wx = *(const device float4*)(dx_base + size_t(k0 + rk) * 64ul + n0 + rn);
            const float4 wm = *(const device float4*)(dm_base + size_t(k0 + rk) * 64ul + n0 + rn);
            Bx[rk * LDB + rn + 0u] = bfloat(wx.x); Bx[rk * LDB + rn + 1u] = bfloat(wx.y); Bx[rk * LDB + rn + 2u] = bfloat(wx.z); Bx[rk * LDB + rn + 3u] = bfloat(wx.w);
            Bm[rk * LDB + rn + 0u] = bfloat(wm.x); Bm[rk * LDB + rn + 1u] = bfloat(wm.y); Bm[rk * LDB + rn + 2u] = bfloat(wm.z); Bm[rk * LDB + rn + 3u] = bfloat(wm.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_bfloat8x8 ax0, ax1, bx0, bx1;
            simdgroup_load(ax0, Ax + (sg_m * 16u + 0u) * LDA + kk, LDA);
            simdgroup_load(ax1, Ax + (sg_m * 16u + 8u) * LDA + kk, LDA);
            simdgroup_load(bx0, Bx + kk * LDB + (sg_n * 16u + 0u), LDB);
            simdgroup_load(bx1, Bx + kk * LDB + (sg_n * 16u + 8u), LDB);
            simdgroup_multiply_accumulate(acc[0][0], ax0, bx0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], ax0, bx1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], ax1, bx0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], ax1, bx1, acc[1][1]);

            simdgroup_bfloat8x8 am0, am1, bm0, bm1;
            simdgroup_load(am0, Am + (sg_m * 16u + 0u) * LDA + kk, LDA);
            simdgroup_load(am1, Am + (sg_m * 16u + 8u) * LDA + kk, LDA);
            simdgroup_load(bm0, Bm + kk * LDB + (sg_n * 16u + 0u), LDB);
            simdgroup_load(bm1, Bm + kk * LDB + (sg_n * 16u + 8u), LDB);
            simdgroup_multiply_accumulate(acc[0][0], am0, bm0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], am0, bm1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], am1, bm0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], am1, bm1, acc[1][1]);
        }
    }

    #pragma unroll
    for (uint mi = 0; mi < 2u; ++mi) {
        #pragma unroll
        for (uint ni = 0; ni < 2u; ++ni) {
            simdgroup_store(acc[mi][ni], Cs + (sg_m * 16u + mi * 8u) * 36u + (sg_n * 16u + ni * 8u), 36u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        const uint rm = idx >> 5;
        const uint rn = idx & 31u;
        const uint gm = m0 + rm;
        const uint gn = n0 + rn;
        if (gm < params.rows && gn < 64u) {
            low_out[(size_t(m) * size_t(params.rows) + size_t(gm)) * 64ul + gn] = bfloat(Cs[rm * 36u + rn]);
        }
    }
}

// 15C. 64-Core Coalesced Loop Up (Gain+Forget) + Gated Mix:
//      - rows <= 8: Grid (36, rows * count, 1), TG (256, 1, 1) -> 64 contiguous cols/TG!
//      - rows >  8: Grid (72, (rows+31)/32, count), TG (128, 1, 1) -> simdgroup_bfloat8x8!
kernel void ink_loop_gate_up_64core(
    const device float* x_in            [[buffer(0)]],
    const device float* messages        [[buffer(1)]],
    const device float* part_in         [[buffer(2)]], // [rows*count, 16, 64]
    const device bfloat* low_in         [[buffer(3)]], // [count, rows, 64]
    const device float* loop_gain_forget[[buffer(4)]], // [4, 64, 4608]
    device float* gated_out             [[buffer(5)]], // [count, rows, 2304]
    constant InkLoopGateParams& params  [[buffer(6)]],
    uint3 tg_pos                        [[threadgroup_position_in_grid]],
    uint3 tid_vec                       [[thread_position_in_threadgroup]],
    uint3 tg_size                       [[threads_per_threadgroup]],
    uint sg                             [[simdgroup_index_in_threadgroup]]
) {
    const uint tid = tid_vec.x;
    const bool in_shared = (params._pad0 == 1u);

    if (params.rows <= 8u) {
        const uint dx = tg_pos.x; // 0..35 (64 cols each)
        const uint rc = tg_pos.y; // 0..rows*count - 1
        if (dx >= 36u || rc >= params.rows * params.count) return;

        const uint m = rc / params.rows;
        const uint row = rc % params.rows;
        const uint ctrl = params.ctrl_offset + m;
        const uint msg_slot = params.msg_offset + m;
        const uint col = tid & 63u;
        const uint r_grp = tid >> 6; // 0..3 (16 rank rows each)
        const uint d = dx * 64u + col;

        threadgroup float s_low[64];
        threadgroup float s_g[4][64];
        threadgroup float s_f[4][64];

        if (tid < 64u) {
            float sum16 = 0.0f;
            #pragma unroll
            for (uint k = 0; k < 16u; ++k) {
                sum16 += part_in[(size_t(rc) * 16ul + k) * 64ul + tid];
            }
            s_low[tid] = float(bfloat(sum16));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const device float* gf_base = loop_gain_forget + size_t(ctrl) * 64ul * 4608ul;
        float ga = 0.0f, fa = 0.0f;
        const uint r0 = r_grp * 16u;
        #pragma unroll
        for (uint r = 0; r < 16u; ++r) {
            const float lv = s_low[r0 + r];
            const device float* gf_row = gf_base + size_t(r0 + r) * 4608ul;
            ga += lv * gf_row[d];
            fa += lv * gf_row[2304u + d];
        }
        s_g[r_grp][col] = ga;
        s_f[r_grp][col] = fa;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 64u) {
            const float g_tot = s_g[0][tid] + s_g[1][tid] + s_g[2][tid] + s_g[3][tid];
            const float f_tot = s_f[0][tid] + s_f[1][tid] + s_f[2][tid] + s_f[3][tid];
            const size_t x_base = in_shared
                ? (size_t(row) * 2304ul)
                : ((size_t(row) * size_t(params.count) + size_t(m)) * 2304ul);
            const size_t msg_base = (size_t(row) * 4ul + size_t(msg_slot)) * 2304ul;
            const size_t out_base = (size_t(m) * size_t(params.rows) + size_t(row)) * 2304ul;
            gated_out[out_base + d] = (1.0f - safe_tanh(f_tot)) * x_in[x_base + d] + safe_tanh(g_tot) * messages[msg_base + d];
        }
        return;
    }

    // Batched Tensor-Unit Prefill (rows > 8, TG = 128): BM=32, BN=32, BK=64 (1 single K-tile!)
    constexpr uint BM = 32u, BN = 32u, BK = 64u, LDA = 72u, LDB = 40u;
    threadgroup bfloat As[BM * LDA];
    threadgroup bfloat Bg[BK * LDB];
    threadgroup bfloat Bf[BK * LDB];
    threadgroup float Cg[BM * 36u];
    threadgroup float Cf[BM * 36u];

    const uint d0 = tg_pos.x * BN;
    const uint m0 = tg_pos.y * BM;
    const uint m = tg_pos.z;
    if (d0 >= 2304u || m0 >= params.rows || m >= params.count || tg_size.x < 128u) return;

    const uint ctrl = params.ctrl_offset + m;
    const uint msg_slot = params.msg_offset + m;
    const device bfloat* low_m = low_in + size_t(m) * size_t(params.rows) * 64ul;
    const device float* gf_base = loop_gain_forget + size_t(ctrl) * 64ul * 4608ul;

    for (uint idx = tid; idx < (BM * BK) / 4u; idx += 128u) {
        const uint rm = idx >> 4;
        const uint rk = (idx & 15u) << 2;
        const uint gm = m0 + rm;
        const bfloat4 vl = (gm < params.rows)
            ? as_type<bfloat4>(*(const device uint2*)(low_m + size_t(gm) * 64ul + rk))
            : bfloat4(bfloat(0.0f));
        As[rm * LDA + rk + 0u] = vl.x; As[rm * LDA + rk + 1u] = vl.y; As[rm * LDA + rk + 2u] = vl.z; As[rm * LDA + rk + 3u] = vl.w;
    }
    for (uint idx = tid; idx < (BK * BN) / 4u; idx += 128u) {
        const uint rk = idx >> 3;
        const uint rn = (idx & 7u) << 2;
        const device float* gf_row = gf_base + size_t(rk) * 4608ul;
        const float4 wg = *(const device float4*)(gf_row + d0 + rn);
        const float4 wf = *(const device float4*)(gf_row + 2304ul + d0 + rn);
        Bg[rk * LDB + rn + 0u] = bfloat(wg.x); Bg[rk * LDB + rn + 1u] = bfloat(wg.y); Bg[rk * LDB + rn + 2u] = bfloat(wg.z); Bg[rk * LDB + rn + 3u] = bfloat(wg.w);
        Bf[rk * LDB + rn + 0u] = bfloat(wf.x); Bf[rk * LDB + rn + 1u] = bfloat(wf.y); Bf[rk * LDB + rn + 2u] = bfloat(wf.z); Bf[rk * LDB + rn + 3u] = bfloat(wf.w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_m = (sg & 3u) >> 1;
    const uint sg_n = (sg & 1u);
    simdgroup_float8x8 acc_g[2][2], acc_f[2][2];
    #pragma unroll
    for (uint mi = 0; mi < 2u; ++mi) {
        #pragma unroll
        for (uint ni = 0; ni < 2u; ++ni) {
            acc_g[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_f[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    #pragma unroll
    for (uint kk = 0u; kk < BK; kk += 8u) {
        simdgroup_bfloat8x8 a0_f, a1_f, bg0, bg1, bf0, bf1;
        simdgroup_load(a0_f, As + (sg_m * 16u + 0u) * LDA + kk, LDA);
        simdgroup_load(a1_f, As + (sg_m * 16u + 8u) * LDA + kk, LDA);
        simdgroup_load(bg0, Bg + kk * LDB + (sg_n * 16u + 0u), LDB);
        simdgroup_load(bg1, Bg + kk * LDB + (sg_n * 16u + 8u), LDB);
        simdgroup_load(bf0, Bf + kk * LDB + (sg_n * 16u + 0u), LDB);
        simdgroup_load(bf1, Bf + kk * LDB + (sg_n * 16u + 8u), LDB);

        simdgroup_multiply_accumulate(acc_g[0][0], a0_f, bg0, acc_g[0][0]);
        simdgroup_multiply_accumulate(acc_g[0][1], a0_f, bg1, acc_g[0][1]);
        simdgroup_multiply_accumulate(acc_g[1][0], a1_f, bg0, acc_g[1][0]);
        simdgroup_multiply_accumulate(acc_g[1][1], a1_f, bg1, acc_g[1][1]);

        simdgroup_multiply_accumulate(acc_f[0][0], a0_f, bf0, acc_f[0][0]);
        simdgroup_multiply_accumulate(acc_f[0][1], a0_f, bf1, acc_f[0][1]);
        simdgroup_multiply_accumulate(acc_f[1][0], a1_f, bf0, acc_f[1][0]);
        simdgroup_multiply_accumulate(acc_f[1][1], a1_f, bf1, acc_f[1][1]);
    }

    #pragma unroll
    for (uint mi = 0; mi < 2u; ++mi) {
        #pragma unroll
        for (uint ni = 0; ni < 2u; ++ni) {
            simdgroup_store(acc_g[mi][ni], Cg + (sg_m * 16u + mi * 8u) * 36u + (sg_n * 16u + ni * 8u), 36u);
            simdgroup_store(acc_f[mi][ni], Cf + (sg_m * 16u + mi * 8u) * 36u + (sg_n * 16u + ni * 8u), 36u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        const uint rm = idx >> 5;
        const uint rn = idx & 31u;
        const uint gm = m0 + rm;
        const uint gd = d0 + rn;
        if (gm < params.rows && gd < 2304u) {
            const float g_val = Cg[rm * 36u + rn];
            const float f_val = Cf[rm * 36u + rn];
            const size_t x_base = in_shared
                ? (size_t(gm) * 2304ul)
                : ((size_t(gm) * size_t(params.count) + size_t(m)) * 2304ul);
            const size_t msg_base = (size_t(gm) * 4ul + size_t(msg_slot)) * 2304ul;
            const size_t out_base = (size_t(m) * size_t(params.rows) + size_t(gm)) * 2304ul;
            gated_out[out_base + gd] = (1.0f - safe_tanh(f_val)) * x_in[x_base + gd] + safe_tanh(g_val) * messages[msg_base + gd];
        }
    }
}

// 15D. SLC-Hot Multi-Output RMSNorm: gated_in [count, rows, 2304] -> out_0, out_1, out_2 [rows, 2304] bf16
//      Grid: (rows, count, 1), TG: (256, 1, 1)
kernel void ink_rms_norm_gated_bf16(
    const device float* gated_in        [[buffer(0)]], // [count, rows, 2304]
    const device bfloat* norm_0         [[buffer(1)]],
    const device bfloat* norm_1         [[buffer(2)]],
    const device bfloat* norm_2         [[buffer(3)]],
    device bfloat* out_0                [[buffer(4)]],
    device bfloat* out_1                [[buffer(5)]],
    device bfloat* out_2                [[buffer(6)]],
    constant InkLoopGateParams& params  [[buffer(7)]],
    uint3 tg_pos                        [[threadgroup_position_in_grid]],
    uint3 tid_vec                       [[thread_position_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]],
    uint sg                             [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_pos.x;
    const uint m = tg_pos.y;
    if (row >= params.rows || m >= params.count) return;

    const uint tid = tid_vec.x;
    const size_t in_base = (size_t(m) * size_t(params.rows) + size_t(row)) * 2304ul;
    const size_t out_base = size_t(row) * 2304ul;

    threadgroup float s_red[32];
    float xr[9];
    float sq = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 9u; ++j) {
        const float v = gated_in[in_base + tid + 256u * j];
        xr[j] = v;
        sq += v * v;
    }
    const float tot = tg_reduce_sum(sq, lane, sg, 8u, s_red);
    const float inv = metal::rsqrt(tot * (1.0f / 2304.0f) + params.eps);

    const device bfloat* nw = (m == 0u) ? norm_0 : ((m == 1u) ? norm_1 : norm_2);
    device bfloat* od = (m == 0u) ? out_0 : ((m == 1u) ? out_1 : out_2);
    #pragma unroll
    for (uint j = 0; j < 9u; ++j) {
        const uint d = tid + 256u * j;
        od[out_base + d] = bfloat(xr[j] * inv * float(nw[d]));
    }
}

// 15E. Deterministic Zero-Atomic Expert Bucketing for Prefill (Grid: (128, 1, 1), TG: (32, 1, 1))
kernel void ink_moe_build_buckets(
    const device uint32_t* topk_idx     [[buffer(0)]], // [rows * 8]
    device uint32_t* counts_out         [[buffer(1)]], // [128]
    device uint32_t* buckets_out        [[buffer(2)]], // [128, 512]
    constant InkMoeParams& params       [[buffer(3)]],
    uint3 tg_pos                        [[threadgroup_position_in_grid]],
    uint lane                           [[thread_index_in_simdgroup]]
) {
    const uint e = tg_pos.x;
    if (e >= params.n_experts) return;

    const uint total_rs = params.rows * params.top_k;
    device uint32_t* dst = buckets_out + size_t(e) * 512ul;
    uint count = 0u;
    for (uint base = 0u; base < total_rs; base += 32u) {
        const uint rs = base + lane;
        const bool hit = (rs < total_rs) && (topk_idx[rs] == e);
        const uint pref = simd_prefix_exclusive_sum(hit ? 1u : 0u);
        if (hit && (count + pref) < 512u) {
            dst[count + pref] = rs;
        }
        count += simd_sum(hit ? 1u : 0u);
    }
    if (lane == 0u) {
        counts_out[e] = min(count, 512u);
    }
}

// 15F. Expert-Bucketed BM=32, BN=64 Zero-Spill Byte-LUT Tensor-Unit MoE W13 + Fused SwiGLU Prefill
//      Grid: (36, max_tiles, 1), TG: (128, 1, 1) — Matches cnt≈32 with 0 zero-row waste & 8x faster bfloat2 dequant!
kernel void ink_moe_w13_prefill(
    const device bfloat* x_norm          [[buffer(0)]], // [rows, 2304]
    const device uint32_t* counts_in     [[buffer(1)]], // [128]
    const device uint32_t* buckets_in    [[buffer(2)]], // [128, 512]
    const device uint32_t* w13_weight    [[buffer(3)]],
    const device void* w13_scales        [[buffer(4)]],
    const device bfloat* w13_biases      [[buffer(5)]],
    const device float* w13_global_scale [[buffer(6)]],
    device bfloat* act_out               [[buffer(7)]], // [rows * 8, 1152]
    constant InkMoeParams& params        [[buffer(8)]],
    uint3 tg_pos                         [[threadgroup_position_in_grid]],
    uint3 tid_vec                        [[thread_position_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]],
    uint sg                              [[simdgroup_index_in_threadgroup]]
) {
    const uint tid = tid_vec.x;
    const uint n0 = tg_pos.x * 64u; // 64 w13 rows = 32 gate+up pairs!
    const uint p0 = tg_pos.x * 32u;
    if (p0 >= params.inter) return;

    const uint target_tile = tg_pos.y;
    const uint my_cnt = (tid < params.n_experts) ? counts_in[tid] : 0u;
    const uint my_nt = (my_cnt + 31u) >> 5;

    threadgroup uint s_warp_tot[4];
    threadgroup uint s_sel[3];
    const uint warp_excl = simd_prefix_exclusive_sum(my_nt);
    const uint warp_sum = simd_sum(my_nt);
    if (lane == 0u) s_warp_tot[sg] = warp_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint warp_base = ((sg > 0u) ? s_warp_tot[0] : 0u)
                         + ((sg > 1u) ? s_warp_tot[1] : 0u)
                         + ((sg > 2u) ? s_warp_tot[2] : 0u);
    const uint total_tiles = s_warp_tot[0] + s_warp_tot[1] + s_warp_tot[2] + s_warp_tot[3];
    if (target_tile >= total_tiles) return;

    const uint my_start = warp_base + warp_excl;
    if (target_tile >= my_start && target_tile < my_start + my_nt) {
        s_sel[0] = tid;
        s_sel[1] = (target_tile - my_start) * 32u;
        s_sel[2] = my_cnt;
    }

    constexpr uint BM = 32u, BK = 64u, LDA = 72u, LDB = 72u, LDC = 68u, K = 2304u;
    threadgroup uint4 raw_sram[864];
    threadgroup bfloat2 s_lut_pair[256];
    threadgroup bfloat* As = (threadgroup bfloat*)raw_sram;
    threadgroup bfloat* Bs = As + (BM * LDA);
    threadgroup float* Cs = (threadgroup float*)raw_sram;

    for (uint b = tid; b < 256u; b += 128u) {
        if (params.mode == 4u) {
            s_lut_pair[b] = bfloat2(bfloat(k_nvfp4_lut[b & 0xFu]), bfloat(k_nvfp4_lut[b >> 4]));
        } else {
            s_lut_pair[b] = bfloat2(bfloat(float(b & 0xFu)), bfloat(float(b >> 4)));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint expert_e = s_sel[0];
    const uint m0 = s_sel[1];
    const uint cnt = s_sel[2];

    const device uint32_t* b_ptr = buckets_in + size_t(expert_e) * 512ul;
    bfloat post_s_bf = bfloat(1.0f);
    if (params.mode == 4u && w13_global_scale != nullptr) {
        const float gs = (params._pad0 == 1u)
            ? w13_global_scale[expert_e]
            : (w13_global_scale[expert_e] * (1.0f / 2688.0f));
        post_s_bf = bfloat(gs);
    }

    const uint sg_m = (sg & 3u) >> 1;
    const uint sg_n = (sg & 1u);

    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint mi = 0; mi < 2u; ++mi) {
        #pragma unroll
        for (uint ni = 0; ni < 4u; ++ni) {
            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint rn = tid >> 1;
    const uint rk_b = (tid & 1u) << 5;
    const uint gn = n0 + rn;
    const size_t erow = size_t(expert_e) * size_t(2u * params.inter) + size_t(gn);

    for (uint k0 = 0u; k0 < K; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < 256u; idx += 128u) {
            const uint rm = idx >> 3;
            const uint rk = (idx & 7u) << 3;
            uint4 av = uint4(0u);
            if (m0 + rm < cnt) {
                const uint row = b_ptr[m0 + rm] >> 3;
                av = *(const device uint4*)(x_norm + size_t(row) * K + k0 + rk);
            }
            *(threadgroup uint4*)(As + rm * LDA + rk) = av;
        }

        threadgroup bfloat2* b_dst2 = (threadgroup bfloat2*)(Bs + rn * LDB + rk_b);
        if (gn < 2u * params.inter) {
            if (params.mode == 4u) {
                const uint grp0 = (k0 + rk_b) >> 4;
                const device uint8_t* sp_row = (const device uint8_t*)w13_scales + erow * (K >> 4) + grp0;
                const bfloat2 sc0 = bfloat2(bfloat(decode_fp8_e4m3(sp_row[0])));
                const bfloat2 sc1 = bfloat2(bfloat(decode_fp8_e4m3(sp_row[1])));
                const uint4 qw = *(const device uint4*)(w13_weight + erow * (K >> 3) + ((k0 + rk_b) >> 3));
                const uint32_t words[4] = { qw.x, qw.y, qw.z, qw.w };
                #pragma unroll
                for (uint j = 0; j < 4u; ++j) {
                    const uint32_t word = words[j];
                    const bfloat2 sc2 = (j < 2u) ? sc0 : sc1;
                    b_dst2[j * 4u + 0u] = s_lut_pair[word & 0xFFu] * sc2;
                    b_dst2[j * 4u + 1u] = s_lut_pair[(word >> 8) & 0xFFu] * sc2;
                    b_dst2[j * 4u + 2u] = s_lut_pair[(word >> 16) & 0xFFu] * sc2;
                    b_dst2[j * 4u + 3u] = s_lut_pair[word >> 24] * sc2;
                }
            } else {
                const uint grp = k0 >> 6;
                const bfloat2 sc2 = bfloat2(((const device bfloat*)w13_scales)[erow * (K >> 6) + grp]);
                const bfloat2 bi2 = bfloat2(w13_biases[erow * (K >> 6) + grp]);
                const uint4 qw = *(const device uint4*)(w13_weight + erow * (K >> 3) + ((k0 + rk_b) >> 3));
                const uint32_t words[4] = { qw.x, qw.y, qw.z, qw.w };
                #pragma unroll
                for (uint j = 0; j < 4u; ++j) {
                    const uint32_t word = words[j];
                    b_dst2[j * 4u + 0u] = s_lut_pair[word & 0xFFu] * sc2 + bi2;
                    b_dst2[j * 4u + 1u] = s_lut_pair[(word >> 8) & 0xFFu] * sc2 + bi2;
                    b_dst2[j * 4u + 2u] = s_lut_pair[(word >> 16) & 0xFFu] * sc2 + bi2;
                    b_dst2[j * 4u + 3u] = s_lut_pair[word >> 24] * sc2 + bi2;
                }
            }
        } else {
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) ((threadgroup uint4*)b_dst2)[j] = uint4(0u);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_bfloat8x8 af[2], bf[4];
            simdgroup_load(af[0], As + (sg_m * 16u + 0u) * LDA + kk, LDA);
            simdgroup_load(af[1], As + (sg_m * 16u + 8u) * LDA + kk, LDA);
            #pragma unroll
            for (uint ni = 0; ni < 4u; ++ni) {
                simdgroup_load(bf[ni], Bs + (sg_n * 32u + ni * 8u) * LDB + kk, LDB, ulong2(0, 0), true);
            }
            #pragma unroll
            for (uint mi = 0; mi < 2u; ++mi) {
                #pragma unroll
                for (uint ni = 0; ni < 4u; ++ni) {
                    simdgroup_multiply_accumulate(acc[mi][ni], af[mi], bf[ni], acc[mi][ni]);
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint mi = 0; mi < 2u; ++mi) {
        #pragma unroll
        for (uint ni = 0; ni < 4u; ++ni) {
            simdgroup_store(acc[mi][ni], Cs + (sg_m * 16u + mi * 8u) * LDC + (sg_n * 32u + ni * 8u), LDC);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * 32u; idx += 128u) {
        const uint rm = idx >> 5;
        const uint pl = idx & 31u;
        if (m0 + rm < cnt && (p0 + pl) < params.inter) {
            const uint rs = b_ptr[m0 + rm];
            const bfloat g_bf = bfloat(Cs[rm * LDC + 2u * pl]);
            const bfloat u_bf = bfloat(Cs[rm * LDC + 2u * pl + 1u]);
            const float gf = (params.mode == 4u) ? float(g_bf * post_s_bf) : float(g_bf);
            const float uf = (params.mode == 4u) ? float(u_bf * post_s_bf) : float(u_bf);
            const float sg_v = safe_tanh(gf / params.gate_cap) * params.gate_cap * safe_sigmoid(gf);
            const float su_v = safe_tanh(uf / params.up_cap) * params.up_cap;
            act_out[size_t(rs) * size_t(params.inter) + p0 + pl] = bfloat(sg_v * su_v);
        }
    }
}

// 15G. Expert-Bucketed BM=32, BN=64 Zero-Spill Byte-LUT Tensor-Unit MoE W2 Prefill
//      Grid: (36, max_tiles, 1), TG: (128, 1, 1)
kernel void ink_moe_w2_prefill(
    const device bfloat* act_in          [[buffer(0)]], // [rows * 8, 1152]
    const device uint32_t* counts_in     [[buffer(1)]], // [128]
    const device uint32_t* buckets_in    [[buffer(2)]], // [128, 512]
    const device uint32_t* w2_weight     [[buffer(3)]],
    const device void* w2_scales         [[buffer(4)]],
    const device bfloat* w2_biases       [[buffer(5)]],
    device bfloat* slot_out              [[buffer(6)]], // [rows * 8, 2304]
    constant InkMoeParams& params        [[buffer(7)]],
    uint3 tg_pos                         [[threadgroup_position_in_grid]],
    uint3 tid_vec                        [[thread_position_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]],
    uint sg                              [[simdgroup_index_in_threadgroup]]
) {
    const uint tid = tid_vec.x;
    const uint n0 = tg_pos.x * 64u;
    if (n0 >= params.hidden) return;

    const uint target_tile = tg_pos.y;
    const uint my_cnt = (tid < params.n_experts) ? counts_in[tid] : 0u;
    const uint my_nt = (my_cnt + 31u) >> 5;

    threadgroup uint s_warp_tot[4];
    threadgroup uint s_sel[3];
    const uint warp_excl = simd_prefix_exclusive_sum(my_nt);
    const uint warp_sum = simd_sum(my_nt);
    if (lane == 0u) s_warp_tot[sg] = warp_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint warp_base = ((sg > 0u) ? s_warp_tot[0] : 0u)
                         + ((sg > 1u) ? s_warp_tot[1] : 0u)
                         + ((sg > 2u) ? s_warp_tot[2] : 0u);
    const uint total_tiles = s_warp_tot[0] + s_warp_tot[1] + s_warp_tot[2] + s_warp_tot[3];
    if (target_tile >= total_tiles) return;

    const uint my_start = warp_base + warp_excl;
    if (target_tile >= my_start && target_tile < my_start + my_nt) {
        s_sel[0] = tid;
        s_sel[1] = (target_tile - my_start) * 32u;
        s_sel[2] = my_cnt;
    }

    constexpr uint BM = 32u, BN = 64u, BK = 64u, LDA = 72u, LDB = 72u, LDC = 68u, K = 1152u;
    threadgroup uint4 raw_sram[864];
    threadgroup bfloat2 s_lut_pair[256];
    threadgroup bfloat* As = (threadgroup bfloat*)raw_sram;
    threadgroup bfloat* Bs = As + (BM * LDA);
    threadgroup float* Cs = (threadgroup float*)raw_sram;

    for (uint b = tid; b < 256u; b += 128u) {
        if (params.mode == 4u) {
            s_lut_pair[b] = bfloat2(bfloat(k_nvfp4_lut[b & 0xFu]), bfloat(k_nvfp4_lut[b >> 4]));
        } else {
            s_lut_pair[b] = bfloat2(bfloat(float(b & 0xFu)), bfloat(float(b >> 4)));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint expert_e = s_sel[0];
    const uint m0 = s_sel[1];
    const uint cnt = s_sel[2];

    const device uint32_t* b_ptr = buckets_in + size_t(expert_e) * 512ul;
    const uint sg_m = (sg & 3u) >> 1;
    const uint sg_n = (sg & 1u);

    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint mi = 0; mi < 2u; ++mi) {
        #pragma unroll
        for (uint ni = 0; ni < 4u; ++ni) {
            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint rn = tid >> 1;
    const uint rk_b = (tid & 1u) << 5;
    const uint gn = n0 + rn;
    const size_t erow = size_t(expert_e) * size_t(params.hidden) + size_t(gn);

    for (uint k0 = 0u; k0 < K; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < 256u; idx += 128u) {
            const uint rm = idx >> 3;
            const uint rk = (idx & 7u) << 3;
            uint4 av = uint4(0u);
            if (m0 + rm < cnt) {
                const uint rs = b_ptr[m0 + rm];
                av = *(const device uint4*)(act_in + size_t(rs) * K + k0 + rk);
            }
            *(threadgroup uint4*)(As + rm * LDA + rk) = av;
        }

        threadgroup bfloat2* b_dst2 = (threadgroup bfloat2*)(Bs + rn * LDB + rk_b);
        if (gn < params.hidden) {
            if (params.mode == 4u) {
                const uint grp0 = (k0 + rk_b) >> 4;
                const device uint8_t* sp_row = (const device uint8_t*)w2_scales + erow * (K >> 4) + grp0;
                const bfloat2 sc0 = bfloat2(bfloat(decode_fp8_e4m3(sp_row[0])));
                const bfloat2 sc1 = bfloat2(bfloat(decode_fp8_e4m3(sp_row[1])));
                const uint4 qw = *(const device uint4*)(w2_weight + erow * (K >> 3) + ((k0 + rk_b) >> 3));
                const uint32_t words[4] = { qw.x, qw.y, qw.z, qw.w };
                #pragma unroll
                for (uint j = 0; j < 4u; ++j) {
                    const uint32_t word = words[j];
                    const bfloat2 sc2 = (j < 2u) ? sc0 : sc1;
                    b_dst2[j * 4u + 0u] = s_lut_pair[word & 0xFFu] * sc2;
                    b_dst2[j * 4u + 1u] = s_lut_pair[(word >> 8) & 0xFFu] * sc2;
                    b_dst2[j * 4u + 2u] = s_lut_pair[(word >> 16) & 0xFFu] * sc2;
                    b_dst2[j * 4u + 3u] = s_lut_pair[word >> 24] * sc2;
                }
            } else {
                const uint grp = k0 >> 6;
                const bfloat2 sc2 = bfloat2(((const device bfloat*)w2_scales)[erow * (K >> 6) + grp]);
                const bfloat2 bi2 = bfloat2(w2_biases[erow * (K >> 6) + grp]);
                const uint4 qw = *(const device uint4*)(w2_weight + erow * (K >> 3) + ((k0 + rk_b) >> 3));
                const uint32_t words[4] = { qw.x, qw.y, qw.z, qw.w };
                #pragma unroll
                for (uint j = 0; j < 4u; ++j) {
                    const uint32_t word = words[j];
                    b_dst2[j * 4u + 0u] = s_lut_pair[word & 0xFFu] * sc2 + bi2;
                    b_dst2[j * 4u + 1u] = s_lut_pair[(word >> 8) & 0xFFu] * sc2 + bi2;
                    b_dst2[j * 4u + 2u] = s_lut_pair[(word >> 16) & 0xFFu] * sc2 + bi2;
                    b_dst2[j * 4u + 3u] = s_lut_pair[word >> 24] * sc2 + bi2;
                }
            }
        } else {
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) ((threadgroup uint4*)b_dst2)[j] = uint4(0u);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_bfloat8x8 af[2], bf[4];
            simdgroup_load(af[0], As + (sg_m * 16u + 0u) * LDA + kk, LDA);
            simdgroup_load(af[1], As + (sg_m * 16u + 8u) * LDA + kk, LDA);
            #pragma unroll
            for (uint ni = 0; ni < 4u; ++ni) {
                simdgroup_load(bf[ni], Bs + (sg_n * 32u + ni * 8u) * LDB + kk, LDB, ulong2(0, 0), true);
            }
            #pragma unroll
            for (uint mi = 0; mi < 2u; ++mi) {
                #pragma unroll
                for (uint ni = 0; ni < 4u; ++ni) {
                    simdgroup_multiply_accumulate(acc[mi][ni], af[mi], bf[ni], acc[mi][ni]);
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint mi = 0; mi < 2u; ++mi) {
        #pragma unroll
        for (uint ni = 0; ni < 4u; ++ni) {
            simdgroup_store(acc[mi][ni], Cs + (sg_m * 16u + mi * 8u) * LDC + (sg_n * 32u + ni * 8u), LDC);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        const uint rm = idx >> 6;
        const uint rn = idx & 63u;
        if (m0 + rm < cnt && (n0 + rn) < params.hidden) {
            const uint rs = b_ptr[m0 + rm];
            slot_out[size_t(rs) * size_t(params.hidden) + n0 + rn] = bfloat(Cs[rm * LDC + rn]);
        }
    }
}

// 15I. Fused DSpark Gate + Up Q8 GEMV + SwiGLU (rows = 8, inter = 9216, K = 2304):
//      Grid: (576, 1, 1), TG: (128, 1, 1) -> reads dspark_norm ONCE & skips 2x147KB DRAM round-trips!
kernel void ink_dspark_mlp_fused(
    const device bfloat* x_norm     [[buffer(0)]], // [8, 2304]
    const device uint32_t* w_gate   [[buffer(1)]], // [9216, 576]
    const device bfloat* s_gate     [[buffer(2)]], // [9216, 36]
    const device bfloat* b_gate     [[buffer(3)]], // [9216, 36]
    const device uint32_t* w_up     [[buffer(4)]], // [9216, 576]
    const device bfloat* s_up       [[buffer(5)]], // [9216, 36]
    const device bfloat* b_up       [[buffer(6)]], // [9216, 36]
    device bfloat* swiglu_out       [[buffer(7)]], // [8, 9216]
    constant uint32_t& rows         [[buffer(8)]],
    uint3 tg_pos                    [[threadgroup_position_in_grid]],
    uint3 tid_vec                   [[thread_position_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]]
) {
    const uint M = rows;
    if (M == 0u || M > 8u) return;

    const uint tid = tid_vec.x;
    const uint sub = lane & 7u;
    const uint r_sub = lane >> 3;
    const uint col = (tg_pos.x * 4u + sg) * 4u + r_sub;
    const bool active = (col < 9216u);

    constexpr uint K = 2304u;
    constexpr uint w_stride = K >> 2;  // 576
    constexpr uint sb_stride = K >> 6; // 36

    threadgroup uint4 sx_u4[128];
    float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f, g4 = 0.f, g5 = 0.f, g6 = 0.f, g7 = 0.f;
    float u0_a = 0.f, u1_a = 0.f, u2_a = 0.f, u3_a = 0.f, u4_a = 0.f, u5_a = 0.f, u6_a = 0.f, u7_a = 0.f;

    const uint rm_load = tid >> 4;
    const uint ru_load = tid & 15u;

    for (uint k_base = 0u; k_base < K; k_base += 128u) {
        sx_u4[tid] = (rm_load < M)
            ? *(const device uint4*)(x_norm + size_t(rm_load) * K + k_base + ru_load * 8u)
            : uint4(0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint4 qwg = uint4(0u), qwu = uint4(0u);
        float scg = 0.0f, big = 0.0f, scu = 0.0f, biu = 0.0f;
        if (active) {
            const uint k_col = k_base + sub * 16u;
            const uint w_idx = k_col >> 2;
            const uint grp = k_col >> 6;
            qwg = *(const device uint4*)(w_gate + size_t(col) * w_stride + w_idx);
            scg = float(s_gate[size_t(col) * sb_stride + grp]);
            big = float(b_gate[size_t(col) * sb_stride + grp]);
            qwu = *(const device uint4*)(w_up + size_t(col) * w_stride + w_idx);
            scu = float(s_up[size_t(col) * sb_stride + grp]);
            biu = float(b_up[size_t(col) * sb_stride + grp]);
        }

        #define DSP_MLP_ACC(IDX, GV, UV) \
            if (M > (IDX)) { \
                const uint4 xu0 = sx_u4[(IDX) * 16u + sub * 2u], xu1 = sx_u4[(IDX) * 16u + sub * 2u + 1u]; \
                if (active) { \
                    GV = q8_accum_step(GV, scg, big, qwg, xu0, xu1); \
                    UV = q8_accum_step(UV, scu, biu, qwu, xu0, xu1); \
                } \
            }
        DSP_MLP_ACC(0u, g0, u0_a)
        DSP_MLP_ACC(1u, g1, u1_a)
        DSP_MLP_ACC(2u, g2, u2_a)
        DSP_MLP_ACC(3u, g3, u3_a)
        DSP_MLP_ACC(4u, g4, u4_a)
        DSP_MLP_ACC(5u, g5, u5_a)
        DSP_MLP_ACC(6u, g6, u6_a)
        DSP_MLP_ACC(7u, g7, u7_a)
        #undef DSP_MLP_ACC
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #define DSP_MLP_OUT(IDX, GV, UV) \
        if (M > (IDX)) { \
            float gs = GV, us = UV; \
            gs += simd_shuffle_xor(gs, 1u); gs += simd_shuffle_xor(gs, 2u); gs += simd_shuffle_xor(gs, 4u); \
            us += simd_shuffle_xor(us, 1u); us += simd_shuffle_xor(us, 2u); us += simd_shuffle_xor(us, 4u); \
            if (sub == 0u && active) { \
                const float gf = float(bfloat(gs)); \
                const float uf = float(bfloat(us)); \
                swiglu_out[size_t(IDX) * 9216ul + col] = bfloat((gf * safe_sigmoid(gf)) * uf); \
            } \
        }
    DSP_MLP_OUT(0u, g0, u0_a)
    DSP_MLP_OUT(1u, g1, u1_a)
    DSP_MLP_OUT(2u, g2, u2_a)
    DSP_MLP_OUT(3u, g3, u3_a)
    DSP_MLP_OUT(4u, g4, u4_a)
    DSP_MLP_OUT(5u, g5, u5_a)
    DSP_MLP_OUT(6u, g6, u6_a)
    DSP_MLP_OUT(7u, g7, u7_a)
    #undef DSP_MLP_OUT
}

// 15H. Exact k=0..7 Weighted Sum of MoE Slot Outputs (Grid: (9, rows, 1), TG: (256, 1, 1))
kernel void ink_moe_sum_slots(
    const device bfloat* slot_in         [[buffer(0)]], // [rows * 8, 2304]
    const device uint32_t* topk_idx      [[buffer(1)]], // [rows * 8]
    const device float* topk_weights     [[buffer(2)]], // [rows * 8]
    const device float* w2_global_scale  [[buffer(3)]], // [128]
    device float* mlp_out_f32            [[buffer(4)]], // [rows, 2304]
    constant InkMoeParams& params        [[buffer(5)]],
    uint3 tg_pos                         [[threadgroup_position_in_grid]],
    uint3 tid_vec                        [[thread_position_in_threadgroup]]
) {
    const uint row = tg_pos.y;
    const uint col = tg_pos.x * 256u + tid_vec.x;
    if (row >= params.rows || col >= params.hidden) return;

    float sum = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 8u; ++k) {
        const uint rs = row * 8u + k;
        const uint32_t expert_e = topk_idx[rs];
        float post_s = 1.0f;
        if (params.mode == 4u && w2_global_scale != nullptr) {
            post_s = (params._pad0 == 1u) ? w2_global_scale[expert_e] : (w2_global_scale[expert_e] * (1.0f / 2688.0f));
        }
        const float wt = topk_weights[rs] * post_s;
        sum += float(slot_in[size_t(rs) * size_t(params.hidden) + col]) * wt;
    }
    mlp_out_f32[size_t(row) * size_t(params.hidden) + col] = sum;
}



