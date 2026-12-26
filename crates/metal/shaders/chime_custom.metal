// Chime product-specific Apple Metal compute shaders (`clade:RFC-66`, `clade:DES-509`).
//
// Only kernels unique to Chime's BI-12L SNLM and EAGLE speculative-head layout live here; all
// generic FP16 quantized, attention, LoRA, sparse-bias, argmax+LSE, and audio frontend kernels
// are dispatched from `tensa-ops`.

#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

struct ConcatPairParams {
    uint M;
    uint inter;
};

struct SnlmGatherParams {
    uint M;
    uint K;
    uint hidden;
    uint G;
    uint per_row_ids;
    uint vocab_size;
    float log_z;
};

inline void chime_load_8_q8(
    const device uchar* row_bytes,
    uint k_idx,
    thread float (&w)[8]
) {
    const device uchar4* p = reinterpret_cast<const device uchar4*>(row_bytes + k_idx);
    uchar4 a = p[0];
    uchar4 b = p[1];
    w[0] = float(a.x); w[1] = float(a.y); w[2] = float(a.z); w[3] = float(a.w);
    w[4] = float(b.x); w[5] = float(b.y); w[6] = float(b.z); w[7] = float(b.w);
}

// Concatenates `[M, inter]` + `[M, inter]` -> `[M, 2 * inter]` (EAGLE draft input pair).
kernel void concat_pair_f16(
    const device half* a [[buffer(0)]],
    const device half* b [[buffer(1)]],
    device half* dst [[buffer(2)]],
    constant ConcatPairParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint m = gid.y;
    if (d >= p.inter || m >= p.M) {
        return;
    }
    size_t src_off = size_t(m) * size_t(p.inter) + d;
    size_t dst_off = size_t(m) * size_t(p.inter * 2u);
    dst[dst_off + d] = a[src_off];
    dst[dst_off + p.inter + d] = b[src_off];
}

// SNLM Sparse 8-bit Tied LM-Head Gather (zero full-vocab materialization!).
// Computes `out[m, k] = dot(h_norm[m], dequant_q8(embed[tok_id])) - log_z` in FP32.
// Grid: (K, M, 1) threadgroups, 32 threads/TG (1 simdgroup per (m, k)).
kernel void snlm_gather_q8(
    const device half* h_norm [[buffer(0)]],
    const device uint* gather_ids [[buffer(1)]],
    const device uchar* w_q [[buffer(2)]],
    const device half* scales [[buffer(3)]],
    const device half* biases [[buffer(4)]],
    device float* out_lps [[buffer(5)]],
    constant SnlmGatherParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint k_slot = tg_id.x;
    uint m = tg_id.y;
    if (k_slot >= p.K || m >= p.M) {
        return;
    }
    uint id_idx = (p.per_row_ids != 0u) ? (m * p.K + k_slot) : k_slot;
    uint tok = min(gather_ids[id_idx], p.vocab_size - 1u);

    uint H = p.hidden;
    uint G = p.G;
    uint n_groups = H / G;
    const device half* h_row = h_norm + size_t(m) * size_t(H);
    const device uchar* w_row = w_q + size_t(tok) * size_t(H);
    const device half* s_row = scales + size_t(tok) * size_t(n_groups);
    const device half* b_row = biases + size_t(tok) * size_t(n_groups);

    float acc = 0.0f;
    for (uint k_base = 0; k_base < H; k_base += 256u) {
        uint k_idx = k_base + lane * 8u;
        if (k_idx + 7u < H) {
            const device half4* hp = reinterpret_cast<const device half4*>(h_row + k_idx);
            half4 h0 = hp[0];
            half4 h1 = hp[1];
            float hv0 = float(h0.x), hv1 = float(h0.y), hv2 = float(h0.z), hv3 = float(h0.w);
            float hv4 = float(h1.x), hv5 = float(h1.y), hv6 = float(h1.z), hv7 = float(h1.w);
            float h_sum = (hv0 + hv1) + (hv2 + hv3) + (hv4 + hv5) + (hv6 + hv7);
            uint g_idx = k_idx / G;

            float wv[8];
            chime_load_8_q8(w_row, k_idx, wv);
            float dot = fma(wv[0], hv0,
                        fma(wv[1], hv1,
                        fma(wv[2], hv2,
                        fma(wv[3], hv3,
                        fma(wv[4], hv4,
                        fma(wv[5], hv5,
                        fma(wv[6], hv6, wv[7] * hv7)))))));
            float sc = float(s_row[g_idx]);
            float bi = float(b_row[g_idx]);
            acc = fma(dot, sc, fma(h_sum, bi, acc));
        }
    }

    float logit = simd_sum(acc);
    if (lane == 0u) {
        out_lps[size_t(m) * size_t(p.K) + k_slot] = logit - p.log_z;
    }
}
