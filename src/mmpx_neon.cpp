// MMPX - AArch64 NEON row kernel (4 pixels per iteration)

#include "mmpx_simd.h"

#if defined(__aarch64__) || defined(_M_ARM64)

#include <arm_neon.h>

int MmpxRowU32Neon(const MmpxRowU32* row)
{
    const uint32_t* rm1 = row->row_m1;
    const uint32_t* r0  = row->row_0;
    const uint32_t* rp1 = row->row_p1;
    uint32_t* out0 = row->out0;
    uint32_t* out1 = row->out1;
    const int width = row->width;
    const int y = row->y;
    const MmpxEdgePixelFn edge_fn = row->edge_fn;
    void* edge_ctx = row->edge_ctx;

    int x = 1;
    const int limit = width - 1;
    const uint32x4_t zero = vdupq_n_u32(0);

    for (; x + 4 <= limit; x += 4) {
        const uint32x4_t E = vld1q_u32(r0 + x);

        uint32x4_t diff = veorq_u32(vld1q_u32(rm1 + x - 1), E);
        diff = vorrq_u32(diff, veorq_u32(vld1q_u32(rm1 + x), E));
        diff = vorrq_u32(diff, veorq_u32(vld1q_u32(rm1 + x + 1), E));
        diff = vorrq_u32(diff, veorq_u32(vld1q_u32(r0 + x - 1), E));
        diff = vorrq_u32(diff, veorq_u32(vld1q_u32(r0 + x + 1), E));
        diff = vorrq_u32(diff, veorq_u32(vld1q_u32(rp1 + x - 1), E));
        diff = vorrq_u32(diff, veorq_u32(vld1q_u32(rp1 + x), E));
        diff = vorrq_u32(diff, veorq_u32(vld1q_u32(rp1 + x + 1), E));

        const uint32x4x2_t dup = { E, E };
        vst2q_u32(out0 + x * 2, dup);
        vst2q_u32(out1 + x * 2, dup);

        const uint32x4_t is_const = vceqq_u32(diff, zero);
        if (vminvq_u32(is_const) == 0) {
            uint32_t lane[4];
            vst1q_u32(lane, is_const);
            for (int k = 0; k < 4; ++k) {
                if (lane[k] == 0) {
                    edge_fn(x + k, y, edge_ctx, out0 + (x + k) * 2, out1 + (x + k) * 2);
                }
            }
        }
    }
    return x - 1;
}

#endif
