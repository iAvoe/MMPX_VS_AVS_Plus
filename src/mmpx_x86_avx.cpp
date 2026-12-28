// MMPX - x86-64 AVX row kernel (4 pixels per iteration via 128-bit integer ops)
// Compiled with -mavx / /arch:AVX.

#include "mmpx_simd.h"

#if defined(__x86_64__) || defined(_M_X64)

#include <immintrin.h>

int MmpxRowU32Avx(const MmpxRowU32* row)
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
    for (; x + 4 <= limit; x += 4) {
        const __m128i E = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r0 + x));

        __m128i diff = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(rm1 + x - 1)), E);
        diff = _mm_or_si128(diff, _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(rm1 + x)), E));
        diff = _mm_or_si128(diff, _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(rm1 + x + 1)), E));
        diff = _mm_or_si128(diff, _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r0 + x - 1)), E));
        diff = _mm_or_si128(diff, _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r0 + x + 1)), E));
        diff = _mm_or_si128(diff, _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(rp1 + x - 1)), E));
        diff = _mm_or_si128(diff, _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(rp1 + x)), E));
        diff = _mm_or_si128(diff, _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(rp1 + x + 1)), E));

        const __m128i lo = _mm_unpacklo_epi32(E, E);
        const __m128i hi = _mm_unpackhi_epi32(E, E);
        uint32_t* d0 = out0 + x * 2;
        uint32_t* d1 = out1 + x * 2;
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d0),     lo);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d0 + 4), hi);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d1),     lo);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d1 + 4), hi);

        const __m128i is_const = _mm_cmpeq_epi32(diff, _mm_setzero_si128());
        const int non_const_mask = (~_mm_movemask_ps(_mm_castsi128_ps(is_const))) & 0xF;
        if (non_const_mask != 0) {
            for (int k = 0; k < 4; ++k) {
                if (non_const_mask & (1 << k)) {
                    edge_fn(x + k, y, edge_ctx, out0 + (x + k) * 2, out1 + (x + k) * 2);
                }
            }
        }
    }
    return x - 1;
}

#endif
