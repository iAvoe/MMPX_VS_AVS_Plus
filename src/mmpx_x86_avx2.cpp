// MMPX - x86-64 AVX2 row kernel (8 pixels per iteration)
// Compiled with -mavx2 / /arch:AVX2.

#include "mmpx_simd.h"

#if defined(__x86_64__) || defined(_M_X64)

#include <immintrin.h>

int MmpxRowU32Avx2(const MmpxRowU32* row)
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
    const __m256i zero = _mm256_setzero_si256();

    for (; x + 8 <= limit; x += 8) {
        const __m256i E = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0 + x));

        __m256i diff = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(rm1 + x - 1)), E);
        diff = _mm256_or_si256(diff, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(rm1 + x)), E));
        diff = _mm256_or_si256(diff, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(rm1 + x + 1)), E));
        diff = _mm256_or_si256(diff, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0 + x - 1)), E));
        diff = _mm256_or_si256(diff, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0 + x + 1)), E));
        diff = _mm256_or_si256(diff, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp1 + x - 1)), E));
        diff = _mm256_or_si256(diff, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp1 + x)), E));
        diff = _mm256_or_si256(diff, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp1 + x + 1)), E));

        // Duplicate each 32-bit pixel horizontally into a 2x2 nearest-neighbor block.
        const __m256i u_lo = _mm256_unpacklo_epi32(E, E);
        const __m256i u_hi = _mm256_unpackhi_epi32(E, E);
        const __m256i dup0 = _mm256_permute2x128_si256(u_lo, u_hi, 0x20);
        const __m256i dup1 = _mm256_permute2x128_si256(u_lo, u_hi, 0x31);

        uint32_t* d0 = out0 + x * 2;
        uint32_t* d1 = out1 + x * 2;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0),     dup0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + 8), dup1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1),     dup0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + 8), dup1);

        const __m256i is_const = _mm256_cmpeq_epi32(diff, zero);
        const int non_const_mask = (~_mm256_movemask_ps(_mm256_castsi256_ps(is_const))) & 0xFF;
        if (non_const_mask != 0) {
            for (int k = 0; k < 8; ++k) {
                if (non_const_mask & (1 << k)) {
                    edge_fn(x + k, y, edge_ctx, out0 + (x + k) * 2, out1 + (x + k) * 2);
                }
            }
        }
    }
    return x - 1;
}

#endif
