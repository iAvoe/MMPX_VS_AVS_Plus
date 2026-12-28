// MMPX - SIMD row kernels (x86-64: AVX, AVX2; AArch64: NEON)
//
// Every kernel reproduces the scalar MMPX rules bit for bit. Kernels accelerate
// the 3x3 constant-neighborhood check and 2x2 nearest-neighbor expansion in
// parallel across each row, invoking the scalar callback only for edge pixels
// that have at least one differing neighbor.
//
// IMPORTANT: This header is included by translation units compiled with
// -mavx/-mavx2 (/arch:AVX, /arch:AVX2). Keep it free of inline functions and
// C++ library headers so wider ISA encodings cannot leak into scalar TUs.

#ifndef MMPX_SIMD_H
#define MMPX_SIMD_H

#include <stdint.h>
#include <stddef.h>

enum MmpxOpt {
    MMPX_OPT_AUTO = 0, // best level the CPU supports
    MMPX_OPT_C    = 1, // scalar reference
    MMPX_OPT_AVX  = 2, // x86-64 (AArch64: NEON)
    MMPX_OPT_AVX2 = 3  // x86-64 (AArch64: NEON)
};

// Scalar fallback callback for a single non-constant pixel at (x, y).
typedef void (*MmpxEdgePixelFn)(int x, int y, void* ctx,
                                uint32_t* out0, uint32_t* out1);

// Processes interior pixels x in [1, width - 2] of a single row `y` stored in
// a padded ABGR8 (or packed 32-bit YUV) row ring.
struct MmpxRowU32 {
    const uint32_t* row_m1;
    const uint32_t* row_0;
    const uint32_t* row_p1;
    uint32_t* out0;
    uint32_t* out1;
    int width;
    int y;
    MmpxEdgePixelFn edge_fn;
    void* edge_ctx;
};

// Returns the number of interior pixels processed starting at x = 1.
typedef int (*MmpxRowU32Fn)(const MmpxRowU32* row);

struct MmpxKernels {
    const char* name;
    MmpxRowU32Fn row_u32; // may be null: scalar only
};

// Kernels for the requested MmpxOpt level, lowered to what the CPU supports.
const MmpxKernels* MmpxSelectKernels(int opt);

#if defined(__x86_64__) || defined(_M_X64)
int MmpxRowU32Avx(const MmpxRowU32* row);
int MmpxRowU32Avx2(const MmpxRowU32* row);
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
int MmpxRowU32Neon(const MmpxRowU32* row);
#endif

#endif // MMPX_SIMD_H
