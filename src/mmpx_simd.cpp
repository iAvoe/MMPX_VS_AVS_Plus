// MMPX - CPU detection and SIMD kernel selection (see mmpx_simd.h)

#include "mmpx_simd.h"

#if defined(__x86_64__) || defined(_M_X64)

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#include <immintrin.h>

// Level the CPU and OS support: 0 = none, 1 = AVX, 2 = AVX2.
static int DetectX86Level()
{
    int info[4];
    __cpuid(info, 0);
    const int max_leaf = info[0];
    if (max_leaf < 1) return 0;
    __cpuid(info, 1);
    const bool osxsave = (info[2] & (1 << 27)) != 0;
    const bool avx     = (info[2] & (1 << 28)) != 0;
    if (!osxsave || !avx) return 0;
    if ((_xgetbv(0) & 0x6) != 0x6) return 0; // XMM and YMM state enabled
    if (max_leaf < 7) return 1;
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 5)) ? 2 : 1;
}
#else
static int DetectX86Level()
{
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2")) return 2;
    if (__builtin_cpu_supports("avx"))  return 1;
    return 0;
}
#endif

static const MmpxKernels kScalar = { "C",    nullptr };
static const MmpxKernels kAvx    = { "AVX",  MmpxRowU32Avx };
static const MmpxKernels kAvx2   = { "AVX2", MmpxRowU32Avx2 };

const MmpxKernels* MmpxSelectKernels(int opt)
{
    static const int level = DetectX86Level();
    int want = 2;
    if (opt == MMPX_OPT_C)        want = 0;
    else if (opt == MMPX_OPT_AVX) want = 1;
    else if (opt == MMPX_OPT_AVX2) want = 2;
    if (want > level) want = level;
    return want == 2 ? &kAvx2 : (want == 1 ? &kAvx : &kScalar);
}

#elif defined(__aarch64__) || defined(_M_ARM64)

static const MmpxKernels kScalar = { "C",    nullptr };
static const MmpxKernels kNeon   = { "NEON", MmpxRowU32Neon };

const MmpxKernels* MmpxSelectKernels(int opt)
{
    return opt == MMPX_OPT_C ? &kScalar : &kNeon;
}

#else

static const MmpxKernels kScalar = { "C", nullptr };

const MmpxKernels* MmpxSelectKernels(int)
{
    return &kScalar;
}

#endif
