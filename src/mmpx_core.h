// MMPX - Core pixel-art 2x upscaling interface (host-independent)
//
// Based on MMPX by Morgan McGuire & Mara Gagiu (2020), MIT License:
//   https://opensource.org/licenses/MIT
// Ported from the ReShade 4 shader MMPX.fx (martymcmodding).
//
// Supports RGB/RGBA (planar & packed) and direct YUV (4:4:4 triplet mode, plus
// per-plane mode for 4:2:2 / 4:2:0 / grayscale) at 8-bit and 9-16-bit integer
// depths, with runtime-dispatched AVX2/AVX/NEON constant-neighborhood SIMD.

#ifndef MMPX_CORE_H
#define MMPX_CORE_H

#include <stddef.h>
#include <stdint.h>

#include "mmpx_simd.h"

namespace mmpx {

// Generic planar view descriptors. `stride` is measured in samples (bytes for
// 8-bit planes, uint16_t elements for 9-16-bit planes).
template <typename T>
struct PlaneRO {
    const T* ptr;
    ptrdiff_t stride;
};

template <typename T>
struct PlaneRW {
    T* ptr;
    ptrdiff_t stride;
};

// 8-bit planar RGB / RGBA -> 2x upscale (dst dimensions must be 2*width x 2*height).
void ProcessPlanarRGB8(
    const PlaneRO<uint8_t>& src_r,
    const PlaneRO<uint8_t>& src_g,
    const PlaneRO<uint8_t>& src_b,
    const PlaneRO<uint8_t>* src_a,
    const PlaneRW<uint8_t>& dst_r,
    const PlaneRW<uint8_t>& dst_g,
    const PlaneRW<uint8_t>& dst_b,
    const PlaneRW<uint8_t>* dst_a,
    int width, int height,
    int opt = MMPX_OPT_AUTO);

// 9-16-bit planar RGB / RGBA -> 2x upscale (exact bit-depth invariant).
void ProcessPlanarRGB16(
    const PlaneRO<uint16_t>& src_r,
    const PlaneRO<uint16_t>& src_g,
    const PlaneRO<uint16_t>& src_b,
    const PlaneRO<uint16_t>* src_a,
    const PlaneRW<uint16_t>& dst_r,
    const PlaneRW<uint16_t>& dst_g,
    const PlaneRW<uint16_t>& dst_b,
    const PlaneRW<uint16_t>* dst_a,
    int width, int height,
    int opt = MMPX_OPT_AUTO);

// 8-bit planar YUV 4:4:4 (+ optional alpha) -> 2x upscale directly on (Y, U, V)
// triplets with zero color-space conversion; uses Y as luma for ordering.
void ProcessPlanarYUV444_8(
    const PlaneRO<uint8_t>& src_y,
    const PlaneRO<uint8_t>& src_u,
    const PlaneRO<uint8_t>& src_v,
    const PlaneRO<uint8_t>* src_a,
    const PlaneRW<uint8_t>& dst_y,
    const PlaneRW<uint8_t>& dst_u,
    const PlaneRW<uint8_t>& dst_v,
    const PlaneRW<uint8_t>* dst_a,
    int width, int height,
    int opt = MMPX_OPT_AUTO);

// 9-16-bit planar YUV 4:4:4 (+ optional alpha) -> 2x upscale directly on (Y, U, V).
void ProcessPlanarYUV444_16(
    const PlaneRO<uint16_t>& src_y,
    const PlaneRO<uint16_t>& src_u,
    const PlaneRO<uint16_t>& src_v,
    const PlaneRO<uint16_t>* src_a,
    const PlaneRW<uint16_t>& dst_y,
    const PlaneRW<uint16_t>& dst_u,
    const PlaneRW<uint16_t>& dst_v,
    const PlaneRW<uint16_t>* dst_a,
    int width, int height,
    int opt = MMPX_OPT_AUTO);

// Single-plane 8-bit (used directly for Y/U/V planes of YUV422/YUV420 & Gray8).
void ProcessPlane8(
    const PlaneRO<uint8_t>& src,
    const PlaneRW<uint8_t>& dst,
    int width, int height,
    int opt = MMPX_OPT_AUTO);

// Single-plane 9-16-bit (used directly for Y/U/V planes of YUV422/YUV420 & Gray10..16).
void ProcessPlane16(
    const PlaneRO<uint16_t>& src,
    const PlaneRW<uint16_t>& dst,
    int width, int height,
    int opt = MMPX_OPT_AUTO);

// 8-bit packed BGR (AviSynth+ RGB24, 3 bytes/pixel).
void ProcessPackedBGR8(
    const uint8_t* src, ptrdiff_t src_stride_bytes,
    uint8_t* dst, ptrdiff_t dst_stride_bytes,
    int width, int height,
    int opt = MMPX_OPT_AUTO);

// 8-bit packed BGRA (AviSynth+ RGB32, 4 bytes/pixel).
void ProcessPackedBGRA8(
    const uint8_t* src, ptrdiff_t src_stride_bytes,
    uint8_t* dst, ptrdiff_t dst_stride_bytes,
    int width, int height,
    int opt = MMPX_OPT_AUTO);

// 16-bit packed BGR (AviSynth+ RGB48, 6 bytes/pixel).
void ProcessPackedBGR16(
    const uint8_t* src, ptrdiff_t src_stride_bytes,
    uint8_t* dst, ptrdiff_t dst_stride_bytes,
    int width, int height,
    int opt = MMPX_OPT_AUTO);

// 16-bit packed BGRA (AviSynth+ RGB64, 8 bytes/pixel).
void ProcessPackedBGRA16(
    const uint8_t* src, ptrdiff_t src_stride_bytes,
    uint8_t* dst, ptrdiff_t dst_stride_bytes,
    int width, int height,
    int opt = MMPX_OPT_AUTO);

// Direct packed ABGR8 (0xAABBGGRR) buffer -> 2x upscale (reference & tests).
void ProcessABGR8(
    const uint32_t* src, ptrdiff_t src_stride,
    uint32_t* dst, ptrdiff_t dst_stride,
    int width, int height,
    int opt = MMPX_OPT_AUTO);

// Returns active SIMD backend name ("C", "AVX", "AVX2", or "NEON") for `opt`.
const char* ActiveSimdName(int opt = MMPX_OPT_AUTO);

} // namespace mmpx

#endif // MMPX_CORE_H
