// MMPX - Core pixel-art 2x upscaling implementation (host-independent)
//
// Copyright 2020 Morgan McGuire & Mara Gagiu.
// Provided under the Open Source MIT license https://opensource.org/licenses/MIT
//
// Rules transcribed verbatim from MMPX.fx (ReShade 4 port by martymcmodding).
// Uses runtime-dispatched AVX2/AVX/NEON kernels to accelerate the 3x3
// constant-neighborhood fast path and 2x2 expansion for all 8-bit formats
// (RGB, YUV444, and per-plane YUV422/420/Gray).

#include "mmpx_core.h"

#include <vector>

namespace mmpx {
namespace {

inline int clamp_coord(int v, int limit) {
    if (v < 0) return 0;
    if (v >= limit) return limit - 1;
    return v;
}

template <typename PixelT>
inline bool all_eq2(PixelT B, PixelT A0, PixelT A1) {
    return ((B ^ A0) | (B ^ A1)) == PixelT(0);
}

template <typename PixelT>
inline bool all_eq3(PixelT B, PixelT A0, PixelT A1, PixelT A2) {
    return ((B ^ A0) | (B ^ A1) | (B ^ A2)) == PixelT(0);
}

template <typename PixelT>
inline bool all_eq4(PixelT B, PixelT A0, PixelT A1, PixelT A2, PixelT A3) {
    return ((B ^ A0) | (B ^ A1) | (B ^ A2) | (B ^ A3)) == PixelT(0);
}

template <typename PixelT>
inline bool any_eq3(PixelT B, PixelT A0, PixelT A1, PixelT A2) {
    return B == A0 || B == A1 || B == A2;
}

template <typename PixelT>
inline bool none_eq2(PixelT B, PixelT A0, PixelT A1) {
    return (B != A0) && (B != A1);
}

template <typename PixelT>
inline bool none_eq4(PixelT B, PixelT A0, PixelT A1, PixelT A2, PixelT A3) {
    return B != A0 && B != A1 && B != A2 && B != A3;
}

// ABGR8 (0xAABBGGRR) luma matching MMPX.fx verbatim.
inline uint32_t luma_rgb(uint32_t C) {
    const uint32_t alpha = (C & 0xFF000000u) >> 24;
    return (((C & 0x00FF0000u) >> 16) +
            ((C & 0x0000FF00u) >> 8) +
            (C & 0x000000FFu) + 1u) * (256u - alpha);
}

// ABGR16 (0xAAAABBBBGGGGRRRR) luma, direct 16-bit analogue of MMPX.fx.
inline uint64_t luma_rgb(uint64_t C) {
    const uint64_t alpha = (C >> 48) & 0xFFFFu;
    const uint64_t b = (C >> 32) & 0xFFFFu;
    const uint64_t g = (C >> 16) & 0xFFFFu;
    const uint64_t r = C & 0xFFFFu;
    return (r + g + b + 1u) * (65536u - alpha);
}

// AUVY8 (0xAAVVUUYY) luma: Y channel directly, weighted by (256 - alpha).
inline uint32_t luma_yuv(uint32_t C) {
    const uint32_t alpha = (C & 0xFF000000u) >> 24;
    return ((C & 0x000000FFu) + 1u) * (256u - alpha);
}

// AUVY16 (0xAAAAVVVVUUUUYYYY) luma: Y channel directly, weighted by (65536 - alpha).
inline uint64_t luma_yuv(uint64_t C) {
    const uint64_t alpha = (C >> 48) & 0xFFFFu;
    const uint64_t y = C & 0xFFFFu;
    return (y + 1u) * (65536u - alpha);
}

template <typename PixelT, typename LumaFn, typename FetchFn>
inline void EvalMMPXPixel(int srcX, int srcY, FetchFn fetch_src, LumaFn luma_fn,
                          PixelT& J, PixelT& K, PixelT& L, PixelT& M)
{
    const PixelT A = fetch_src(srcX - 1, srcY - 1);
    const PixelT B = fetch_src(srcX,     srcY - 1);
    const PixelT C = fetch_src(srcX + 1, srcY - 1);
    const PixelT D = fetch_src(srcX - 1, srcY + 0);
    const PixelT E = fetch_src(srcX,     srcY + 0);
    const PixelT F = fetch_src(srcX + 1, srcY + 0);
    const PixelT G = fetch_src(srcX - 1, srcY + 1);
    const PixelT H = fetch_src(srcX,     srcY + 1);
    const PixelT I = fetch_src(srcX + 1, srcY + 1);

    J = E; K = E; L = E; M = E;

    if (((A ^ E) | (B ^ E) | (C ^ E) | (D ^ E) |
         (F ^ E) | (G ^ E) | (H ^ E) | (I ^ E)) != PixelT(0))
    {
        const PixelT P = fetch_src(srcX,     srcY - 2);
        const PixelT S = fetch_src(srcX,     srcY + 2);
        const PixelT Q = fetch_src(srcX - 2, srcY);
        const PixelT R = fetch_src(srcX + 2, srcY);

        const auto Bl = luma_fn(B);
        const auto Dl = luma_fn(D);
        const auto El = luma_fn(E);
        const auto Fl = luma_fn(F);
        const auto Hl = luma_fn(H);

        // 1:1 slope rules
        if ((D == B && D != H && D != F) && (El >= Dl || E == A) && any_eq3(E, A, C, G) && ((El < Dl) || A != D || E != P || E != Q)) J = D;
        if ((B == F && B != D && B != H) && (El >= Bl || E == C) && any_eq3(E, A, C, I) && ((El < Bl) || C != B || E != P || E != R)) K = B;
        if ((H == D && H != F && H != B) && (El >= Hl || E == G) && any_eq3(E, A, G, I) && ((El < Hl) || G != H || E != S || E != Q)) L = H;
        if ((F == H && F != B && F != D) && (El >= Fl || E == I) && any_eq3(E, C, G, I) && ((El < Fl) || I != H || E != R || E != S)) M = F;

        // Intersection rules
        if ((E != F && all_eq4(E, C, I, D, Q) && all_eq2(F, B, H)) && (F != fetch_src(srcX + 3, srcY))) K = M = F;
        if ((E != D && all_eq4(E, A, G, F, R) && all_eq2(D, B, H)) && (D != fetch_src(srcX - 3, srcY))) J = L = D;
        if ((E != H && all_eq4(E, G, I, B, P) && all_eq2(H, D, F)) && (H != fetch_src(srcX, srcY + 3))) L = M = H;
        if ((E != B && all_eq4(E, A, C, H, S) && all_eq2(B, D, F)) && (B != fetch_src(srcX, srcY - 3))) J = K = B;
        if (Bl < El && all_eq4(E, G, H, I, S) && none_eq4(E, A, D, C, F)) J = K = B;
        if (Hl < El && all_eq4(E, A, B, C, P) && none_eq4(E, D, G, I, F)) L = M = H;
        if (Fl < El && all_eq4(E, A, D, G, Q) && none_eq4(E, B, C, I, H)) K = M = F;
        if (Dl < El && all_eq4(E, C, F, I, R) && none_eq4(E, B, A, G, H)) J = L = D;

        // 2:1 slope rules
        if (H != B) {
            if (H != A && H != E && H != C) {
                if (all_eq3(H, G, F, R) && none_eq2(H, D, fetch_src(srcX + 2, srcY - 1))) L = M;
                if (all_eq3(H, I, D, Q) && none_eq2(H, F, fetch_src(srcX - 2, srcY - 1))) M = L;
            }
            if (B != I && B != G && B != E) {
                if (all_eq3(B, A, F, R) && none_eq2(B, D, fetch_src(srcX + 2, srcY + 1))) J = K;
                if (all_eq3(B, C, D, Q) && none_eq2(B, F, fetch_src(srcX - 2, srcY + 1))) K = J;
            }
        }
        if (F != D) {
            if (D != I && D != E && D != C) {
                if (all_eq3(D, A, H, S) && none_eq2(D, B, fetch_src(srcX + 1, srcY + 2))) J = L;
                if (all_eq3(D, G, B, P) && none_eq2(D, H, fetch_src(srcX + 1, srcY - 2))) L = J;
            }
            if (F != E && F != A && F != G) {
                if (all_eq3(F, C, H, S) && none_eq2(F, B, fetch_src(srcX - 1, srcY + 2))) K = M;
                if (all_eq3(F, I, B, P) && none_eq2(F, H, fetch_src(srcX - 1, srcY - 2))) M = K;
            }
        }
    }
}

template <typename PixelT, typename LumaFn, typename FetchFn, typename StoreFn>
void RunMMPXScalar(int width, int height, FetchFn fetch_src, LumaFn luma_fn, StoreFn store_2x2) {
    if (width <= 0 || height <= 0) return;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            PixelT J, K, L, M;
            EvalMMPXPixel<PixelT>(x, y, fetch_src, luma_fn, J, K, L, M);
            store_2x2(x, y, J, K, L, M);
        }
    }
}

// ---------------------------------------------------------------------------
// SIMD-accelerated uint32_t driver (shared by ABGR8, PlanarRGB8, YUV444_8,
// Plane8, PackedBGR8, PackedBGRA8).
// ---------------------------------------------------------------------------

struct U32EdgeCtx {
    const uint32_t* src;
    ptrdiff_t src_stride;
    int width;
    int height;
    bool use_yuv_luma;
};

static void EdgePixelU32Callback(int x, int y, void* ctx, uint32_t* out0, uint32_t* out1) {
    const auto* c = static_cast<const U32EdgeCtx*>(ctx);
    auto fetch = [c](int fx, int fy) -> uint32_t {
        fx = clamp_coord(fx, c->width);
        fy = clamp_coord(fy, c->height);
        return c->src[ptrdiff_t(fy) * c->src_stride + fx];
    };
    uint32_t J, K, L, M;
    if (c->use_yuv_luma) {
        EvalMMPXPixel<uint32_t>(x, y, fetch, [](uint32_t p) { return luma_yuv(p); }, J, K, L, M);
    } else {
        EvalMMPXPixel<uint32_t>(x, y, fetch, [](uint32_t p) { return luma_rgb(p); }, J, K, L, M);
    }
    out0[0] = J;
    out0[1] = K;
    out1[0] = L;
    out1[1] = M;
}

void RunMMPXU32(
    const uint32_t* src, ptrdiff_t src_stride,
    uint32_t* dst, ptrdiff_t dst_stride,
    int width, int height,
    bool use_yuv_luma, int opt)
{
    if (width <= 0 || height <= 0) return;

    const MmpxKernels* kernels = MmpxSelectKernels(opt);
    U32EdgeCtx ctx{ src, src_stride, width, height, use_yuv_luma };

    auto eval_one = [&](int x, int y) {
        uint32_t* row0 = dst + ptrdiff_t(y * 2) * dst_stride + x * 2;
        uint32_t* row1 = row0 + dst_stride;
        EdgePixelU32Callback(x, y, &ctx, row0, row1);
    };

    if (!kernels->row_u32 || width < 6 || height < 3) {
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x)
                eval_one(x, y);
        return;
    }

    // Top row (clamped boundary)
    for (int x = 0; x < width; ++x)
        eval_one(x, 0);

    // Interior rows: SIMD fast path across x in [1, width - 2]
    for (int y = 1; y < height - 1; ++y) {
        eval_one(0, y);

        uint32_t* out0 = dst + ptrdiff_t(y * 2) * dst_stride;
        uint32_t* out1 = out0 + dst_stride;
        MmpxRowU32 r{};
        r.row_m1   = src + ptrdiff_t(y - 1) * src_stride;
        r.row_0    = src + ptrdiff_t(y)     * src_stride;
        r.row_p1   = src + ptrdiff_t(y + 1) * src_stride;
        r.out0     = out0;
        r.out1     = out1;
        r.width    = width;
        r.y        = y;
        r.edge_fn  = EdgePixelU32Callback;
        r.edge_ctx = &ctx;

        const int done = kernels->row_u32(&r);
        for (int x = 1 + done; x < width - 1; ++x)
            eval_one(x, y);

        eval_one(width - 1, y);
    }

    // Bottom row (clamped boundary)
    for (int x = 0; x < width; ++x)
        eval_one(x, height - 1);
}

inline uint32_t pack_u32(uint8_t c0, uint8_t c1, uint8_t c2, uint8_t c3) {
    return (uint32_t(c3) << 24) |
           (uint32_t(c2) << 16) |
           (uint32_t(c1) << 8)  |
            uint32_t(c0);
}

inline uint64_t pack_u64(uint16_t c0, uint16_t c1, uint16_t c2, uint16_t c3) {
    return (uint64_t(c3) << 48) |
           (uint64_t(c2) << 32) |
           (uint64_t(c1) << 16) |
            uint64_t(c0);
}

inline uint16_t read_u16_le(const uint8_t* p) {
    return uint16_t(p[0]) | (uint16_t(p[1]) << 8);
}

inline void write_u16_le(uint8_t* p, uint16_t v) {
    p[0] = uint8_t(v & 0xFFu);
    p[1] = uint8_t((v >> 8) & 0xFFu);
}

void UnpackU32ToPlanar8(
    const std::vector<uint32_t>& buf, int ow, int oh,
    const PlaneRW<uint8_t>& d0,
    const PlaneRW<uint8_t>& d1,
    const PlaneRW<uint8_t>& d2,
    const PlaneRW<uint8_t>* d3)
{
    const bool has_a = (d3 != nullptr);
    for (int y = 0; y < oh; ++y) {
        const uint32_t* s = buf.data() + ptrdiff_t(y) * ow;
        uint8_t* p0 = d0.ptr + ptrdiff_t(y) * d0.stride;
        uint8_t* p1 = d1.ptr + ptrdiff_t(y) * d1.stride;
        uint8_t* p2 = d2.ptr + ptrdiff_t(y) * d2.stride;
        uint8_t* p3 = has_a ? (d3->ptr + ptrdiff_t(y) * d3->stride) : nullptr;
        for (int x = 0; x < ow; ++x) {
            const uint32_t v = s[x];
            p0[x] = uint8_t(v & 0xFFu);
            p1[x] = uint8_t((v >> 8) & 0xFFu);
            p2[x] = uint8_t((v >> 16) & 0xFFu);
            if (has_a) p3[x] = uint8_t((v >> 24) & 0xFFu);
        }
    }
}

void ProcessPlanarTriplet8(
    const PlaneRO<uint8_t>& s0,
    const PlaneRO<uint8_t>& s1,
    const PlaneRO<uint8_t>& s2,
    const PlaneRO<uint8_t>* s3,
    const PlaneRW<uint8_t>& d0,
    const PlaneRW<uint8_t>& d1,
    const PlaneRW<uint8_t>& d2,
    const PlaneRW<uint8_t>* d3,
    int width, int height,
    bool use_yuv_luma, int opt)
{
    if (width <= 0 || height <= 0) return;
    const bool has_a = (s3 != nullptr && d3 != nullptr);
    std::vector<uint32_t> src(size_t(width) * size_t(height));
    std::vector<uint32_t> dst(size_t(width) * 2 * size_t(height) * 2);

    for (int y = 0; y < height; ++y) {
        uint32_t* row = src.data() + ptrdiff_t(y) * width;
        const uint8_t* p0 = s0.ptr + ptrdiff_t(y) * s0.stride;
        const uint8_t* p1 = s1.ptr + ptrdiff_t(y) * s1.stride;
        const uint8_t* p2 = s2.ptr + ptrdiff_t(y) * s2.stride;
        const uint8_t* p3 = has_a ? (s3->ptr + ptrdiff_t(y) * s3->stride) : nullptr;
        for (int x = 0; x < width; ++x) {
            row[x] = pack_u32(p0[x], p1[x], p2[x], has_a ? p3[x] : 0xFFu);
        }
    }

    RunMMPXU32(src.data(), width, dst.data(), width * 2, width, height, use_yuv_luma, opt);
    UnpackU32ToPlanar8(dst, width * 2, height * 2, d0, d1, d2, has_a ? d3 : nullptr);
}

void ProcessPlanarTriplet16(
    const PlaneRO<uint16_t>& s0,
    const PlaneRO<uint16_t>& s1,
    const PlaneRO<uint16_t>& s2,
    const PlaneRO<uint16_t>* s3,
    const PlaneRW<uint16_t>& d0,
    const PlaneRW<uint16_t>& d1,
    const PlaneRW<uint16_t>& d2,
    const PlaneRW<uint16_t>* d3,
    int width, int height,
    bool use_yuv_luma)
{
    if (width <= 0 || height <= 0) return;
    const bool has_a = (s3 != nullptr && d3 != nullptr);

    auto fetch = [=](int x, int y) -> uint64_t {
        x = clamp_coord(x, width);
        y = clamp_coord(y, height);
        const uint16_t c0 = s0.ptr[ptrdiff_t(y) * s0.stride + x];
        const uint16_t c1 = s1.ptr[ptrdiff_t(y) * s1.stride + x];
        const uint16_t c2 = s2.ptr[ptrdiff_t(y) * s2.stride + x];
        const uint16_t c3 = has_a ? s3->ptr[ptrdiff_t(y) * s3->stride + x] : 0xFFFFu;
        return pack_u64(c0, c1, c2, c3);
    };

    auto store = [=](int x, int y, uint64_t J, uint64_t K, uint64_t L, uint64_t M) {
        const ptrdiff_t dx = x * 2;
        const ptrdiff_t dy0 = ptrdiff_t(y) * 2;
        const ptrdiff_t dy1 = dy0 + 1;

        uint16_t* r0 = d0.ptr + dy0 * d0.stride + dx;
        uint16_t* r1 = d0.ptr + dy1 * d0.stride + dx;
        r0[0] = uint16_t(J & 0xFFFFu); r0[1] = uint16_t(K & 0xFFFFu);
        r1[0] = uint16_t(L & 0xFFFFu); r1[1] = uint16_t(M & 0xFFFFu);

        uint16_t* g0 = d1.ptr + dy0 * d1.stride + dx;
        uint16_t* g1 = d1.ptr + dy1 * d1.stride + dx;
        g0[0] = uint16_t((J >> 16) & 0xFFFFu); g0[1] = uint16_t((K >> 16) & 0xFFFFu);
        g1[0] = uint16_t((L >> 16) & 0xFFFFu); g1[1] = uint16_t((M >> 16) & 0xFFFFu);

        uint16_t* b0 = d2.ptr + dy0 * d2.stride + dx;
        uint16_t* b1 = d2.ptr + dy1 * d2.stride + dx;
        b0[0] = uint16_t((J >> 32) & 0xFFFFu); b0[1] = uint16_t((K >> 32) & 0xFFFFu);
        b1[0] = uint16_t((L >> 32) & 0xFFFFu); b1[1] = uint16_t((M >> 32) & 0xFFFFu);

        if (has_a) {
            uint16_t* a0 = d3->ptr + dy0 * d3->stride + dx;
            uint16_t* a1 = d3->ptr + dy1 * d3->stride + dx;
            a0[0] = uint16_t((J >> 48) & 0xFFFFu); a0[1] = uint16_t((K >> 48) & 0xFFFFu);
            a1[0] = uint16_t((L >> 48) & 0xFFFFu); a1[1] = uint16_t((M >> 48) & 0xFFFFu);
        }
    };

    if (use_yuv_luma) {
        RunMMPXScalar<uint64_t>(width, height, fetch, [](uint64_t p) { return luma_yuv(p); }, store);
    } else {
        RunMMPXScalar<uint64_t>(width, height, fetch, [](uint64_t p) { return luma_rgb(p); }, store);
    }
}

} // namespace

const char* ActiveSimdName(int opt) {
    return MmpxSelectKernels(opt)->name;
}

void ProcessABGR8(
    const uint32_t* src, ptrdiff_t src_stride,
    uint32_t* dst, ptrdiff_t dst_stride,
    int width, int height, int opt)
{
    RunMMPXU32(src, src_stride, dst, dst_stride, width, height, false, opt);
}

void ProcessPlanarRGB8(
    const PlaneRO<uint8_t>& src_r,
    const PlaneRO<uint8_t>& src_g,
    const PlaneRO<uint8_t>& src_b,
    const PlaneRO<uint8_t>* src_a,
    const PlaneRW<uint8_t>& dst_r,
    const PlaneRW<uint8_t>& dst_g,
    const PlaneRW<uint8_t>& dst_b,
    const PlaneRW<uint8_t>* dst_a,
    int width, int height, int opt)
{
    ProcessPlanarTriplet8(src_r, src_g, src_b, src_a, dst_r, dst_g, dst_b, dst_a,
                          width, height, false, opt);
}

void ProcessPlanarRGB16(
    const PlaneRO<uint16_t>& src_r,
    const PlaneRO<uint16_t>& src_g,
    const PlaneRO<uint16_t>& src_b,
    const PlaneRO<uint16_t>* src_a,
    const PlaneRW<uint16_t>& dst_r,
    const PlaneRW<uint16_t>& dst_g,
    const PlaneRW<uint16_t>& dst_b,
    const PlaneRW<uint16_t>* dst_a,
    int width, int height, int /*opt*/)
{
    ProcessPlanarTriplet16(src_r, src_g, src_b, src_a, dst_r, dst_g, dst_b, dst_a,
                           width, height, false);
}

void ProcessPlanarYUV444_8(
    const PlaneRO<uint8_t>& src_y,
    const PlaneRO<uint8_t>& src_u,
    const PlaneRO<uint8_t>& src_v,
    const PlaneRO<uint8_t>* src_a,
    const PlaneRW<uint8_t>& dst_y,
    const PlaneRW<uint8_t>& dst_u,
    const PlaneRW<uint8_t>& dst_v,
    const PlaneRW<uint8_t>* dst_a,
    int width, int height, int opt)
{
    ProcessPlanarTriplet8(src_y, src_u, src_v, src_a, dst_y, dst_u, dst_v, dst_a,
                          width, height, true, opt);
}

void ProcessPlanarYUV444_16(
    const PlaneRO<uint16_t>& src_y,
    const PlaneRO<uint16_t>& src_u,
    const PlaneRO<uint16_t>& src_v,
    const PlaneRO<uint16_t>* src_a,
    const PlaneRW<uint16_t>& dst_y,
    const PlaneRW<uint16_t>& dst_u,
    const PlaneRW<uint16_t>& dst_v,
    const PlaneRW<uint16_t>* dst_a,
    int width, int height, int /*opt*/)
{
    ProcessPlanarTriplet16(src_y, src_u, src_v, src_a, dst_y, dst_u, dst_v, dst_a,
                           width, height, true);
}

void ProcessPlane8(
    const PlaneRO<uint8_t>& src_p,
    const PlaneRW<uint8_t>& dst_p,
    int width, int height, int opt)
{
    if (width <= 0 || height <= 0) return;
    std::vector<uint32_t> src(size_t(width) * size_t(height));
    std::vector<uint32_t> dst(size_t(width) * 2 * size_t(height) * 2);

    for (int y = 0; y < height; ++y) {
        uint32_t* row = src.data() + ptrdiff_t(y) * width;
        const uint8_t* sp = src_p.ptr + ptrdiff_t(y) * src_p.stride;
        for (int x = 0; x < width; ++x)
            row[x] = uint32_t(sp[x]);
    }

    RunMMPXU32(src.data(), width, dst.data(), width * 2, width, height, true, opt);

    const int ow = width * 2;
    const int oh = height * 2;
    for (int y = 0; y < oh; ++y) {
        const uint32_t* s = dst.data() + ptrdiff_t(y) * ow;
        uint8_t* d = dst_p.ptr + ptrdiff_t(y) * dst_p.stride;
        for (int x = 0; x < ow; ++x)
            d[x] = uint8_t(s[x] & 0xFFu);
    }
}

void ProcessPlane16(
    const PlaneRO<uint16_t>& src_p,
    const PlaneRW<uint16_t>& dst_p,
    int width, int height, int /*opt*/)
{
    if (width <= 0 || height <= 0) return;
    auto fetch = [=](int x, int y) -> uint64_t {
        x = clamp_coord(x, width);
        y = clamp_coord(y, height);
        return uint64_t(src_p.ptr[ptrdiff_t(y) * src_p.stride + x]);
    };
    auto store = [=](int x, int y, uint64_t J, uint64_t K, uint64_t L, uint64_t M) {
        uint16_t* r0 = dst_p.ptr + ptrdiff_t(y * 2) * dst_p.stride + x * 2;
        uint16_t* r1 = r0 + dst_p.stride;
        r0[0] = uint16_t(J & 0xFFFFu);
        r0[1] = uint16_t(K & 0xFFFFu);
        r1[0] = uint16_t(L & 0xFFFFu);
        r1[1] = uint16_t(M & 0xFFFFu);
    };
    RunMMPXScalar<uint64_t>(width, height, fetch, [](uint64_t p) { return p + 1u; }, store);
}

void ProcessPackedBGR8(
    const uint8_t* src_b, ptrdiff_t src_stride_bytes,
    uint8_t* dst_b, ptrdiff_t dst_stride_bytes,
    int width, int height, int opt)
{
    if (width <= 0 || height <= 0) return;
    std::vector<uint32_t> src(size_t(width) * size_t(height));
    std::vector<uint32_t> dst(size_t(width) * 2 * size_t(height) * 2);

    for (int y = 0; y < height; ++y) {
        const uint8_t* p = src_b + ptrdiff_t(y) * src_stride_bytes;
        uint32_t* row = src.data() + ptrdiff_t(y) * width;
        for (int x = 0; x < width; ++x)
            row[x] = pack_u32(p[x * 3 + 2], p[x * 3 + 1], p[x * 3 + 0], 0xFFu);
    }

    RunMMPXU32(src.data(), width, dst.data(), width * 2, width, height, false, opt);

    const int ow = width * 2, oh = height * 2;
    for (int y = 0; y < oh; ++y) {
        const uint32_t* s = dst.data() + ptrdiff_t(y) * ow;
        uint8_t* d = dst_b + ptrdiff_t(y) * dst_stride_bytes;
        for (int x = 0; x < ow; ++x) {
            const uint32_t c = s[x];
            d[x * 3 + 0] = uint8_t((c >> 16) & 0xFFu);
            d[x * 3 + 1] = uint8_t((c >> 8)  & 0xFFu);
            d[x * 3 + 2] = uint8_t(c & 0xFFu);
        }
    }
}

void ProcessPackedBGRA8(
    const uint8_t* src_b, ptrdiff_t src_stride_bytes,
    uint8_t* dst_b, ptrdiff_t dst_stride_bytes,
    int width, int height, int opt)
{
    if (width <= 0 || height <= 0) return;
    std::vector<uint32_t> src(size_t(width) * size_t(height));
    std::vector<uint32_t> dst(size_t(width) * 2 * size_t(height) * 2);

    for (int y = 0; y < height; ++y) {
        const uint8_t* p = src_b + ptrdiff_t(y) * src_stride_bytes;
        uint32_t* row = src.data() + ptrdiff_t(y) * width;
        for (int x = 0; x < width; ++x)
            row[x] = pack_u32(p[x * 4 + 2], p[x * 4 + 1], p[x * 4 + 0], p[x * 4 + 3]);
    }

    RunMMPXU32(src.data(), width, dst.data(), width * 2, width, height, false, opt);

    const int ow = width * 2, oh = height * 2;
    for (int y = 0; y < oh; ++y) {
        const uint32_t* s = dst.data() + ptrdiff_t(y) * ow;
        uint8_t* d = dst_b + ptrdiff_t(y) * dst_stride_bytes;
        for (int x = 0; x < ow; ++x) {
            const uint32_t c = s[x];
            d[x * 4 + 0] = uint8_t((c >> 16) & 0xFFu);
            d[x * 4 + 1] = uint8_t((c >> 8)  & 0xFFu);
            d[x * 4 + 2] = uint8_t(c & 0xFFu);
            d[x * 4 + 3] = uint8_t((c >> 24) & 0xFFu);
        }
    }
}

void ProcessPackedBGR16(
    const uint8_t* src_b, ptrdiff_t src_stride_bytes,
    uint8_t* dst_b, ptrdiff_t dst_stride_bytes,
    int width, int height, int /*opt*/)
{
    if (width <= 0 || height <= 0) return;
    auto fetch = [=](int x, int y) -> uint64_t {
        x = clamp_coord(x, width);
        y = clamp_coord(y, height);
        const uint8_t* p = src_b + ptrdiff_t(y) * src_stride_bytes + x * 6;
        return pack_u64(read_u16_le(p + 4), read_u16_le(p + 2), read_u16_le(p + 0), 0xFFFFu);
    };
    auto write_px = [](uint8_t* p, uint64_t c) {
        write_u16_le(p + 0, uint16_t((c >> 32) & 0xFFFFu));
        write_u16_le(p + 2, uint16_t((c >> 16) & 0xFFFFu));
        write_u16_le(p + 4, uint16_t(c & 0xFFFFu));
    };
    auto store = [=](int x, int y, uint64_t J, uint64_t K, uint64_t L, uint64_t M) {
        uint8_t* row0 = dst_b + ptrdiff_t(y * 2) * dst_stride_bytes + x * 12;
        uint8_t* row1 = dst_b + ptrdiff_t(y * 2 + 1) * dst_stride_bytes + x * 12;
        write_px(row0 + 0, J);
        write_px(row0 + 6, K);
        write_px(row1 + 0, L);
        write_px(row1 + 6, M);
    };
    RunMMPXScalar<uint64_t>(width, height, fetch, [](uint64_t p) { return luma_rgb(p); }, store);
}

void ProcessPackedBGRA16(
    const uint8_t* src_b, ptrdiff_t src_stride_bytes,
    uint8_t* dst_b, ptrdiff_t dst_stride_bytes,
    int width, int height, int /*opt*/)
{
    if (width <= 0 || height <= 0) return;
    auto fetch = [=](int x, int y) -> uint64_t {
        x = clamp_coord(x, width);
        y = clamp_coord(y, height);
        const uint8_t* p = src_b + ptrdiff_t(y) * src_stride_bytes + x * 8;
        return pack_u64(read_u16_le(p + 4), read_u16_le(p + 2), read_u16_le(p + 0), read_u16_le(p + 6));
    };
    auto write_px = [](uint8_t* p, uint64_t c) {
        write_u16_le(p + 0, uint16_t((c >> 32) & 0xFFFFu));
        write_u16_le(p + 2, uint16_t((c >> 16) & 0xFFFFu));
        write_u16_le(p + 4, uint16_t(c & 0xFFFFu));
        write_u16_le(p + 6, uint16_t((c >> 48) & 0xFFFFu));
    };
    auto store = [=](int x, int y, uint64_t J, uint64_t K, uint64_t L, uint64_t M) {
        uint8_t* row0 = dst_b + ptrdiff_t(y * 2) * dst_stride_bytes + x * 16;
        uint8_t* row1 = dst_b + ptrdiff_t(y * 2 + 1) * dst_stride_bytes + x * 16;
        write_px(row0 + 0, J);
        write_px(row0 + 8, K);
        write_px(row1 + 0, L);
        write_px(row1 + 8, M);
    };
    RunMMPXScalar<uint64_t>(width, height, fetch, [](uint64_t p) { return luma_rgb(p); }, store);
}

} // namespace mmpx
