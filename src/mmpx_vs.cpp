// MMPX - VapourSynth API 4 front end
//
// Thin wrapper around mmpx_core. Supports constant 8-16 bit integer planar:
//   - RGB (RGB24, RGB30, RGB36, RGB42, RGB48)
//   - Direct YUV (4:4:4 triplet mode, 4:2:2 & 4:2:0 per-plane mode)
//   - Gray (GRAY8..GRAY16)
// Exports VapourSynthPluginInit2 with optional `opt` (0=auto, 1=C, 2=AVX, 3=AVX2).

#if !defined(MMPX_ENABLE_VS) || MMPX_ENABLE_VS

#include <VapourSynth4.h>
#include <VSHelper4.h>

#include "mmpx_core.h"

#include <new>
#include <string>

namespace {

struct MMPXData {
    VSNode* node = nullptr;
    VSVideoInfo outVi{};
    int opt = MMPX_OPT_AUTO;
};

const VSFrame* VS_CC MMPXGetFrame(
    int n, int activationReason, void* instanceData, void** frameData,
    VSFrameContext* frameCtx, VSCore* core, const VSAPI* vsapi)
{
    (void)frameData;
    auto* d = static_cast<MMPXData*>(instanceData);

    if (activationReason == arInitial) {
        vsapi->requestFrameFilter(n, d->node, frameCtx);
        return nullptr;
    }

    if (activationReason != arAllFramesReady) {
        return nullptr;
    }

    const VSFrame* src = vsapi->getFrameFilter(n, d->node, frameCtx);
    if (!src) {
        vsapi->setFilterError("MMPX: failed to retrieve input frame", frameCtx);
        return nullptr;
    }

    VSFrame* dst = vsapi->newVideoFrame(&d->outVi.format, d->outVi.width, d->outVi.height, src, core);
    if (!dst) {
        vsapi->freeFrame(src);
        vsapi->setFilterError("MMPX: failed to allocate output frame", frameCtx);
        return nullptr;
    }

    const VSVideoFormat& fmt = d->outVi.format;
    const bool is_8bit = (fmt.bytesPerSample == 1);
    const int src_w = d->outVi.width / 2;
    const int src_h = d->outVi.height / 2;

    if (fmt.colorFamily == cfRGB) {
        if (is_8bit) {
            mmpx::PlaneRO<uint8_t> sr{ vsapi->getReadPtr(src, 0), vsapi->getStride(src, 0) };
            mmpx::PlaneRO<uint8_t> sg{ vsapi->getReadPtr(src, 1), vsapi->getStride(src, 1) };
            mmpx::PlaneRO<uint8_t> sb{ vsapi->getReadPtr(src, 2), vsapi->getStride(src, 2) };
            mmpx::PlaneRW<uint8_t> dr{ vsapi->getWritePtr(dst, 0), vsapi->getStride(dst, 0) };
            mmpx::PlaneRW<uint8_t> dg{ vsapi->getWritePtr(dst, 1), vsapi->getStride(dst, 1) };
            mmpx::PlaneRW<uint8_t> db{ vsapi->getWritePtr(dst, 2), vsapi->getStride(dst, 2) };
            mmpx::ProcessPlanarRGB8(sr, sg, sb, nullptr, dr, dg, db, nullptr, src_w, src_h, d->opt);
        } else {
            mmpx::PlaneRO<uint16_t> sr{ reinterpret_cast<const uint16_t*>(vsapi->getReadPtr(src, 0)), vsapi->getStride(src, 0) >> 1 };
            mmpx::PlaneRO<uint16_t> sg{ reinterpret_cast<const uint16_t*>(vsapi->getReadPtr(src, 1)), vsapi->getStride(src, 1) >> 1 };
            mmpx::PlaneRO<uint16_t> sb{ reinterpret_cast<const uint16_t*>(vsapi->getReadPtr(src, 2)), vsapi->getStride(src, 2) >> 1 };
            mmpx::PlaneRW<uint16_t> dr{ reinterpret_cast<uint16_t*>(vsapi->getWritePtr(dst, 0)), vsapi->getStride(dst, 0) >> 1 };
            mmpx::PlaneRW<uint16_t> dg{ reinterpret_cast<uint16_t*>(vsapi->getWritePtr(dst, 1)), vsapi->getStride(dst, 1) >> 1 };
            mmpx::PlaneRW<uint16_t> db{ reinterpret_cast<uint16_t*>(vsapi->getWritePtr(dst, 2)), vsapi->getStride(dst, 2) >> 1 };
            mmpx::ProcessPlanarRGB16(sr, sg, sb, nullptr, dr, dg, db, nullptr, src_w, src_h, d->opt);
        }
    } else if (fmt.colorFamily == cfYUV && fmt.subSamplingW == 0 && fmt.subSamplingH == 0) {
        // Direct YUV444 triplet processing (zero conversion error, Y as luma).
        if (is_8bit) {
            mmpx::PlaneRO<uint8_t> sy{ vsapi->getReadPtr(src, 0), vsapi->getStride(src, 0) };
            mmpx::PlaneRO<uint8_t> su{ vsapi->getReadPtr(src, 1), vsapi->getStride(src, 1) };
            mmpx::PlaneRO<uint8_t> sv{ vsapi->getReadPtr(src, 2), vsapi->getStride(src, 2) };
            mmpx::PlaneRW<uint8_t> dy{ vsapi->getWritePtr(dst, 0), vsapi->getStride(dst, 0) };
            mmpx::PlaneRW<uint8_t> du{ vsapi->getWritePtr(dst, 1), vsapi->getStride(dst, 1) };
            mmpx::PlaneRW<uint8_t> dv{ vsapi->getWritePtr(dst, 2), vsapi->getStride(dst, 2) };
            mmpx::ProcessPlanarYUV444_8(sy, su, sv, nullptr, dy, du, dv, nullptr, src_w, src_h, d->opt);
        } else {
            mmpx::PlaneRO<uint16_t> sy{ reinterpret_cast<const uint16_t*>(vsapi->getReadPtr(src, 0)), vsapi->getStride(src, 0) >> 1 };
            mmpx::PlaneRO<uint16_t> su{ reinterpret_cast<const uint16_t*>(vsapi->getReadPtr(src, 1)), vsapi->getStride(src, 1) >> 1 };
            mmpx::PlaneRO<uint16_t> sv{ reinterpret_cast<const uint16_t*>(vsapi->getReadPtr(src, 2)), vsapi->getStride(src, 2) >> 1 };
            mmpx::PlaneRW<uint16_t> dy{ reinterpret_cast<uint16_t*>(vsapi->getWritePtr(dst, 0)), vsapi->getStride(dst, 0) >> 1 };
            mmpx::PlaneRW<uint16_t> du{ reinterpret_cast<uint16_t*>(vsapi->getWritePtr(dst, 1)), vsapi->getStride(dst, 1) >> 1 };
            mmpx::PlaneRW<uint16_t> dv{ reinterpret_cast<uint16_t*>(vsapi->getWritePtr(dst, 2)), vsapi->getStride(dst, 2) >> 1 };
            mmpx::ProcessPlanarYUV444_16(sy, su, sv, nullptr, dy, du, dv, nullptr, src_w, src_h, d->opt);
        }
    } else {
        // Subsampled YUV (4:2:2 / 4:2:0) or Grayscale: process each plane directly.
        for (int p = 0; p < fmt.numPlanes; ++p) {
            const int pw = vsapi->getFrameWidth(src, p);
            const int ph = vsapi->getFrameHeight(src, p);
            if (is_8bit) {
                mmpx::PlaneRO<uint8_t> sp{ vsapi->getReadPtr(src, p), vsapi->getStride(src, p) };
                mmpx::PlaneRW<uint8_t> dp{ vsapi->getWritePtr(dst, p), vsapi->getStride(dst, p) };
                mmpx::ProcessPlane8(sp, dp, pw, ph, d->opt);
            } else {
                mmpx::PlaneRO<uint16_t> sp{ reinterpret_cast<const uint16_t*>(vsapi->getReadPtr(src, p)), vsapi->getStride(src, p) >> 1 };
                mmpx::PlaneRW<uint16_t> dp{ reinterpret_cast<uint16_t*>(vsapi->getWritePtr(dst, p)), vsapi->getStride(dst, p) >> 1 };
                mmpx::ProcessPlane16(sp, dp, pw, ph, d->opt);
            }
        }
    }

    // Remove _Alpha if copied from src, because its dimensions no longer match
    // the 2x upscaled output frame.
    if (VSMap* props = vsapi->getFramePropertiesRW(dst)) {
        vsapi->mapDeleteKey(props, "_Alpha");
    }

    vsapi->freeFrame(src);
    return dst;
}

void VS_CC MMPXFree(void* instanceData, VSCore* core, const VSAPI* vsapi) {
    (void)core;
    auto* d = static_cast<MMPXData*>(instanceData);
    if (d) {
        if (d->node) vsapi->freeNode(d->node);
        delete d;
    }
}

void VS_CC MMPXCreate(const VSMap* in, VSMap* out, void* userData,
                      VSCore* core, const VSAPI* vsapi)
{
    (void)userData;
    VSNode* node = vsapi->mapGetNode(in, "clip", 0, nullptr);
    if (!node) {
        vsapi->mapSetError(out, "MMPX: missing input clip");
        return;
    }

    int err = 0;
    int opt = static_cast<int>(vsapi->mapGetInt(in, "opt", 0, &err));
    if (err) opt = MMPX_OPT_AUTO;
    if (opt < MMPX_OPT_AUTO || opt > MMPX_OPT_AVX2) {
        vsapi->freeNode(node);
        vsapi->mapSetError(out, "MMPX: opt must be 0 (auto), 1 (C), 2 (AVX), or 3 (AVX2)");
        return;
    }

    const VSVideoInfo* vi = vsapi->getVideoInfo(node);
    if (!vsh::isConstantVideoFormat(vi)) {
        vsapi->freeNode(node);
        vsapi->mapSetError(out, "MMPX: input clip must have a constant format and dimensions");
        return;
    }

    const VSVideoFormat& fmt = vi->format;
    const bool bits_ok = fmt.sampleType == stInteger &&
                         fmt.bitsPerSample >= 8 && fmt.bitsPerSample <= 16;
    const bool family_ok = (fmt.colorFamily == cfRGB) ||
                           (fmt.colorFamily == cfYUV) ||
                           (fmt.colorFamily == cfGray);

    if (!bits_ok || !family_ok) {
        vsapi->freeNode(node);
        vsapi->mapSetError(out, "MMPX: only constant 8-16 bit integer RGB, YUV, and Gray clips are supported");
        return;
    }

    if (vi->width <= 0 || vi->height <= 0) {
        vsapi->freeNode(node);
        vsapi->mapSetError(out, "MMPX: input clip must have positive dimensions");
        return;
    }

    MMPXData* d = new (std::nothrow) MMPXData();
    if (!d) {
        vsapi->freeNode(node);
        vsapi->mapSetError(out, "MMPX: out of memory");
        return;
    }

    d->node = node;
    d->opt = opt;
    d->outVi = *vi;
    d->outVi.width *= 2;
    d->outVi.height *= 2;

    VSFilterDependency deps[] = { { d->node, rpStrictSpatial } };
    vsapi->createVideoFilter(
        out, "MMPX", &d->outVi, MMPXGetFrame, MMPXFree,
        fmParallel, deps, 1, d, core);
}

} // namespace

// ---------------------------------------------------------------------------
// Plugin entry point
// ---------------------------------------------------------------------------

VS_EXTERNAL_API(void) VapourSynthPluginInit2(VSPlugin* plugin, const VSPLUGINAPI* vspapi)
{
    vspapi->configPlugin(
        "mmpx.MMPX",
        "mmpx",
        "MMPX - 2x pixel-art upscaling filter (RGB, direct YUV, Gray; AVX2/AVX/NEON)",
        VS_MAKE_VERSION(0, 1),
        VAPOURSYNTH_API_VERSION,
        0,
        plugin);

    vspapi->registerFunction(
        "MMPX",
        "clip:vnode;opt:int:opt;",
        "clip:vnode;",
        MMPXCreate,
        nullptr,
        plugin);
}

#endif // MMPX_ENABLE_VS
