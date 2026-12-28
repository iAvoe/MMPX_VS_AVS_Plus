// MMPX - AviSynth+ front end
//
// Thin wrapper around mmpx_core. Supports:
//   - Planar RGB/RGBA (8/10/12/14/16-bit integer)
//   - Packed RGB24, RGB32, RGB48, RGB64
//   - Direct Planar YUV/YUVA (4:4:4 triplet mode, 4:2:2 & 4:2:0 per-plane mode,
//     8/10/12/14/16-bit integer)
//   - Grayscale Y (8/10/12/14/16-bit integer)
// Exports AvisynthPluginInit3 with optional `opt` (0=auto, 1=C, 2=AVX, 3=AVX2).

#if !defined(MMPX_ENABLE_AVS) || MMPX_ENABLE_AVS

#include "avisynth.h"
#include "mmpx_core.h"

#include <stdint.h>

class MMPXFilter : public GenericVideoFilter {
    int opt;
    bool has_frame_props;

public:
    MMPXFilter(PClip _child, int _opt, IScriptEnvironment* env)
        : GenericVideoFilter(_child), opt(_opt), has_frame_props(false)
    {
        if (vi.width <= 0 || vi.height <= 0)
            env->ThrowError("MMPX: input clip must have positive dimensions");

        if (opt < MMPX_OPT_AUTO || opt > MMPX_OPT_AVX2)
            env->ThrowError("MMPX: opt must be 0 (auto), 1 (C), 2 (AVX), or 3 (AVX2)");

        const int bits = vi.BitsPerComponent();
        const bool bits_ok = (bits >= 8 && bits <= 16);

        const bool is_planar_rgb = (vi.IsPlanarRGB() || vi.IsPlanarRGBA()) && bits_ok;
        const bool is_packed_rgb = vi.IsRGB24() || vi.IsRGB32() || vi.IsRGB48() || vi.IsRGB64();
        const bool is_planar_yuv = vi.IsPlanar() && vi.IsYUV() && bits_ok &&
                                   (vi.Is444() || vi.Is422() || vi.Is420());
        const bool is_gray = vi.IsY() && bits_ok;

        if (!is_planar_rgb && !is_packed_rgb && !is_planar_yuv && !is_gray) {
            env->ThrowError(
                "MMPX: unsupported pixel format. Supported formats are "
                "RGB24/32/48/64, planar RGB/RGBA (8-16 bit), "
                "planar YUV/YUVA 4:4:4/4:2:2/4:2:0 (8-16 bit), and Y (8-16 bit).");
        }

        try {
            has_frame_props = env->FunctionExists("propCopy");
        } catch (...) {
            has_frame_props = false;
        }

        vi.width *= 2;
        vi.height *= 2;
    }

    ~MMPXFilter() override = default;

    PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment* env) override {
        PVideoFrame src = child->GetFrame(n, env);
        PVideoFrame dst = env->NewVideoFrame(vi);

        const int src_w = vi.width / 2;
        const int src_h = vi.height / 2;
        const bool is_8bit = (vi.BitsPerComponent() == 8);

        if (vi.IsPlanarRGB() || vi.IsPlanarRGBA()) {
            const bool has_alpha = vi.IsPlanarRGBA();
            if (is_8bit) {
                mmpx::PlaneRO<uint8_t> sr{ src->GetReadPtr(PLANAR_R), src->GetPitch(PLANAR_R) };
                mmpx::PlaneRO<uint8_t> sg{ src->GetReadPtr(PLANAR_G), src->GetPitch(PLANAR_G) };
                mmpx::PlaneRO<uint8_t> sb{ src->GetReadPtr(PLANAR_B), src->GetPitch(PLANAR_B) };
                mmpx::PlaneRW<uint8_t> dr{ dst->GetWritePtr(PLANAR_R), dst->GetPitch(PLANAR_R) };
                mmpx::PlaneRW<uint8_t> dg{ dst->GetWritePtr(PLANAR_G), dst->GetPitch(PLANAR_G) };
                mmpx::PlaneRW<uint8_t> db{ dst->GetWritePtr(PLANAR_B), dst->GetPitch(PLANAR_B) };
                if (has_alpha) {
                    mmpx::PlaneRO<uint8_t> sa{ src->GetReadPtr(PLANAR_A), src->GetPitch(PLANAR_A) };
                    mmpx::PlaneRW<uint8_t> da{ dst->GetWritePtr(PLANAR_A), dst->GetPitch(PLANAR_A) };
                    mmpx::ProcessPlanarRGB8(sr, sg, sb, &sa, dr, dg, db, &da, src_w, src_h, opt);
                } else {
                    mmpx::ProcessPlanarRGB8(sr, sg, sb, nullptr, dr, dg, db, nullptr, src_w, src_h, opt);
                }
            } else {
                mmpx::PlaneRO<uint16_t> sr{ reinterpret_cast<const uint16_t*>(src->GetReadPtr(PLANAR_R)), src->GetPitch(PLANAR_R) >> 1 };
                mmpx::PlaneRO<uint16_t> sg{ reinterpret_cast<const uint16_t*>(src->GetReadPtr(PLANAR_G)), src->GetPitch(PLANAR_G) >> 1 };
                mmpx::PlaneRO<uint16_t> sb{ reinterpret_cast<const uint16_t*>(src->GetReadPtr(PLANAR_B)), src->GetPitch(PLANAR_B) >> 1 };
                mmpx::PlaneRW<uint16_t> dr{ reinterpret_cast<uint16_t*>(dst->GetWritePtr(PLANAR_R)), dst->GetPitch(PLANAR_R) >> 1 };
                mmpx::PlaneRW<uint16_t> dg{ reinterpret_cast<uint16_t*>(dst->GetWritePtr(PLANAR_G)), dst->GetPitch(PLANAR_G) >> 1 };
                mmpx::PlaneRW<uint16_t> db{ reinterpret_cast<uint16_t*>(dst->GetWritePtr(PLANAR_B)), dst->GetPitch(PLANAR_B) >> 1 };
                if (has_alpha) {
                    mmpx::PlaneRO<uint16_t> sa{ reinterpret_cast<const uint16_t*>(src->GetReadPtr(PLANAR_A)), src->GetPitch(PLANAR_A) >> 1 };
                    mmpx::PlaneRW<uint16_t> da{ reinterpret_cast<uint16_t*>(dst->GetWritePtr(PLANAR_A)), dst->GetPitch(PLANAR_A) >> 1 };
                    mmpx::ProcessPlanarRGB16(sr, sg, sb, &sa, dr, dg, db, &da, src_w, src_h, opt);
                } else {
                    mmpx::ProcessPlanarRGB16(sr, sg, sb, nullptr, dr, dg, db, nullptr, src_w, src_h, opt);
                }
            }
        } else if (vi.IsPlanar() && vi.IsYUV()) {
            const bool has_alpha = vi.IsYUVA();
            if (vi.Is444()) {
                // Direct YUV444 triplet processing (zero conversion error, Y as luma).
                if (is_8bit) {
                    mmpx::PlaneRO<uint8_t> sy{ src->GetReadPtr(PLANAR_Y), src->GetPitch(PLANAR_Y) };
                    mmpx::PlaneRO<uint8_t> su{ src->GetReadPtr(PLANAR_U), src->GetPitch(PLANAR_U) };
                    mmpx::PlaneRO<uint8_t> sv{ src->GetReadPtr(PLANAR_V), src->GetPitch(PLANAR_V) };
                    mmpx::PlaneRW<uint8_t> dy{ dst->GetWritePtr(PLANAR_Y), dst->GetPitch(PLANAR_Y) };
                    mmpx::PlaneRW<uint8_t> du{ dst->GetWritePtr(PLANAR_U), dst->GetPitch(PLANAR_U) };
                    mmpx::PlaneRW<uint8_t> dv{ dst->GetWritePtr(PLANAR_V), dst->GetPitch(PLANAR_V) };
                    if (has_alpha) {
                        mmpx::PlaneRO<uint8_t> sa{ src->GetReadPtr(PLANAR_A), src->GetPitch(PLANAR_A) };
                        mmpx::PlaneRW<uint8_t> da{ dst->GetWritePtr(PLANAR_A), dst->GetPitch(PLANAR_A) };
                        mmpx::ProcessPlanarYUV444_8(sy, su, sv, &sa, dy, du, dv, &da, src_w, src_h, opt);
                    } else {
                        mmpx::ProcessPlanarYUV444_8(sy, su, sv, nullptr, dy, du, dv, nullptr, src_w, src_h, opt);
                    }
                } else {
                    mmpx::PlaneRO<uint16_t> sy{ reinterpret_cast<const uint16_t*>(src->GetReadPtr(PLANAR_Y)), src->GetPitch(PLANAR_Y) >> 1 };
                    mmpx::PlaneRO<uint16_t> su{ reinterpret_cast<const uint16_t*>(src->GetReadPtr(PLANAR_U)), src->GetPitch(PLANAR_U) >> 1 };
                    mmpx::PlaneRO<uint16_t> sv{ reinterpret_cast<const uint16_t*>(src->GetReadPtr(PLANAR_V)), src->GetPitch(PLANAR_V) >> 1 };
                    mmpx::PlaneRW<uint16_t> dy{ reinterpret_cast<uint16_t*>(dst->GetWritePtr(PLANAR_Y)), dst->GetPitch(PLANAR_Y) >> 1 };
                    mmpx::PlaneRW<uint16_t> du{ reinterpret_cast<uint16_t*>(dst->GetWritePtr(PLANAR_U)), dst->GetPitch(PLANAR_U) >> 1 };
                    mmpx::PlaneRW<uint16_t> dv{ reinterpret_cast<uint16_t*>(dst->GetWritePtr(PLANAR_V)), dst->GetPitch(PLANAR_V) >> 1 };
                    if (has_alpha) {
                        mmpx::PlaneRO<uint16_t> sa{ reinterpret_cast<const uint16_t*>(src->GetReadPtr(PLANAR_A)), src->GetPitch(PLANAR_A) >> 1 };
                        mmpx::PlaneRW<uint16_t> da{ reinterpret_cast<uint16_t*>(dst->GetWritePtr(PLANAR_A)), dst->GetPitch(PLANAR_A) >> 1 };
                        mmpx::ProcessPlanarYUV444_16(sy, su, sv, &sa, dy, du, dv, &da, src_w, src_h, opt);
                    } else {
                        mmpx::ProcessPlanarYUV444_16(sy, su, sv, nullptr, dy, du, dv, nullptr, src_w, src_h, opt);
                    }
                }
            } else {
                // Subsampled YUV (4:2:2 / 4:2:0): process each plane directly.
                const int planes[4] = { PLANAR_Y, PLANAR_U, PLANAR_V, PLANAR_A };
                const int num_planes = has_alpha ? 4 : 3;
                for (int i = 0; i < num_planes; ++i) {
                    const int p = planes[i];
                    const int pw = dst->GetRowSize(p) / (is_8bit ? 2 : 4);
                    const int ph = dst->GetHeight(p) / 2;
                    if (is_8bit) {
                        mmpx::PlaneRO<uint8_t> sp{ src->GetReadPtr(p), src->GetPitch(p) };
                        mmpx::PlaneRW<uint8_t> dp{ dst->GetWritePtr(p), dst->GetPitch(p) };
                        mmpx::ProcessPlane8(sp, dp, pw, ph, opt);
                    } else {
                        mmpx::PlaneRO<uint16_t> sp{ reinterpret_cast<const uint16_t*>(src->GetReadPtr(p)), src->GetPitch(p) >> 1 };
                        mmpx::PlaneRW<uint16_t> dp{ reinterpret_cast<uint16_t*>(dst->GetWritePtr(p)), dst->GetPitch(p) >> 1 };
                        mmpx::ProcessPlane16(sp, dp, pw, ph, opt);
                    }
                }
            }
        } else if (vi.IsY()) {
            if (is_8bit) {
                mmpx::PlaneRO<uint8_t> sp{ src->GetReadPtr(PLANAR_Y), src->GetPitch(PLANAR_Y) };
                mmpx::PlaneRW<uint8_t> dp{ dst->GetWritePtr(PLANAR_Y), dst->GetPitch(PLANAR_Y) };
                mmpx::ProcessPlane8(sp, dp, src_w, src_h, opt);
            } else {
                mmpx::PlaneRO<uint16_t> sp{ reinterpret_cast<const uint16_t*>(src->GetReadPtr(PLANAR_Y)), src->GetPitch(PLANAR_Y) >> 1 };
                mmpx::PlaneRW<uint16_t> dp{ reinterpret_cast<uint16_t*>(dst->GetWritePtr(PLANAR_Y)), dst->GetPitch(PLANAR_Y) >> 1 };
                mmpx::ProcessPlane16(sp, dp, src_w, src_h, opt);
            }
        } else {
            // Packed RGB (bottom-up buffer; MMPX is vertically symmetric).
            const uint8_t* sp = src->GetReadPtr();
            uint8_t* dp = dst->GetWritePtr();
            const ptrdiff_t s_pitch = src->GetPitch();
            const ptrdiff_t d_pitch = dst->GetPitch();

            if (vi.IsRGB24()) {
                mmpx::ProcessPackedBGR8(sp, s_pitch, dp, d_pitch, src_w, src_h, opt);
            } else if (vi.IsRGB32()) {
                mmpx::ProcessPackedBGRA8(sp, s_pitch, dp, d_pitch, src_w, src_h, opt);
            } else if (vi.IsRGB48()) {
                mmpx::ProcessPackedBGR16(sp, s_pitch, dp, d_pitch, src_w, src_h, opt);
            } else if (vi.IsRGB64()) {
                mmpx::ProcessPackedBGRA16(sp, s_pitch, dp, d_pitch, src_w, src_h, opt);
            }
        }

        if (has_frame_props) {
            env->copyFrameProps(src, dst);
        }
        return dst;
    }

    int __stdcall SetCacheHints(int cachehints, int frame_range) override {
        if (cachehints == CACHE_GET_MTMODE)
            return MT_NICE_FILTER;
        return GenericVideoFilter::SetCacheHints(cachehints, frame_range);
    }

    static AVSValue __cdecl Create(AVSValue args, void* user_data, IScriptEnvironment* env) {
        (void)user_data;
        const int opt = args[1].AsInt(MMPX_OPT_AUTO);
        return new MMPXFilter(args[0].AsClip(), opt, env);
    }
};

/* ---------------- plugin entry (AviSynth+ v3) ---------------- */
const AVS_Linkage* AVS_linkage = nullptr;

#ifdef _WIN32
#define MMPX_AVS_EXPORT extern "C" __declspec(dllexport)
#else
#define MMPX_AVS_EXPORT extern "C" __attribute__((visibility("default")))
#endif

MMPX_AVS_EXPORT const char* __stdcall
AvisynthPluginInit3(IScriptEnvironment* env, const AVS_Linkage* const vectors)
{
    AVS_linkage = vectors;
    env->AddFunction("MMPX", "c[opt]i", MMPXFilter::Create, nullptr);
    return "'MMPX' 2x pixel-art upscaling filter (RGB/RGBA, direct YUV/YUVA, Gray; AVX2/AVX/NEON)";
}

#endif // MMPX_ENABLE_AVS
