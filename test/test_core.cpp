#include "mmpx_core.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>

namespace {

inline uint32_t abgr8(uint8_t r, uint8_t g, uint8_t b, uint8_t a = 255) {
    return (uint32_t(a) << 24) | (uint32_t(b) << 16) | (uint32_t(g) << 8) | r;
}

inline uint8_t ch_r(uint32_t c) { return uint8_t(c & 0xFFu); }
inline uint8_t ch_g(uint32_t c) { return uint8_t((c >> 8) & 0xFFu); }
inline uint8_t ch_b(uint32_t c) { return uint8_t((c >> 16) & 0xFFu); }
inline uint8_t ch_a(uint32_t c) { return uint8_t((c >> 24) & 0xFFu); }

int failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        fprintf(stderr, "FAIL: %s\n", msg);
        ++failures;
    }
}

void test_constant_frame() {
    const int w = 32, h = 16;
    const uint32_t fill = abgr8(42, 128, 200, 255);
    std::vector<uint32_t> src(w * h, fill);

    for (int opt = MMPX_OPT_C; opt <= MMPX_OPT_AVX2; ++opt) {
        std::vector<uint32_t> dst(w * 2 * h * 2, 0);
        mmpx::ProcessABGR8(src.data(), w, dst.data(), w * 2, w, h, opt);
        for (uint32_t p : dst) {
            if (p != fill) {
                check(false, "constant frame must remain unchanged across SIMD levels");
                return;
            }
        }
    }
}

void test_tiny_frames() {
    for (int h = 1; h <= 4; ++h) {
        for (int w = 1; w <= 12; ++w) {
            std::vector<uint32_t> src(w * h);
            for (int i = 0; i < w * h; ++i)
                src[i] = abgr8(uint8_t(i * 37), uint8_t(i * 71), uint8_t(i * 113), 255);
            std::vector<uint32_t> ref(w * 2 * h * 2, 0);
            mmpx::ProcessABGR8(src.data(), w, ref.data(), w * 2, w, h, MMPX_OPT_C);

            for (int opt : { MMPX_OPT_AVX, MMPX_OPT_AVX2, MMPX_OPT_AUTO }) {
                std::vector<uint32_t> dst(w * 2 * h * 2, 0);
                mmpx::ProcessABGR8(src.data(), w, dst.data(), w * 2, w, h, opt);
                if (dst != ref) {
                    check(false, "tiny frame SIMD output must match scalar C reference");
                    return;
                }
            }
        }
    }
}

void test_diagonal_1to1_slope() {
    const int w = 16, h = 16;
    const uint32_t W = abgr8(255, 255, 255, 255);
    const uint32_t K = abgr8(0, 0, 0, 255);

    std::vector<uint32_t> src(w * h, W);
    for (int i = 0; i < w; ++i) src[i * w + i] = K;

    std::vector<uint32_t> ref(w * 2 * h * 2, 0);
    mmpx::ProcessABGR8(src.data(), w, ref.data(), w * 2, w, h, MMPX_OPT_C);

    // At pixel (3,2): E=W, A=K, D=K, H=K, B=W, F=W, G=W, I=W.
    // Rule 3 (H==D && H!=F && H!=B) smooths the bottom-left subpixel L to K.
    const uint32_t* row_y2 = ref.data() + (2 * 2 + 1) * (w * 2);
    check(row_y2[3 * 2 + 0] == K, "1:1 diagonal corner pixel (3,2).L should be smoothed to K");

    for (int opt : { MMPX_OPT_AVX, MMPX_OPT_AVX2, MMPX_OPT_AUTO }) {
        std::vector<uint32_t> dst(w * 2 * h * 2, 0);
        mmpx::ProcessABGR8(src.data(), w, dst.data(), w * 2, w, h, opt);
        check(dst == ref, "diagonal 1:1 slope SIMD must match scalar C bit-for-bit");
    }
}

void test_simd_and_yuv_equivalence() {
    const int w = 37, h = 23; // odd dimensions to exercise scalar tails
    std::vector<uint32_t> src(w * h);
    uint32_t state = 0x12345678u;
    const uint32_t palette[4] = {
        abgr8(0, 0, 0, 255),
        abgr8(255, 255, 255, 255),
        abgr8(220, 40, 30, 255),
        abgr8(20, 140, 240, 255),
    };
    for (int i = 0; i < w * h; ++i) {
        state = state * 1664525u + 1013904223u;
        src[i] = palette[(state >> 28) & 3];
    }

    // Scalar C reference
    std::vector<uint32_t> ref(w * 2 * h * 2, 0);
    mmpx::ProcessABGR8(src.data(), w, ref.data(), w * 2, w, h, MMPX_OPT_C);

    // Every SIMD level must match scalar C bit-for-bit
    for (int opt : { MMPX_OPT_AVX, MMPX_OPT_AVX2, MMPX_OPT_AUTO }) {
        std::vector<uint32_t> got(w * 2 * h * 2, 0);
        mmpx::ProcessABGR8(src.data(), w, got.data(), w * 2, w, h, opt);
        check(got == ref, "ABGR8 SIMD mismatch vs scalar C");
    }

    const int ow = w * 2, oh = h * 2;
    std::vector<uint8_t> sr(w * h), sg(w * h), sb(w * h), sa(w * h);
    for (int i = 0; i < w * h; ++i) {
        sr[i] = ch_r(src[i]);
        sg[i] = ch_g(src[i]);
        sb[i] = ch_b(src[i]);
        sa[i] = ch_a(src[i]);
    }

    // Planar RGB8 (auto SIMD) vs reference
    std::vector<uint8_t> dr(ow * oh), dg(ow * oh), db(ow * oh), da(ow * oh);
    mmpx::PlaneRO<uint8_t> p_sr{sr.data(), w}, p_sg{sg.data(), w}, p_sb{sb.data(), w}, p_sa{sa.data(), w};
    mmpx::PlaneRW<uint8_t> p_dr{dr.data(), ow}, p_dg{dg.data(), ow}, p_db{db.data(), ow}, p_da{da.data(), ow};
    mmpx::ProcessPlanarRGB8(p_sr, p_sg, p_sb, &p_sa, p_dr, p_dg, p_db, &p_da, w, h, MMPX_OPT_AUTO);
    for (int i = 0; i < ow * oh; ++i) {
        if (abgr8(dr[i], dg[i], db[i], da[i]) != ref[i]) {
            check(false, "PlanarRGB8 mismatch vs scalar reference");
            break;
        }
    }

    // Direct YUV444 8-bit: AVX2/AVX vs scalar C
    std::vector<uint8_t> dy_c(ow * oh), du_c(ow * oh), dv_c(ow * oh);
    std::vector<uint8_t> dy_s(ow * oh), du_s(ow * oh), dv_s(ow * oh);
    mmpx::PlaneRW<uint8_t> p_dyc{dy_c.data(), ow}, p_duc{du_c.data(), ow}, p_dvc{dv_c.data(), ow};
    mmpx::PlaneRW<uint8_t> p_dys{dy_s.data(), ow}, p_dus{du_s.data(), ow}, p_dvs{dv_s.data(), ow};
    mmpx::ProcessPlanarYUV444_8(p_sr, p_sg, p_sb, nullptr, p_dyc, p_duc, p_dvc, nullptr, w, h, MMPX_OPT_C);
    mmpx::ProcessPlanarYUV444_8(p_sr, p_sg, p_sb, nullptr, p_dys, p_dus, p_dvs, nullptr, w, h, MMPX_OPT_AUTO);
    check(dy_c == dy_s && du_c == du_s && dv_c == dv_s, "YUV444_8 SIMD mismatch vs scalar C");

    // Direct YUV444 16-bit vs 8-bit
    std::vector<uint16_t> sr16(w * h), sg16(w * h), sb16(w * h);
    for (int i = 0; i < w * h; ++i) {
        sr16[i] = uint16_t(sr[i]) * 257u;
        sg16[i] = uint16_t(sg[i]) * 257u;
        sb16[i] = uint16_t(sb[i]) * 257u;
    }
    std::vector<uint16_t> dy16(ow * oh), du16(ow * oh), dv16(ow * oh);
    mmpx::PlaneRO<uint16_t> p_sr16{sr16.data(), w}, p_sg16{sg16.data(), w}, p_sb16{sb16.data(), w};
    mmpx::PlaneRW<uint16_t> p_dy16{dy16.data(), ow}, p_du16{du16.data(), ow}, p_dv16{dv16.data(), ow};
    mmpx::ProcessPlanarYUV444_16(p_sr16, p_sg16, p_sb16, nullptr, p_dy16, p_du16, p_dv16, nullptr, w, h);
    for (int i = 0; i < ow * oh; ++i) {
        if (dy16[i] / 257u != dy_c[i] || du16[i] / 257u != du_c[i] || dv16[i] / 257u != dv_c[i]) {
            check(false, "YUV444_16 mismatch vs YUV444_8");
            break;
        }
    }

    // Single-plane (YUV422/420/Gray): 8-bit SIMD vs C & 16-bit vs 8-bit
    std::vector<uint8_t> pl_c(ow * oh), pl_s(ow * oh);
    mmpx::PlaneRW<uint8_t> p_plc{pl_c.data(), ow}, p_pls{pl_s.data(), ow};
    mmpx::ProcessPlane8(p_sr, p_plc, w, h, MMPX_OPT_C);
    mmpx::ProcessPlane8(p_sr, p_pls, w, h, MMPX_OPT_AUTO);
    check(pl_c == pl_s, "ProcessPlane8 SIMD mismatch vs scalar C");

    std::vector<uint16_t> pl16(ow * oh);
    mmpx::PlaneRW<uint16_t> p_pl16{pl16.data(), ow};
    mmpx::ProcessPlane16(p_sr16, p_pl16, w, h);
    for (int i = 0; i < ow * oh; ++i) {
        if (pl16[i] / 257u != pl_c[i]) {
            check(false, "ProcessPlane16 mismatch vs ProcessPlane8");
            break;
        }
    }
}

} // namespace

int main() {
    printf("Active SIMD backend (auto): %s\n", mmpx::ActiveSimdName(MMPX_OPT_AUTO));
    test_constant_frame();
    test_tiny_frames();
    test_diagonal_1to1_slope();
    test_simd_and_yuv_equivalence();

    if (failures > 0) {
        fprintf(stderr, "MMPX core tests FAILED (%d failures)\n", failures);
        return 1;
    }
    printf("MMPX core tests PASSED\n");
    return 0;
}
