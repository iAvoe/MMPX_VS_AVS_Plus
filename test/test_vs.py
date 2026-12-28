#!/usr/bin/env python3
"""Functional tests for the MMPX VapourSynth plugin (API 4); run in CI on every platform.

Usage: python test/test_vs.py [path/to/MMPX plugin]

Without an argument the plugin is expected to be autoloaded (e.g. from the installed wheel).
Every SIMD level (opt=2, 3 and the default) has to return the frames of the scalar code (opt=1).
MMPX is a 2x upscaler: the output keeps the input format and doubles width and height.
"""
import hashlib
import sys

import vapoursynth as vs

core = vs.core
FAILURES = []
W, H, LENGTH = 70, 46, 3


def check(cond, msg):
    if not cond:
        FAILURES.append(msg)
        print("FAIL: " + msg)
        return
    print("ok  ", msg)


def expect_error(fn, msg, contains):
    try:
        fn()
    except vs.Error as e:
        check(contains in str(e), "%s (%s)" % (msg, str(e).strip().splitlines()[-1]))
    else:
        check(False, "no error raised: " + msg)


def source(fmt):
    """Deterministic noise in every plane, full code range of the format."""
    clip = core.std.BlankClip(format=fmt, width=W, height=H, length=LENGTH)
    peak = (1 << clip.format.bits_per_sample) - 1

    def fill(n, f):
        out = f.copy()
        state = 0x2545F491 + n * 7919
        for p in range(out.format.num_planes):
            plane = out[p]
            for y in range(plane.shape[0]):
                for x in range(plane.shape[1]):
                    state = (state * 1103515245 + 12345) & 0x7FFFFFFF
                    plane[y, x] = (state >> 8) & peak
        return out

    return core.std.ModifyFrame(clip, clip, fill)


def digest(clip):
    h = hashlib.md5()
    for f in clip.frames():
        for p in range(f.format.num_planes):
            h.update(bytes(f[p]))
    return h.hexdigest()


def main():
    if len(sys.argv) > 1:
        core.std.LoadPlugin(sys.argv[1])
    check(hasattr(core, "mmpx"), "plugin loaded (namespace mmpx)")
    if FAILURES:
        return 1
    mmpx = core.mmpx.MMPX

    # Planar RGB (triplet mode), direct YUV 4:4:4, subsampled YUV and Gray (per-plane mode),
    # 8-bit and 16-bit integers each.
    formats = [
        vs.RGB24, vs.RGB48,
        vs.YUV444P8, vs.YUV444P10, vs.YUV444P16,
        vs.YUV420P8, vs.YUV420P10, vs.YUV422P10,
        vs.GRAY8, vs.GRAY16,
    ]
    for fmt in formats:
        src = source(fmt)
        name = src.format.name
        ref = mmpx(src, opt=1)
        check(ref.format.id == src.format.id, "%s: format unchanged" % name)
        check(ref.width == 2 * W and ref.height == 2 * H, "%s: output is 2x the input" % name)
        check(ref.num_frames == LENGTH, "%s: frame count unchanged" % name)
        want = digest(ref)
        check(want != digest(src), "%s: the filter changes the picture" % name)
        for opt in (0, 2, 3):
            check(digest(mmpx(src, opt=opt)) == want,
                  "%s: opt=%d equals the scalar code" % (name, opt))

    src = source(vs.YUV420P10)
    expect_error(lambda: mmpx(src, opt=4), "opt=4 is rejected", "opt must be")
    expect_error(lambda: mmpx(src, opt=-1), "opt=-1 is rejected", "opt must be")
    expect_error(lambda: mmpx(source(vs.YUV444PS)), "float is rejected", "8-16 bit integer")
    expect_error(lambda: mmpx(source(vs.GRAYH)), "half-float is rejected", "8-16 bit integer")

    print("%d failure(s)" % len(FAILURES))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())