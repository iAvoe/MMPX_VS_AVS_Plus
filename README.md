# MMPX (AviSynth+ & VapourSynth Plugin)

Dual-host C++17 port of **MMPX** (Morgan McGuire & Mara Gagiu, 2020, MIT License) 2x pixel-art upscaling filter, transcribed from the ReShade 4 `MMPX.fx` shader.

A single compiled plugin binary exports both:
- **AviSynth+**: `AvisynthPluginInit3` -> `MMPX(clip, opt=0)`
- **VapourSynth API 4**: `VapourSynthPluginInit2` -> `core.mmpx.MMPX(clip, opt=0)`

## Supported Pixel Formats

- **AviSynth+**:
  - Packed RGB: `RGB24`, `RGB32`, `RGB48`, `RGB64`
  - Planar RGB/RGBA: 8–16 bit integer (`RGBP8`, `RGBAP8`, `RGBP10/12/14/16`, `RGBAP10/12/14/16`)
  - Direct Planar YUV/YUVA: 8–16 bit integer (`4:4:4` triplet mode with Y-as-luma; `4:2:2` / `4:2:0` per-plane mode)
  - Grayscale: `Y8`, `Y10`, `Y12`, `Y14`, `Y16`
- **VapourSynth**:
  - Constant-format 8–16 bit integer planar `RGB`, `YUV` (`4:4:4` triplet mode, `4:2:2`/`4:2:0` per-plane mode), and `Gray`

Note: VapourSynth's `_Alpha` frame property is removed on output because its dimensions no longer match the 2x upscaled frame.

## Parameters

- `opt` (int, default `0`): SIMD instruction level
  - `0`: auto-select best supported by CPU (`AVX2` > `AVX` > `C` on x86-64; `NEON` on ARM64)
  - `1`: scalar C reference
  - `2`: AVX (x86-64) / NEON (ARM64)
  - `3`: AVX2 (x86-64) / NEON (ARM64)

## Build

### Windows (MSVC)
Run `build.bat` (requires `meson` and `ninja` on `PATH` and Visual Studio C++ Build Tools).

### Meson + Ninja (Windows / Linux / macOS)
```bash
meson setup build
meson compile -C build
meson test -C build --print-errorlogs
```
