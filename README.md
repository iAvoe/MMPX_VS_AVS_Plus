# MMPX (AviSynth+ & VapourSynth Plugin)

Dual-host C++17 port of **MMPX** (Morgan McGuire & Mara Gagiu, 2020, MIT License) 2x pixel-art upscaling filter, transcribed from the ReShade 4 `MMPX.fx` shader.

## Usage

Only 2x zoom is implemented so far, so the parameters are simply:

**AviSynth+**
```c
MMPX(clip, opt=0)
```
OR:
```c
MMPX()
```

**VapourSynth**
```python
clip = core.mmpx.MMPX(clip, opt=0)
```
OR:
```python
clip = core.mmpx.MMPX(clip)
```

## Supported Pixel Formats

- **AviSynth+**:
  - Packed RGB: `RGB24`, `RGB32`, `RGB48`, `RGB64`
  - Planar RGB/RGBA: 8–16bit integer (`RGBP8`, `RGBAP8`, `RGBP10/12/14/16`, `RGBAP10/12/14/16`)
  - Direct Planar YUV/YUVA: 8–16bit integer (`4:4:4` triplet mode with Y-as-luma; `4:2:2` / `4:2:0` per-plane mode)
  - Grayscale: `Y8`, `Y10`, `Y12`, `Y14`, `Y16`
- **VapourSynth**:
  - Constant-format 8–16bit integer planar `RGB`, `YUV` (`4:4:4` triplet mode, `4:2:2`/`4:2:0` per-plane mode), and `Gray`

Note: VapourSynth's `_Alpha` frame property is removed on output because its dimensions no longer match the 2x upscaled frame.

## Parameters

- `opt` (int): SIMD instruction level
  - `0`: Auto-select (default; `AVX2` > `AVX` > `C` on x86-64; `NEON` on ARM64)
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

### Pip wheel (VapourSynth autoload)
```bash
python -m pip install build
python -m build --wheel
```

The wheel (meson-python backend, defined in `pyproject.toml`) installs the plugin into
`site-packages/vapoursynth/plugins`, where VapourSynth autoloads it. On Windows run this from
a Developer Command Prompt so Meson picks MSVC: the AviSynth+ ABI requires MSVC, and a
MinGW-built plugin additionally drags in `libstdc++`/`libgcc` at load time.

## Files

| Name                                                                       | Description                                                                                                                 |
|----------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------|
| `MMPX.fx`                                                                  | ReShade 4 shader reference                                                                                                  |
| `src/mmpx_core.h` / `src/mmpx_core.cpp`                                    | Host-agnostic 16-bit core: matrix/fixed-point math, LUT, HSL lightness preservation, parameter parsing, strided pixel loops |
| `src/mmpx_avs.cpp`                                                         | AviSynth+ frontend: normalization wrapper, frame-property parsing, `AvisynthPluginInit3`                                    |
| `src/mmpx_vs.cpp`                                                          | VapourSynth API v4 frontend: parameter parsing, built-in `resize.Point` chain, frame handling, `VapourSynthPluginInit2`     |
| `src/mmpx_simd.h` / `src/mmpx_simd.cpp`                                    | SIMD kernel interface, CPU detection and level selection                                                                    |
| `src/mmpx_x86_kernel.inl`, `src/mmpx_x86_avx.cpp`, `src/mmpx_x86_avx2.cpp` | x86-64 row kernels: one source built as AVX and as AVX2                                                                     |
| `src/mmpx_neon.cpp`                                                        | AArch64 NEON row kernels                                                                                                    |
| `meson.build`, `meson_options.txt`, `pyproject.toml`                       | Build and Python wheel definition                                                                                           |
| `test/`                                                                    | Core, VapourSynth and AviSynth+ tests of the SIMD levels                                                                    |
| `avisynth.h` / `avs`                                                       | Avisynth+ 3.7.5 headers and dependencies                                                                                    |
