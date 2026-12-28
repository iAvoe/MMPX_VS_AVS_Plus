project('MMPX', 'cpp',
  default_options : ['buildtype=release', 'b_ndebug=if-release', 'cpp_std=c++17'],
  meson_version : '>=0.64.0',
  version : '0.1'
)

# One plugin binary for AviSynth+ (AvisynthPluginInit3) and VapourSynth API 4
# (VapourSynthPluginInit2). Headers for both hosts are bundled in this repo.
incs = include_directories('.', 'vapoursynth', 'src')

cxx = meson.get_compiler('cpp')
cpu = host_machine.cpu_family()
msvc = cxx.get_argument_syntax() == 'msvc'

if msvc
  add_project_arguments('/D_CRT_SECURE_NO_WARNINGS', language : 'cpp')
else
  add_project_arguments('-Wall', '-Wextra', language : 'cpp')
endif

core_sources = ['src/mmpx_core.cpp', 'src/mmpx_simd.cpp']
simd_libs = []

if cpu == 'x86_64'
  # Each SIMD level is compiled in its own static library so wider instruction
  # encodings never leak into scalar code; runtime CPUID selects the best level.
  simd_libs += static_library('mmpx_avx', 'src/mmpx_x86_avx.cpp',
    include_directories : incs,
    cpp_args : msvc ? ['/arch:AVX'] : ['-mavx'],
    gnu_symbol_visibility : 'hidden')
  simd_libs += static_library('mmpx_avx2', 'src/mmpx_x86_avx2.cpp',
    include_directories : incs,
    cpp_args : msvc ? ['/arch:AVX2'] : ['-mavx2'],
    gnu_symbol_visibility : 'hidden')
elif cpu == 'aarch64'
  core_sources += 'src/mmpx_neon.cpp'
endif

core = static_library('mmpx_core', core_sources,
  include_directories : incs,
  link_with : simd_libs,
  gnu_symbol_visibility : 'hidden')

# VapourSynth only autoloads *.dylib on macOS, while Meson defaults to *.so for modules.
module_kwargs = {}
if host_machine.system() == 'darwin'
  module_kwargs += {'name_suffix' : 'dylib'}
endif

if get_option('python_package')
  # Same layout as the VapourSynth PyPI package autoloads from: site-packages/vapoursynth/plugins
  py = import('python').find_installation(pure : false)
  install_dir = join_paths(py.get_install_dir(), 'vapoursynth', 'plugins')
else
  install_dir = join_paths(get_option('prefix'), get_option('libdir'), 'vapoursynth')
endif

hosts = get_option('hosts')
if host_machine.system() == 'windows' and cpu == 'aarch64'
  if hosts == 'avs'
    error('The AviSynth+ headers do not support Windows ARM64; use -Dhosts=vs')
  elif hosts == 'both'
    message('Windows ARM64: building the VapourSynth entry only')
    hosts = 'vs'
  endif
endif

host_sources = []
host_args = []
if hosts != 'vs'
  host_sources += 'src/mmpx_avs.cpp'
else
  host_args += '-DMMPX_ENABLE_AVS=0'
endif
if hosts != 'avs'
  host_sources += 'src/mmpx_vs.cpp'
else
  host_args += '-DMMPX_ENABLE_VS=0'
endif

shared_module('MMPX', host_sources,
  include_directories : incs,
  cpp_args : host_args,
  link_with : core,
  install : true,
  install_dir : install_dir,
  gnu_symbol_visibility : 'hidden',
  kwargs : module_kwargs
)

test_core = executable('test_core', 'test/test_core.cpp',
  include_directories : incs,
  link_with : core)
test('core', test_core)
