@echo off
rem Local MSVC build with Meson: build\MMPX.dll for AviSynth+ and VapourSynth (static runtime).
rem Needs meson and ninja on PATH (e.g. pip install meson ninja).
setlocal
cd /d "%~dp0"
if not exist build\build.ninja (
  meson setup build --vsenv -Db_vscrt=mt || goto :fail
)
meson compile -C build || goto :fail
meson test -C build --print-errorlogs || goto :fail

echo.
echo OK: build\MMPX.dll
pause
exit /b 0

:fail
echo.
echo Build failed with errorlevel %ERRORLEVEL%.
pause
exit /b 1
