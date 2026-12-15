@echo off
setlocal
if not defined CUDA_PATH exit /b 2
if not defined HIP_PATH exit /b 2
if not defined TR_CUDA_ARCH set TR_CUDA_ARCH=sm_89
if not defined TR_HIP_ARCH set TR_HIP_ARCH=gfx1100
set "FLAGS="
set "TARGET=bench"
set "OUT=tr-gpu"
if /i "%~1"=="real" (
    set "FLAGS=-DTR_REAL"
    set "TARGET=real"
    set "OUT=tr-real"
)
if /i "%~1"=="stack" (
    set "FLAGS=-DTR_REAL"
    set "TARGET=stack"
    set "OUT=tr-stack"
)
if not exist build-gpu mkdir build-gpu
cd /d build-gpu || exit /b 1
"%CUDA_PATH%\bin\nvcc.exe" %FLAGS% -O3 -std=c++14 -arch=%TR_CUDA_ARCH% -c ..\gpu\expert.cu -o nv.obj -Xcompiler /MD || exit /b 1
"%HIP_PATH%\lib\llvm\bin\clang++.exe" -x hip --rocm-path="%HIP_PATH%" --rocm-device-lib-path="%HIP_PATH%\lib\llvm\amdgcn\bitcode" --offload-arch=%TR_HIP_ARCH% %FLAGS% -O3 -std=c++14 -fms-runtime-lib=dll -c ..\gpu\expert.cu -o amd.obj || exit /b 1
cl %TR_CPU_FLAGS% %FLAGS% /nologo /EHsc /MD /O2 /std:c++14 /I..\include ..\gpu\%TARGET%.cpp nv.obj amd.obj "%CUDA_PATH%\lib\x64\cudart.lib" "%HIP_PATH%\lib\amdhip64.lib" /Fe:%OUT%.exe || exit /b 1
exit /b 0
