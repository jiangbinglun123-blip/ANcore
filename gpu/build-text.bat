@echo off
setlocal
cd /d "%~dp0.."
if not exist build-text\src\src\models\qwen4exp.cpp exit /b 1
findstr /C:"tr_bind_batch_ffn" build-text\src\src\models\qwen4exp.cpp >nul || exit /b 1
cmake -S build-text\src -B build-text\build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_BACKEND_DL=ON -DGGML_CPU=ON -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_AVX=ON -DGGML_FMA=ON -DBUILD_SHARED_LIBS=ON -DGGML_CCACHE=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_COMMON=OFF || exit /b 1
cmake --build build-text\build --target llama ggml-cpu --parallel 12 || exit /b 1
set "TR_CPU_FLAGS=/arch:AVX2"
call gpu\build.bat stack || exit /b 1
cd /d "%~dp0.."
call gpu\link-text.bat || exit /b 1
