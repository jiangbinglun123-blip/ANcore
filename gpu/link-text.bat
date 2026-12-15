@echo off
setlocal
set "B=build-text\build"
cl /utf-8 /nologo /EHsc /MD /O2 /std:c++17 /arch:AVX2 /DTR_REAL /Iinclude /Ibuild-text\src\include /Ibuild-text\src\ggml\include gpu\text.cpp build-gpu\nv.obj build-gpu\amd.obj "%CUDA_PATH%\lib\x64\cudart.lib" "%HIP_PATH%\lib\amdhip64.lib" "%B%\src\llama.lib" "%B%\ggml\src\ggml.lib" "%B%\ggml\src\ggml-base.lib" /Fo:build-text\text.obj /Fe:%B%\bin\tr-text.exe
