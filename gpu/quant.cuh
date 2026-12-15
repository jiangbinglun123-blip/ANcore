#pragma once
#ifdef __HIP__
#include <hip/hip_fp16.h>
#else
#include <cuda_fp16.h>
#endif

namespace trgpu {
namespace {
using Byte = unsigned char;
__device__ __constant__ signed char levels[16] =
    {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};

__device__ inline float half_scale(const Byte* b) {
    return __half2float(__ushort_as_half(unsigned(b[0]) | (unsigned(b[1]) << 8)));
}

// Row-major GGUF blocks. Mode 0 uses IQ4_XS for gate/up and Q4_K for down.
// Mode 1 uses Q5_K throughout. Mode 2 uses Q8_0 (including the shared expert).
__device__ inline float unpack(const Byte* base, int idx, int mode, bool down_proj) {
    if (mode == 2) {
        auto b = base + (idx / 32)*34;
        return half_scale(b)*int(static_cast<signed char>(b[2+(idx%32)]));
    }
    const int group = (idx/32)%8, lane = idx%32;
    if (!mode && !down_proj) {
        auto b = base + (idx/256)*136;
        const int hi = ((b[2] | (int(b[3])<<8)) >> (2*group)) & 3;
        const int lo = (b[4+group/2] >> (4*(group%2))) & 15;
        const int q = (b[8+16*group+lane%16] >> (4*(lane/16))) & 15;
        return half_scale(b)*(lo+16*hi-32)*int(levels[q]);
    }
    auto b = base + (idx/256)*(mode ? 176 : 144);
    auto s = b+4;
    const int scale = group<4 ? s[group]&63 : (s[group+4]&15) | ((s[group-4]>>6)<<4);
    const int minimum = group<4 ? s[group+4]&63 : (s[group+4]>>4) | ((s[group]>>6)<<4);
    int q = (b[(mode?48:16)+32*(group/2)+lane] >> (4*(group%2))) & 15;
    if (mode) q |= ((b[16+lane]>>group)&1)<<4;
    return half_scale(b)*scale*q - half_scale(b+2)*minimum;
}
}
}
