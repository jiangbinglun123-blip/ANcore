#pragma once
// W is the stride in 32-bit words. Packed slots store a mode tag then three matrices.
namespace trgpu {
#ifdef TR_REAL
constexpr int D = 2048, H = 512, K = 8, W = 1+3*(D*H/32)*34/4;
#else
constexpr int D = 512, H = 256, K = 8, W = 3*D*H;
#endif
struct Device {
    void* (*create)(const float*, int);
    bool (*submit)(void*, const float*, const int*, int);
    bool (*finish)(void*, float*);
    void (*destroy)(void*);
};
Device nvidia();
Device amd();
}
