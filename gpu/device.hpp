#pragma once
// Fixed synthetic fixture. Each device owns up to eight local experts.
namespace trgpu {
constexpr int D = 512, H = 256, K = 8, W = 3*D*H;
struct Device {
    void* (*create)(const float*, int);
    bool (*submit)(void*, const float*, const int*, int);
    bool (*finish)(void*, float*);
    void (*destroy)(void*);
};
Device nvidia();
Device amd();
}
