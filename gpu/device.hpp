#pragma once
#include <cstddef>
// W is the maximum slot size in 32-bit words. Packed slots have no tail padding.
namespace trgpu {
#ifdef TR_REAL
constexpr int D = 2048, H = 512, K = 8, W = 1+3*(D*H/32)*34/4;
#else
constexpr int D = 512, H = 256, K = 8, W = 3*D*H;
#endif
constexpr int Batch = K+1; // up to eight routed experts and the shared expert
constexpr int Tile = 8;
constexpr int Jobs = Tile*Batch;
constexpr int MaxSlots = 257;
inline int packed_words(unsigned mode) {
    return mode>2 ? 0 : 1+(D*H/256)*(mode==0 ? 416 : mode==1 ? 528 : 816)/4;
}
struct Device {
    void* (*create)(const float*, int, int);
    bool (*submit)(void*, const float*, const int*, const int*, int, int);
    bool (*finish)(void*, float*);
    void (*destroy)(void*);
    std::size_t (*available)();
};
Device nvidia();
Device amd();
}
