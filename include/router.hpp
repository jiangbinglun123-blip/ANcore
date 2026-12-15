#pragma once
#include "moe.hpp"
#include <algorithm>
#include <numeric>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace twinroute {
inline double router_dot(const float* a, const float* b, int width, bool vectorize) {
    double sum=0;
    int j=0;
#if defined(__AVX2__)
    if (vectorize) {
        __m256d lanes[4]={};
        for (;j+15<width;j+=16) {
            for (int k=0;k<4;++k) {
                auto u=_mm256_cvtps_pd(_mm_loadu_ps(a+j+4*k));
                auto v=_mm256_cvtps_pd(_mm_loadu_ps(b+j+4*k));
                lanes[k]=_mm256_add_pd(lanes[k],_mm256_mul_pd(u,v));
            }
        }
        double tmp[4];
        _mm256_storeu_pd(tmp,_mm256_add_pd(_mm256_add_pd(lanes[0],lanes[1]),
                                          _mm256_add_pd(lanes[2],lanes[3])));
        sum=(tmp[0]+tmp[1])+(tmp[2]+tmp[3]);
    }
#else
    (void)vectorize;
#endif
    for (;j<width;++j) sum+=double(a[j])*b[j];
    return sum;
}

// Stable top-8 on a row-major 256 x width router plus a separate sigmoid gate.
inline std::vector<Pick> route_token(const float* gate, const float* x, int width, float scale, bool vectorize=true) {
    std::array<double,257> scores{};
    for (int i=0;i<257;++i) {
        const double sum=router_dot(gate+i*width,x,width,vectorize);
        if (!std::isfinite(sum)) throw std::invalid_argument("nonfinite router score");
        scores[i]=sum;
    }
    std::array<unsigned,256> ids;
    std::iota(ids.begin(),ids.end(),0u);
    std::partial_sort(ids.begin(),ids.begin()+8,ids.end(),[&](unsigned a,unsigned b){
        return scores[a]==scores[b] ? a<b : scores[a]>scores[b];
    });
    double weights[8], total=0;
    for (int i=0;i<8;++i) total+=weights[i]=std::exp(scores[ids[i]]-scores[ids[0]]);
    std::vector<Pick> result;
    result.reserve(9);
    for (int i=0;i<8;++i) result.push_back({ids[i],float(scale*weights[i]/total)});
    result.push_back({256,float(1/(1+std::exp(-scores[256])))});
    return result;
}

inline unsigned shared_owner(const std::vector<Pick>& top, unsigned cut) {
    int left=0;
    for (const auto& pick:top) if (pick.expert<cut) ++left;
    return left<4 ? 0u : 1u;
}
}
