#include "queue.hpp"
#include "worker.hpp"
#include "device.hpp"
#include "dispatch.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
using namespace trgpu;
using namespace twinroute;

std::vector<float> reference(const float* w, const float* x) {
    float h[H];
    for (int i=0;i<H;++i) {
        double g=0,u=0;
        for (int j=0;j<D;++j) {
            g+=double(w[i*D+j])*x[j];
            u+=double(w[(i+H)*D+j])*x[j];
        }
        h[i]=float(g*u/(1+std::exp(-g)));
    }
    std::vector<float> y(D);
    for (int i=0;i<D;++i) {
        double v=0;
        for (int j=0;j<H;++j) v+=double(w[2*H*D+i*H+j])*h[j];
        y[i]=float(v);
    }
    return y;
}

int main() try {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1,1);
    std::vector<float> weights(2*K*W), x(D);
    for (auto& f:weights) f=dist(rng)*0.1f;
    for (auto& f:x) f=dist(rng);
    Queue nv(nvidia(),weights.data(),x.data()), hip(amd(),weights.data()+K*W,x.data());
    std::vector<unsigned> owners(2*K);
    std::vector<std::vector<float>> ref;
    for (unsigned i=0;i<2*K;++i) {
        owners[i]=i/K;
        ref.push_back(reference(weights.data()+i*W,x.data()));
    }
    std::vector<Pick> top;
    Worker<Queue> worker(nv);
    float worst=0;
    for (int split : {0,1,7,8,4}) {
        top.clear();
        for (int i=0;i<K;++i) {
            const unsigned j=(i*5)%K;
            top.push_back({j+(j<unsigned(split)?0u:unsigned(K)),float(i+1)/36});
        }
        auto expected=evaluate(owners,top,D,[&](unsigned,unsigned e){return ref[e];});
        for (int mode : {0,1,2}) {
            auto actual=mode==2 ? dispatch(owners,top,D,worker,hip) : dispatch(owners,top,D,nv,hip,mode==1);
            for(int i=0;i<D;++i) {
                float err=std::abs(expected[i]-actual[i]);
                if (!std::isfinite(err) || err>1e-5f) throw std::runtime_error("parity failure");
                worst=std::max(err,worst);
            }
        }
    }
    std::printf("FP32 checked 5 splits, max absolute error %.8g\n",worst);
    using Clock=std::chrono::steady_clock;
    std::vector<double> samples[3];
    for(int i=0;i<660;++i) {
        int mode = i%6<3 ? i%6 : 5-i%6;
        auto start=Clock::now();
        auto y=mode==2 ? dispatch(owners,top,D,worker,hip) : dispatch(owners,top,D,nv,hip,mode==1);
        double us=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
        if (!std::isfinite(y[0])) return 2;
        if(i>=60) samples[mode].push_back(us);
    }
    for(int i=0;i<3;++i) {
        auto& a=samples[i];
        std::sort(a.begin(),a.end());
        std::printf("%s n=%zu p50=%.2f us p95=%.2f us\n",i==2?"worker":i?"overlap":"serial",a.size(),a[99],a[189]);
    }
} catch (const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
