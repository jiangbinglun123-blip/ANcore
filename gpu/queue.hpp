#pragma once
#include "device.hpp"
#include "moe.hpp"
#include <algorithm>
namespace trgpu {
using twinroute::Job;
struct Queue {
    Device api;
    void* state;
    const float* x;
    const std::vector<Job>* pending = nullptr;
    float* rows = nullptr;
    float tmp[K*D];
    Queue(Device a, const float* w, const float* input, int count=K):api(a),state(a.create(w,count)),x(input) {
        if (!state) throw std::runtime_error("GPU initialization failed");
    }
    Queue(const Queue&) = delete;
    ~Queue() { api.destroy(state); }
    bool submit(const std::vector<Job>& jobs, float* output, std::size_t width) noexcept {
        if (pending || jobs.size()>K || width!=D) return false;
        int ids[K];
        for (size_t j=0;j<jobs.size();++j) ids[j]=int(jobs[j].expert%K);
        if (!api.submit(state,x,ids,int(jobs.size()))) return false;
        pending=&jobs;
        rows=output;
        return true;
    }
    bool finish() noexcept {
        const auto& jobs=*pending;
        pending=nullptr;
        if (!api.finish(state,tmp)) return false;
        for (size_t j=0;j<jobs.size();++j)
            std::copy_n(tmp+j*D,D,rows+jobs[j].slot*D);
        return true;
    }
};
}
