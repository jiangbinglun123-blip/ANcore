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
    const int* mapping;
    float tmp[Batch*D];
    Queue(Device a, const float* w, const float* input, int count=K, int words=0, const int* local=nullptr)
        :api(a),state(a.create(w,count,words ? words : count*W)),x(input),mapping(local) {
        if (!state) throw std::runtime_error("GPU initialization failed");
    }
    Queue(const Queue&) = delete;
    ~Queue() { api.destroy(state); }
    bool submit(const std::vector<Job>& jobs, float* output, std::size_t width) noexcept {
        if (pending || jobs.size()>Batch || width!=D) return false;
        int ids[Batch];
        for (size_t j=0;j<jobs.size();++j) {
            unsigned id=jobs[j].expert;
            if (mapping && id>=MaxSlots) return false;
            ids[j]=mapping ? mapping[id] : int(id%K);
        }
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
