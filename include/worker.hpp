#pragma once
#include "moe.hpp"
#include <condition_variable>
#include <mutex>
#include <thread>

namespace twinroute {
// One persistent submission thread. The wrapped queue must support use on
// this thread. Only one caller may submit, and must finish before reuse.
template<class Q>
class Worker {
    Q& device;
    std::mutex mutex;
    std::condition_variable changed;
    enum Phase { idle, queued, done, stop } phase = idle;
    const std::vector<Job>* jobs = nullptr;
    float* rows = nullptr;
    std::size_t width = 0;
    bool success = false;
    std::thread thread;

    void loop() {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            changed.wait(lock,[this]{ return phase==queued || phase==stop; });
            if (phase==stop) return;
            lock.unlock();
            bool ok = device.submit(*jobs,rows,width) && device.finish();
            lock.lock();
            success = ok;
            phase = done;
            changed.notify_one();
        }
    }
public:
    explicit Worker(Q& q): device(q), thread(&Worker::loop,this) {}
    ~Worker() {
        std::unique_lock<std::mutex> lock(mutex);
        changed.wait(lock,[this]{return phase!=queued;});
        phase=stop;
        lock.unlock();
        changed.notify_one();
        thread.join();
    }
    bool submit(const std::vector<Job>& batch, float* out, std::size_t n) noexcept {
        std::lock_guard<std::mutex> lock(mutex);
        if (phase!=idle) return false;
        jobs=&batch;
        rows=out;
        width=n;
        phase=queued;
        changed.notify_one();
        return true;
    }
    bool finish() noexcept {
        std::unique_lock<std::mutex> lock(mutex);
        if (phase==idle) return false;
        changed.wait(lock,[this]{return phase==done;});
        phase=idle;
        return success;
    }
};
}
