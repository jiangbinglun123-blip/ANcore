#pragma once
#include <cstddef>
#include <cstdint>

namespace twinroute {
// Zero-initialized, single producer. One slot per destination queue.
// Ops must keep host memory alive until wait() and never throw after enqueue.
struct Slot {
    std::uint64_t copies;
    std::size_t allocated;
    bool tried;
    bool ready;
    bool pending;

    template<class Ops>
    void drain(Ops & ops) {
        if (pending) {
            ops.wait();
            pending = false;
        }
    }

    template<class Ops>
    bool transfer(Ops & ops, std::size_t bytes, std::size_t capacity) {
        if (!bytes || bytes > capacity) return false;
        if (!tried) {
            tried = true;
            ready = ops.allocate(capacity);
            if (ready) allocated = capacity;
        }
        if (!ready || bytes > allocated) return false;
        drain(ops);
        ops.download(bytes);
        ops.sync_source();
        ops.upload(bytes);
        ops.record();
        pending = true;
        ++copies;
        return true;
    }
};
}
