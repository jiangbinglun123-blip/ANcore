#include "dispatch.hpp"
#include "worker.hpp"
#include <stdexcept>
using namespace twinroute;
#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while(0)

struct Fake {
    int started=0, drained=0;
    bool reject=false, fail=false;
    const std::vector<Job>* jobs=nullptr;
    float* out=nullptr;
    bool submit(const std::vector<Job>& batch, float* rows, std::size_t width) noexcept {
        if (reject || jobs || width!=2 || batch.empty()) return false;
        jobs=&batch;
        out=rows;
        ++started;
        return true;
    }
    bool finish() noexcept {
        if (!jobs) return false;
        for (auto j:*jobs) {
            out[2*j.slot]=float(j.expert);
            out[2*j.slot+1]=1;
        }
        ++drained;
        jobs=nullptr;
        return !fail;
    }
};
int main() {
    Fake a,b;
    const std::vector<unsigned> owners{0,1,0,1};
    const std::vector<Pick> picks{{3,.25f},{2,.5f},{3,.25f}};
    Worker<Fake> w(a);
    for (int i=0;i<1000;++i) {
        auto v=dispatch(owners,picks,2,w,b);
        CHECK(v[0]==2.5f && v[1]==1.f);
    }
    CHECK(a.drained==1000 && b.drained==1000);
    dispatch(owners,{{0,1}},2,w,b);
    dispatch(owners,{},2,w,b);
    CHECK(a.drained==1001 && b.drained==1000);
    for (int i=0;i<3;++i) {
        b.reject=i==0;
        b.fail=i==1;
        a.fail=i==2;
        try { dispatch(owners,picks,2,w,b); return 1; }
        catch(const std::runtime_error&) {}
        CHECK(a.started==a.drained && b.started==b.drained);
    }
    a.fail=false;
    CHECK(dispatch(owners,picks,2,w,b)[0]==2.5f);
    CHECK(dispatch(owners,picks,2,a,b,false)[0]==2.5f);
    try { dispatch(owners,picks,0,w,b); return 1; }
    catch(const std::invalid_argument&) {}
}
