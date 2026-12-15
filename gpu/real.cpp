#include "queue.hpp"
#include "worker.hpp"
#include "dispatch.hpp"
#include <chrono>
#include <cstdio>
#include <fcntl.h>
#include <io.h>
#include <string>
using namespace trgpu;
using namespace twinroute;

static void read_bytes(void* dst, size_t n) {
    if (std::fread(dst,1,n,stdin)!=n) throw std::runtime_error("truncated fixture");
}
static double compare(const float* actual, const float* ref) {
    double worst=0;
    for (int j=0;j<D;++j) {
        double diff=std::abs(double(actual[j])-ref[j]);
        if (!std::isfinite(diff) || diff>2e-5+2e-4*std::abs(ref[j])) {
            std::fprintf(stderr,"element %d got %.8g expected %.8g\n",j,actual[j],ref[j]);
            throw std::runtime_error("numerical mismatch");
        }
        worst=std::max(worst,diff);
    }
    return worst;
}
#include <cstring>
#include "resident.inc"

static void run_layer() {
    char magic[4];
    read_bytes(magic,4);
    if (std::string(magic,4)=="TR02") return run_resident();
    if (std::string(magic,4)!="TR01") throw std::runtime_error("invalid fixture");
    std::vector<float> x(D), factors(9), weights, ref(10*D);
    read_bytes(x.data(),D*4);
    read_bytes(factors.data(),9*4);
    read_bytes(ref.data(),ref.size()*4);
    std::vector<unsigned> owners(2*K);
    std::vector<Pick> picks;
    int split=0;
    for (int i=0;i<9;++i) {
        if (i==4) split=int(weights.size());
        unsigned mode;
        read_bytes(&mode,4);
        if (mode>2) throw std::runtime_error("bad quantization mode");
        const auto start=weights.size();
        weights.resize(start+packed_words(mode));
        auto slot=reinterpret_cast<unsigned char*>(weights.data()+start);
        slot[0]=static_cast<unsigned char>(mode);
        read_bytes(slot+4,(D*H/256)*(mode==0 ? 416 : mode==1 ? 528 : 816));
        unsigned id=i<4 ? i : K+i-4;
        owners[id]=id/K;
        picks.push_back({id,factors[i]});
    }
    Queue nv(nvidia(),weights.data(),x.data(),4,split);
    Queue hip(amd(),weights.data()+split,x.data(),5,int(weights.size())-split);
    Worker<Queue> worker(nv);
    double individual=0, merged=0;
    for (int i=0;i<9;++i) {
        auto row=dispatch(owners,{{picks[i].expert,1.f}},D,nv,hip);
        individual=std::max(individual,compare(row.data(),ref.data()+i*D));
    }
    std::vector<double> times[3];
    for (int r=0;r<360;++r) {
        const int m=r%6<3 ? r%6 : 5-r%6;
        auto start=std::chrono::steady_clock::now();
        auto y=m==2 ? dispatch(owners,picks,D,worker,hip) : dispatch(owners,picks,D,nv,hip,m==1);
        double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
        merged=std::max(merged,compare(y.data(),ref.data()+9*D));
        if (r>=60) times[m].push_back(us);
    }
    std::printf("max_abs individual=%.4g merged=%.4g",individual,merged);
    for (int m=0;m<3;++m) {
        auto& a=times[m];
        std::sort(a.begin(),a.end());
        std::printf(" %s=%.1f/%.1f",m==0?"serial":m==1?"overlap":"worker",a[49],a[94]);
    }
    std::puts(" us (p50/p95)");
}
int main() try {
    _setmode(_fileno(stdin),_O_BINARY);
    unsigned layers = 0;
    read_bytes(&layers,4);
    if (!layers || layers>40) throw std::runtime_error("invalid layer count");
    for (unsigned i=0;i<layers;++i) {
        run_layer();
        std::fflush(stdout);
    }
} catch (const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
