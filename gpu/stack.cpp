#include "queue.hpp"
#include "worker.hpp"
#include "dispatch.hpp"
#include "router.hpp"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <fcntl.h>
#include <io.h>
#include <cstdint>

using namespace trgpu;
using namespace twinroute;
using Clock = std::chrono::steady_clock;
constexpr size_t MiB=1u<<20;
static void read_exact(FILE* file, void* dst, size_t bytes) {
    if (std::fread(dst,1,bytes,file)!=bytes) throw std::runtime_error("short read");
}
template<class T> T get() {
    T x;
    read_exact(stdin,&x,sizeof(x));
    return x;
}
struct Sample {
    std::array<float,D> x, ref;
    std::array<unsigned,8> ids;
};
struct Layer {
    unsigned mode;
    float scale;
    std::array<uint64_t,6> pos;
    std::vector<float> gate = std::vector<float>(257*D);
    std::vector<Sample> samples;
    std::unique_ptr<Queue> q[2];

    void parse(unsigned n) {
        mode=get<unsigned>();
        scale=get<float>();
        if (mode>2 || !std::isfinite(scale)) throw std::runtime_error("bad metadata");
        read_exact(stdin,pos.data(),sizeof(pos));
        read_exact(stdin,gate.data(),gate.size()*4);
        samples.resize(n);
        for (auto& s:samples) {
            read_exact(stdin,s.x.data(),D*4);
            read_exact(stdin,s.ids.data(),8*4);
            read_exact(stdin,s.ref.data(),D*4);
        }
    }

    size_t words(unsigned cut,int side) const {
        return side ? (256-cut)*packed_words(mode)+packed_words(2) : cut*packed_words(mode);
    }

    void load(FILE* file,unsigned cut,int side,Device api,const int* map) {
        const unsigned first=side ? cut : 0, count=side ? 256-cut : cut;
        int stride=packed_words(mode);
        std::vector<float> packed(words(cut,side));
        for (unsigned j=0;j<count;++j) std::memcpy(&packed[j*stride],&mode,4);
        // Read each projection in a contiguous span then interleave by expert.
        std::vector<unsigned char> scratch;
        for (int shared=0;shared<=side;++shared) {
            unsigned tag=shared ? 2 : mode;
            unsigned rows=shared ? 1 : count;
            auto dst=packed.data()+(shared ? count*stride : 0);
            if (shared) std::memcpy(dst,&tag,4);
            size_t off=1;
            for (int part=0;part<3;++part) {
                size_t bytes=(D*H/256)*(tag==2 ? 272 : tag==1 ? 176 : part==2 ? 144 : 136);
                auto base=pos[shared*3+part];
                if (base>INT64_MAX-uint64_t(256)*bytes ||
                    _fseeki64(file,base+(shared ? 0 : first*bytes),SEEK_SET))
                    throw std::runtime_error("invalid GGUF offset");
                scratch.resize(rows*bytes);
                read_exact(file,scratch.data(),scratch.size());
                for (unsigned j=0;j<rows;++j)
                    std::memcpy(dst+j*stride+off,scratch.data()+j*bytes,bytes);
                off+=bytes/4;
            }
            if (off!=size_t(packed_words(tag))) throw std::runtime_error("packed size mismatch");
        }
        q[side].reset(new Queue(api,packed.data(),nullptr,count+side,int(packed.size()),map));
    }
};

// Reuse a single submission thread. Change the target only after finish().
struct Cursor {
    Queue* current=nullptr;
    bool submit(const std::vector<Job>& jobs,float* rows,size_t width) noexcept {
        return current->submit(jobs,rows,width);
    }
    bool finish() noexcept { return current->finish(); }
};

int wmain(int argc,wchar_t** argv) try {
    if (argc!=2) throw std::runtime_error("pass a GGUF shard via stack.py");
    _setmode(_fileno(stdin),_O_BINARY);
    char magic[4];
    read_exact(stdin,magic,4);
    unsigned depth=get<unsigned>(), n=get<unsigned>(), cut=get<unsigned>();
    if (std::memcmp(magic,"TR03",4) || !depth || depth>40 || !n || n>32 || !cut || cut>=256)
        throw std::runtime_error("bad stack descriptor");
    std::unique_ptr<FILE,decltype(&std::fclose)> file(_wfopen(argv[1],L"rb"),std::fclose);
    if (!file) throw std::runtime_error("cannot open shard");
    std::vector<unsigned> owner(257);
    int map[2][257];
    for (unsigned id=0;id<257;++id) {
        owner[id]=id>=cut;
        map[0][id]=id<cut ? int(id) : -1;
        map[1][id]=id>=cut ? int(id-cut) : -1;
    }
    std::vector<Layer> layers(depth);
    size_t need[2]={};
    Device dev[]={nvidia(),amd()};
    for (auto& l:layers) {
        l.parse(n);
        for (int d=0;d<2;++d) need[d]+=l.words(cut,d)*4;
    }
    constexpr size_t reserve=1024*MiB;
    for (int d=0;d<2;++d) {
        const auto free=dev[d].available();
        std::printf("device %d free %.1f MiB, weights %.1f MiB\n",d,double(free)/MiB,double(need[d])/MiB);
        if (free<need[d]+reserve+depth*MiB) throw std::runtime_error("insufficient headroom");
    }
    auto start=Clock::now();
    for (unsigned i=0;i<depth;++i) {
        for (int d=0;d<2;++d) {
            if (dev[d].available()<reserve+layers[i].words(cut,d)*4+MiB)
                throw std::runtime_error("VRAM changed during loading");
            layers[i].load(file.get(),cut,d,dev[d],map[d]);
        }
        if ((i+1)%10==0) { std::printf("resident %u\n",i+1); std::fflush(stdout); }
    }
    file.reset();
    std::printf("loaded %.2fs free MiB %.1f/%.1f\n",std::chrono::duration<double>(Clock::now()-start).count(),
                double(dev[0].available())/MiB,double(dev[1].available())/MiB);
    Cursor cursor;
    Worker<Cursor> worker(cursor);
    double worst=0;
    std::vector<double> times[2];
    for (int pass=0;pass<12;++pass) for (unsigned t=0;t<n;++t) for (int k=0;k<2;++k) {
        const bool parallel=(pass+k)%2;
        double sweep=0;
        for (auto& l:layers) {
            auto& s=l.samples[t];
            auto begin=Clock::now();
            auto picks=route_token(l.gate.data(),s.x.data(),D,l.scale);
            cursor.current=l.q[0].get();
            cursor.current->x=l.q[1]->x=s.x.data();
            auto out=parallel ? dispatch(owner,picks,D,worker,*l.q[1]) :
                                dispatch(owner,picks,D,*cursor.current,*l.q[1],false);
            sweep+=std::chrono::duration<double,std::milli>(Clock::now()-begin).count();
            for (int i=0;i<8;++i) if (s.ids[i]!=picks[i].expert) throw std::runtime_error("router mismatch");
            for (int j=0;j<D;++j) {
                const double err=std::abs(double(out[j])-s.ref[j]);
                if (!std::isfinite(err) || err>2e-5+2e-4*std::abs(s.ref[j])) throw std::runtime_error("output mismatch");
                worst=std::max(worst,err);
            }
        }
        if (pass>=2) times[parallel].push_back(sweep);
    }
    for (int i=0;i<2;++i) {
        auto& a=times[i];
        std::sort(a.begin(),a.end());
        std::printf("%s n=%zu sweep p50/p95 %.3f/%.3f ms\n",i?"worker":"serial",a.size(),a[(a.size()-1)/2],a[(95*a.size()-1)/100]);
    }
    std::printf("checked %u layers x %u inputs max_abs=%.6g\n",depth,n,worst);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
