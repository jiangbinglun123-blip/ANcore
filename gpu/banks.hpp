#pragma once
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

struct Banks {
    std::vector<unsigned> owner = std::vector<unsigned>(257);
    int map[2][257];
    std::vector<Layer> layers;
    Cursor cursor;
    Worker<Cursor> worker;
    Banks(const wchar_t* shard,unsigned depth,unsigned n,unsigned cut) :
        layers(depth), worker(cursor) {
        if (!cut || cut>=256 || !depth || depth>40 || n>32)
            throw std::runtime_error("invalid bank dimensions");
        std::unique_ptr<FILE,decltype(&std::fclose)> file(_wfopen(shard,L"rb"),std::fclose);
        if (!file) throw std::runtime_error("cannot open shard");
        for (unsigned id=0;id<257;++id) {
            owner[id]=id>=cut;
            map[0][id]=id<cut ? int(id) : -1;
            map[1][id]=id>=cut ? int(id-cut) : -1;
        }
        size_t need[2]={};
        Device dev[]={nvidia(),amd()};
        for (auto& l:layers) {
            l.parse(n);
            for (int d=0;d<2;++d) need[d]+=l.words(cut,d)*4;
        }
        constexpr size_t reserve=1024*MiB;
        for (int d=0;d<2;++d) {
            const auto free=dev[d].available();
            std::fprintf(stderr,"device %d free %.1f MiB, weights %.1f MiB\n",d,double(free)/MiB,double(need[d])/MiB);
            if (free<need[d]+reserve+depth*MiB) throw std::runtime_error("insufficient headroom");
        }
        auto start=Clock::now();
        for (unsigned i=0;i<depth;++i) {
            for (int d=0;d<2;++d) {
                if (dev[d].available()<reserve+layers[i].words(cut,d)*4+MiB)
                    throw std::runtime_error("VRAM changed during loading");
                layers[i].load(file.get(),cut,d,dev[d],map[d]);
            }
            if ((i+1)%10==0) { std::fprintf(stderr,"resident %u\n",i+1); std::fflush(stderr); }
        }
        file.reset();
        std::fprintf(stderr,"loaded %.2fs free MiB %.1f/%.1f\n",std::chrono::duration<double>(Clock::now()-start).count(),
                    double(dev[0].available())/MiB,double(dev[1].available())/MiB);
    }
    std::vector<float> apply(unsigned index,const float* x,bool parallel=true,int count=1) {
        auto& l=layers.at(index);
        if (count<1 || count>Tile) throw std::invalid_argument("bad tile");
        auto picks=route_token(l.gate.data(),x,D,l.scale);
        picks.reserve(count*Batch);
        for (int row=1;row<count;++row) {
            auto more=route_token(l.gate.data(),x+row*D,D,l.scale);
            picks.insert(picks.end(),more.begin(),more.end());
        }
        l.q[0]->tokens=l.q[1]->tokens=count;
        cursor.current=l.q[0].get();
        cursor.current->x=l.q[1]->x=x;
        return parallel ? dispatch(owner,picks,D,worker,*l.q[1],true,Batch) :
                          dispatch(owner,picks,D,*cursor.current,*l.q[1],false,Batch);
    }
};
