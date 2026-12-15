#include "device.hpp"
#include <cstdio>
#include <cstring>
#ifdef __HIP__
#include <hip/hip_runtime.h>
#define API(x) hip##x
#define FACTORY amd
#else
#include <cuda_runtime.h>
#define API(x) cuda##x
#define FACTORY nvidia
#endif

#ifdef TR_REAL
#include "quant.cuh"
#endif
namespace trgpu {
namespace {
struct State {
    API(Stream_t) stream{};
    float *weights{}, *x{}, *hidden{}, *y{}, *host{};
    int count{}, active{}, offsets[MaxSlots]{};
};
__device__ float reduce_block(float v, float* partial) {
    const int t = threadIdx.x;
    partial[t] = v;
    __syncthreads();
    for (int s = 64; s; s >>= 1) {
        if (t < s) partial[t] += partial[t+s];
        __syncthreads();
    }
    return partial[0];
}
__global__ void gate_up(const float* w, const float* x, const int* ids, float* h) {
    const int i = blockIdx.x, e = blockIdx.y;
    const int offset=ids[2*e];
#ifdef TR_REAL
    const auto slot = reinterpret_cast<const Byte*>(w + offset);
    const int mode = slot[0];
    const int step = (D*H/256)*(mode==0 ? 136 : mode==1 ? 176 : 272);
#else
    const float* row = w + offset + i*D;
#endif
    x += ids[2*e+1]*D;
    float g = 0, u = 0;
    for (int j = threadIdx.x; j < D; j += 128) {
#ifdef TR_REAL
        g += unpack(slot+4,i*D+j,mode,false)*x[j];
        u += unpack(slot+4+step,i*D+j,mode,false)*x[j];
#else
        g += row[j]*x[j];
        u += row[H*D+j]*x[j];
#endif
    }
    __shared__ float a[128], b[128];
    g = reduce_block(g,a);
    u = reduce_block(u,b);
    if (!threadIdx.x) h[e*H+i] = (g/(1.0f+expf(-g)))*u;
}
__global__ void down(const float* w, const float* h, const int* ids, float* y) {
    const int i = blockIdx.x, e = blockIdx.y;
    const int offset=ids[2*e];
#ifdef TR_REAL
    const auto slot = reinterpret_cast<const Byte*>(w + offset);
    const int mode = slot[0];
    const int step = (D*H/256)*(mode==0 ? 136 : mode==1 ? 176 : 272);
#else
    const float* row = w + offset + 2*H*D + i*H;
#endif
    float v = 0;
    for (int j = threadIdx.x; j < H; j += 128) {
#ifdef TR_REAL
        v += unpack(slot+4+2*step,i*H+j,mode,true)*h[e*H+j];
#else
        v += row[j]*h[e*H+j];
#endif
    }
    __shared__ float a[128];
    v = reduce_block(v,a);
    if (!threadIdx.x) y[e*D+i] = v;
}
bool check(API(Error_t) rc, int line) {
    if (rc == API(Success)) return true;
    std::fprintf(stderr, "GPU error at line %d: %s\n",line,API(GetErrorString)(rc));
    return false;
}
#define OK(x) check((x),__LINE__)
void destroy(void* ptr) {
    auto s = static_cast<State*>(ptr);
    if (!s) return;
    if (s->stream) {
        API(StreamSynchronize)(s->stream);
        API(StreamDestroy)(s->stream);
    }
    if (s->host) {
#ifdef __HIP__
        hipHostFree(s->host);
#else
        cudaFreeHost(s->host);
#endif
    }
    if (s->weights) API(Free)(s->weights);
    delete s;
}
void* create(const float* w, int count, int words) {
    if (!w || count < 1 || count > MaxSlots || words<1 || words>count*W) return nullptr;
    State* s = new State{};
    s->count = count;
    int offset = 0;
    for (int i=0;i<count;++i) {
        s->offsets[i] = offset;
#ifdef TR_REAL
        if (offset >= words) { delete s; return nullptr; }
        unsigned mode;
        std::memcpy(&mode,w+offset,4);
        int length = packed_words(mode);
        if (!length) { delete s; return nullptr; }
        offset += length;
#else
        offset += W;
#endif
    }
    if (offset!=words) { delete s; return nullptr; }
    const size_t staging = (Tile+Jobs)*D*sizeof(float)+2*Jobs*sizeof(int);
    if (!OK(API(SetDevice)(0)) || !OK(API(StreamCreate)(&s->stream)) ||
        !OK(API(Malloc)((void**)&s->weights,words*sizeof(float)+Jobs*H*sizeof(float)+staging)) ||
#ifdef __HIP__
        !OK(hipHostMalloc((void**)&s->host,staging)) ||
#else
        !OK(cudaMallocHost((void**)&s->host,staging)) ||
#endif
        !OK(API(Memcpy)(s->weights,w,words*sizeof(float),API(MemcpyHostToDevice)))) {
        destroy(s);
        return nullptr;
    }
    s->hidden = s->weights+words;
    s->y = s->hidden+Jobs*H;
    s->x = s->y+Jobs*D;
    return s;
}
bool submit(void* ptr, const float* x, const int* ids, const int* tokens, int n, int rows) {
    auto s = static_cast<State*>(ptr);
    if (n < 1 || n > Jobs || rows<1 || rows>Tile) return false;
    for (int j=0;j<n;++j) if (ids[j]<0 || ids[j]>=s->count || tokens[j]<0 || tokens[j]>=rows) return false;
    s->active = n;
    auto input = s->host+Jobs*D;
    std::memcpy(input,x,rows*D*sizeof(float));
    int offsets[2*Jobs];
    for (int j=0;j<n;++j) {
        offsets[2*j]=s->offsets[ids[j]];
        offsets[2*j+1]=tokens[j];
    }
    auto device_ids=reinterpret_cast<int*>(s->x+rows*D);
    std::memcpy(input+rows*D,offsets,2*n*sizeof(int));
    if (!OK(API(MemcpyAsync)(s->x,input,rows*D*sizeof(float)+2*n*sizeof(int),API(MemcpyHostToDevice),s->stream))) return false;
    gate_up<<<dim3(H,n),128,0,s->stream>>>(s->weights,s->x,device_ids,s->hidden);
    if (OK(API(GetLastError)())) {
        down<<<dim3(D,n),128,0,s->stream>>>(s->weights,s->hidden,device_ids,s->y);
        if (OK(API(GetLastError)()) && OK(API(MemcpyAsync)(s->host,s->y,n*D*sizeof(float),API(MemcpyDeviceToHost),s->stream))) return true;
    }
    API(StreamSynchronize)(s->stream);
    return false;
}
bool finish(void* ptr, float* out) {
    auto s = static_cast<State*>(ptr);
    if (!OK(API(StreamSynchronize)(s->stream))) return false;
    std::memcpy(out,s->host,s->active*D*sizeof(float));
    return true;
}
}
static std::size_t available() {
    std::size_t free_bytes=0, total=0;
    if (!OK(API(SetDevice)(0)) || !OK(API(MemGetInfo)(&free_bytes,&total))) return 0;
    return free_bytes;
}
Device FACTORY() { return {create,submit,finish,destroy,available}; }
}
