#include "banks.hpp"
#include "llama.h"
#include <string>
#include <codecvt>
#include <locale>
#include <exception>
#include <cstdlib>
#include <vector>

extern "C" __declspec(dllimport) void tr_bind_batch_ffn(void (*)(int,const float*,float*,int64_t,size_t,size_t));
static Banks* active=nullptr;
static std::array<unsigned,40> visits{};
static std::exception_ptr failure;

static std::string env_string(const char* name) {
    const char* value=std::getenv(name);
    return value ? value : "";
}

static int tile=Tile;
static unsigned submissions=0;

static void run_ffn(int layer,const float* x,float* y,int64_t rows,size_t xs,size_t ys) noexcept {
    try {
        if (!failure) {
            std::array<float,Tile*D> packed;
            for (int64_t i=0;i<rows;i+=tile) {
                int count=int(std::min<int64_t>(tile,rows-i));
                auto src=reinterpret_cast<const unsigned char*>(x)+i*xs;
                const float* input=reinterpret_cast<const float*>(src);
                if (count>1 && xs!=D*sizeof(float)) {
                    for (int k=0;k<count;++k)
                        std::memcpy(packed.data()+k*D,src+k*xs,D*sizeof(float));
                    input=packed.data();
                }
                auto out=active->apply(layer,input,true,count);
                for (float v:out) if (!std::isfinite(v)) throw std::runtime_error("nonfinite expert output");
                for (int k=0;k<count;++k)
                    std::memcpy(reinterpret_cast<unsigned char*>(y)+(i+k)*ys,out.data()+k*D,D*sizeof(float));
                visits.at(layer)+=count;
                ++submissions;
            }
            return;
        }
    } catch (...) { failure=std::current_exception(); }
    for (int64_t i=0;i<rows;++i)
        std::memset(reinterpret_cast<unsigned char*>(y)+i*ys,0,D*sizeof(float));
}

static void frame(const char* text,unsigned len) {
    std::fwrite(&len,4,1,stdout);
    if (len) std::fwrite(text,1,len,stdout);
    std::fflush(stdout);
}

static void generate(llama_model* model, const std::string& prompt, int limit) {
    const auto* vocab=llama_model_get_vocab(model);
    std::vector<llama_token> tokens(2048);
    int n=llama_tokenize(vocab,prompt.data(),int(prompt.size()),tokens.data(),int(tokens.size()),true,true);
    if (n<=0 || n+limit>2048) throw std::runtime_error("prompt and generation exceed 2048 tokens");
    auto params=llama_context_default_params();
    params.n_ctx=2048;
    params.n_batch=256;
    params.n_ubatch=128;
    params.n_threads=params.n_threads_batch=8;
    auto ctx=std::unique_ptr<llama_context,decltype(&llama_free)>(llama_init_from_model(model,params),llama_free);
    if (!ctx) throw std::runtime_error("context creation failed");
    auto batch=std::unique_ptr<llama_batch_ext,decltype(&llama_batch_ext_free)>(llama_batch_ext_init(ctx.get()),llama_batch_ext_free);
    auto sampler=std::unique_ptr<llama_sampler,decltype(&llama_sampler_free)>(llama_sampler_init_greedy(),llama_sampler_free);
    if (!batch || !sampler) throw std::runtime_error("sampler or batch creation failed");
    int pos=0, emitted=0, steps=0;
    llama_token next=0;
    unsigned calls=0;
    submissions=0;
    auto start=Clock::now();
    auto first=start;
    while (emitted<limit) {
        llama_batch_ext_clear(batch.get());
        int size=pos<n ? std::min(128,n-pos) : 1;
        for (int j=0;j<size;++j) {
            int idx=llama_batch_ext_add_token(batch.get(),0,pos<n ? tokens[pos+j] : next);
            if (idx<0) throw std::runtime_error("batch insertion failed");
            const llama_pos location=pos+j;
            if (!llama_batch_ext_set_pos(batch.get(),idx,&location)) throw std::runtime_error("position failed");
        }
        llama_batch_ext_set_output_logits(batch.get(),size-1,true);
        visits.fill(0);
        if (llama_process(ctx.get(),LLAMA_PROCESS_TYPE_DECODE,batch.get()))
            throw std::runtime_error("decode failed");
        llama_synchronize(ctx.get());
        if (failure) std::rethrow_exception(failure);
        for (auto count:visits) {
            if (!count || (size==1 && count!=1)) throw std::runtime_error("missing or repeated TwinRoute layer");
            calls+=count;
        }
        ++steps;
        pos+=size;
        if (pos<n) continue;
        next=llama_sampler_sample(sampler.get(),ctx.get(),-1);
        if (llama_vocab_is_eog(vocab,next)) break;
        char piece[4096];
        int len=llama_token_to_piece(vocab,next,piece,sizeof(piece),0,false);
        if (len<0) throw std::runtime_error("invalid piece");
        if (len) frame(piece,unsigned(len));
        if (!emitted) first=Clock::now();
        ++emitted;
    }
    const auto end=Clock::now();
    std::fprintf(stderr,"TwinRoute prompt=%d generated=%d steps=%d layers=40/40 expert_calls=%u tile=%d groups=%u first=%.3fs elapsed=%.3fs\n",
        n,emitted,steps,calls,tile,submissions,std::chrono::duration<double>(first-start).count(),
        std::chrono::duration<double>(end-start).count());
    if (!emitted) throw std::runtime_error("empty generation");
}

int wmain(int argc,wchar_t** argv) try {
    if (argc!=2) throw std::runtime_error("use gpu/text.py");
    _setmode(_fileno(stdin),_O_BINARY);
    _setmode(_fileno(stdout),_O_BINARY);
    char magic[4];
    read_exact(stdin,magic,4);
    unsigned cut=get<unsigned>(),limit=get<unsigned>();
    if (std::memcmp(magic,"TR05",4) || limit<1 || limit>512) throw std::runtime_error("bad request");
    Banks banks(argv[1],40,0,cut);
    active=&banks;
    tr_bind_batch_ffn(run_ffn);
    llama_log_set([](ggml_log_level level,const char* text,void*) {
        if (std::strstr(text,"unused tensor blk.40.")) return;
        if (std::strstr(text,"tensor overrides to CPU are used with mmap")) return;
        if (std::getenv("TR_VERBOSE")) { std::fputs(text,stderr); return; }
        if (level==GGML_LOG_LEVEL_ERROR || level==GGML_LOG_LEVEL_WARN) std::fputs(text,stderr);
    },nullptr);
    ggml_backend_load_all_from_path(".");
    llama_backend_init();
    auto mp=llama_model_default_params();
    const std::string graph_device=env_string("TR_GRAPH_DEVICE");
    ggml_backend_dev_t devices[2]={nullptr,nullptr};
    std::vector<llama_model_tensor_buft_override> overrides;
    if (!graph_device.empty()) {
        if (graph_device!="CUDA0" && graph_device!="ROCm0")
            throw std::runtime_error("TR_GRAPH_DEVICE must be CUDA0 or ROCm0");
        std::string runtime=env_string("TR_GPU_RUNTIME");
        if (runtime.empty()) throw std::runtime_error("TR_GPU_RUNTIME is required for GPU graph");
        const std::string plugin=runtime+"\\"+(graph_device=="CUDA0" ? "ggml-cuda.dll" : "ggml-hip.dll");
        if (!ggml_backend_load(plugin.c_str()))
            throw std::runtime_error("failed to load graph backend: "+plugin);
        devices[0]=ggml_backend_dev_by_name(graph_device.c_str());
        if (!devices[0]) throw std::runtime_error("graph backend device not found");
        mp.devices=devices;
        mp.n_gpu_layers=-1;
        mp.split_mode=LLAMA_SPLIT_MODE_NONE;
        // TwinRoute owns every expert bank. Keep the llama copies out of VRAM;
        // they remain metadata-only from the graph's point of view.
        overrides.push_back({"blk\\.[0-9]+\\.ffn_.*", ggml_backend_cpu_buffer_type()});
        overrides.push_back({nullptr,nullptr});
        mp.tensor_buft_overrides=overrides.data();
        std::fprintf(stderr,"TwinRoute non-expert graph target: %s (%s)\n",graph_device.c_str(),plugin.c_str());
    } else {
        mp.n_gpu_layers=0;
    }
    mp.use_extra_bufts=false;
    mp.load_mode=LLAMA_LOAD_MODE_MMAP;
    const auto path=std::wstring_convert<std::codecvt_utf8_utf16<wchar_t>>{}.to_bytes(argv[1]);
    auto model=std::unique_ptr<llama_model,decltype(&llama_model_free)>(llama_model_load_from_file(path.c_str(),mp),llama_model_free);
    if (!model) throw std::runtime_error("model load failed");
    frame(nullptr,0);
    for (;;) {
        unsigned bytes=get<unsigned>();
        if (!bytes) break;
        tile=int(get<unsigned>());
        if (tile<1 || tile>Tile) throw std::runtime_error("invalid prefill tile");
        if (bytes>65536) throw std::runtime_error("message too large");
        std::string prompt(bytes,' ');
        read_exact(stdin,&prompt[0],bytes);
        generate(model.get(),prompt,int(limit));
        frame(nullptr,0);
    }
    model.reset();
    llama_backend_free();
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"TwinRoute: %s\n",e.what());
    return 1;
}
