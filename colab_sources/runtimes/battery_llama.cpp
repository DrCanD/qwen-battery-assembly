// Application adapter for the public llama.cpp Qwen3 inference and embedding APIs.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
using F=std::vector<float>;
using D=std::vector<double>;
constexpr int E=1024,T=8,Z=432,P=144;
template<class V> void read_values(std::ifstream& in,V& v,size_t n){
    v.resize(n); in.read(reinterpret_cast<char*>(v.data()),n*sizeof(v[0]));
    if(!in)throw std::runtime_error("Truncated head");
}
template<class A> void read_fixed(std::ifstream& in,A& a){in.read(reinterpret_cast<char*>(&a),sizeof(a));if(!in)throw std::runtime_error("Bad header");}
struct Seed{std::array<F,7> p;std::array<F,3> r;D mu,sd,lin,centers,coef;};
struct Head{
    std::array<uint32_t,7> dims;uint32_t n;double nominal;F tokens;std::array<Seed,3> seeds;
    D bias,gamma;
    explicit Head(const char* path){
        std::ifstream in(path,std::ios::binary);char magic[8];read_fixed(in,magic);
        if(std::memcmp(magic,"BATHEAD1",8))throw std::runtime_error("Bad head magic");
        read_fixed(in,dims);read_fixed(in,n);read_fixed(in,nominal);read_values(in,tokens,T*E);
        for(auto& s:seeds){
            for(int j=0;j<7;j++)read_values(in,s.p[j],dims[j]*E);
            for(auto& r:s.r)read_values(in,r,E*P);
            read_values(in,s.mu,Z);read_values(in,s.sd,Z);read_values(in,s.lin,Z);
            read_values(in,s.centers,std::max<size_t>(1,n*Z));read_values(in,s.coef,std::max<size_t>(1,n));
        }
        read_values(in,bias,3);read_values(in,gamma,3);
        if(in.peek()!=std::ifstream::traits_type::eof())throw std::runtime_error("Trailing head bytes");
    }
};
float half_round(float x){
    float a=std::fabs(x);if(a<0x1p-14f)return std::copysign(std::nearbyint(a*0x1p24f)*0x1p-24f,x);
    if(a>=65520.f)return std::copysign(INFINITY,x);
    uint32_t u;std::memcpy(&u,&x,4);u=(u+0xfffu+((u>>13)&1u))&0xffffe000u;std::memcpy(&x,&u,4);return x;
}
void linear(const float* x,const F& w,float* out,int m,int n){
    std::fill_n(out,n,0.f);
    for(int i=0;i<m;i++)for(int j=0;j<n;j++)out[j]=std::fma(x[i],w[i*n+j],out[j]);
}
float hsum(const float* x){return ((x[0]+x[4])+(x[1]+x[5]))+((x[2]+x[6])+(x[3]+x[7]));}
void normalize(F& v){
    float a[8]{},b[8]{};
    for(int i=0;i<E;i++)a[i%8]+=v[i];
    float mean=hsum(a)/E;
    for(int i=0;i<E;i++){v[i]-=mean;b[i%8]=std::fma(v[i],v[i],b[i%8]);}
    float s=1.f/std::sqrt(hsum(b)/E+1.e-5f);for(float& val:v)val*=s;
}
void embeds(const Head& h,int k,const float* x,F& out){
    int pos=0;for(int j=0;j<7;j++){
        float* y=out.data()+j*E;linear(x+pos,h.seeds[k].p[j],y,h.dims[j],E);
        for(int i=0;i<E;i++)y[i]=half_round(y[i]+h.tokens[j*E+i]);pos+=h.dims[j];
    }
    std::copy_n(h.tokens.data()+7*E,E,out.data()+7*E);
}
double estimate(const Head& h,int k,const F& states){
    const auto& s=h.seeds[k];F x(E),z(Z);D t(Z);
    for(int j=0;j<3;j++){
        if(j==1){std::fill(x.begin(),x.end(),0.f);for(int p=0;p<7;p++)for(int i=0;i<E;i++)x[i]+=states[p*E+i];for(float& val:x)val*=1.f/7.f;}
        else std::copy_n(states.data()+(j==0?7:8)*E,E,x.data());
        normalize(x);linear(x.data(),s.r[j],z.data()+j*P,E,P);
    }
    double sum=h.bias[k];
    for(int i=0;i<Z;i++){t[i]=std::clamp((double(z[i])-s.mu[i])/s.sd[i],-8.,8.);sum=std::fma(t[i],s.lin[i],sum);}
    for(unsigned int j=0;j<h.n;j++){double d=0.;for(int i=0;i<Z;i++){double dx=t[i]-s.centers[j*Z+i];d=std::fma(dx,dx,d);}sum=std::fma(std::exp(h.gamma[k]*d),s.coef[j],sum);}
    return sum;
}
struct Capture{F* states=nullptr;bool found=false;};
bool final_node(ggml_tensor* t,bool ask,void* ptr){
    if(ask)return std::strcmp(t->name,"result_norm")==0;
    auto& c=*static_cast<Capture*>(ptr);
    if(c.states&&t->type==GGML_TYPE_F32&&t->ne[0]==E&&t->ne[1]==T){
        for(int i=0;i<T;i++)ggml_backend_tensor_get(t,c.states->data()+i*E,i*t->nb[1],E*sizeof(float));
        c.found=true;
    }
    return true;
}
struct Encoder{
    llama_model* model=nullptr;llama_context* ctx=nullptr;llama_batch batch{};Capture capture;
    const bool pool;
    Encoder(const char* path,int nt,bool pool):pool(pool){
        ggml_backend_load_all();llama_backend_init();auto mp=llama_model_default_params();mp.n_gpu_layers=0;
        model=llama_model_load_from_file(path,mp);if(!model)throw std::runtime_error("llama_model_load_from_file failed");
        auto cp=llama_context_default_params();cp.n_ctx=64;cp.n_batch=T;cp.n_ubatch=T;
        cp.n_threads=cp.n_threads_batch=nt;cp.n_seq_max=1;cp.embeddings=true;
        cp.attention_type=LLAMA_ATTENTION_TYPE_CAUSAL;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cp.type_k=GGML_TYPE_F32;cp.type_v=GGML_TYPE_F32;cp.offload_kqv=false;cp.op_offload=false;
        cp.pooling_type=pool?LLAMA_POOLING_TYPE_LAST:LLAMA_POOLING_TYPE_NONE;
        if(pool){cp.cb_eval=final_node;cp.cb_eval_user_data=&capture;}
        ctx=llama_init_from_model(model,cp);if(!ctx)throw std::runtime_error("llama_init_from_model failed");
        llama_set_embeddings_layer_inp(ctx,14,true);batch=llama_batch_init(T,E,1);
    }
    ~Encoder(){llama_batch_free(batch);llama_free(ctx);llama_model_free(model);llama_backend_free();}
    void forward(const F& in,F& out){
        llama_memory_clear(llama_get_memory(ctx),true);batch.n_tokens=T;
        std::copy(in.begin(),in.end(),batch.embd);
        for(int i=0;i<T;i++){batch.pos[i]=i;batch.n_seq_id[i]=1;batch.seq_id[i][0]=0;batch.logits[i]=1;}
        capture.states=&out;capture.found=false;
        if(llama_decode(ctx,batch))throw std::runtime_error("llama_decode failed");
        llama_synchronize(ctx);
        if(pool){if(!capture.found)throw std::runtime_error("Unpooled result_norm not captured");}
        else for(int i=0;i<T;i++){const float* p=llama_get_embeddings_ith(ctx,i);if(!p)throw std::runtime_error("Missing final state");std::copy_n(p,E,out.data()+i*E);}
        const float* middle=llama_get_embeddings_layer_inp(ctx,14);if(!middle)throw std::runtime_error("Missing middle state");
        std::copy_n(middle+7*E,E,out.data()+8*E);capture.states=nullptr;
    }
};
size_t recv(float* dst,size_t n){
    size_t read=std::fread(dst,sizeof(float),n,stdin);if(read&&read!=n)throw std::runtime_error("Partial input record");return read;
}
void send(const void* data,size_t bytes){if(std::fwrite(data,1,bytes,stdout)!=bytes||std::fflush(stdout))throw std::runtime_error("Write failed");}
int main(int argc,char** argv){
    try{
        if(argc!=5)throw std::runtime_error("usage: battery-llama model.gguf head.bin threads pool|stock|states|stock-states|embeds|readout");
        std::string mode=argv[4];Head head(argv[2]);F x(215),in(T*E),out(9*E);
        if(mode=="embeds"){while(recv(x.data(),x.size()))for(int k=0;k<3;k++){embeds(head,k,x.data(),in);send(in.data(),in.size()*4);}return 0;}
        if(mode=="readout"){while(recv(out.data(),out.size())){double h=estimate(head,0,out);send(&h,8);}return 0;}
        Encoder encoder(argv[1],std::stoi(argv[3]),mode=="pool"||mode=="states");
        if(mode=="states"||mode=="stock-states"){while(recv(in.data(),in.size())){encoder.forward(in,out);send(out.data(),out.size()*4);}return 0;}
        while(recv(x.data(),x.size())){
            double soh=0;for(int k=0;k<3;k++){embeds(head,k,x.data(),in);encoder.forward(in,out);soh+=estimate(head,k,out);}
            soh/=3.;double soc=std::clamp(1.-double(x.back())/(head.nominal*std::clamp(soh,.1,1.4)),0.,1.);
            double answer[]={soc,soh};send(answer,sizeof(answer));
        }
        return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 2;}
}
