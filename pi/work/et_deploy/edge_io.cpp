// Application adapter for the public llama.cpp Qwen3 inference and embedding APIs.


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

extern "C" void* battery_open(const char* path){return new Head(path);}
extern "C" void battery_close(void* p){delete static_cast<Head*>(p);}
extern "C" void battery_embed(void* ptr,const float* x,float* dest){
    const Head& h=*static_cast<Head*>(ptr);F y(T*E);
    for(int k=0;k<3;k++){embeds(h,k,x,y);std::copy(y.begin(),y.end(),dest+k*T*E);}
}
extern "C" void battery_finish(void* ptr,const float* hs,float draw,double* answer){
    const Head& h=*static_cast<Head*>(ptr);double sum=0.;F y(9*E);
    for(int k=0;k<3;k++){std::copy_n(hs+k*9*E,9*E,y.data());sum+=estimate(h,k,y);}
    sum/=3.;answer[0]=std::clamp(1.-double(draw)/(h.nominal*std::clamp(sum,.1,1.4)),0.,1.);answer[1]=sum;
}
