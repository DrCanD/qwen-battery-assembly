// Independent batch-one CPU reference for the pinned ASML v2 Qwen3 encoder.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <immintrin.h>
#include <fcntl.h>
#include <omp.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
using Vec=std::vector<float>;
using Byte=std::uint8_t;
template<typename T> T read_value(const Byte* p) {
    T x; std::memcpy(&x,p,sizeof(x)); return x;
}
struct Map {
    int fd;
    size_t size;
    const Byte* base;
    explicit Map(const char* path) {
        fd=open(path,O_RDONLY);struct stat s{};
        if(fd<0 || fstat(fd,&s)!=0)throw std::runtime_error("Cannot read weights");
        size=s.st_size;base=static_cast<const Byte*>(mmap(nullptr,size,PROT_READ,MAP_PRIVATE,fd,0));
        if(base==MAP_FAILED)throw std::runtime_error("Cannot map weights");
    }
    ~Map(){munmap(const_cast<Byte*>(base),size);close(fd);}
};
static size_t aligned(size_t n){return (n+63)&~size_t(63);}
struct Matrix {const Byte* data;int rows,cols;};
struct Layer {
    const float *in,*qn,*kn,*post;
    Matrix q,k,v,o,gate,up,down;
};
static float horizontal_sum(__m256 a){
    __m128 x=_mm_add_ps(_mm256_castps256_ps128(a),_mm256_extractf128_ps(a,1));
    x=_mm_hadd_ps(x,x);x=_mm_hadd_ps(x,x);return _mm_cvtss_f32(x);
}
static void project(const Matrix& m,const Vec& x,Vec& y,int threads){
    const int n=m.cols, blocks=n/32;
    alignas(32) std::int8_t quant[4096];
    alignas(32) float xs[128];
    for(int b=0;b<blocks;b++){
        float vmax=0;
        for(int j=0;j<32;j++)vmax=std::max(vmax,std::abs(x[32*b+j]));
        const float inv=vmax>0?127.f/vmax:0.f;
        xs[b]=vmax*(1.f/127.f);
        for(int j=0;j<32;j++)
            quant[b*32+j]=static_cast<std::int8_t>(std::clamp(std::nearbyint(x[32*b+j]*inv),-127.f,127.f));
    }
    const size_t stride=n+blocks*2;
    #pragma omp parallel for schedule(static) if(threads>1) num_threads(threads)
    for(int r=0;r<m.rows;r++){
        const Byte* w=m.data+r*stride;
        __m256 sums[4]={_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps()};
        for(int b=0;b<blocks;b++){
            __m256i a=_mm256_load_si256(reinterpret_cast<const __m256i*>(quant+32*b));
            __m256i z=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w+32*b));
            __m256i pairs=_mm256_maddubs_epi16(_mm256_abs_epi8(a),_mm256_sign_epi8(z,a));
            __m256 acc=_mm256_cvtepi32_ps(_mm256_madd_epi16(pairs,_mm256_set1_epi16(1)));
            float scale=_cvtsh_ss(read_value<std::uint16_t>(w+n+2*b))*xs[b];
            sums[b&3]=_mm256_fmadd_ps(acc,_mm256_set1_ps(scale),sums[b&3]);
        }
        y[r]=horizontal_sum(_mm256_add_ps(_mm256_add_ps(sums[0],sums[1]),_mm256_add_ps(sums[2],sums[3])));
    }
}
static void norm(const float* x,const float* w,float* out,int dim,float eps){
    float sum=0;
    for(int i=0;i<dim;i++)sum+=x[i]*x[i];
    const float mult=1.f/std::sqrt(sum/dim+eps);
    for(int i=0;i<dim;i++)out[i]=(x[i]*mult)*w[i];
}
class Encoder {
    Map map;
    int d,ff,layers,nh,nkv,hd,qdim,kdim,threads;
    float eps,theta;
    std::vector<Layer> layer;
    const float* final_norm;
    Vec kvk,kvv;
    std::array<Vec,8> cs,sn;
public:
    Encoder(const char* filename,int nt):map(filename),threads(nt){
        auto h=map.base;
        if(read_value<unsigned>(h)!=0x4c4d5341 || read_value<int>(h+4)!=2)throw std::runtime_error("Expected ASML v2");
        d=read_value<int>(h+8);ff=read_value<int>(h+12);layers=read_value<int>(h+16);
        nh=read_value<int>(h+20);nkv=read_value<int>(h+24);hd=read_value<int>(h+28);qdim=nh*hd;kdim=nkv*hd;
        if(d!=1024||layers!=28||ff>4096||qdim>4096)throw std::runtime_error("Unexpected Qwen configuration");
        eps=read_value<float>(h+40);theta=read_value<float>(h+44);
        auto base=read_value<std::uint64_t>(h+80), stride=read_value<std::uint64_t>(h+88);
        if(read_value<std::uint64_t>(h+104)!=map.size)throw std::runtime_error("Bad size");
        final_norm=reinterpret_cast<const float*>(h+read_value<std::uint64_t>(h+96));
        for(int i=0;i<layers;i++){
            size_t off=base+i*stride; Layer a;
            auto vec=[&](int n){const auto* p=reinterpret_cast<const float*>(h+off);off+=4*n;return p;};
            auto mat=[&](int rows,int cols){off=aligned(off);Matrix m{h+off,rows,cols};off+=size_t(rows)*(cols+cols/16);return m;};
            a.in=vec(d);a.qn=vec(hd);a.kn=vec(hd);a.post=vec(d);
            a.q=mat(qdim,d);a.k=mat(kdim,d);a.v=mat(kdim,d);a.o=mat(d,qdim);
            a.gate=mat(ff,d);a.up=mat(ff,d);a.down=mat(d,ff);
            if(aligned(off)!=base+(i+1)*stride)throw std::runtime_error("Layer layout mismatch");
            layer.push_back(a);
        }
        kvk.resize(layers*8*kdim);kvv.resize(kvk.size());
        for(int t=0;t<8;t++)for(int j=0;j<hd/2;j++){
            double angle=t*std::pow(double(theta),-2.0*j/hd);
            cs[t].push_back(float(std::cos(angle)));sn[t].push_back(float(std::sin(angle)));
        }
    }
    void sequence(const Vec& in,Vec& states){
        Vec x(d),xb(d),q(qdim),k(kdim),v(kdim),att(qdim),gate(ff),up(ff);
        for(int t=0;t<8;t++){
            std::copy_n(in.data()+t*d,d,x.data());
            for(int l=0;l<layers;l++){
                const auto& a=layer[l];
                norm(x.data(),a.in,xb.data(),d,eps);
                project(a.q,xb,q,threads);project(a.k,xb,k,threads);project(a.v,xb,v,threads);
                auto qknorm=[&](Vec& z,int heads,const float* weight){
                    for(int h=0;h<heads;h++){
                        float* p=z.data()+h*hd;
                        norm(p,weight,p,hd,eps);
                        for(int j=0;j<hd/2;j++){
                            float x0=p[j],x1=p[j+hd/2];
                            p[j]=x0*cs[t][j]-x1*sn[t][j];p[j+hd/2]=x1*cs[t][j]+x0*sn[t][j];
                        }
                    }
                };
                qknorm(q,nh,a.qn);qknorm(k,nkv,a.kn);
                auto base=(l*8+t)*kdim;
                std::copy(k.begin(),k.end(),kvk.begin()+base);std::copy(v.begin(),v.end(),kvv.begin()+base);
                for(int h=0;h<nh;h++){
                    float score[8],max_score=-INFINITY,den=0;
                    int head_offset=(h/(nh/nkv))*hd;
                    for(int s=0;s<=t;s++){
                        const float* key=kvk.data()+(l*8+s)*kdim+head_offset;
                        float dot=0;for(int j=0;j<hd;j++)dot+=q[h*hd+j]*key[j];
                        score[s]=dot/std::sqrt(float(hd));max_score=std::max(max_score,score[s]);
                    }
                    for(int s=0;s<=t;s++){score[s]=std::exp(score[s]-max_score);den+=score[s];}
                    float* dst=att.data()+h*hd;std::fill_n(dst,hd,0.f);
                    for(int s=0;s<=t;s++){
                        const float* val=kvv.data()+(l*8+s)*kdim+head_offset;
                        float p=score[s]/den;for(int j=0;j<hd;j++)dst[j]+=p*val[j];
                    }
                }
                project(a.o,att,xb,threads);for(int j=0;j<d;j++)x[j]+=xb[j];
                norm(x.data(),a.post,xb.data(),d,eps);
                project(a.gate,xb,gate,threads);project(a.up,xb,up,threads);
                for(int j=0;j<ff;j++)gate[j]=(gate[j]/(1.f+std::exp(-gate[j])))*up[j];
                project(a.down,gate,xb,threads);for(int j=0;j<d;j++)x[j]+=xb[j];
                if(l==13&&t==7)std::copy_n(x.data(),d,states.data()+8*d);
            }
            norm(x.data(),final_norm,states.data()+t*d,d,eps);
        }
    }
};
int main(int argc,char** argv){
    if(argc!=3)return 2;
    std::ios::sync_with_stdio(false);std::cin.tie(nullptr);
    try{
        Encoder encoder(argv[1],std::stoi(argv[2]));
        Vec x(8192),h(9216);
        while(std::cin.read(reinterpret_cast<char*>(x.data()),x.size()*4)){
            encoder.sequence(x,h);
            std::cout.write(reinterpret_cast<const char*>(h.data()),h.size()*4).flush();
            if(!std::cout)return 3;
        }
        if(std::cin.gcount()!=0)return 2;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 2;}
}
