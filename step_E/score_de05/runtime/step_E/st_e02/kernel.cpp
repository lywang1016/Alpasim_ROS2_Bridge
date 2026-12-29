// Reuse the exact C01 raster convention and R2 signed convex distance.
#include "../stomp_e01/geometry.cpp"
#include <cstdint>
#include <numeric>
#include <unordered_map>
extern "C" void dynamic(int n,const double* bodies,const double* slots,double h,
                        int m,const double* actors,const double* info,double* out) {
    Grid grid(.25,0,0);
    vector<Box> objects;
    vector<int> by_time[64];
    for(int j=0;j<m;j++){
        objects.emplace_back(actors+10*j,4,grid);
        by_time[int(info[4*j])].push_back(j);
    }
    for(int i=0;i<n;i++){
        Box body(bodies+10*i,4,grid);
        double dgrid=INFINITY,dvec=INFINITY;
        int id=-1,raw=-1,mask=0;
        for(int j:by_time[int(slots[2*i])]){
            const auto& o=objects[j];
            auto p=info+4*j;
            if(!body.near(o,10.25)||abs(slots[2*i+1]-p[2])>(h+p[3])*.5)continue;
            if(empty_pixels(o.pixels))mask=4;
            double d=.25*nearest(body.pixels,o.pixels),v=gap(body,o);
            if(d<dgrid){dgrid=d;id=int(p[1]);}
            if(v<dvec){dvec=v;raw=int(p[1]);}
        }
        auto r=out+5*i;
        r[0]=min(10.,dgrid); r[1]=min(10.,dvec);
        r[2]=dgrid<=10?id:-1;r[3]=dvec<=10?raw:-1;r[4]=mask;
    }
}

// Geometry lookups here guide exploration only. Full plans are rescored in Python.
namespace st {
constexpr double rho=.36787944117144233, gain_a=1.-rho;
constexpr double lim=0.7841465995953674; // atan(2.85 * .35)
// The heuristic uses the same exposure components over a visited prefix.
// The denominator stays 64. Complete schedules are independently rescored.
struct Exposure{
    int ticks=0;
    double peak=0,sum=0;
    void update(double signed_clearance){
        ++ticks;
        double p=max(0.,.5-signed_clearance);
        double a=p/(p+.5);
        peak=max(peak,a);
        sum+=a;
    }
    double penalty(int first) const{
        return first ? ((65-first)/64.+ticks/64.+peak+sum/64.)*.25 : 0.;
    }
};
struct Label{
    Exposure oc,rd;
    double s=0,v=0,a=0,lo=0,hi=0,ds=0,ax=0,ay=0,omega=0,heading=0;
    double obs=10,road=2,effort=0,worst=0,score=0,b=0,early=0,first=0,second=0;
    int c=0,r=0,parent=-1,idx=0;
};
double square(double x){return x*x;}
double clear(double d,double cap){double x=clamp((d-.5)/(cap-.5),0.,1.);return x*(2-x);}
double risk(const Label& z,int t){
    double safety=min(clear(z.obs,10),clear(z.road,2));
    double quality=(6*safety+4/(1+z.effort/t))/17.;
    double c=z.oc.penalty(z.c), r=z.rd.penalty(z.r);
    if(z.c) return z.r ? 5*(1-(2*c+r)/3) : 5+5*(1-c);
    return z.r ? 20+40*(1-r) : 90+10*quality;
}
double bucket(double s,double scale){return floor(s*scale+.5);}
uint64_t code(const Label& z){
    uint64_t k=uint64_t(bucket(z.s,4));
    k=k*192+int(bucket(z.v,4));k=k*36+int(bucket(z.a+9,2));
    k=k*65+z.c;k=k*65+z.r;k=k*3+int(z.obs<=0);
    k=k*32+int((z.hi+z.lo+2)*7);
    k=k*4+(z.early<-.1?0:z.early>.1?2:1);
    return k;
}
}
extern "C" int solve_de05(int nt,int width,int m,const double* st,const double* obstacle,
    const double* road,const double* signed_o,const double* signed_r,
    const double* ref,int n,const double* curve,const double* state,
    const double* actions,int na,int rich,int exhaustive,double* trace,double* stats){
    using namespace st;
    double L=st[m-1], step=L/(n-1);
    Label start;
    start.v=state[0]; start.lo=start.hi=state[1]; start.a=state[2];start.ds=start.v*.1;
    vector<Label> beam{start},pool,next;
    pool.reserve(width*(na+8));
    vector<int> lut(n);
    for(int j=0,i=0;j<n;j++){
        while(i+1<m && abs(st[i+1]-step*j)<=abs(st[i]-step*j))i++;
        lut[j]=i;
    }
    for(int t=1;t<=nt;t++){
        double* log=stats+10*(t-1);
        pool.clear();
        for(int parent=0;parent<int(beam.size());parent++){
            auto& x=beam[parent];
            double vs=(ref[t]-ref[t-1])*10;
            double follower=(vs-x.v)*3+2*(ref[t-1]-x.s)-.35*x.a;
            double stop=(-x.v-.1*gain_a*(1+rho)*x.a+.1*rho*rho*rho*x.a/gain_a)/(.1*gain_a);
            double finish=-rho*x.a/gain_a;
            double maxv=curve[3*clamp(int((x.s+.24*x.v)/step),0,n-1)+2];
            double targets[]={t<=2?-8.92:-9.,t<=2?5.92:6.,follower,x.a,.6*x.a,stop,finish,(maxv-x.v)*3-.4*x.a,
                               (L-x.s-x.v*(nt-t+1)*.1)*2/square(max(.3,(nt-t+1)*.1))};
            for(int j=0;j<na+(exhaustive?0:9);j++){
                double b=j<na?actions[j]:clamp(targets[j-na],-9.,6.);
                log[0]++;
                if(j>=na && (abs(b)<1.e-10 || b>=6 || b<=-9)){log[1]++;continue;}
                Label z=x;
                z.a=b+(x.a-b)*rho;
                z.v=x.v+.1*b+.1*gain_a*(x.a-b);
                z.s=x.s+.1*x.v+.005*b+.01*rho*(x.a-b);
                double ds=z.s-x.s;
                if(z.v< -1e-10 || z.v>45+1e-10 || ds< -1e-11){log[2]++;continue;}
                if(x.a*z.a<0){
                    double dt=-.1*std::log(-b/(x.a-b));
                    double extremum=x.v+b*dt+.1*x.a;
                    if(extremum< -1e-10 || extremum>45+1e-10){log[2]++;continue;}
                }
                if(z.s>L+1e-10 || z.s< -1.e-10){log[3]++;continue;}
                double d=min(max(z.v,0.)/9.,(nt-t)*.1);
                if(!exhaustive && z.s+z.v*d-4.5*d*d>L+1.e-9){log[4]++;continue;}
                double q=clamp(z.s/step,0.,double(n-1));
                int i=min(n-2,int(q));
                int si=lut[int(q+.5)];
                double o=obstacle[(t-1)*m+si],r=road[si];
                if(!isfinite(o)||!isfinite(r)){log[5]++;continue;}
                if(o<=.5){ if(!z.c) z.c=t; z.oc.update(signed_o[(t-1)*m+si]); }
                if(signed_r[si]<=.5){ if(!z.r) z.r=t; z.rd.update(signed_r[si]); }
                z.obs=min(x.obs,o);z.road=min(x.road,r);
                z.heading=curve[3*i]+(q-i)*(curve[3*i+3]-curve[3*i]);
                double dy=z.heading-x.heading;
                z.ds=ds;
                z.ax=(ds-x.ds)*(t==1?200:100);
                z.omega=10*dy;z.ay=10*ds*z.omega;
                double fade=t==1?sqrt(rho):rho;
                double lo=atan2(2.85*(dy-.001),abs(ds)),hi=atan2(2.85*(dy+.001),abs(ds));
                double radius=(1-fade)*lim,lower=fade*x.lo-radius,upper=fade*x.hi+radius;
                z.lo=clamp(lo,lower,upper);z.hi=clamp(hi,lower,upper);
                double cmd=max(lo-fade*x.hi,fade*x.lo-hi)/radius;
                double accel=t==1 ? state[2]+(z.ax-state[2])/(1-2*rho):
                        t==2 ? state[2]+(z.ax-state[2])/(1-gain_a*gain_a):(z.ax-rho*x.ax)/gain_a;
                z.worst=max({z.worst,cmd,accel/6,-accel/9,hypot(max(-z.ax/9,z.ax/6),z.ay/6)});
                double norm=max({z.ax/2.4,-z.ax/4.05,abs(z.ay)/4.89,abs(z.omega)/.95});
                if(t>1)norm=max({norm,abs(z.ax-x.ax)*10/4.13,hypot(z.ax-x.ax,z.ay-x.ay)*10/8.37,abs(z.omega-x.omega)*10/1.93});
                z.effort+=square(norm);
                if(t==1)z.first=b;
                if(t==2)z.second=b;
                if(t<=15)z.early+=b*.1;
                double progress=min(1.,z.s/max(.1,ref[t]));
                double envelope=hypot(max(-z.a/9,z.a/6),square(z.v)*curve[3*i+1]/6);
                double cost=500.*max(0.,z.worst-.998)+min(8.,8.*max(0.,envelope-.94));
                double track=min(5.,abs(z.s-ref[t])/(1+ref[t])+.04*abs(z.v-vs));
                double quality=risk(z,t)+4*progress-.3*track-2.*(z.obs<=0);
                z.score=quality-cost;
                z.parent=parent;z.b=b;z.idx=pool.size();
                pool.push_back(z);
            }
        }
        if(pool.empty())return t-1;
        next.clear();
        vector<int> order(pool.size());
        vector<double> merit(pool.size());
        vector<char> used(pool.size(),0);
        unordered_map<uint64_t,int> buckets;
        buckets.reserve(width*2);
        int lanes=exhaustive?1:6;
        for(int lane=0;lane<lanes;lane++){
            int target=exhaustive?width:width*(lane+1)/lanes;
            int count=0;
            for(auto& p:pool){
                if(used[p.idx])continue;
                double penalty=700*max(0.,p.worst-.998);
                double base=-penalty-min(3.,p.effort/t*.05);
                double vref=(ref[t]-ref[t-1])*10;
                double vcap=curve[3*clamp(int((p.s+.15*p.v)/step),0,n-1)+2];
                double diff=p.s-ref[t];
                double score=p.score;
                if(lane==0){
                    double wave=min(3.5,.55*L/6.4);
                    double lead=wave*(1.-cos(2*M_PI*t/64.))*64./(20*M_PI);
                    score=base-abs(diff-lead)-.85*abs(p.v-vref-wave*sin(2*M_PI*t/64.))-.02*abs(p.a);
                }
                if(lane==1)score=base-p.v-.25*p.s-.015*p.a;
                if(lane==2)score=base-.75*abs(diff)-abs(p.v-vref)-.1*abs(p.a);
                if(lane==3)score=base-.4*abs(p.v-min(vref*.64,vcap))-.03*abs(p.a)+.02*p.obs;
                if(lane==4)score=base+min(p.obs,3.)+min(p.road,1.)-.35*abs(p.v-min(vref,vcap))-.15*abs(p.a);
                if(rich && t<12 && lane==3)score=base-p.worst-.1*abs(p.v-vcap);
                merit[p.idx]=score;order[count++]=p.idx;
            }
            auto comp=[&](int a,int b){return merit[a]!=merit[b]?merit[a]>merit[b]:a<b;};
            int sorted=0;
            while(sorted<count && int(next.size())<target){
                int end=min(count,sorted+max(width/2,32));
                if(end<count) nth_element(order.begin()+sorted,order.begin()+end,order.begin()+count,comp);
                sort(order.begin()+sorted,order.begin()+end,comp);
                for(;sorted<end && int(next.size())<target;sorted++){
                    auto z=pool[order[sorted]];
                    used[z.idx]=1;
                    if(!exhaustive && ++buckets[code(z)]>3){log[6]++;continue;}
                    z.idx=next.size();next.push_back(z);
                }
            }
        }
        log[7]=pool.size()-next.size()-log[6];
        log[8]=next.size();
        for(const auto& z:next){
            double* dest=trace+((t-1)*width+z.idx)*20;
            double vals[]={z.s,z.v,z.a,z.b,double(z.parent),double(z.c),double(z.r),z.obs,z.road,
                 z.lo,z.hi,z.ax,z.ay,z.omega,z.effort,z.worst,z.score,z.first,z.second,z.early};
            copy(vals,vals+20,dest);
            log[9]+=z.worst<=1+1e-9;
        }
        beam.swap(next);
    }
    return nt;
}
