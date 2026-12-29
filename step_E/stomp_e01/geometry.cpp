// Build this translation unit only. Include the unchanged C01 rasterizer.
#include "span.cpp"
#include <array>
namespace {
struct P {
    double x,y;
    P operator+(P a)const{return {x+a.x,y+a.y};}
    P operator-(P a)const{return {x-a.x,y-a.y};}
    P operator*(double a)const{return {x*a,y*a};}
    double dot(P a)const{return x*a.x+y*a.y;}
    double cross(P a)const{return x*a.y-y*a.x;}
    double len()const{return hypot(x,y);}
    P perp()const{return {-y,x};}
};
P get(const double* p){return {p[0],p[1]};}
bool crosses(P a,P b,P c,P d){
    P u=b-a,v=d-c;
    if(abs(u.cross(v))<1e-12)return false;
    double t=(c-a).cross(v)/u.cross(v), r=(c-a).cross(u)/u.cross(v);
    return t>=0 && t<=1 && r>=0 && r<=1;
}
struct Box{
    P c,x,y,lo,hi;
    double w,h;
    const double* v;
    int n;
    Rows pixels;
    Box(const double* z,int count,const Grid& grid): v(z), n(count){
        P a=get(z), b=get(z+2), d=n==2?a:get(z+6);
        c=a+((b-a)+(d-a))*.5;
        w=.5*(b-a).len(); h=.5*(d-a).len();
        x=(b-a)*(1/(2*w)); y=x.perp();
        P r{abs(x.x)*w+abs(y.x)*h,abs(x.y)*w+abs(y.y)*h};
        lo=c-r;hi=c+r;
        pixels=grid.fill(v,n==2?2:5,false);
    }
    bool near(const Box& b,double d) const{
        return (lo.x-d<=b.hi.x && hi.x+d>=b.lo.x && lo.y-d<=b.hi.y && hi.y+d>=b.lo.y);
    }
    double radius(P a)const{return w*abs(x.dot(a))+h*abs(y.dot(a));}
    double dist(P a)const{
        a=a-c;
        return hypot(max(0.,abs(a.dot(x))-w),max(0.,abs(a.dot(y))-h));
    }
};
// For intersecting convex boxes, erode the ego box in its own axes until
// contact is lost. The separating-axis inequalities give the exact depth.
// A rail segment is a box with one zero half-extent.
double gap(const Box& e,const Box& other){
    double depth=min(e.w,e.h);
    for(P a:{e.x,e.y,other.x,other.y}){
        double slack=e.radius(a)+other.radius(a)-abs((e.c-other.c).dot(a));
        depth=min(depth,slack/(abs(e.x.dot(a))+abs(e.y.dot(a))));
    }
    if(depth>=-1.e-10) return -max(0.,depth);
    double d=1e30;
    for(int i=0;i<e.n;i++)d=min(d,other.dist(get(e.v+2*i)));
    for(int i=0;i<other.n;i++)d=min(d,e.dist(get(other.v+2*i)));
    return d;
}
bool empty_pixels(const Rows& r){
    for(auto v:r.span)if(v.lo<=v.hi)return false;
    return true;
}
}
extern "C" void spatial_layers(int n,const double* bodies,const double* world,double height,
                               int m,const double* lines,const double* metadata,
                               int k,const double* obs,const double* obszh,double* out){
    Grid grid(.25,0,0);
    vector<Box> edges,objects;
    for(int j=0;j<m;j++)edges.emplace_back(lines+4*j,2,grid);
    for(int j=0;j<k;j++)objects.emplace_back(obs+10*j,4,grid);
    bool crossed=false;
    P prior{0,0};
    for(int i=0;i<n;i++){
        Box e(bodies+i*10,4,grid);
        const double* w=world+i*3;
        double oraw=INFINITY,ogap=INFINITY,rraw=INFINITY,rgap=INFINITY,tip=INFINITY;
        int om=0,rm=0;
        for(int j=0;j<k;j++){
            const auto& o=objects[j];
            if(!e.near(o,10.25) || abs(w[2]-obszh[2*j])>(height+obszh[2*j+1])*.5)continue;
            if(empty_pixels(o.pixels))om=4;
            oraw=min(oraw,.25*nearest(e.pixels,o.pixels));ogap=min(ogap,gap(e,o));
        }
        for(int j=0;j<m;j++){
            const auto& r=edges[j];
            if(!e.near(r,2.25))continue;
            const double* info=metadata+8*j;
            P a=get(info),v=get(info+3)-a;
            double f=(get(w)-a).dot(v)/v.dot(v);
            double dz0=abs(info[2]-w[2]),dz1=abs(info[5]-w[2]);
            if((dz0<=3)!=(dz1<=3))rm=7;
            if(abs(info[2]+clamp(f,0.,1.)*(info[5]-info[2])-w[2])>3)continue;
            double d=.25*nearest(e.pixels,r.pixels);
            rraw=min(rraw,d);
            rgap=min(rgap,gap(e,r));
            if((f<0 && info[6])||(f>1 && info[7]))tip=min(tip,d);
            if(i && crosses(prior,e.c,get(r.v),get(r.v+2)))crossed=true;
        }
        if(tip<=2.25 && tip==rraw && rraw>2)rm=8;
        prior=e.c;
        double* row=out+7*i;
        row[0]=min(10.,oraw);row[1]=min(10.,ogap);row[2]=min(2.,rraw);
        row[3]=min(2.,rgap);row[4]=om;row[5]=rm;row[6]=crossed && rgap>1e-10;
    }
}
