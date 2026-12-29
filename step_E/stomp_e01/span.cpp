// A convex footprint is one integer interval per grid row. Road segments
// are two-vertex shapes, always closed supercovers. No edge clamping.
#include <cmath>
#include <algorithm>
#include <vector>
#include <climits>
using namespace std;
namespace {
constexpr double eps=1e-9; // grid units; ties are inclusive
struct Row {int lo=INT_MAX,hi=INT_MIN;};
struct Rows {int start; vector<Row> span;};
struct Grid {
    double ox,oy,r; int nx,ny;
    Grid(double spacing,double px,double py):ox(-80+spacing*px),oy(-80+spacing*py),r(spacing),
        nx(lround(320/r)-(px!=0)),ny(lround(160/r)-(py!=0)){}
    Rows fill(const double* p,int n,bool touch)const {
        if(n==2) touch=true;
        double lower=1e20,upper=-1e20;
        for(int i=0;i<n;i++){
            double y=(p[2*i+1]-oy)/r;
            lower=min(lower,y);upper=max(upper,y);
        }
        auto first=[touch](double v){return int(ceil(v-(touch?1.:.5)-eps));};
        auto last=[touch](double v){return int(floor(v-(touch?0.:.5)+eps));};
        int a=max(0,first(lower)),b=min(ny-1,last(upper));
        Rows out{a,vector<Row>(max(0,b-a+1))};
        for(int j=1;j<n;j++){
            double x0=(p[2*j-2]-ox)/r,x1=(p[2*j]-ox)/r;
            double y0=(p[2*j-1]-oy)/r,y1=(p[2*j+1]-oy)/r;
            if(y1<y0){swap(y1,y0);swap(x1,x0);}
            int end=min(b,last(y1));
            for(int k=max(a,first(y0));k<=end;k++){
                double s=x0,t=x1;
                if(y1-y0>1e-13){
                    auto at=[&](double y){return x0+(x1-x0)*clamp((y-y0)/(y1-y0),0.,1.);};
                    s=at(k+(touch?0.:.5));t=at(k+(touch?1.:.5));
                }
                Row &row=out.span[k-a];
                row.lo=min(row.lo,max(0,first(min(s,t))));
                row.hi=max(row.hi,min(nx-1,last(max(s,t))));
            }
        }
        return out;
    }
};
double nearest(const Rows& a,const Rows& b){
    int best=INT_MAX;
    for(int i=0;i<(int)a.span.size();i++){
        auto x=a.span[i];
        if(x.lo>x.hi)continue;
        const int center=a.start+i-b.start;
        for(int j=0;j<(int)b.span.size();j++){
            const int y2=(j-center)*(j-center);
            if(y2>=best){if(j>=center)break;continue;}
            auto z=b.span[j];
            if(z.lo>z.hi)continue;
            int dx=max({0,x.lo-z.hi,z.lo-x.hi});
            best=min(best,dx*dx+y2);
            if(!best)return 0.;
        }
    }
    return best==INT_MAX?INFINITY:sqrt(double(best));
}
}
extern "C" void pairs(const double *p,const int *offset,int n,const int *ij,int m,
                      double r,double px,double py,int touch,double *out){
    Grid g(r,px,py);
    vector<Rows> v; v.reserve(n);
    for(int i=0;i<n;i++)v.push_back(g.fill(p+2*offset[i],offset[i+1]-offset[i],touch));
    for(int i=0;i<m;i++)out[i]=r*nearest(v[ij[2*i]],v[ij[2*i+1]]);
}
extern "C" int occupied(const double *p,int n,double r,double px,double py,int touch,int *out,int cap){
    auto a=Grid(r,px,py).fill(p,n,touch);
    int k=0;
    for(int i=0;i<(int)a.span.size();i++)
        for(int x=a.span[i].lo;x<=a.span[i].hi;x++){
            if(k>=cap)return -1;
            out[2*k]=x; out[2*k+1]=i+a.start; k++;
        }
    return k;
}
