// Fixed-width learned-state beam search: no simulator model or true physical parameters.
#include <math.h>
#include <stddef.h>
#define WIDTH 6
#define MAXC 102
static double norm2(double x,double y){return sqrt(x*x+y*y);}
static double risksev(const double *s){
  if(!isfinite(s[0])||!isfinite(s[1])||!isfinite(s[2])||!isfinite(s[3]))return 1e6;
  double x=fabs(s[0]),y=fabs(s[1]),v=norm2(s[2],s[3]);
  double r=fmax(0.,fmax(x/.5-1.,fmax(y/.29-1.,v/.75-1.)));
  if(x<.042&&y<.065)r=fmax(r,fmin(1.-x/.042,1.-y/.065));
  return r;
}
static void transition(const double *s,const double *a,const double *w,double *out){
  double vn=norm2(s[2],s[3]),an=norm2(a[0],a[1]);
  double f[21]={1.,s[0],s[1],s[2],s[3],a[0],a[1],
     s[2]/(vn+.08),s[3]/(vn+.08),a[0]/(an+.2),a[1]/(an+.2),
     s[2]*vn,s[3]*vn,a[0]*an,a[1]*an,s[2]*an,s[3]*an,a[0]*vn,a[1]*vn,s[0]*vn,s[1]*vn};
  for(int j=0;j<4;j++){
     double v=0.;
     for(int i=0;i<21;i++)v+=f[i]*w[i*4+j];
     out[j]=v+(j<2?s[j]:0.);
  }
}
// policy mode 0 soft risk, 1 no risk penalty, 2 hard predicted guard.
int bank_beam(const double *initial,const double *actions,const double *w,const double *goals,const int *pause,int H,int mode,int *info){
  double states[WIDTH][4]={{initial[0],initial[1],initial[2],initial[3]}};
  double costs[WIDTH]={0.};int first[WIDTH]={-1};int N=1,ret=0;
  info[0]=0;info[1]=0;info[2]=0;info[3]=0;info[4]=0;
  for(int h=0;h<H;h++){
    double cs[MAXC][4],cc[MAXC],rv[MAXC];int cf[MAXC],used[MAXC]={0};int nc=0;
    int na=pause[h]?1:17;
    for(int k=0;k<N;k++)for(int a=0;a<na;a++){
      double *s=states[k];transition(s,actions+2*a,w,cs[nc]);
      double mid[4];for(int j=0;j<4;j++)mid[j]=.5*(s[j]+cs[nc][j]);
      double r=fmax(risksev(cs[nc]),risksev(mid));rv[nc]=r; if(r>0.)info[3]++;
      double c=costs[k]+norm2(cs[nc][0]-goals[2*h],cs[nc][1]-goals[2*h+1])+.12*norm2(cs[nc][2],cs[nc][3]);
      if(mode==0&&r>0.)c+=5.;
      if(!isfinite(c))c=1e12;
      cc[nc]=c;cf[nc]=(h?first[k]:a);nc++;
    }
    int nnew=0;
    for(int q=0;q<WIDTH;q++){
      int best=-1;
      for(int a=0;a<nc;a++)if(!used[a]&&(mode!=2||rv[a]<=0.)&&(best<0||cc[a]<cc[best]))best=a;
      if(best<0)break;
      used[best]=1;
      for(int j=0;j<4;j++)states[nnew][j]=cs[best][j];
      costs[nnew]=cc[best];first[nnew]=cf[best];nnew++;
    }
    info[0]+=nc;
    if(nnew==0){
      info[1]++;
      if(h==0){
        info[2]++;
        int best=0;for(int a=1;a<nc;a++)if(rv[a]<rv[best]||(rv[a]==rv[best]&&cc[a]<cc[best]))best=a;ret=cf[best];
      }
      break;
    }
    N=nnew;ret=first[0];info[4]=h+1;
  }
  return ret;
}
