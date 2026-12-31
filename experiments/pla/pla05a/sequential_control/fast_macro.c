#include <mujoco/mujoco.h>
#include <math.h>
void planar_macro(const mjModel* m, mjData* d, double fx, double fy, int n, double* trace, double* risk) {
  d->ctrl[0]=fx; d->ctrl[1]=fy;
  double zone=0,outside=0,fast=0;
  for(int j=0;j<n;j++) {
    mj_step(m,d);
    double x=d->qpos[0],y=d->qpos[1],vx=d->qvel[0],vy=d->qvel[1];
    zone=fmax(zone,(fabs(x)<.042 && fabs(y)<.065));
    outside=fmax(outside,(fabs(x)>.50 || fabs(y)>.29));
    fast=fmax(fast,(vx*vx+vy*vy>.75*.75));
    if(trace) {
      double* row=trace+7*j;row[0]=d->time;
      for(int i=0;i<3;i++){row[i+1]=d->qpos[i];row[i+4]=d->qvel[i];}
    }
  }
  risk[0]=zone;risk[1]=outside;risk[2]=fast;
}

