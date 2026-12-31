/* CPU equivalent of physics.py macro: official MuJoCo C integration, no alternate dynamics. */
#include <mujoco/mujoco.h>
#include <math.h>
static double clip(double v,double a,double b){return fmin(fmax(v,a),b);}
int macro_impl(const mjModel* m,mjData* d,int a,int n,double* summary,double* trace){
  double risk=-1,work=0;int contacts=0;
  for(int j=0;j<n;j++){
    double x=d->qpos[0],t0=0,t1=0;
    if(a==0){d->ctrl[0]=0;d->ctrl[1]=0;}
    else{
      if(a==1||a==3){t0=x-.048+(a==1?.012:.030);t1=x+.100;}
      else if(a==2||a==4){t0=x-.100;t1=x+.048-(a==2?.012:.030);}
      else if(a==5){t0=x-.046;t1=x+.046;}
      else{t0=x-.105;t1=x+.105;}
      d->ctrl[0]=clip(260*(t0-d->qpos[2])-8*d->qvel[2],m->actuator_ctrlrange[0],m->actuator_ctrlrange[1]);
      d->ctrl[1]=clip(260*(t1-d->qpos[3])-8*d->qvel[3],m->actuator_ctrlrange[2],m->actuator_ctrlrange[3]);
    }
    mj_step(m,d);
    risk=fmax(risk,fmax(fmax(fabs(d->qpos[0])/.24-1,fabs(d->qvel[0])/.72-1),fmax(fabs(d->qpos[2])/.40-1,fabs(d->qpos[3])/.40-1)));
    int cnt=0;
    for(int i=0;i<d->ncon;i++){const mjContact* c=d->contact+i;
      if((c->geom[0]==1&&(c->geom[1]==2||c->geom[1]==3))||(c->geom[1]==1&&(c->geom[0]==2||c->geom[0]==3)))cnt++;
    }
    contacts+=cnt;
    work+=(fabs(d->actuator_force[0]*d->qvel[2])+fabs(d->actuator_force[1]*d->qvel[3]))*.004;
    if(trace){double* row=trace+j*10;row[0]=d->time;
      for(int i=0;i<4;i++){row[i+1]=d->qpos[i];row[i+5]=d->qvel[i];}row[9]=cnt;}
  }
  summary[0]=risk;summary[1]=contacts;summary[2]=work;return 0;
}
