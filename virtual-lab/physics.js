(function(root){
  'use strict';
  const defaults={M:0.075,b:0.15,a:0.1526,EA:4.024816152325101,d:0.0028,E:4.024816152325101/(Math.PI*0.0028**2/4),k:4.024816152325101/0.1526,materialMode:'modulus',c:0.03047770601668147,mu:0.11619655141467097,x0:0.12,v0:0,A:0.6,f:2.5,duration:20,mode:'free'};
  function material(p){
    if(!Number.isFinite(p.d)||p.d<0.0001||p.d>0.02)throw Error('Wire diameter must be between 0.1 and 20 mm.');
    const area=Math.PI*p.d*p.d/4;
    if(p.materialMode==='modulus'){
      if(!Number.isFinite(p.E)||p.E<=0)throw Error('Young’s modulus must be positive.');
      return {...p,area,EA:p.E*area,k:p.E*area/p.a};
    }
    if(p.materialMode!=='stiffness'||!Number.isFinite(p.k)||p.k<=0)throw Error('Axial stiffness k must be positive.');
    return {...p,area,EA:p.k*p.a,E:p.k*p.a/area};
  }
  function validate(p){
    const limits={M:[0.01,1],b:[0.05,0.4],a:[0.05,0.5],EA:[0.001,2000000],c:[0,2],mu:[0,0.5],x0:[-0.3,0.3],v0:[-2,2],A:[0,5],f:[0.1,15],duration:[2,60]};
    for(const [k,[lo,hi]] of Object.entries(limits)) if(!Number.isFinite(p[k])||p[k]<lo||p[k]>hi) throw Error(`${k} must be between ${lo} and ${hi} (SI units).`);
    if(!['free','forced'].includes(p.mode)) throw Error('Choose free or forced vibration.');
  }
  function forces(p,t,x,v){
    const L=Math.hypot(p.b,x),extension=Math.max(L-p.a,0),tension=p.EA/p.a*extension;
    const restoring=2*tension*x/L,force=p.mode==='forced'?p.A*Math.sin(2*Math.PI*p.f*t):0;
    return {acc:(force-p.c*v-p.mu*p.M*9.81*Math.tanh(v/0.001)-restoring)/p.M,force,tension,restoring,energy:0.5*p.M*v*v+p.EA/p.a*extension*extension};
  }
  function shaker(p,t){
    const omega=2*Math.PI*p.f;
    const amplitude=p.mode==='forced'?p.A/(p.M*omega*omega):0;
    return {amplitude,y:amplitude*Math.sin(omega*t),v:amplitude*omega*Math.cos(omega*t),acc:-amplitude*omega*omega*Math.sin(omega*t)};
  }
  function simulate(p,dt=0.0001){
    validate(p);const fs=1000;
    const maxDt=Math.min(dt,0.1*Math.sqrt(p.M/(2*p.EA/p.a)));
    const every=Math.ceil(1/fs/maxDt);dt=1/fs/every;
    const steps=Math.round(p.duration*fs)*every,n=Math.round(p.duration*fs)+1;
    if(steps>3000000)throw Error('This stiff material needs more than 3 million integration steps. Shorten the experiment duration or reduce stiffness.');
    const out={p:{...p},fs,dt};for(const key of ['t','x','v','acc','force','tension','energy'])out[key]=new Float64Array(n);
    let x=p.x0,v=p.v0,j=0;
    for(let i=0;i<=steps;i++){
      const t=i*dt,q=forces(p,t,x,v);
      if(i%every===0){out.t[j]=t;out.x[j]=x;out.v[j]=v;for(const key of ['acc','force','tension','energy'])out[key][j]=q[key];j++;}
      if(i===steps)break;
      const a1=q.acc,v2=v+dt*a1/2,a2=forces(p,t+dt/2,x+dt*v/2,v2).acc;
      const v3=v+dt*a2/2,a3=forces(p,t+dt/2,x+dt*v2/2,v3).acc;
      const v4=v+dt*a3,a4=forces(p,t+dt,x+dt*v3,v4).acc;
      x+=dt*(v+2*v2+2*v3+v4)/6;v+=dt*(a1+2*a2+2*a3+a4)/6;
      if(!Number.isFinite(x)||Math.abs(x)>10)throw Error('Response exceeds the virtual rig range. Reduce excitation.');
    }return out;
  }
  function spectrum(values,fs){
    let n=1;while(n*2<=values.length)n*=2;
    const re=new Float64Array(n),im=new Float64Array(n),start=values.length-n;
    let mean=0;for(let i=0;i<n;i++)mean+=values[start+i]/n;
    let wsum=0;for(let i=0;i<n;i++){const w=0.5-0.5*Math.cos(2*Math.PI*i/(n-1));re[i]=(values[start+i]-mean)*w;wsum+=w;}
    for(let i=1,j=0;i<n;i++){let bit=n>>1;for(;j&bit;bit>>=1)j^=bit;j^=bit;if(i<j){const z=re[i];re[i]=re[j];re[j]=z;}}
    for(let len=2;len<=n;len*=2)for(let i=0;i<n;i+=len)for(let j=0;j<len/2;j++){
      const angle=-2*Math.PI*j/len,c=Math.cos(angle),s=Math.sin(angle),a=i+j,b=a+len/2,tr=re[b]*c-im[b]*s,ti=re[b]*s+im[b]*c;
      re[b]=re[a]-tr;im[b]=im[a]-ti;re[a]+=tr;im[a]+=ti;
    }
    const f=[],amp=[];let peak=1;for(let i=0;i<=Math.min(n/2,Math.floor(20*n/fs));i++){f.push(i*fs/n);amp.push(2*Math.hypot(re[i],im[i])/wsum);if(i>0&&amp[i]>amp[peak])peak=i;}
    return {f,amp,peak:amp[peak]>1e-7?f[peak]:null,resolution:fs/n,seconds:n/fs};
  }
  function summary(out){
    let peak=0,rms=0,tension=0,acc=0,taut=0;const start=Math.floor((out.x.length-1)*0.75);
    for(let i=0;i<out.x.length;i++){peak=Math.max(peak,Math.abs(out.x[i]));tension=Math.max(tension,out.tension[i]);acc=Math.max(acc,Math.abs(out.acc[i]));if(out.tension[i]>0)taut++;if(i>=start)rms+=out.x[i]**2;}
    return {peak,rms:Math.sqrt(rms/(out.x.length-start)),tension,acc,taut:taut/out.x.length};
  }
  const api={defaults,material,validate,forces,shaker,simulate,spectrum,summary};if(typeof module!=='undefined')module.exports=api;root.SlackPhysics=api;
})(typeof globalThis!=='undefined'?globalThis:this);
