/* Offline 3D mesh renderer: world-space solids, orbit camera and depth-sorted faces. */
const SchematicRig3D=(()=>{
  let canvas,invalidate,yaw=-0.55,elevation=0.70,zoom=1,drag=null;
  function init(el,redraw){canvas=el;invalidate=redraw;
    canvas.addEventListener('pointerdown',e=>{drag=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId);});
    canvas.addEventListener('pointermove',e=>{if(!drag)return;yaw+=(e.clientX-drag[0])*.008;elevation=Math.max(.12,Math.min(1.56,elevation+(e.clientY-drag[1])*.006));drag=[e.clientX,e.clientY];invalidate();});
    for(const event of ['pointerup','pointercancel','lostpointercapture'])canvas.addEventListener(event,()=>drag=null);
    canvas.addEventListener('wheel',e=>{e.preventDefault();zoom=Math.max(.55,Math.min(2.5,zoom*Math.exp(-e.deltaY*.001)));invalidate();},{passive:false});
    canvas.addEventListener('keydown',e=>{if(!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','+','-','='].includes(e.key))return;e.preventDefault();if(e.key==='ArrowLeft')yaw-=.12;if(e.key==='ArrowRight')yaw+=.12;if(e.key==='ArrowUp')elevation=Math.min(1.56,elevation+.1);if(e.key==='ArrowDown')elevation=Math.max(.12,elevation-.1);if(e.key==='+'||e.key==='=')zoom=Math.min(2.5,zoom*1.1);if(e.key==='-')zoom=Math.max(.55,zoom/1.1);invalidate();});
    for(const [id,y,e] of [['view-iso',-.55,.70],['view-top',0,Math.PI/2],['view-front',0,.14],['view-reset',-.55,.70]])document.getElementById(id).onclick=()=>{yaw=y;elevation=e;zoom=1;document.querySelectorAll('.view-tools button').forEach(b=>b.classList.toggle('active',b.id===id));invalidate();};
  }
  function render(out,index){
    const rect=canvas.getBoundingClientRect(),w=rect.width,h=rect.height,dpr=devicePixelRatio||1;
    if(canvas.width!==Math.round(w*dpr)||canvas.height!==Math.round(h*dpr)){canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);}
    const c=canvas.getContext('2d');c.setTransform(dpr,0,0,dpr,0,0);c.clearRect(0,0,w,h);
    const bg=c.createLinearGradient(0,0,0,h);bg.addColorStop(0,'#142a36');bg.addColorStop(1,'#203d4b');c.fillStyle=bg;c.fillRect(0,0,w,h);
    const p=out.p,x=out.x[index],taut=out.tension[index]>1e-8,shaker=SlackPhysics.shaker(p,out.t[index]),travelScale=Math.min(1,.08/Math.max(shaker.amplitude,1e-12)),travel=shaker.y*travelScale;let stageShift=0;
    let extent=.22;for(let j=0;j<out.x.length;j+=10)extent=Math.max(extent,Math.abs(out.x[j])+.07);
    const bx=extent+.03,by=p.b+.055,z=.055,radius=Math.hypot(bx+.12,by+.02),distance=radius*4;
    const scale=Math.min(w/(2.8*radius),h/(1.8*radius))*zoom;
    const cs=Math.cos(yaw),sn=Math.sin(yaw),ce=Math.cos(elevation),se=Math.sin(elevation),faces=[];
    function project(v){const xx=v[0]+stageShift;const u=xx*cs-v[1]*sn,q=xx*sn+v[1]*cs,depth=q*ce+v[2]*se,perspective=distance/(distance-depth);return [w*.5+u*scale*perspective,h*.55+(q*se-v[2]*ce)*scale*perspective,depth];}
    function face(vertices,color,stroke){
      // Split long faces so the base/rod cannot incorrectly hide raised parts.
      const add=v=>{const pts=v.map(project);faces.push({pts,color,stroke,depth:pts.reduce((a,q)=>a+q[2],0)/pts.length});};
      if(vertices.length!==4){add(vertices);return;}
      const dist=(a,b)=>Math.hypot(...a.map((v,i)=>v-b[i]));
      const nu=Math.max(1,Math.ceil(dist(vertices[0],vertices[1])/.018)),nv=Math.max(1,Math.ceil(dist(vertices[0],vertices[3])/.018));
      const at=(u,v)=>vertices[0].map((_,i)=>(1-v)*((1-u)*vertices[0][i]+u*vertices[1][i])+v*((1-u)*vertices[3][i]+u*vertices[2][i]));
      if(nu*nv>1)stroke=null;
      for(let i=0;i<nu;i++)for(let j=0;j<nv;j++)add([at(i/nu,j/nv),at((i+1)/nu,j/nv),at((i+1)/nu,(j+1)/nv),at(i/nu,(j+1)/nv)]);
    }
    function box(x,y,z,dx,dy,dz,colors=['#335564','#486b79','#70909c']){
      const v=[[x-dx/2,y-dy/2,z],[x+dx/2,y-dy/2,z],[x+dx/2,y+dy/2,z],[x-dx/2,y+dy/2,z],[x-dx/2,y-dy/2,z+dz],[x+dx/2,y-dy/2,z+dz],[x+dx/2,y+dy/2,z+dz],[x-dx/2,y+dy/2,z+dz]];
      for(const [indices,color] of [[[0,1,5,4],colors[0]],[[1,2,6,5],colors[1]],[[2,3,7,6],colors[0]],[[3,0,4,7],colors[1]],[[4,5,6,7],colors[2]]])face(indices.map(i=>v[i]),color,'#16334222');
    }
    function tube(a,b,r,color,sides=8){const delta=b.map((v,i)=>v-a[i]),length=Math.hypot(...delta);if(length<1e-10)return;const n=delta.map(v=>v/length),ref=Math.abs(n[2])<.9?[0,0,1]:[0,1,0];
      let u=[n[1]*ref[2]-n[2]*ref[1],n[2]*ref[0]-n[0]*ref[2],n[0]*ref[1]-n[1]*ref[0]],ul=Math.hypot(...u);u=u.map(v=>v/ul);const v=[n[1]*u[2]-n[2]*u[1],n[2]*u[0]-n[0]*u[2],n[0]*u[1]-n[1]*u[0]];
      const rings=[a,b].map(center=>Array.from({length:sides},(_,i)=>center.map((q,j)=>q+r*(u[j]*Math.cos(i*2*Math.PI/sides)+v[j]*Math.sin(i*2*Math.PI/sides)))));
      for(let i=0;i<sides;i++){const j=(i+1)%sides;face([rings[0][i],rings[0][j],rings[1][j],rings[1][i]],Array.isArray(color)?color[i%color.length]:color);}face(rings[0],Array.isArray(color)?color[0]:color);face(rings[1],Array.isArray(color)?color[0]:color);
    }
    // Stationary shaker frame and slide rails in the laboratory frame.
    box(0,0,-.105,2*bx+.16,2*by+.045,.025,['#132c3b','#21475c','#315d70']);
    for(const yy of [-by*.72,by*.72]){
      tube([-bx-.04,yy,-.052],[bx+.06,yy,-.052],.008,['#506876','#a0b6c3','#7392a2']);
      for(const xx of [-bx,bx])box(xx,yy,-.08,.025,.035,.025,['#253d49','#37596b','#517a8b']);
    }
    // Fixed actuator housing and piston connected to the moving table.
    box(-bx-.10,0,-.09,.10,.11,.13,['#164f85','#1b65a3','#398ac3']);
    tube([-bx-.05,0,-.026],[-bx+travel,0,-.026],.009,['#7396a8','#cfdee6','#8daebd']);
    stageShift=travel;
    for(const yy of [-by*.72,by*.72])for(const xx of [-bx*.7,bx*.7])box(xx,yy,-.06,.05,.035,.044,['#4f6979','#6f91a3','#94b3c0']);
    box(0,0,-.016,2*bx,2*by,.016,['#384e59','#526c79','#718b97']);
    const slack=Math.min(extent,Math.sqrt(Math.max(p.a*p.a-p.b*p.b,0)));
    if(slack>0)face([[-slack,-.027,.001],[slack,-.027,.001],[slack,.027,.001],[-slack,.027,.001]],'#7ab7a277');
    for(let xx=-Math.floor(extent/.05)*.05;xx<=extent;xx+=.05){face([[xx-.0005,-.04,.002],[xx+.0005,-.04,.002],[xx+.0005,-.032,.002],[xx-.0005,-.032,.002]],'#bacbd0');}
    for(const xx of [-extent,extent]){box(xx,0,0,.032,.045,.047,['#617984','#8fa5af','#c0cfd5']);tube([xx,0,.047],[xx,0,.063],.009,['#9daeb4','#d8e3e7','#738992']);}
    tube([-extent-.01,0,z],[extent+.01,0,z],.005,['#7e939f','#afc0c9','#e1edf2','#a8bbc5']);
    for(const sign of [-1,1]){
      box(0,sign*p.b,0,.034,.032,.04,['#6c8792','#91a7b0','#bdcdd4']);tube([0,sign*p.b,.04],[0,sign*p.b,z+.004],.005,['#536c78','#c9d8de','#91a7b1']);
      for(const xx of [-.01,.01])tube([xx,sign*p.b,.04],[xx,sign*p.b,.043],.0028,'#405b69');
      const L=Math.hypot(x,p.b),sag=Math.min(.035,Math.sqrt(Math.max(p.a*p.a-L*L,0))*.35),points=[];
      for(let j=0;j<=24;j++){const t=j/24;points.push([x*t,sign*p.b*(1-t),z-sag*Math.sin(Math.PI*t)]);}
      for(let j=1;j<points.length;j++)tube(points[j-1],points[j],Math.max(.0008,p.d/2),taut?['#39c5a2','#a3f2d7','#1e9479']:['#7eada5','#b0d5c8','#678f89'],6);
    }
    const massSize=.034+Math.cbrt(p.M/.075)*.012;
    box(x,0,z-.017,massSize,.04,.034,['#163b4b','#2a576a','#548292']);
    box(x,0,z+.017,.016,.018,.012,['#c48226','#e4a13c','#ffd174']);
    tube([x,0,z+.029],[x,0,z+.035],.003,'#374e58');
    for(const dx of [-massSize*.34,massSize*.34])for(const dy of [-.013,.013])tube([x+dx,dy,z+.017],[x+dx,dy,z+.019],.002,'#d2dee3');
    faces.sort((a,b)=>a.depth-b.depth);
    for(const f of faces){c.beginPath();f.pts.forEach((v,i)=>i?c.lineTo(v[0],v[1]):c.moveTo(v[0],v[1]));c.closePath();c.fillStyle=f.color;c.fill();if(f.stroke){c.strokeStyle=f.stroke;c.lineWidth=.6;c.stroke();}}
    function label(s,at,dx=0,dy=0,color='#e1edf1'){const pt=project(at);c.font='12px Segoe UI, sans-serif';c.textAlign='center';const tw=c.measureText(s).width;c.fillStyle='#122c3de8';c.fillRect(pt[0]+dx-tw/2-5,pt[1]+dy-13,tw+10,20);c.fillStyle=color;c.fillText(s,pt[0]+dx,pt[1]+dy+1);}
    label(`${Math.round(p.M*1000)} g`,[x,0,z+.05],0,-15);label(`b = ${(p.b*100).toFixed(1)} cm`,[-.03,-p.b/2,.008],-25);label('Table-mounted anchor',[0,p.b,z],0,27);
    stageShift=0;label(p.mode==='forced'?'SHAKER ON':'SHAKER OFF',[-bx-.10,0,.065],0,-8,'#9cd8ff');stageShift=travel;
    if(p.mode==='forced'){
      const a=project([x,0,z+.085]),b=project([x+.065*out.force[index]/Math.max(p.A,.001),0,z+.085]);
      c.strokeStyle='#c98120';c.lineWidth=3;c.beginPath();c.moveTo(a[0],a[1]);c.lineTo(b[0],b[1]);c.stroke();const angle=Math.atan2(b[1]-a[1],b[0]-a[0]);if(Math.hypot(b[0]-a[0],b[1]-a[1])>3){c.beginPath();c.moveTo(b[0],b[1]);c.lineTo(b[0]-8*Math.cos(angle-.5),b[1]-8*Math.sin(angle-.5));c.lineTo(b[0]-8*Math.cos(angle+.5),b[1]-8*Math.sin(angle+.5));c.fillStyle='#c98120';c.fill();}
    }
    c.textAlign='left';c.fillStyle='#b2cbd5';c.font='12px Segoe UI';c.fillText(`${p.mode==='free'?'FREE':'FORCED'} VIBRATION  ·  k = ${(p.EA/p.a).toFixed(2)} N/m  ·  d = ${(p.d*1000).toFixed(2)} mm`,18,25);
    c.fillText(p.mode==='forced'?`Table y = ${(shaker.y*1000).toFixed(2)} mm · ${travelScale<1?'table travel visually reduced':'true-scale table travel'} · relative mass motion`:'Table stationary · drag to rotate · scroll to zoom',18,h-16);
  }
  return {init,render};
})();

if(typeof window!=='undefined')window.SchematicRig3D=SchematicRig3D;
