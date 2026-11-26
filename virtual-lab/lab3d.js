import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

// All apparatus dimensions are in metres. y is vertical; vibration is along x.
let renderer, scene, camera, controls, canvas, hooks={}, rig, stage, mass, piston;
let wireSegments=[], labels=[], pickables=[], lastOut=null, lastIndex=0, rigKey='', fallback=false, wantExtent=.25, extentOut=null;
let armed=false, dragging=false, dragX=0, guideHeight=1.055, stageOffset=0, extent=.25, currentView='bench';
let resizeObserver, labelEnabled=true, ghost, resizeWidth=0, resizeHeight=0;
const raycaster=new THREE.Raycaster(),pointer=new THREE.Vector2(),plane=new THREE.Plane(),hit=new THREE.Vector3();
const up=new THREE.Vector3(0,1,0),aVec=new THREE.Vector3(),bVec=new THREE.Vector3(),direction=new THREE.Vector3();
const assets=new Map();
const $=id=>document.getElementById(id);

function material(color,metalness=.2,roughness=.55){
  const key=`${color}/${metalness}/${roughness}`;
  if(!assets.has(key))assets.set(key,new THREE.MeshStandardMaterial({color,metalness,roughness}));
  return assets.get(key);
}
const unitBox=new THREE.BoxGeometry(1,1,1),unitCylinder=new THREE.CylinderGeometry(1,1,1,20);
function box(parent,size,pos,color,metal=.2){
  const mesh=new THREE.Mesh(unitBox,material(color,metal));mesh.scale.set(...size);mesh.position.set(...pos);
  mesh.castShadow=true;mesh.receiveShadow=true;parent.add(mesh);return mesh;
}
function cylinder(parent,r,length,pos,color,axis='y',metal=.6){
  const mesh=new THREE.Mesh(unitCylinder,material(color,metal,.32));mesh.scale.set(r,length,r);mesh.position.set(...pos);
  if(axis==='x')mesh.rotation.z=Math.PI/2;if(axis==='z')mesh.rotation.x=Math.PI/2;
  mesh.castShadow=true;mesh.receiveShadow=true;parent.add(mesh);return mesh;
}
function segment(mesh,a,b,r){
  aVec.set(...a);bVec.set(...b);direction.subVectors(bVec,aVec);const length=direction.length();
  mesh.visible=length>1e-9;if(!mesh.visible)return;
  mesh.position.copy(aVec).add(bVec).multiplyScalar(.5);mesh.quaternion.setFromUnitVectors(up,direction.divideScalar(length));mesh.scale.set(r,length,r);
}
function textTexture(title,subtitle=''){
  const c=document.createElement('canvas');c.width=768;c.height=192;const ctx=c.getContext('2d');
  ctx.fillStyle='#142d3b';ctx.fillRect(0,0,768,192);ctx.fillStyle='#74d8b5';ctx.fillRect(0,0,8,192);
  ctx.fillStyle='#f0f7fa';ctx.font='600 46px Segoe UI, Arial';ctx.fillText(title,32,80);
  if(subtitle){ctx.fillStyle='#a6bdc9';ctx.font='28px Segoe UI, Arial';ctx.fillText(subtitle,32,137);}
  const texture=new THREE.CanvasTexture(c);texture.colorSpace=THREE.SRGBColorSpace;return texture;
}
function sign(parent,title,subtitle,pos,width=.35){
  const sprite=new THREE.Sprite(new THREE.SpriteMaterial({map:textTexture(title,subtitle),depthTest:true}));
  sprite.scale.set(width,width/4,1);sprite.position.set(...pos);parent.add(sprite);return sprite;
}
function tag(mesh,title,body){mesh.userData={title,body};pickables.push(mesh);return mesh;}
function buildRoom(){
  scene.background=new THREE.Color('#d4e0e6');scene.fog=new THREE.Fog('#d4e0e6',6,14);
  const hemi=new THREE.HemisphereLight('#ecf7ff','#58616b',2.4);scene.add(hemi);
  const key=new THREE.DirectionalLight('#fff4e7',3.2);key.position.set(1.5,4,2);key.castShadow=true;
  key.shadow.mapSize.set(1024,1024);key.shadow.camera.left=-2;key.shadow.camera.right=2;key.shadow.camera.top=2;key.shadow.camera.bottom=-2;key.shadow.normalBias=.008;key.shadow.bias=-.0001;scene.add(key);
  const rim=new THREE.DirectionalLight('#b0def4',1.8);rim.position.set(-2,2,-2);scene.add(rim);
  box(scene,[6,.08,5],[0,-.05,0],'#b5c2c7',0);
  const grid=new THREE.GridHelper(6,24,'#a1b2b9','#aabac1');grid.position.y=.001;scene.add(grid);
  box(scene,[6,2.8,.09],[0,1.4,-1.8],'#e6edee',0);
  box(scene,[.09,2.8,4.8],[-2.5,1.4,.55],'#d6e1e4',0);
  box(scene,[6,.08,.11],[0,.055,-1.74],'#748c98');
  // Glazed window and wall panels are static scene elements.
  box(scene,[1.5,1.05,.025],[1.45,1.65,-1.735],'#94bcca',.15);
  for(const xx of [.68,1.45,2.22])box(scene,[.025,1.1,.04],[xx,1.65,-1.7],'#edf3f4');
  for(const yy of [1.1,1.65,2.2])box(scene,[1.57,.025,.04],[1.45,yy,-1.7],'#edf3f4');
  const wallSign=new THREE.Mesh(new THREE.PlaneGeometry(1.5,.375),new THREE.MeshBasicMaterial({map:textTexture('DYNAMICS LAB','NONLINEAR VIBRATION / IIT DELHI')}));
  wallSign.position.set(-.75,2,-1.735);scene.add(wallSign);
  // Storage cabinet, shelves and reference weights.
  box(scene,[1.1,.78,.42],[-1.4,.4,-1.48],'#6f8e9c');
  for(const x of [-1.68,-1.13]){box(scene,[.51,.68,.025],[x,.43,-1.255],'#c9d8dc');box(scene,[.035,.14,.035],[x+.18,.44,-1.23],'#496675',.7);}
  box(scene,[1.18,.04,.48],[-1.4,.82,-1.46],'#344f5e');
  for(const yy of [1.16,1.5]){box(scene,[1.14,.035,.28],[-1.4,yy,-1.52],'#587684');for(let j=0;j<5;j++)cylinder(scene,.025,.04+j*.008,[-1.8+j*.19,yy+.045,-1.5],'#aebfc6');}
  // Main workbench.
  box(scene,[1.85,.065,1.05],[0,.825,0],'#304d5b',.3);
  box(scene,[1.83,.018,1.03],[0,.865,0],'#afc2c8',.35);
  for(const x of [-.79,.79])for(const z of [-.41,.41]){box(scene,[.055,.78,.055],[x,.4,z],'#34515f',.6);box(scene,[.09,.025,.09],[x,.02,z],'#23343e');}
  for(const z of [-.41,.41])box(scene,[1.6,.035,.035],[0,.24,z],'#426371',.6);
  const stationSign=new THREE.Mesh(new THREE.PlaneGeometry(.55,.1375),new THREE.MeshBasicMaterial({map:textTexture('SLACK-WIRE OSCILLATOR','EXPERIMENTAL STATION 01')}));
  stationSign.position.set(0,.72,.535);scene.add(stationSign);
  // Oscilloscope and signal-generator models on the rear of the bench.
  const scope=new THREE.Group();scope.position.set(.57,.9,-.29);scene.add(scope);
  box(scope,[.26,.18,.15],[0,.07,0],'#d9e4e6');box(scope,[.155,.12,.008],[-.025,.08,.078],'#122d3b');
  const display=document.createElement('canvas');display.width=512;display.height=256;const dc=display.getContext('2d');dc.fillStyle='#102b36';dc.fillRect(0,0,512,256);dc.strokeStyle='#294651';dc.lineWidth=1;
  for(let x=0;x<512;x+=32){dc.beginPath();dc.moveTo(x,0);dc.lineTo(x,256);dc.stroke();}for(let y=0;y<256;y+=32){dc.beginPath();dc.moveTo(0,y);dc.lineTo(512,y);dc.stroke();}
  dc.strokeStyle='#68ddb5';dc.lineWidth=4;dc.beginPath();for(let x=0;x<512;x++){const y=128+70*Math.sin(x/27);x?dc.lineTo(x,y):dc.moveTo(x,y);}dc.stroke();
  const tex=new THREE.CanvasTexture(display);tex.colorSpace=THREE.SRGBColorSpace;const screen=new THREE.Mesh(new THREE.PlaneGeometry(.145,.105),new THREE.MeshBasicMaterial({map:tex}));screen.position.set(-.025,.08,.083);scope.add(screen);
  for(let j=0;j<3;j++)cylinder(scope,.009,.008,[.09,.03+j*.04,.083],'#536c79','z');
  sign(scope,'DAQ / MONITOR','illustrative display',[0,.2,0],.24);
  const gen=box(scene,[.24,.06,.16],[-.64,.91,-.32],'#d3dfe3');
  box(scene,[.12,.023,.005],[-.67,.916,-.237],'#1a4f5b');
  for(let j=0;j<3;j++)cylinder(scene,.008,.009,[-.58+j*.025,.916,-.235],'#647c8a','z');
  // Work-light mast.
  cylinder(scene,.009,.6,[-.83,1.18,-.42],'#526f7c');box(scene,[.34,.025,.08],[-.68,1.48,-.42],'#e3ebee');
  tag(gen,'Signal generator','The force amplitude and frequency controls define the harmonic excitation.');
}
function releaseRig(){
  if(!rig)return;
  rig.traverse(o=>{if(o.isSprite){o.material.map?.dispose();o.material.dispose();}if(o.userData.ownedGeometry)o.geometry.dispose();if(o.userData.ownedMaterial)o.material.dispose();});
  scene.remove(rig);pickables=pickables.filter(o=>!o.userData.rigPart);wireSegments=[];labels=[];
}
function buildRig(p){
  releaseRig();rig=new THREE.Group();rig.position.set(0,.88,0);scene.add(rig);stage=new THREE.Group();stage.position.y=.13;rig.add(stage);
  extent=wantExtent;const halfDepth=Math.max(.20,p.b+.05),baseWidth=2*extent+.12;
  box(rig,[baseWidth,.025,halfDepth*2+.06],[0,.014,0],'#1f4c68',.55);
  for(const xx of [-extent,extent])for(const zz of [-halfDepth,halfDepth])cylinder(rig,.012,.015,[xx,.036,zz],'#a8b9c1');
  for(const z of [-halfDepth*.72,halfDepth*.72]){
    cylinder(rig,.007,baseWidth-.04,[0,.065,z],'#b7c8d0','x',.85);
    for(const xx of [-extent,extent])box(rig,[.025,.04,.025],[xx,.048,z],'#566e7c');
    for(const xx of [-extent*.65,extent*.65])box(stage,[.04,.045,.03],[xx,-.035,z],'#8da5af',.6);
  }
  const housing=cylinder(rig,.065,.12,[-extent-.11,.10,0],'#126697','x',.45);
  box(rig,[.14,.035,.16],[-extent-.11,.035,0],'#264c63');
  for(let j=0;j<5;j++)cylinder(rig,.067,.004,[-extent-.16+j*.023,.10,0],'#294f64','x');
  piston=cylinder(rig,.008,.07,[-extent-.025,.10,0],'#d4e1e6','x',.9);
  const deck=box(stage,[extent*2,.018,halfDepth*2],[0,0,0],'#617d89',.35);
  // Guide and wire attachments all belong to the moving stage.
  for(const xx of [-extent+.02,extent-.02]){
    box(stage,[.035,.055,.04],[xx,.035,0],'#bbccd2',.6);
    for(const z of [-.013,.013])cylinder(stage,.003,.003,[xx,.064,z],'#516e7b');
  }
  const guide=cylinder(stage,.0045,extent*2-.015,[0,.065,0],'#d7e3e7','x',.9);
  const h=Math.sqrt(Math.max(p.a*p.a-p.b*p.b,0));
  if(h>0){const zone=box(stage,[Math.min(h*2,extent*2),.001,.055],[0,.010,0],'#55a58f',.1);zone.material=new THREE.MeshStandardMaterial({color:'#55a58f',transparent:true,opacity:.42,depthWrite:false});zone.userData.ownedMaterial=true;}
  for(let j=-Math.floor(extent/.01);j<=Math.floor(extent/.01);j++)box(stage,[.0006,.0006,j%5===0?.015:.007],[j*.01,.011,.045],'#c3d4db');
  for(const side of [-1,1]){
    const anchor=box(stage,[.04,.047,.028],[0,.034,side*p.b],'#9eb5bf',.6);
    cylinder(stage,.005,.025,[0,.063,side*p.b],'#d4e2e7');
    for(const xx of [-.012,.012])cylinder(stage,.003,.003,[xx,.059,side*p.b],'#405968');
    pick(anchor,'Wire anchor','Attached to the moving table. Its perpendicular offset from the guide is b.');
    const segments=[];for(let j=0;j<28;j++){const seg=cylinder(stage,Math.max(.0008,p.d/2),.01,[0,0,0],'#29b88f');segments.push(seg);}wireSegments.push({side,segments});
  }
  mass=new THREE.Group();stage.add(mass);const size=.035+Math.cbrt(p.M/.075)*.012;
  const block=box(mass,[size,.035,.042],[0,.065,0],'#d29a3c',.55);
  box(mass,[size-.006,.004,.037],[0,.085,0],'#edbd62',.55);
  cylinder(mass,.009,.046,[0,.065,0],'#66818b','x');
  box(mass,[.014,.012,.014],[0,.093,0],'#396b86');
  for(const xx of [-size*.32,size*.32])for(const zz of [-.013,.013])cylinder(mass,.0025,.003,[xx,.088,zz],'#536d7b');
  ghost=box(stage,[size+.008,.045,.052],[p.x0,.065,0],'#85e9bd');ghost.material=new THREE.MeshBasicMaterial({color:'#85e9bd',wireframe:true,transparent:true,opacity:.8});ghost.visible=false;ghost.userData.ownedMaterial=true;
  const massLabel=sign(mass,`${(p.M*1000).toFixed(0)} g`,'MOVING MASS',[0,.15,-.055],.14);labels.push(massLabel);
  labels.push(sign(stage,`b = ${(p.b*100).toFixed(1)} cm`,'WIRE ANCHOR',[.045,.12,p.b],.18));
  labels.push(sign(rig,'SHAKER','fixed actuator',[-extent-.11,.23,0],.18));
  labels.forEach(l=>l.visible=labelEnabled);
  function pick(mesh,title,body){tag(mesh,title,body);mesh.userData.rigPart=true;}
  pick(block,'Moving mass',`${(p.M*1000).toFixed(0)} g, constrained to translate along the guide. Use “Set release” to drag and release it for a free-vibration experiment.`);
  pick(guide,'Guide rod','The rod and anchors move with the shaker table. The mass displacement x is measured relative to this rod.');
  pick(deck,'Shaker table','Prescribed horizontal base motion along the guide. The equivalent stroke is A/[M(2πf)²], not a measured shaker stroke.');
  pick(housing,'Electrodynamic shaker','Stationary housing with a translating piston. In free vibration, the table remains stationary.');
  mass.userData.block=block;guideHeight=.88+.13+.065;
}
function setCamera(view){
  if(fallback)return;currentView=view;const target=new THREE.Vector3(0,1.015,0);
  const wide=Math.max(1,extent/.25);
  const views={bench:[.68*wide,1.5,.78*wide],top:[0,2.05*wide,.001],front:[.02,1.12,1.15*wide],room:[2.7,2.45,3.25]};
  if(view==='room')target.set(0,.95,-.35);
  camera.position.set(...(views[view]||views.bench));controls.target.copy(target);controls.update();drawScene();
  document.querySelectorAll('.view-tools [data-view]').forEach(b=>{const active=b.dataset.view===view;b.classList.toggle('active',active);b.setAttribute('aria-pressed',String(active));});
}
function drawScene(){
  if(!renderer)return;
  const r=canvas.getBoundingClientRect();if(r.width<1||r.height<1)return;
  if(r.width!==resizeWidth||r.height!==resizeHeight){resizeWidth=r.width;resizeHeight=r.height;renderer.setSize(r.width,r.height,false);camera.aspect=r.width/r.height;camera.fov=Math.min(80,THREE.MathUtils.radToDeg(2*Math.atan(Math.tan(THREE.MathUtils.degToRad(43/2))*Math.max(1,1.35/camera.aspect))));camera.updateProjectionMatrix();}
  renderer.render(scene,camera);
}
function pickRay(e){const r=canvas.getBoundingClientRect();pointer.set((e.clientX-r.left)/r.width*2-1,-(e.clientY-r.top)/r.height*2+1);raycaster.setFromCamera(pointer,camera);}
function showInfo(title,body){if($('object-title')){$('object-title').textContent=title;$('object-body').textContent=body;$('object-info').hidden=false;}}
function setArmed(on){armed=on;dragging=false;if(ghost)ghost.visible=on;
  $('release-panel').hidden=!on;$('drag-release').setAttribute('aria-pressed',String(on));canvas.style.cursor=on?'crosshair':'grab';
  if(on){hooks.pause?.();showInfo('Set a free-vibration release','Drag the gold mass along the guide, then let go. Or set a release position below and choose Release mass. This starts a free run with zero initial velocity.');}
  if(!on)$('object-info').hidden=true;
  controls.enabled=true;drawScene();
}
export function init(el,redraw,callbacks={}){
  canvas=el;hooks=callbacks;
  try{renderer=new THREE.WebGLRenderer({canvas,antialias:true,alpha:false,powerPreference:'high-performance'});}catch(error){
    fallback=true;const replacement=canvas.cloneNode();canvas.replaceWith(replacement);canvas=replacement;
    window.SchematicRig3D.init(canvas,redraw);if($('renderer-mode'))$('renderer-mode').textContent='Compatibility view · WebGL unavailable';
    if($('drag-release'))$('drag-release').disabled=true;if($('view-room'))$('view-room').disabled=true;
    if($('toggle-labels'))$('toggle-labels').disabled=true;
    return;
  }
  renderer.setPixelRatio(Math.min(devicePixelRatio||1,1.75));renderer.shadowMap.enabled=true;renderer.shadowMap.type=THREE.PCFSoftShadowMap;
  renderer.outputColorSpace=THREE.SRGBColorSpace;renderer.toneMapping=THREE.ACESFilmicToneMapping;renderer.toneMappingExposure=1.05;
  scene=new THREE.Scene();camera=new THREE.PerspectiveCamera(43,1,.005,30);buildRoom();
  canvas.addEventListener('pointerdown',e=>{
    if(!armed||!mass||e.button!==0)return;pickRay(e);const hits=raycaster.intersectObject(mass,true);if(!hits.length)return;
    dragging=true;hooks.pause?.();controls.enabled=false;canvas.setPointerCapture(e.pointerId);e.stopImmediatePropagation();
    plane.set(new THREE.Vector3(0,1,0),-guideHeight);dragX=mass.position.x;
  },true);
  canvas.addEventListener('pointermove',e=>{if(!dragging)return;pickRay(e);if(raycaster.ray.intersectPlane(plane,hit)){
    dragX=THREE.MathUtils.clamp(hit.x-stageOffset,-Math.min(.3,extent-.035),Math.min(.3,extent-.035));
    $('release-position').value=(dragX*100).toFixed(1);$('release-value').textContent=`${(dragX*100).toFixed(1)} cm`;
    if(lastOut)render(lastOut,lastIndex);
  }});
  canvas.addEventListener('pointerup',e=>{if(!dragging)return;const x=dragX;dragging=false;canvas.releasePointerCapture(e.pointerId);setArmed(false);hooks.release?.(x);});
  canvas.addEventListener('pointercancel',()=>{dragging=false;controls.enabled=true;setArmed(false);if(lastOut)render(lastOut,lastIndex);});
  let down;
  canvas.addEventListener('pointerdown',e=>{down=[e.clientX,e.clientY];});
  canvas.addEventListener('pointerup',e=>{if(armed||!down||Math.hypot(e.clientX-down[0],e.clientY-down[1])>5)return;pickRay(e);const result=raycaster.intersectObjects(pickables,false)[0];if(result)showInfo(result.object.userData.title,result.object.userData.body);});
  controls=new OrbitControls(camera,canvas);controls.enableDamping=false;controls.minDistance=.25;controls.maxDistance=6;controls.maxPolarAngle=Math.PI*.49;controls.minPolarAngle=.001;
  controls.addEventListener('change',drawScene);controls.listenToKeyEvents(canvas);controls.keyPanSpeed=2;
  for(const [id,view] of [['view-iso','bench'],['view-top','top'],['view-front','front'],['view-room','room'],['view-reset','bench']]){
    $(id).dataset.view=view;$(id).onclick=()=>setCamera(view);
  }
  $('toggle-labels').onclick=()=>{labelEnabled=!labelEnabled;labels.forEach(l=>l.visible=labelEnabled);$('toggle-labels').setAttribute('aria-pressed',String(labelEnabled));drawScene();};
  $('drag-release').onclick=()=>setArmed(!armed);
  $('release-position').oninput=()=>{dragX=Number($('release-position').value)/100;$('release-value').textContent=`${(dragX*100).toFixed(1)} cm`;if(ghost){ghost.position.x=dragX;ghost.visible=true;}drawScene();};
  $('release-mass').onclick=()=>{const x=Number($('release-position').value)/100;setArmed(false);hooks.release?.(x);};
  $('close-info').onclick=()=>{$('object-info').hidden=true;};
  canvas.addEventListener('webglcontextlost',e=>{e.preventDefault();hooks.pause?.();$('renderer-mode').textContent='Graphics context interrupted. Reload to restore the 3D scene.';});
  resizeObserver=new ResizeObserver(drawScene);resizeObserver.observe(canvas);setCamera('bench');
  $('renderer-mode').textContent='Three.js · interactive 3D laboratory';
}
export function render(out,index){
  if(fallback){window.SchematicRig3D.render(out,index);return;}
  if(!renderer)return;lastOut=out;lastIndex=index;
  const p=out.p;
  // Size the guide from the whole response (not only the release point) so a forced run never carries the mass off the rod.
  if(out!==extentOut){extentOut=out;let m=Math.abs(p.x0);for(let j=0;j<out.x.length;j+=5)m=Math.max(m,Math.abs(out.x[j]));wantExtent=Math.max(.25,Math.min(.85,Math.ceil((m+.065)/.05)*.05));}
  const key=[p.M,p.b,p.a,p.d,p.x0,wantExtent].join('/');
  if(key!==rigKey){rigKey=key;buildRig(p);setCamera(currentView);}
  const base=window.SlackPhysics.shaker(p,out.t[index]),visualScale=Math.min(1,.08/Math.max(base.amplitude,1e-12));
  stageOffset=base.y*visualScale;stage.position.x=stageOffset;
  const x=dragging?dragX:out.x[index];mass.position.x=x;
  segment(piston,[-extent-.05,.10,0],[-extent+stageOffset+.02,.10,0],.008);
  const length=Math.hypot(p.b,x),sag=Math.min(.035,Math.sqrt(Math.max(p.a*p.a-length*length,0))*.35);
  const taut=length>p.a;
  for(const {side,segments} of wireSegments)for(let j=0;j<segments.length;j++){
    const t=j/segments.length,u=(j+1)/segments.length;
    segment(segments[j],[x*t,.065-sag*Math.sin(Math.PI*t),side*p.b*(1-t)],[x*u,.065-sag*Math.sin(Math.PI*u),side*p.b*(1-u)],Math.max(.00065,p.d/2));
    segments[j].material=material(taut?'#23bb8d':'#7ca69b',.25,.55);
  }
  if(ghost)ghost.visible=armed;
  $('scene-note').textContent=`${p.mode==='forced'?'Shaker ON':'Shaker OFF'} · table ${(base.y*1000).toFixed(2)} mm · x ${(x*100).toFixed(2)} cm${visualScale<1?' · table travel visually reduced':''}${Math.abs(x)>extent-.025?' · mass exceeds modeled guide length':''}`;
  drawScene();
}
export function capabilities(){return {webgl:!fallback,engine:'Three.js',constrainedMotion:true};}
