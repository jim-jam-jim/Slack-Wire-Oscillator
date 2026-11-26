// Test the renderer's numeric geometry without a browser or graphics dependency.
const vm=require('node:vm'),fs=require('node:fs'),assert=require('node:assert/strict');
const physics=require('./physics.js');
let points=[];
const ctx=new Proxy({
  createLinearGradient:()=>({addColorStop(){}}),
  measureText:s=>({width:s.length*6}),
  moveTo:(...v)=>points.push(v),lineTo:(...v)=>points.push(v),
},{get:(obj,key)=>key in obj?obj[key]:()=>{}});
const canvas={width:1000,height:480,getBoundingClientRect:()=>({width:1000,height:480}),getContext:()=>ctx,addEventListener(){}};
const sandbox={SlackPhysics:physics,devicePixelRatio:1,document:{getElementById:()=>({}),querySelectorAll:()=>[]}};
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(__dirname+'/rig3d.js','utf8')+'\nthis.renderer=SchematicRig3D;',sandbox);
sandbox.renderer.init(canvas,()=>{});
function geometry(mode,t,A=.6){
  points=[];
  sandbox.renderer.render({p:{...physics.defaults,mode,A},t:[t],x:[0],tension:[0],force:[A*Math.sin(2*Math.PI*2.5*t)]},0);
  assert(points.length>100,'scene contains rendered geometry');
  assert(points.flat().every(Number.isFinite),'all projected coordinates are finite');
  return JSON.stringify(points);
}
assert.notEqual(geometry('forced',.1),geometry('forced',.3),'table geometry moves between opposite forcing phases');
assert.equal(geometry('free',.1),geometry('free',.3),'free table remains stationary');
geometry('forced',0,0);
console.log('PASS: finite shaker meshes, opposite-phase table motion, stationary free table, zero excitation.');
