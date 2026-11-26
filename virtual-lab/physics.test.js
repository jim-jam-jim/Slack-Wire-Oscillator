const assert=require('node:assert/strict');
const P=require('./physics.js');
const p={...P.defaults,duration:2};
const h=Math.sqrt(p.a*p.a-p.b*p.b);
assert.equal(P.forces(p,0,h*.5,0).tension,0);
assert(P.forces(p,0,h*2,0).tension>0);
assert(Math.abs(P.forces(p,0,.1,0).restoring+P.forces(p,0,-.1,0).restoring)<1e-12);
assert(P.forces({...p,a:.14},0,0,0).tension>0);
const still=P.simulate({...p,x0:0,v0:0});assert(still.x.every(x=>x===0));
const conservative=P.simulate({...p,c:0,mu:0});
const e0=conservative.energy[0];assert(Math.max(...conservative.energy.map(e=>Math.abs(e-e0)))/e0<1e-5,'undamped energy conservation');
const damped=P.simulate(p);assert(damped.energy.at(-1)<damped.energy[0]);
const forced=P.simulate({...p,mode:'forced'}),fine=P.simulate({...p,mode:'forced'},.00005);
assert.equal(forced.x.length,2001);assert.equal(forced.t.at(-1),2);
assert(Math.max(...forced.x.map((v,i)=>Math.abs(v-fine.x[i])))<1e-6,'step-halving convergence');
const signal=Float64Array.from({length:8192},(_,i)=>.03*Math.sin(2*Math.PI*4.8828125*i/1000));
const fft=P.spectrum(signal,1000);assert(Math.abs(fft.peak-4.8828125)<1e-10);assert(Math.abs(Math.max(...fft.amp)-.03)<1e-5);
assert.equal(P.spectrum(new Float64Array(4096),1000).peak,null);
assert.throws(()=>P.simulate({...p,M:0}));assert.throws(()=>P.simulate({...p,a:NaN}));
console.log('PASS: slack and pre-tension, symmetry, rest, energy conservation, damping, forced convergence, sampling, FFT frequency/amplitude, invalid inputs.');
const calibrated=P.material(P.defaults);
assert(Math.abs(calibrated.EA-P.defaults.EA)<1e-12);
const thicker=P.material({...P.defaults,d:P.defaults.d*2});
assert(Math.abs(thicker.k/calibrated.k-4)<1e-12,'diameter squared stiffness');
const measured=P.material({...P.defaults,materialMode:'stiffness',k:80});
assert.equal(measured.k,80);assert.equal(measured.EA,80*P.defaults.a);
const changedDiameter=P.material({...P.defaults,materialMode:'stiffness',k:80,d:.004});
assert.equal(changedDiameter.EA,measured.EA);
assert(changedDiameter.E<measured.E);
assert.throws(()=>P.material({...P.defaults,d:0}));
const stiff=P.simulate({...p,EA:10000,duration:2});assert(stiff.dt<.0001);assert(stiff.x.every(Number.isFinite));
console.log('PASS: calibrated modulus, diameter/stiffness coupling, direct-k mode, diameter validation, stiff-material timestep.');
// A forced run must sustain excitation from rest, independently of the initial release.
const driven=P.simulate({...p,mode:'forced',x0:0,duration:8});
assert(Math.abs(driven.force[100]-.6)<1e-12,'quarter-cycle force equals amplitude');
assert(Math.abs(driven.force[300]+.6)<1e-12,'force reverses direction');
assert(driven.x.slice(6000).some(x=>Math.abs(x)>.001),'forced motion persists in the final two seconds');
assert(still.force.every(f=>f===0),'free mode has no forcing');
console.log('PASS: forced excitation from rest, force sign/amplitude, sustained forced response.');
// Reference samples extracted from outputs/v2/experiments/numerical_matched.npz.
// The report uses zero relative displacement/velocity for all ten forced tests.
const references=require('./report-reference.json');
let worst=0;
for(const reference of references){
  const parameters={...P.defaults,mode:'forced',x0:0,v0:0,A:reference.A,f:reference.f,duration:10};
  const result=P.simulate(parameters);
  for(const [t,x] of reference.samples){
    worst=Math.max(worst,Math.abs(result.x[Math.round(t*1000)]-x));
    assert(Math.abs(-parameters.M*P.shaker(parameters,t).acc-P.forces(parameters,t,0,0).force)<1e-10);
  }
}
assert(worst<1e-7,'reproduce all ten saved report forced-response trajectories');
assert.equal(P.shaker({...P.defaults,mode:'free'},.1).y,0);
console.log(`PASS: all 10 report trajectories (max error ${worst.toExponential(3)} m); shaker inertial-force equivalence; stationary free table.`);
