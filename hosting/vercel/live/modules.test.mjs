import test from "node:test";
import assert from "node:assert/strict";
import {Challenge,Sound,Streak,faceDistance,reportOutcome,moduleIndicator} from "./modules.mjs";
test("A sustained observation requires consecutive samples and fires once",()=>{
  const s=new Streak();
  assert.equal(s.update("phone",0,1200,900),false);
  assert.equal(s.update("phone",1500,1200,900),false);
  assert.equal(s.update("phone",2250,1200,900),false);
  assert.equal(s.update("phone",3000,1200,900),true);
  assert.equal(s.update("phone",3700,1200,900),false);
});
test("Audio calibrates on real sample amplitudes and flags only sustained above threshold",()=>{
  const s=new Sound(),wave=Float32Array.from({length:128},(_,i)=>Math.sin(i/4)*.2);
  for(let i=0;i<30;i++)assert.equal(s.sample(new Float32Array(128),i*100).ready,false);
  for(let i=30;i<55;i++)assert.equal(s.sample(wave,i*100).flag,false);
  assert.equal(s.sample(wave,5500).flag,true);
  assert.equal(s.sample(wave,5600).flag,false);
  assert.equal(s.sample(new Float32Array(128),5700).loud,false);
});
test("Challenge requires two full blinks, requested turn and return",()=>{
  const c=new Challenge(-1);
  for(let i=0;i<10;i++)c.update({ear:.27,yaw:0},i*90);
  assert.equal(c.step,"blink");
  c.update({ear:.08,yaw:0},900);
  c.update(null,950);
  c.update({ear:.27,yaw:0},1000);
  assert.equal(c.blinks,0);
  for(const [i,ear] of [.08,.27,.08,.27].entries())c.update({ear,yaw:0},1050+i*120);
  assert.equal(c.step,"turn");
  assert.equal(c.update({ear:.27,yaw:.3},1600),"turn");
  assert.equal(c.update({ear:.27,yaw:-.25},1800),"return");
  assert.equal(c.update({ear:.27,yaw:0},2000),"passed");
});
test("Incomplete modules never count as clear and report separates human review",()=>{
  assert.equal(reportOutcome([{state:"active",observed:true},{state:"waiting"}],[]).complete,false);
  assert.equal(reportOutcome([{state:"inconclusive",observed:true}],[]).complete,false);
  assert.equal(reportOutcome([{state:"passed",observed:true}],[]).complete,true);
  assert.equal(reportOutcome([{state:"active",observed:true}],[{kind:"review"},{kind:"info"}]).review,1);
});
test("One-to-one vector comparison checks correct descriptor size and finite data",()=>{
  const a=new Float32Array(128),b=new Float32Array(128);b[0]=.5;
  assert.equal(faceDistance(a,b),.5);assert.throws(()=>faceDistance(a,[]));b[0]=NaN;
  assert.throws(()=>faceDistance(a,b));
});

test("Only the affected module gets an error or review label",()=>{
  assert.deepEqual(moduleIndicator("unavailable"),{tone:"danger",label:"Error"});
  assert.deepEqual(moduleIndicator("active","review"),{tone:"danger",label:"Review"});
  assert.deepEqual(moduleIndicator("inconclusive","timeout"),{tone:"danger",label:"Timed out"});
  for(const state of ["waiting","off","starting","calibrating","active","passed","muted","inconclusive"]){
    assert.deepEqual(moduleIndicator(state),{tone:"normal",label:null});
  }
});
