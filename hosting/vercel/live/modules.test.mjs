import test from "node:test";
import assert from "node:assert/strict";
import {Challenge,Sound,Streak,faceDistance,reportOutcome,moduleIndicator,calibrationHint,objectObservations,CameraSignal,FaceConsensus} from "./modules.mjs";
test("A sustained observation requires consecutive samples and fires once",()=>{
  const s=new Streak();
  assert.equal(s.update("phone",0,1200,900),false);
  assert.equal(s.update("phone",1500,1200,900),false);
  assert.equal(s.update("phone",2250,1200,900),false);
  assert.equal(s.update("phone",3000,1200,900),true);
  assert.equal(s.update("phone",3700,1200,900),false);
});
test("Clap is flagged without a sustained sound; the indicator holds and rearms",()=>{
  const s=new Sound();
  for(let i=0;i<40;i++)assert.equal(s.level(.001,.004,i*50).ready,false);
  assert.equal(s.level(.001,.004,2000).alert,false);
  const clap=s.level(.003,.10,2050);
  assert.equal(clap.flag,true);assert.equal(clap.kind,"peak");
  for(let i=42;i<=63;i++){const out=s.level(.001,.004,i*50);assert.equal(out.alert,true);assert.equal(out.flag,false);}
  assert.equal(s.level(.001,.004,3200).alert,false);
  assert.equal(s.level(.035,.06,3250).flag,true);
  assert.equal(s.level(.035,.06,3300).flag,false);
  s.pause();assert.equal(s.level(.001,.004,3350).alert,false);
});
test("Calibration requires one centered face and absence is explicit",()=>{
  assert.match(calibrationHint(null,4/3,0),/Position one face/);
  assert.match(calibrationHint([],4/3,2),/Position one face/);
  const p=Array.from({length:478},()=>({x:.05,y:.4}));
  assert.match(calibrationHint(p,4/3,1),/toward the center/);
  assert.deepEqual(moduleIndicator("waiting","no-face"),{tone:"danger",label:"No face"});
  assert.deepEqual(moduleIndicator("active","noise"),{tone:"danger",label:"Noise"});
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

const detection=(categoryName,score,originX,originY,width,height)=>({
  categories:[{categoryName,score}],boundingBox:{originX,originY,width,height}
});
test("Counts distinct people, preserves smaller relevant objects and suppresses overlapping duplicates",()=>{
  const rows=[
    detection("person",.96,9,10,90,200),detection("person",.55,12,12,89,198),
    detection("person",.72,80,10,84,180),detection("cell phone",.32,45,55,15,28),
    detection("book",.21,5,5,50,60),detection("bottle",.92,160,160,40,60)
  ];
  const {personCount,signals,boxes}=objectObservations(rows);
  assert.equal(personCount,2);
  assert.deepEqual(Object.keys(signals),["multiple-people","cell phone"]);
  assert.equal(signals["multiple-people"].immediate,true);
  assert.equal(signals["cell phone"].immediate,false);
  assert.deepEqual(boxes.map(x=>x.label),["person","person","cell phone"]);
  assert.equal(moduleIndicator("active","multiple-people").tone,"danger");
});
test("Object review logs only consecutive observations and resets after a blank or gap",()=>{
  const flag=new CameraSignal();
  assert.equal(flag.update(true,0),false);
  assert.equal(flag.update(true,700),true);
  assert.equal(flag.update(true,1400),false);
  assert.equal(flag.update(true,5200),false);
  assert.equal(flag.update(false,5700),false);
  assert.equal(flag.update(true,6300),false);
  assert.equal(flag.update(true,7000),true);
});
test("Face verification does not carry a stale match into a mixed or interrupted comparison",()=>{
  const s=new FaceConsensus();
  assert.equal(s.update(.41,0).result,null);
  assert.equal(s.update(.45,750).result,null);
  assert.equal(s.update(.49,1500).result,"match");
  assert.equal(s.update(.74,2250).result,"uncertain");
  s.reset();
  assert.equal(s.update(.72,3100).result,null);
  assert.equal(s.update(.80,3800).result,null);
  assert.equal(s.update(.67,4500).result,"mismatch");
  assert.equal(s.update(.68,11300).n,1);
});
