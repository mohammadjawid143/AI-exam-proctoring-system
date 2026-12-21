import test from "node:test";
import assert from "node:assert/strict";
import {Challenge,Sound,Streak,faceDistance,reportOutcome,moduleIndicator,calibrationHint} from "./modules.mjs";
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

test("preview stays neutral until every enabled check has a fresh clear result",async()=>{
  const {previewOutcome}=await import("./modules.mjs");
  const identity={state:"active",observed:true,metrics:{last_comparison:"Reference likely matches"}};
  const starting={state:"starting",observed:false};
  const objects={state:"active",observed:true};
  assert.deepEqual(previewOutcome({identity,objects:starting},{identity:100},100),{tone:"neutral",identityMatched:true,identityFailure:null});
  assert.deepEqual(previewOutcome({identity,objects},{identity:100,objects:100},100),{tone:"clear",identityMatched:true,identityFailure:null});
  assert.deepEqual(previewOutcome({identity,objects},{identity:100,objects:100},3400),{tone:"neutral",identityMatched:false,identityFailure:null});
  assert.deepEqual(previewOutcome({},{},100),{tone:"neutral",identityMatched:false,identityFailure:null});
});

test("warnings and errors take priority without erasing a fresh identity match",async()=>{
  const {previewOutcome}=await import("./modules.mjs");
  const identity={state:"active",observed:true,metrics:{last_comparison:"Reference likely matches"}};
  const objects={state:"active",observed:true,attention:"review"};
  const times={identity:100,objects:100,audio:100};
  assert.deepEqual(previewOutcome({identity,objects},times,100,true),{tone:"danger",identityMatched:true,identityFailure:null});
  assert.deepEqual(previewOutcome({identity,objects},times,2000,false),{tone:"neutral",identityMatched:true,identityFailure:null});
  assert.equal(previewOutcome({identity,audio:{state:"active",attention:"noise"}},times,100).tone,"danger");
  assert.equal(previewOutcome({identity,objects:{state:"unavailable"}},times,100).tone,"danger");
  const mismatch={...identity,metrics:{last_comparison:"Possible reference mismatch"}};
  assert.deepEqual(previewOutcome({identity:mismatch},times,100),{tone:"danger",identityMatched:false,identityFailure:"Possible reference mismatch"});
  assert.equal(previewOutcome({identity:{state:"unavailable"}},times,10000).identityFailure,"Face verification unavailable");
  assert.equal(previewOutcome({identity:{state:"waiting",attention:"no-face"}},times,100).identityFailure,"No face found");
  assert.equal(previewOutcome({identity:{state:"starting"}},times,100).identityFailure,null);
  const uncertain={...identity,state:"inconclusive"};
  assert.deepEqual(previewOutcome({identity:uncertain},times,100),{tone:"danger",identityMatched:false,identityFailure:"Face verification inconclusive"});
});


test("slow YOLO results are delayed evidence, never a current clear",async()=>{
  const {objectTiming,previewOutcome,reportOutcome,Streak}=await import("./modules.mjs");
  assert.deepEqual(objectTiming(11200,7300),{usable:true,delayed:true,maxGap:8300});
  assert.equal(objectTiming(15001,500).usable,false);
  assert.equal(objectTiming(1999).delayed,false);
  const streak=new Streak();
  assert.equal(streak.update("cell phone",100,450,2000),false);
  assert.equal(streak.update("cell phone",7440,450,objectTiming(7000,7300).maxGap),true);
  const objects={state:"delayed",observed:true};
  assert.equal(previewOutcome({objects},{objects:9000},9100).tone,"neutral");
  assert.equal(previewOutcome({objects},{objects:9000},9100,true).tone,"danger");
  assert.equal(reportOutcome([objects],[]).measured,1);
});

test("setup waits for every selected check and calibration before monitoring",async()=>{
  const {setupStage}=await import("./modules.mjs");
  const ready={state:"ready"},starting={state:"starting"};
  assert.equal(setupStage({gaze:ready,audio:starting}),"loading");
  assert.equal(setupStage({gaze:ready,audio:ready}),"ready");
  assert.equal(setupStage({gaze:{state:"calibrating"},audio:ready},true,false,true),"calibrating");
  assert.equal(setupStage({gaze:ready,audio:ready},true,true,true),"monitoring");
  assert.equal(setupStage({objects:ready},true),"monitoring");
  assert.equal(setupStage({audio:{state:"unavailable"}},true),"blocked");
});

test("camera permission, busy hardware and no video produce distinct guidance",async()=>{
  const {deviceError}=await import("./modules.mjs");
  assert.match(deviceError({name:"NotAllowedError"},"Camera"),/Site settings/);
  assert.match(deviceError({name:"NotReadableError"},"Camera"),/Close other apps/);
  assert.match(deviceError({message:"Camera was allowed, but no video frames arrived."},"Camera"),/no video frames/);
});

test("automatic object profile uses safe capabilities and a warm speed check",async()=>{
  const {chooseObjectVariant,keepQuality}=await import("./modules.mjs");
  assert.equal(chooseObjectVariant("auto",{mobile:true,cores:16,memory:16}),"lite");
  assert.equal(chooseObjectVariant("auto",{cores:4,memory:16}),"lite");
  assert.equal(chooseObjectVariant("auto",{cores:12,memory:4}),"lite");
  assert.equal(chooseObjectVariant("auto",{cores:12,memory:16,saveData:true}),"lite");
  assert.equal(chooseObjectVariant("auto",{cores:12,memory:16}),"quality");
  assert.equal(chooseObjectVariant("auto",{}),"lite");
  assert.equal(chooseObjectVariant("quality",{mobile:true}),"quality");
  assert.equal(chooseObjectVariant("lite",{cores:32,memory:16}),"lite");
  assert.equal(keepQuality(1199),true);
  assert.equal(keepQuality(1201),false);
  assert.equal(keepQuality(null),false);
});
