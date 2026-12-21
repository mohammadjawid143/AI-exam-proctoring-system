import test from "node:test";
import assert from "node:assert/strict";
import {Gaze,CALIBRATION} from "./gaze.mjs";

function face() {
  const points=Array.from({length:478},()=>({x:.5,y:.5}));
  function eye(indices,iris,full,x) {
    indices.forEach((i,j)=>{points[i]={x:x+[-.04,-.02,.02,.04,.02,-.02][j],y:.45+[0,-.014,-.014,0,.014,.014][j]};});
    full.filter(i=>!indices.includes(i)).forEach((i,j)=>{points[i]={x:x+(j%2?.02:-.02),y:.45+(j<5?.013:-.013)};});
    iris.forEach(i=>{points[i]={x,y:.45};});
  }
  eye([362,385,387,263,373,380],[474,475,476,477],
    [362,382,381,380,374,373,390,249,263,466,388,387,386,385,384,398],.6);
  eye([33,160,158,133,153,144],[469,470,471,472],
    [33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246],.4);
  points[4]={x:.5,y:.53};
  return points;
}

test("no face does not calibrate, centered frames do, and sustained turn changes result",()=>{
  const gaze=new Gaze();
  assert.deepEqual(gaze.track(undefined,640,480),{direction:"no_face"});
  assert.deepEqual(gaze.track([],640,480),{direction:"iris_not_found"});
  assert.equal(gaze.progress,0);
  const straight=face();
  for(let i=0;i<CALIBRATION;i++){
    const result=gaze.track(straight,640,480);
    assert.equal(result.direction,"calibrating");
    assert.equal(result.progress,i+1);
  }
  for(let i=0;i<9;i++) gaze.track(straight,640,480);
  assert.equal(gaze.direction,"center");
  const turn=face();
  turn[4].x-=.07;
  assert.equal(gaze.track(turn,640,480).direction,"center");
  for(let i=0;i<20;i++) gaze.track(turn,640,480);
  assert.equal(gaze.direction,"right");
  assert.deepEqual(gaze.track(undefined,640,480),{direction:"no_face"});
});
