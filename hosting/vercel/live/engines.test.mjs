import test from "node:test";
import assert from "node:assert/strict";
import {objectEngine} from "./engines.mjs";

test("object preview reads the exact worker bitmap before ownership is transferred",async(t)=>{
  const events=[];
  const bitmap={width:320,height:240,close(){events.push("close");}};
  const priorWorker=globalThis.Worker, priorBitmap=globalThis.createImageBitmap;
  t.after(()=>{globalThis.Worker=priorWorker;globalThis.createImageBitmap=priorBitmap;});
  globalThis.createImageBitmap=async()=>bitmap;
  globalThis.Worker=class{
    postMessage({id,type,frame},transfer){
      if(type==="detect"){
        assert.equal(frame,bitmap);
        assert.deepEqual(transfer,[bitmap]);
        events.push("transfer");
      }
      queueMicrotask(()=>this.onmessage({data:{id,value:type}}));
    }
    terminate(){}
  };
  const engine=objectEngine();
  try{
    await engine.ready;
    const video={videoWidth:320,videoHeight:240};
    assert.equal(await engine.sample(video,10,captured=>{assert.equal(captured,bitmap);events.push("copy");}),"detect");
    assert.deepEqual(events,["copy","transfer"]);
    await assert.rejects(engine.sample(video,20,()=>{throw Error("copy failed");}),/copy failed/);
    assert.deepEqual(events,["copy","transfer","close"]);
  }finally{engine.close();}
});
