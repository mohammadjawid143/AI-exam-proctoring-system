import test from "node:test";
import assert from "node:assert/strict";
import {objectEngine} from "./engines.mjs";

test("object detection transfers the current bitmap with its capture timestamp",async(t)=>{
  const transfers=[];
  const bitmap={width:320,height:240};
  const priorWorker=globalThis.Worker, priorBitmap=globalThis.createImageBitmap;
  t.after(()=>{globalThis.Worker=priorWorker;globalThis.createImageBitmap=priorBitmap;});
  globalThis.createImageBitmap=async()=>bitmap;
  globalThis.Worker=class{
    postMessage({id,type,frame,now,init},transfer){
      if(type==="init")assert.deepEqual(init,{variant:"quality",benchmark:true});
      if(type==="detect"){
        assert.equal(frame,bitmap);
        assert.deepEqual(transfer,[bitmap]);
        transfers.push(now);
      }
      queueMicrotask(()=>this.onmessage({data:{id,value:type}}));
    }
    terminate(){}
  };
  const engine=objectEngine("quality",true);
  try{
    await engine.ready;
    const video={videoWidth:320,videoHeight:240};
    assert.equal(await engine.sample(video,10),"detect");
    assert.deepEqual(transfers,[10]);
  }finally{engine.close();}
});
