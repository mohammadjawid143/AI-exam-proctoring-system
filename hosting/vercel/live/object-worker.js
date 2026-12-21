"use strict";
const ORT="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.23.2/dist/";
const MODEL="https://huggingface.co/besit/yolo-onnx/resolve/a1aeb3042b111ffc6b3335aba96f55b83c66cb8e/yolo26s.onnx";
const DIGEST="5f19621d5473aff7d74eb7930853afb2fbd9510d42194ceb0b142c418de9f954";

async function weights(){
  const response=await fetch(MODEL,{credentials:"omit",signal:AbortSignal.timeout(100000)});
  if(!response.ok)throw Error("Could not fetch YOLO26s");
  const bytes=await response.arrayBuffer();
  const hash=await crypto.subtle.digest("SHA-256",bytes);
  const hex=Array.from(new Uint8Array(hash),x=>x.toString(16).padStart(2,"0")).join("");
  if(hex!==DIGEST)throw Error("Unexpected YOLO26s weights");
  return new Uint8Array(bytes);
}

let session,ctx,tensor,vision;
async function initialize(){
  const [ort,helpers,bytes]=await Promise.all([import(ORT+"ort.wasm.min.mjs"),import("./vision.mjs"),weights()]);
  vision=helpers;
  ort.env.wasm.numThreads=1;
  ort.env.wasm.wasmPaths=ORT;
  session=await ort.InferenceSession.create(bytes,{executionProviders:["wasm"]});
  const size=vision.SIZE;
  ctx=new OffscreenCanvas(size,size).getContext("2d",{willReadFrequently:true});
  tensor=new ort.Tensor("float32",new Float32Array(3*size*size),[1,3,size,size]);
}

async function detect(frame){
  const fit=vision.letterbox(frame.width,frame.height),size=vision.SIZE;
  ctx.fillStyle="#727272";
  ctx.fillRect(0,0,size,size);
  ctx.drawImage(frame,fit.left,fit.top,fit.w,fit.h);
  vision.rgbTensor(ctx.getImageData(0,0,size,size).data,tensor.data);
  const output=await session.run({[session.inputNames[0]]:tensor});
  const rows=output[session.outputNames[0]];
  try{
    if(rows.dims.length!==3 || rows.dims[2]!==6)throw Error("Unexpected YOLO output");
    return vision.parseYolo(rows.data,fit);
  }finally{rows.dispose();}
}

self.onmessage=async({data:{id,type,frame}})=>{
  try{
    if(type==="init"){await initialize();postMessage({id,value:true});}
    else if(type==="detect" && session)postMessage({id,value:await detect(frame)});
    else throw Error("Object detector not ready");
  }catch(e){postMessage({id,error:e.message??"Object model error"});}
  finally{frame?.close();}
};
