/* Dedicated local worker; no video, photo or descriptor is sent over the network. */
"use strict";
const FACE="https://cdn.jsdelivr.net/npm/@vladmandic/face-api@1.7.15/";
const TF_WASM="https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-backend-wasm@4.22.0/dist/";
let api,ready;
async function initialize(){
  const response=await fetch(FACE+"dist/face-api.js",{credentials:"omit",
    integrity:"sha384-M5nePoB6/w/a9JhtegEibSLGiJy/+QMZZMfvcxjWVCQW/HPwrQ7i21V/Px/8AyVA"});
  if(!response.ok)throw Error("Face verification library unavailable");
  const url=URL.createObjectURL(await response.blob());
  try{importScripts(url);}finally{URL.revokeObjectURL(url);}
  api=self.faceapi;
  api.env.setEnv({
    Canvas:OffscreenCanvas, CanvasRenderingContext2D:OffscreenCanvasRenderingContext2D,
    Image:ImageBitmap, ImageData, Video:class {},
    createCanvasElement:()=>new OffscreenCanvas(1,1),
    fetch:self.fetch.bind(self),
  });
  let accelerated=false;
  try{
    api.tf.env().set("WASM_HAS_MULTITHREAD_SUPPORT",false);
    api.tf.setWasmPaths(TF_WASM);
    accelerated=await api.tf.setBackend("wasm");
  }catch(_){/* keep the local CPU fallback */}
  if(!accelerated)await api.tf.setBackend("cpu");
  await api.tf.ready();
  await Promise.all([api.nets.ssdMobilenetv1,api.nets.faceLandmark68Net,api.nets.faceRecognitionNet]
    .map(net=>net.loadFromUri(FACE+"model")));
}
self.onmessage=async({data:{id,type,frame}})=>{
  let tensor;
  try{
    if(type==="init"){
      ready??=initialize();
      await ready;
      postMessage({id,value:true});
      return;
    }
    if(type!=="compare" || !frame)throw Error("Unsupported operation");
    await ready;
    const canvas=new OffscreenCanvas(frame.width,frame.height);
    const ctx=canvas.getContext("2d",{willReadFrequently:true});
    ctx.drawImage(frame,0,0);
    tensor=api.tf.browser.fromPixels(ctx.getImageData(0,0,canvas.width,canvas.height));
    const found=await api.detectAllFaces(tensor,new api.SsdMobilenetv1Options({minConfidence:.46,maxResults:4}))
      .withFaceLandmarks();
    let quality=null, descriptor=null;
    if(found.length===1){
      const entry=found[0], {box,score}=entry.detection;
      const center=points=>points.reduce((sum,p)=>sum+p.x,0)/points.length;
      const left=center(entry.landmarks.getLeftEye()),right=center(entry.landmarks.getRightEye());
      const nose=entry.landmarks.getNose()[3].x;
      const pose=Math.abs(nose-(left+right)/2)/Math.max(1,Math.abs(right-left));
      const padding=Math.min(box.left,box.top,frame.width-box.right,frame.height-box.bottom);
      if(Math.min(box.width,box.height)<Math.max(72,Math.min(frame.width,frame.height)*.13))quality="Move closer to the camera.";
      else if(padding<Math.min(box.width,box.height)*.035)quality="Keep your entire face inside the frame.";
      else if(pose>.48)quality="Face the camera directly.";
      else if(score<.65)quality="Use brighter, even lighting and keep your face clear.";
      else{
        const aligned=entry.alignedRect.box;
        const sx=Math.max(0,Math.floor(aligned.x)),sy=Math.max(0,Math.floor(aligned.y));
        const ex=Math.min(frame.width,Math.ceil(aligned.x+aligned.width)),ey=Math.min(frame.height,Math.ceil(aligned.y+aligned.height));
        if(ex-sx<10 || ey-sy<10)quality="Keep your entire face inside the frame.";
        else{
          const crop=tensor.slice([sy,sx,0],[ey-sy,ex-sx,3]);
          try{descriptor=await api.computeFaceDescriptor(crop);}finally{crop.dispose();}
        }
      }
    }
    postMessage({id,value:{count:found.length,quality,descriptor}},descriptor?[descriptor.buffer]:[]);
  }catch(e){
    postMessage({id,error:e.message??"Face verification error"});
  }finally{tensor?.dispose();frame?.close();}
};
