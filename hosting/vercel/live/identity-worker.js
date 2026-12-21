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
    const found=await api.detectAllFaces(tensor,new api.SsdMobilenetv1Options({minConfidence:.55,maxResults:4}))
      .withFaceLandmarks().withFaceDescriptors();
    const value=found.map(({descriptor,detection})=>{
      const {x,y,width,height}=detection.box;
      return {descriptor,box:{x:x/frame.width,y:y/frame.height,w:width/frame.width,h:height/frame.height}};
    });
    postMessage({id,value},value.map(x=>x.descriptor.buffer));
  }catch(e){
    postMessage({id,error:e.message??"Face verification error"});
  }finally{tensor?.dispose();frame?.close();}
};
