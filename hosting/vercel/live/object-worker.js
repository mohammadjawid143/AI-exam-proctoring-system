"use strict";
const VISION="https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22-rc.20250304/";
const OBJECT_MODELS=[
  "/models/objects-lite0-0720bf24.tflite",
  "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/int8/1/efficientdet_lite0.tflite",
  "https://huggingface.co/litert-community/MediaPipe-ObjectDetector-EfficientDet-Lite0/resolve/2c3b3e2fc45b9fddf8ef8ad03a63ca874458add6/efficientdet_lite0_int8.tflite"
];
const MODEL_SHA="0720bf247bd76e6594ea28fa9c6f7c5242be774818997dbbeffc4da460c723bb";
async function objectWeights(){
  for(const url of OBJECT_MODELS){
    try{
      const response=await fetch(url,{credentials:"omit",signal:AbortSignal.timeout(url.startsWith("/")?18000:8500)});
      if(!response.ok)continue;
      const bytes=await response.arrayBuffer();
      if(bytes.byteLength!==4602795)continue;
      const digest=await crypto.subtle.digest("SHA-256",bytes);
      const sha=Array.from(new Uint8Array(digest),x=>x.toString(16).padStart(2,"0")).join("");
      if(sha===MODEL_SHA)return new Uint8Array(bytes);
    }catch(_){/* try the pinned mirror */}
  }
  throw Error("Could not load verified object model");
}
let detector;
self.onmessage=async({data:{id,type,frame,now}})=>{
  try{
    if(type==="init"){
      const {FilesetResolver,ObjectDetector}=await import(VISION+"vision_bundle.mjs");
      const [files,modelAssetBuffer]=await Promise.all([FilesetResolver.forVisionTasks(VISION+"wasm"),objectWeights()]);
      detector=await ObjectDetector.createFromOptions(files,{baseOptions:{modelAssetBuffer,delegate:"CPU"},
        runningMode:"VIDEO",scoreThreshold:.22,maxResults:24,
        categoryAllowlist:["person","cell phone","book","laptop"]},new OffscreenCanvas(1,1));
      postMessage({id,value:true});
    }else if(type==="detect"){
      if(!detector)throw Error("Object detector not ready");
      const {detections}=detector.detectForVideo(frame,now);
      postMessage({id,value:{detections,width:frame.width,height:frame.height}});
    }else throw Error("Unsupported operation");
  }catch(e){postMessage({id,error:e.message??"Object model error"});}
  finally{frame?.close();}
};
