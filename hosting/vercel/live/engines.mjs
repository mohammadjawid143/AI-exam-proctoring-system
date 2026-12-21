export const MESH="https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh@0.4.1633559619/";
const VISION="https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22-rc.20250304/";
const OBJECT_MODELS=[
  "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/int8/1/efficientdet_lite0.tflite",
  "https://huggingface.co/litert-community/MediaPipe-ObjectDetector-EfficientDet-Lite0/resolve/2c3b3e2fc45b9fddf8ef8ad03a63ca874458add6/efficientdet_lite0_int8.tflite"
];
const MODEL_SHA="0720bf247bd76e6594ea28fa9c6f7c5242be774818997dbbeffc4da460c723bb";
async function objectWeights(){
  for(const url of OBJECT_MODELS){
    try{
      const response=await fetch(url,{credentials:"omit",signal:AbortSignal.timeout(14000)});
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
const FACE="https://cdn.jsdelivr.net/npm/@vladmandic/face-api@1.7.15/";
const scripts=new Map();
let faceReady;
function loadScript(url,integrity){
  if(!scripts.has(url)){
    const p=new Promise((resolve,reject)=>{
      const s=document.createElement("script");s.src=url;s.crossOrigin="anonymous";
      if(integrity)s.integrity=integrity;
      s.onload=resolve;s.onerror=()=>{s.remove();reject(Error("Could not load model library"));};
      document.head.append(s);
    }).catch(e=>{scripts.delete(url);throw e;});
    scripts.set(url,p);
  }
  return scripts.get(url);
}
export const loadMesh=()=>loadScript(MESH+"face_mesh.js","sha384-nKiz5QrpRlMQLw5nrZcprT7N9vmmAcIgV8TuGuep4x91V4JIPsXa+D44Wxj0guoa");
export async function objectEngine(){
  const {FilesetResolver,ObjectDetector}=await import(VISION+"vision_bundle.mjs");
  const [files,modelAssetBuffer]=await Promise.all([FilesetResolver.forVisionTasks(VISION+"wasm"),objectWeights()]);
  return ObjectDetector.createFromOptions(files,{baseOptions:{modelAssetBuffer,delegate:"CPU"},
    runningMode:"VIDEO",scoreThreshold:.5,maxResults:12});
}
export function identityEngine(){
  if(!faceReady)faceReady=(async()=>{
    await loadScript(FACE+"dist/face-api.js","sha384-M5nePoB6/w/a9JhtegEibSLGiJy/+QMZZMfvcxjWVCQW/HPwrQ7i21V/Px/8AyVA");
    const api=window.faceapi;
    await api.tf.setBackend("cpu");
    await api.tf.ready();
    await Promise.all([api.nets.tinyFaceDetector,api.nets.faceLandmark68TinyNet,api.nets.faceRecognitionNet]
      .map(net=>net.loadFromUri(FACE+"model")));
    return frame=>api.detectAllFaces(frame,new api.TinyFaceDetectorOptions({inputSize:320,scoreThreshold:.55}))
      .withFaceLandmarks(true).withFaceDescriptors();
  })().catch(e=>{faceReady=null;throw e;});
  return faceReady;
}
export async function referenceBitmap(file){
  if(!/^image\/(jpeg|png|webp)$/.test(file.type) || file.size>8*1024*1024) throw Error("Use a JPEG, PNG or WebP, up to 8 MB.");
  const bmp=await createImageBitmap(file);
  try {
    const scale=Math.min(1,768/Math.max(bmp.width,bmp.height));
    const canvas=document.createElement("canvas");canvas.width=Math.round(bmp.width*scale);canvas.height=Math.round(bmp.height*scale);
    canvas.getContext("2d").drawImage(bmp,0,0,canvas.width,canvas.height);
    return canvas;
  }finally{bmp.close();}
}
