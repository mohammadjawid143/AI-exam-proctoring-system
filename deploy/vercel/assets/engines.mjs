export const MESH="https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh@0.4.1633559619/";
const scripts=new Map();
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
function engine(path,type,init){
  const worker=new Worker("/static/"+path);
  const pending=new Map();
  let seq=0,closed=false;
  function close(){
    if(closed)return;
    closed=true;worker.terminate();
    for(const item of pending.values())item.reject(Error("Analysis worker stopped"));
    pending.clear();
  }
  worker.onerror=close;
  worker.onmessage=({data:{id,value,error}})=>{
    const item=pending.get(id);
    if(!item)return;
    pending.delete(id);
    if(error)item.reject(Error(error));else item.resolve(value);
  };
  function ask(type,frame,now){
    if(closed){frame?.close();return Promise.reject(Error("Analysis worker stopped"));}
    return new Promise((resolve,reject)=>{
      const id=++seq;pending.set(id,{resolve,reject});
      try{worker.postMessage({id,type,frame,now,init:type==="init"?init:undefined},frame?[frame]:[]);}
      catch(e){pending.delete(id);frame?.close();reject(e);}
    });
  }
  return {ready:ask("init"),close,sample:async(frame,now)=>{
    const w=frame.videoWidth??frame.width,h=frame.videoHeight??frame.height;
    // Keep the native aspect ratio. YOLO pads to a square inside its worker.
    const factor=Math.min(1,640/Math.max(w,h));
    let snapshot;
    const width=Math.max(1,Math.round(w*factor)),height=Math.max(1,Math.round(h*factor));
    try{snapshot=await createImageBitmap(frame,{resizeWidth:width,resizeHeight:height,resizeQuality:"medium"});}
    catch(_){
      const local=document.createElement("canvas");local.width=width;local.height=height;
      try{local.getContext("2d").drawImage(frame,0,0,width,height);snapshot=await createImageBitmap(local);}
      finally{local.width=0;local.height=0;}
    }
    return ask(type,snapshot,now);
  }};
}
export const identityEngine=()=>engine("identity-worker.js","compare");
export const objectEngine=(variant="lite",benchmark=false)=>engine("object-worker.js","detect",{variant,benchmark});
export const referenceMaxBytes=20*1024*1024;
export const referenceIssues=Object.freeze({
  unsupported:"That file is not a JPEG, PNG or WebP photo. Choose an original photo or a screenshot.",
  heif:"This browser cannot open HEIC/HEIF. Save or export the photo as JPEG, or upload a screenshot.",
  corrupt:"The photo file could not be opened. Download the original to your phone and choose it again.",
  large:"The photo is over 20 MiB. Crop it or save a smaller copy and choose it again.",
  missing:"Choose a reference photo first.",
});
export function referenceMediaType(bytes){
  const starts=(arr,at=0)=>arr.every((v,i)=>bytes[at+i]===v);
  if(starts([0xff,0xd8,0xff]))return "image/jpeg";
  if(starts([137,80,78,71,13,10,26,10]))return "image/png";
  if(starts([82,73,70,70]) && starts([87,69,66,80],8))return "image/webp";
  if(starts([102,116,121,112],4)){
    const brand=String.fromCharCode(...bytes.subarray(8,12));
    if(["heic","heix","hevc","hevx","mif1","msf1","heim","heis"].includes(brand))return "image/heic";
  }
  return null;
}
function imageElement(source){
  const url=URL.createObjectURL(source);
  const img=new Image();
  const ready=new Promise((resolve,reject)=>{
    img.onload=()=>resolve(img);
    img.onerror=()=>reject(Error("Image decoder could not open the file"));
    img.src=url;
  });
  return {ready,close:()=>{img.onload=null;img.onerror=null;img.removeAttribute("src");URL.revokeObjectURL(url);}};
}
export async function referenceBitmap(file){
  if(!file?.size)throw Error(referenceIssues.missing);
  if(file.size>referenceMaxBytes)throw Error(referenceIssues.large);
  let type;
  try{type=referenceMediaType(new Uint8Array(await file.slice(0,32).arrayBuffer()));}
  catch(_){throw Error(referenceIssues.corrupt);}
  if(!type)throw Error(referenceIssues.unsupported);
  // Android providers occasionally return no MIME type (or the wrong one).
  const source=file.slice(0,file.size,type);
  let image,close;
  try{
    try{
      image=await createImageBitmap(source,{imageOrientation:"from-image"});
      close=()=>image.close();
    }catch(_){
      // Some mobile decoders accept the same photo through HTMLImageElement.
      const fallback=imageElement(source);close=fallback.close;
      image=await fallback.ready;
    }
    const w=image.naturalWidth??image.width,h=image.naturalHeight??image.height;
    if(!w || !h)throw Error("Empty photo");
    const scale=Math.min(1,768/Math.max(w,h)),canvas=document.createElement("canvas");
    canvas.width=Math.max(1,Math.round(w*scale));canvas.height=Math.max(1,Math.round(h*scale));
    canvas.getContext("2d").drawImage(image,0,0,canvas.width,canvas.height);
    return canvas;
  }catch(_){throw Error(type==="image/heic"?referenceIssues.heif:referenceIssues.corrupt);}
  finally{close?.();}
}
