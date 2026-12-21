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
function engine(path,type){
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
      try{worker.postMessage({id,type,frame,now},frame?[frame]:[]);}
      catch(e){pending.delete(id);frame?.close();reject(e);}
    });
  }
  return {ready:ask("init"),close,sample:async(frame,now,beforeSend)=>{
    const w=frame.videoWidth??frame.width,h=frame.videoHeight??frame.height;
    // Keep the native aspect ratio. YOLO pads to a square inside its worker.
    const factor=Math.min(1,640/Math.max(w,h));
    const snapshot=await createImageBitmap(frame,{resizeWidth:Math.max(1,Math.round(w*factor)),
      resizeHeight:Math.max(1,Math.round(h*factor)),resizeQuality:"medium"});
    // If needed, copy the actual bitmap being analyzed before transferring it.
    // Reading the <video> again later would show a different camera frame.
    try{beforeSend?.(snapshot);}
    catch(e){snapshot.close();throw e;}
    return ask(type,snapshot,now);
  }};
}
export const identityEngine=()=>engine("identity-worker.js","compare");
export const objectEngine=()=>engine("object-worker.js","detect");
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
