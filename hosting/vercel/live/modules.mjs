export const names={gaze:"Eye gaze",objects:"Object detection",audio:"Audio monitoring",identity:"Face verification",liveness:"Liveness challenge"};
export const methods={gaze:"MediaPipe Face Mesh, calibrated iris/head tracking",objects:"YOLO26 (COCO) · phone, book, laptop, remote, TV",audio:"Calibrated microphone sound level (not speech recognition)",identity:"SSD MobileNet V1 + 68 landmarks, local one-to-one face comparison",liveness:"Active blink and head-turn challenge (not a passive anti-spoof model)"};
export const mean=a=>a.reduce((x,y)=>x+y,0)/a.length;
export function reportOutcome(rows,events,totalReview=null){
  const measured=rows.filter(x=>x.observed && ["active","delayed","passed"].includes(x.state)).length;
  const complete=rows.length>0 && measured===rows.length;
  const review=totalReview??events.filter(e=>e.kind==="review").length;
  return {complete,measured,selected:rows.length,review,label:!complete?(review?"Incomplete coverage · observations to review":"Incomplete coverage"):review?"Observations to review":"No review observations in this session"};
}
export class Streak {
  key=null; since=0; previous=0; fired=false;
  update(key,now,after,maxGap){
    if(this.key!==key || now-this.previous>maxGap){this.key=key;this.since=now;this.fired=false;}
    this.previous=now;
    if(key && !this.fired && now-this.since>=after){this.fired=true;return true;}
    return false;
  }
}
export class Sound {
  calibrationWindows=40; baseline=[]; threshold=null; until=-Infinity; previous=null;
  static measure(samples){
    let sum=0,peak=0;
    for(const x of samples){sum+=x*x;peak=Math.max(peak,Math.abs(x));}
    return {rms:Math.sqrt(sum/samples.length),peak};
  }
  pause(){this.until=-Infinity;this.previous=null;if(this.threshold===null)this.baseline=[];}
  level(rms,peak,now){
    const db=Math.round(20*Math.log10(Math.max(rms,0.00001)));
    if(this.previous!==null && now-this.previous>450)this.pause();
    this.previous=now;
    if(this.threshold===null){
      this.baseline.push(rms);
      if(this.baseline.length>=this.calibrationWindows){
        const mid=[...this.baseline].sort((a,b)=>a-b)[Math.floor(this.baseline.length/2)];
        this.threshold=Math.max(.006,mid*2.4,mid+.004);
      }
      return {db,ready:false,flag:false};
    }
    const loud=rms>=this.threshold;
    const sharp=peak>=Math.max(.045,this.threshold*4.5) && rms>=Math.max(.002,this.threshold*.30);
    const flag=(loud||sharp) && now>=this.until;
    if(loud||sharp)this.until=now+1150;
    return {db,ready:true,alert:now<this.until,flag,kind:loud?"level":"peak",
      thresholdDb:Math.round(20*Math.log10(this.threshold))};
  }
}
const distance=(a,b,aspect)=>Math.hypot((a.x-b.x)*aspect,a.y-b.y);
export function faceMotion(p,aspect){
  const eye=(a,b,c,d,e,f)=>{
    const span=distance(p[a],p[d],aspect);
    return span>1e-5?(distance(p[b],p[f],aspect)+distance(p[c],p[e],aspect))/(span*2):NaN;
  };
  const corners=p[263].x-p[33].x;
  return {ear:(eye(33,160,158,133,153,144)+eye(362,385,387,263,373,380))/2,
    yaw:corners>1e-5?(p[4].x-(p[33].x+p[263].x)/2)/corners:NaN};
}
export function calibrationHint(points,aspect,faceCount){
  if(faceCount!==1 || !points || points.length<478)return "Position one face inside the guide.";
  const x=(points[33].x+points[263].x)/2,y=(points[33].y+points[263].y)/2;
  if(x<.31 || x>.69 || y<.20 || y>.74)return "Move your face toward the center of the frame.";
  if(points[263].x-points[33].x<.075)return "Move a little closer to the camera.";
  const {ear,yaw}=faceMotion(points,aspect);
  if(!Number.isFinite(yaw)||Math.abs(yaw)>.24)return "Face forward and look at the center.";
  if(!Number.isFinite(ear)||ear<.16)return "Keep your eyes open and look straight ahead.";
  return null;
}
export class Challenge {
  constructor(side){this.side=side;this.step="baseline";this.samples=[];this.blinks=0;this.closed=false;this.started=null;this.previous=null;}
  update(motion,now){
    if(["passed","inconclusive"].includes(this.step))return this.step;
    if(this.started===null && motion)this.started=now;
    if(this.started!==null && now-this.started>45000){this.step="inconclusive";return this.step;}
    if(!motion || !Number.isFinite(motion.ear) || !Number.isFinite(motion.yaw)){
      this.closed=false;this.previous=null;return this.step;
    }
    if(this.previous!==null && now-this.previous>1200)this.closed=false;
    this.previous=now;
    const {ear,yaw}=motion;
    if(this.step==="baseline"){
      if(ear>=.15 && Math.abs(yaw)<.30)this.samples.push(motion);
      if(this.samples.length===10){
        this.open=mean(this.samples.map(x=>x.ear));this.front=mean(this.samples.map(x=>x.yaw));this.step="blink";
      }
    }else if(this.step==="blink"){
      if(ear<this.open*.64)this.closed=true;
      if(this.closed && ear>this.open*.84){
        this.closed=false;
        if(++this.blinks===2)this.step="turn";
      }
    }else if(this.step==="turn" && (yaw-this.front)*this.side>.19){
      this.step="return";
    }else if(this.step==="return" && Math.abs(yaw-this.front)<.09){
      this.step="passed";
    }
    return this.step;
  }
}
export function faceDistance(a,b){
  if(a.length!==128 || b.length!==128)throw Error("Unexpected face descriptor");
  const d=Math.sqrt(a.reduce((s,x,i)=>s+(x-b[i])**2,0));
  if(!Number.isFinite(d))throw Error("Invalid face descriptor");
  return d;
}

export function moduleIndicator(state,attention){
  if(state==="unavailable")return {tone:"danger",label:"Error"};
  if(attention==="timeout")return {tone:"danger",label:"Timed out"};
  if(attention==="no-face")return {tone:"danger",label:"No face"};
  if(attention==="multiple-faces")return {tone:"danger",label:"Multiple faces"};
  if(attention==="noise")return {tone:"danger",label:"Noise"};
  if(attention==="review")return {tone:"danger",label:"Review"};
  return {tone:"normal",label:null};
}

// A slow result is evidence for its capture time, never a current all-clear.
export function objectTiming(latency,previous=0){
  return {usable:latency<=15000,delayed:latency>=2000,
    maxGap:Math.max(2000,Math.min(16000,previous+1000))};
}

const previewMaxAge={gaze:1800,objects:2000,audio:1250,identity:3200,liveness:1800};

export function previewOutcome(rows,times,now,objectWarning=false){
  const items=Object.entries(rows);
  const fresh=(id,row)=>row.state==="passed" || now-(times[id]??-Infinity)<previewMaxAge[id];
  const comparison=row=>row.metrics?.last_comparison;
  const identity=rows.identity;
  const identityMatched=!!identity && identity.state==="active" && identity.observed
    && !identity.attention && fresh("identity",identity)
    && comparison(identity)==="Reference likely matches";
  let identityFailure=null;
  if(identity?.state==="unavailable")identityFailure="Face verification unavailable";
  else if(identity && fresh("identity",identity)){
    if(identity.attention==="no-face")identityFailure="No face found";
    else if(identity.attention==="multiple-faces")identityFailure="More than one face";
    else if(identity.state==="active" && comparison(identity)==="Possible reference mismatch")
      identityFailure="Possible reference mismatch";
    else if(identity.state==="inconclusive")identityFailure="Face verification inconclusive";
  }
  const danger=!!identityFailure || objectWarning || items.some(([id,row])=>{
    if(row.state==="unavailable" || row.attention==="timeout")return true;
    if(id==="objects" || !fresh(id,row))return false;
    return moduleIndicator(row.state,row.attention).tone==="danger";
  });
  const clear=items.length>0 && items.every(([id,row])=>row.observed && !row.attention
    && ["active","passed"].includes(row.state) && fresh(id,row) && (id!=="identity" || identityMatched));
  return {tone:danger?"danger":clear?"clear":"neutral",identityMatched,identityFailure};
}

export function setupStage(rows,calibrating=false,gazeReady=false,audioReady=false){
  const items=Object.values(rows);
  if(items.some(row=>row.state==="unavailable"))return "blocked";
  if(!items.length || items.some(row=>row.state==="starting"))return "loading";
  if(!calibrating)return items.every(row=>row.state==="ready")?"ready":"loading";
  return (rows.gaze && !gazeReady) || (rows.audio && !audioReady)?"calibrating":"monitoring";
}

export function deviceError(error,device){
  const name=error?.name;
  if(["NotAllowedError","PermissionDeniedError","SecurityError"].includes(name))
    return device+" access is blocked. Open this page directly in Chrome, allow access in Site settings, and check Android app permissions.";
  if(["NotFoundError","DevicesNotFoundError"].includes(name))return device+" not found on this device.";
  if(["NotReadableError","TrackStartError","AbortError"].includes(name))
    return device+" could not open. Close other apps or tabs using it and try again.";
  if(name==="InvalidStateError")return "Open this tab in the foreground before starting "+device.toLowerCase()+".";
  if(name==="OverconstrainedError")return device+" is available, but its settings are not supported.";
  if(/^No response|^Camera (?:was allowed|is allowed|preview)|^Microphone audio|^This browser/.test(error?.message??""))return error.message;
  return device+" could not start"+(name && name!=="Error"?" ("+name+")":"")+". Try opening the page in Chrome.";
}


// Use only coarse, local hints; quality mode in Auto must also pass a real
// inference probe on a synthetic frame before an exam starts.
export function chooseObjectVariant(profile,{mobile=false,cores=0,memory=0,saveData=false}={}){
  if(profile==="lite" || profile==="quality")return profile;
  return !mobile && !saveData && cores>=8 && (!memory || memory>=8)?"quality":"lite";
}
export const keepQuality=inferenceMs=>Number.isFinite(inferenceMs) && inferenceMs>=0 && inferenceMs<=1200;
export const objectModelNames=Object.freeze({lite:"YOLO26n",quality:"YOLO26s"});
