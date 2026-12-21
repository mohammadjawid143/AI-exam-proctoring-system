export const names={gaze:"Eye gaze",objects:"Object detection",audio:"Audio monitoring",identity:"Face verification",liveness:"Liveness challenge"};
export const methods={gaze:"MediaPipe Face Mesh, calibrated iris/head tracking",objects:"EfficientDet-Lite0: people, phones, books and laptops",audio:"Calibrated microphone sound level (not speech recognition)",identity:"face-api.js, one-to-one comparison with a locally selected reference",liveness:"Active blink and head-turn challenge (not a passive anti-spoof model)"};
export const mean=a=>a.reduce((x,y)=>x+y,0)/a.length;
export function reportOutcome(rows,events,totalReview=null){
  const measured=rows.filter(x=>x.observed && ["active","passed"].includes(x.state)).length;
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
  if(attention==="multiple-people")return {tone:"danger",label:"Multiple people"};
  if(attention==="multiple-faces")return {tone:"danger",label:"Multiple faces"};
  if(attention==="noise")return {tone:"danger",label:"Noise"};
  if(attention==="review")return {tone:"danger",label:"Review"};
  return {tone:"normal",label:null};
}

export const reviewObjects={
  "cell phone":{label:"Phone visible",min:.24,immediate:.62},
  book:{label:"Book visible",min:.34,immediate:.72},
  laptop:{label:"Laptop visible",min:.34,immediate:.70}
};
const objectIou=(a,b)=>{
  const w=Math.max(0,Math.min(a.originX+a.width,b.originX+b.width)-Math.max(a.originX,b.originX));
  const h=Math.max(0,Math.min(a.originY+a.height,b.originY+b.height)-Math.max(a.originY,b.originY));
  return w*h/(a.width*a.height+b.width*b.height-w*h);
};
export function objectObservations(detections){
  const boxes=[];
  const sorted=detections.map(x=>({label:x.categories?.[0]?.categoryName,score:x.categories?.[0]?.score,box:x.boundingBox}))
    .filter(({label,score,box})=>{
      const limit=label==="person"?.27:Object.hasOwn(reviewObjects,label)?reviewObjects[label].min:Infinity;
      return Number.isFinite(score) && score>=limit && box && box.width>0 && box.height>0;
    }).sort((a,b)=>b.score-a.score);
  for(const x of sorted)if(!boxes.some(y=>x.label===y.label && objectIou(x.box,y.box)>.56))boxes.push(x);
  const people=boxes.filter(x=>x.label==="person");
  const signals={};
  if(people.length>=2)signals["multiple-people"]={label:"Multiple people in view",immediate:people[1].score>=.54};
  for(const x of boxes){
    if(Object.hasOwn(reviewObjects,x.label) && !signals[x.label]){
      const rule=reviewObjects[x.label];
      signals[x.label]={label:rule.label,immediate:x.score>=rule.immediate};
    }
  }
  return {boxes,personCount:people.length,signals};
}
// Two adjacent detections are sufficient at normal inference cadence. A single
// strong detection is visible immediately but isn't logged as a sustained event.
export class CameraSignal{
  previous=null;count=0;
  update(found,now){
    if(!found){this.previous=null;this.count=0;return false;}
    if(this.previous===null || now-this.previous>3500)this.count=0;
    this.previous=now;
    return ++this.count===2;
  }
}
export class FaceConsensus{
  values=[];previous=null;
  reset(){this.values=[];this.previous=null;}
  update(distance,now){
    if(this.previous!==null && now-this.previous>6500)this.reset();
    this.previous=now;
    this.values.push(distance);
    if(this.values.length>3)this.values.shift();
    const n=this.values.length;
    if(n<3)return {n,result:null,median:null};
    const median=[...this.values].sort((a,b)=>a-b)[1];
    const result=this.values.every(x=>x<=.55)?"match":this.values.every(x=>x>=.65)?"mismatch":"uncertain";
    return {n,result,median};
  }
}
