export const labels = new Map([
  [0, ["person", .45]], [62, ["tv", .45]], [63, ["laptop", .40]],
  [65, ["remote", .38]], [67, ["cell phone", .26]], [73, ["book", .32]]
]);
export const prohibited = [...labels.values()].map(([label])=>label).filter(label=>label!=="person");
export const SIZE = 640;

export function letterbox(width,height){
  const ratio = SIZE/Math.max(width,height);
  const w = Math.max(1,Math.round(width*ratio)), h = Math.max(1,Math.round(height*ratio));
  return {w,h,left:Math.floor((SIZE-w)/2),top:Math.floor((SIZE-h)/2)};
}

export function rgbTensor(pixels,input){
  const plane = SIZE*SIZE;
  for(let i=0,j=0;i<plane;i++,j+=4){
    input[i]=pixels[j]/255;
    input[i+plane]=pixels[j+1]/255;
    input[i+2*plane]=pixels[j+2]/255;
  }
}

// The worker receives a resized bitmap. Send normalized boxes back so both
// video and canvas use the same coordinates at every display resolution.
export function parseYolo(data,{left,top,w,h}){
  const clamp = x=>Math.max(0,Math.min(1,x));
  const detections=[];
  for(let i=0;i<data.length;i+=6){
    const entry=labels.get(data[i+5]),score=data[i+4];
    if(!entry || !Number.isFinite(score) || score<entry[1])continue;
    const x=clamp((data[i]-left)/w),y=clamp((data[i+1]-top)/h);
    const r=clamp((data[i+2]-left)/w),b=clamp((data[i+3]-top)/h);
    if(r>x && b>y)detections.push({label:entry[0],score,box:{x,y,w:r-x,h:b-y}});
  }
  return detections;
}

export function faceHint({x,y,w,h},reference=false){
  if(x<=.005 || y<=.005 || x+w>=.995 || y+h>=.995)return "Keep your entire face in view.";
  if(h<.22 || w<.11)return "Move closer to the camera.";
  if(!reference && (Math.abs(x+w/2-.5)>.22 || Math.abs(y+h/2-.47)>.24))
    return "Move your face toward the center of the frame.";
  return null;
}

// Display-only phone tracks. They never supply detections to the report or
// confirm a review flag. One missed sample may leave a short-lived outline.
const coords=["x","y","w","h"];
function overlap(a,b){
  const w=Math.max(0,Math.min(a.x+a.w,b.x+b.w)-Math.max(a.x,b.x));
  const h=Math.max(0,Math.min(a.y+a.h,b.y+b.h)-Math.max(a.y,b.y));
  return w*h/(a.w*a.h+b.w*b.h-w*h);
}
function steadyBox(a,b){
  // Ignore small edge shifts (including a few pixels of quantization noise).
  const quiet=(key,extent)=>Math.abs(a[key]-b[key])<=Math.max(.004,.07*extent);
  return quiet("x",a.w) && quiet("w",a.w) && quiet("y",a.h) && quiet("h",a.h);
}
export class PhoneOverlay {
  tracks=[];
  #prune(now){
    this.tracks=this.tracks.filter(t=>t.misses<2 && now-t.received<1800 && now-t.captured<2650);
  }
  #advance(t,now){
    const blend=1-Math.exp(-Math.max(0,now-t.painted)/65);
    for(const key of coords)t.box[key]+=(t.target[key]-t.box[key])*blend;
    t.painted=now;
  }
  update(detections,captured,received,confirmed){
    this.#prune(received);
    const phones=detections.filter(d=>d.label==="cell phone");
    const pairs=[];
    this.tracks.forEach((t,i)=>phones.forEach(({box},j)=>{
      const iou=overlap(t.measured,box);
      if(iou>=.22)pairs.push({i,j,iou});
    }));
    pairs.sort((a,b)=>b.iou-a.iou);
    const usedTracks=new Set(),usedPhones=new Set();
    for(const {i,j} of pairs){
      if(usedTracks.has(i) || usedPhones.has(j))continue;
      usedTracks.add(i);usedPhones.add(j);
      const t=this.tracks[i],{box,score}=phones[j];
      this.#advance(t,received);
      if(!steadyBox(t.target,box))t.target={...box};
      Object.assign(t,{measured:box,score,captured,received,misses:0,confirmed:t.confirmed||confirmed});
    }
    const newPhone=usedPhones.size<phones.length;
    for(let i=0;i<this.tracks.length;i++)if(!usedTracks.has(i)){
      // If a phone appears elsewhere, favor its new outline over a stale
      // duplicate (a fast movement can make the two boxes disjoint).
      this.tracks[i].misses+=newPhone?2:1;
    }
    phones.forEach(({box,score},j)=>{
      if(!usedPhones.has(j))this.tracks.push({
        box:{...box},target:{...box},measured:box,score,captured,received,
        painted:received,misses:0,confirmed:false,
      });
    });
    this.#prune(received);
  }
  visible(now){
    this.#prune(now);
    return this.tracks.map(t=>{
      this.#advance(t,now);
      return {label:"cell phone",box:t.box,score:t.score,confirmed:t.confirmed};
    });
  }
}
