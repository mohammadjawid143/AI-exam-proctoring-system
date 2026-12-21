export const labels = new Map([
  [0, ["person", .45]], [62, ["tv", .45]], [63, ["laptop", .40]],
  [65, ["remote", .38]], [67, ["cell phone", .26]], [73, ["book", .32]]
]);
export const prohibited = [...labels.values()].map(([label])=>label).filter(label=>label!=="person");
export const SIZE = 640;
export function objectAlertText(confirmed){
  const names=[...new Set(confirmed)].filter(name=>prohibited.includes(name))
    .map(name=>name==="cell phone"?"phone":name);
  return names.length?"Detected: "+names.join(", "):"";
}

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

export function referenceFaceIssue({x,y,w,h},width,height){
  if(![x,y,w,h].every(Number.isFinite) || x<=.005 || y<=.005 || x+w>=.995 || y+h>=.995)
    return "The face is cut off in the reference photo. Use a photo that shows the whole face.";
  // Judge the analysis input in pixels, rather than rejecting all wide portraits.
  const scale=Math.min(1,640/Math.max(width,height));
  if(w*width*scale<65 || h*height*scale<80)
    return "The face is too small in the photo. Crop around the face and keep all of it visible.";
  return null;
}
