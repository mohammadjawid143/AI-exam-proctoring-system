import {prohibited,faceHint,objectAlertText} from "./vision.mjs";
import {Gaze,CALIBRATION} from "./gaze.mjs";
import {names,methods,reportOutcome,moduleIndicator,previewOutcome,calibrationHint,Streak,Sound,Challenge,faceMotion,faceDistance,objectTiming} from "./modules.mjs";
import {MESH,loadMesh,objectEngine,identityEngine,referenceBitmap} from "./engines.mjs";

const el=id=>document.getElementById(id);
const [video,overlay,start,stop,reset,source,placeholder,eventsList,saveReport,summary,setupNote,reference,consent,all] =
  ["camera","overlay","start","stop","reset","source","placeholder","events","export","summary","setup-note","reference","consent","all"].map(el);
const canvas=overlay.getContext("2d");
const webcamPreview=el("webcam-preview"),objectAlert=el("object-alert"),identityOk=el("identity-ok"),identityFailed=el("identity-failed");
const guide=el("gaze-guide"),guideText=el("guide-detail"),guideProgress=el("guide-progress"),guideCount=el("guide-count");
const ids=Object.keys(names);
const labels={center:"Centered",left:"Looking left",right:"Looking right",up:"Looking up",down:"Looking down",
  no_face:"No face detected",iris_not_found:"Iris not detected",eyes_closed:"Eyes closed",calibrating:"Look straight ahead"};
const choice={},cards={};
for(const id of ids){
  const label=document.createElement("label"), input=document.createElement("input");
  label.className="choice"; input.type="checkbox";input.checked=id==="gaze";choice[id]=input;
  label.append(input,document.createTextNode(names[id]));el("choices").append(label);
  input.addEventListener("change",updateSetup);
  const card=document.createElement("section"), header=document.createElement("header"), title=document.createElement("h3"),
    badge=document.createElement("small"), detail=document.createElement("p"), samples=document.createElement("small");
  card.className="result";card.dataset.module=id;badge.className="module-indicator";
  title.textContent=names[id];header.append(title,badge);
  card.append(header,detail,samples);
  let meter;
  if(id==="audio"){
    meter=document.createElement("progress");meter.className="audio-meter";meter.max=65;meter.value=0;meter.hidden=true;
    meter.setAttribute("aria-label","Live microphone signal");card.append(meter);
  }
  el("results").append(card);cards[id]={card,badge,detail,samples,meter};
}
let run=null,report=null;
const selected=()=>ids.filter(id=>choice[id].checked);
const stateLabels={off:"Not selected",waiting:"Waiting",starting:"Loading",calibrating:"Calibrating",active:"Measured",delayed:"Delayed sample",passed:"Completed",inconclusive:"Inconclusive",unavailable:"Unavailable",muted:"Input paused"};
function updateSetup(){
  const wanted=selected(), locked=!!run;
  el("reference-row").hidden=!wanted.includes("identity");
  all.disabled=reference.disabled=consent.disabled=locked;
  for(const id of ids) choice[id].disabled=locked;
  start.disabled=locked || !wanted.length || !consent.checked || (wanted.includes("identity") && !reference.files.length);
  stop.disabled=!locked;stop.textContent=run?.pending?"Cancel setup":"Stop session";
  reset.disabled=!!run?.pending || !run?.meshReady || !wanted.includes("gaze") || run.rows.gaze.state==="unavailable";
  if(!locked && !report)for(const id of ids)paint(id,wanted.includes(id)?{state:"waiting",detail:methods[id],samples:0}:null);
  if(!locked && wanted.includes("identity") && !reference.files.length)setupNote.textContent="Choose a reference photo to run face verification.";
  else if(!locked && (!report || setupNote.textContent.startsWith("Choose")))setupNote.textContent="";
}
all.addEventListener("click",()=>{for(const id of ids)choice[id].checked=true;updateSetup();});
reference.addEventListener("change",updateSetup);
consent.addEventListener("change",updateSetup);
function paint(id,row){
  const {card,badge,detail,samples,meter}=cards[id];
  const state=row?.state??"off";
  card.dataset.state=state;
  const indicator=moduleIndicator(state,row?.attention);
  card.dataset.attention=indicator.tone;
  badge.textContent=indicator.label??stateLabels[state];
  detail.textContent=row?.detail??"Not run";
  samples.textContent=row?.samples ? row.samples+" samples analyzed" : "";
  if(meter){
    meter.hidden=!Number.isFinite(row?.metrics?.last_dbfs) || ["off","muted","unavailable"].includes(state);
    if(!meter.hidden)meter.value=Math.max(0,Math.min(65,65+row.metrics.last_dbfs));
  }
}
function status(r,id,state,detail,{sample=false,observed=false,metrics,attention=null}={}){
  if(run!==r)return;
  const row=r.rows[id];
  if(sample)row.samples++;
  row.observed ||=observed;
  if(metrics)row.metrics={...row.metrics,...metrics};
  Object.assign(row,{state,detail,attention});
  r.signalTimes[id]=performance.now();
  paint(id,row);syncPreview(r);
}
function record(r,module,kind,observation,captured=performance.now()){
  if(run!==r || r.pending)return;
  if(kind==="review")r.reviewCount++;
  if(report.events.length>=750){report.omitted++;return;}
  const row={time:new Date(Date.now()-(performance.now()-captured)).toISOString(),elapsed_s: +((captured-r.startAt)/1000).toFixed(2),module,kind,observation};
  report.events.push(row);
  const entry=document.createElement("li"), time=document.createElement("time"), desc=document.createElement("span");
  time.dateTime=row.time; time.textContent=new Date(row.time).toLocaleTimeString();
  desc.textContent=(names[module]?names[module]+" · ":"")+observation;
  entry.dataset.kind=kind;entry.append(time,desc);eventsList.prepend(entry);
  if(eventsList.childElementCount>14)eventsList.lastElementChild.remove();
}
function unavailable(r,id,reason){
  if(run!==r || r.rows[id].state==="unavailable")return;
  status(r,id,"unavailable",reason);
  if(id==="objects")setObjectAlert(r);
  record(r,id,"coverage",reason);
  if(id==="gaze")guide.hidden=true;
  if(r.pending)stopRun("Setup failed · "+names[id]+": "+reason);
}
const release=s=>s?.getTracks().forEach(t=>t.stop());
function cutoff(p,ms,message,onLate=()=>{}){
  let timed=false,timer;
  const result=Promise.resolve(p).then(x=>{if(timed)onLate(x);return x;});
  return Promise.race([result,new Promise((_,reject)=>{timer=setTimeout(()=>{timed=true;reject(Error(message));},ms);})])
    .finally(()=>clearTimeout(timer));
}
function closeAudio(r){
  clearInterval(r.audioTimer);r.resolveAudioReady?.();release(r.mic);
  if(r.audioMeter){r.audioMeter.port.onmessage=null;r.audioMeter.disconnect();}
  r.audioContext?.close().catch(()=>{});
}
function stopRun(reason="Session ended"){
  const r=run;if(!r)return;
  if(r.pending){finishSetup(r,reason);return;}
  for(const [id,row] of Object.entries(r.rows)){
    if(["calibrating","waiting","starting","muted"].includes(row.state)){
      row.state="inconclusive";
      row.detail="Session ended before this module could finish: "+row.detail;
      paint(id,row);
      record(r,id,"coverage",row.detail);
    }
  }
  record(r,"system","info",reason);
  report.ended=new Date().toISOString();
  report.result=reportOutcome(Object.values(r.rows),report.events,r.reviewCount);
  summary.textContent=report.result.label+" · "+report.result.measured+" / "+report.result.selected+" modules completed · "+report.result.review+" flagged for review";
  cleanup(r);
  setupNote.textContent="Session finished. Review each module or download the report.";
  saveReport.disabled=false;updateSetup();
}
function finishSetup(r,reason){
  cleanup(r);
  updateSetup();
  // Preserve setup errors while still letting the user retry with the same file.
  for(const [id,row] of Object.entries(r.rows))if(row.state==="unavailable")paint(id,row);
  setupNote.textContent=reason==="Session ended"?"Setup canceled. No session was started.":reason;
  summary.textContent="No session started.";
}
function cleanup(r){
  run=null;
  cancelFrame(r);clearInterval(r.previewTimer);release(r.camera);closeAudio(r);setObjectAlert(r);
  if(r.mesh){const mesh=r.mesh;Promise.resolve(r.meshJob).catch(()=>{}).then(()=>mesh.close()).catch(()=>{});}
  r.objectWorker?.close();r.identity?.close();
  if(r.referenceDescriptor)r.referenceDescriptor.fill(0);
  release(video.srcObject);video.srcObject=null;canvas.clearRect(0,0,overlay.width,overlay.height);
  source.textContent="Camera off";placeholder.hidden=false;guide.hidden=true;
}
function draw(r){
  const w=video.videoWidth,h=video.videoHeight;
  if(overlay.width!==w)overlay.width=w;if(overlay.height!==h)overlay.height=h;
  canvas.clearRect(0,0,w,h);
  const now=performance.now();
  canvas.lineWidth=Math.max(2,w/300);
  if(r.compare && r.rows.identity.state!=="unavailable"){
    const fresh=now-r.facesCaptured<1500;
    canvas.strokeStyle="#9ee5ce";
    if((!fresh || r.needsPosition) && guide.hidden){
      canvas.beginPath();canvas.ellipse(w*.5,h*.47,Math.min(w*.31,h*.26),h*.36,0,0,Math.PI*2);canvas.stroke();
    }
    if(fresh)for(const box of r.faceBoxes)canvas.strokeRect(box.x*w,box.y*h,box.w*w,box.h*h);
  }
}
function showGuide(r,detail){
  guide.hidden=!r.camera?.active || !r.rows.gaze || r.rows.gaze.state==="unavailable" || r.gaze.progress>=CALIBRATION;
  if(guide.hidden)return;
  guideProgress.value=r.gaze.progress;
  guideCount.textContent=r.gaze.progress+" / "+CALIBRATION;
  guideText.textContent=detail;
}
function meshResult(r,result){
  if(run!==r || r.pending)return;
  const now=performance.now(),pointsList=result.multiFaceLandmarks??[],p=pointsList.length===1?pointsList[0]:null;
  if(r.rows.gaze && r.rows.gaze.state!=="unavailable"){
    const framing=r.calibrated?null:calibrationHint(p,video.videoWidth/video.videoHeight,pointsList.length);
    const out=framing?{direction:"calibrating"}:r.gaze.track(p,video.videoWidth,video.videoHeight);
    const dir=out.direction,ready=r.gaze.progress===CALIBRATION;
    showGuide(r,framing??"Keep looking at the center. Hold your head steady.");
    const desc=pointsList.length>1?"More than one face":labels[dir];
    if(ready && !r.calibrated){r.calibrated=true;record(r,"gaze","info","Gaze calibration completed");}
    const measured=ready && ["center","left","right","up","down"].includes(dir) && !!p;
    const challengeActive=r.rows.liveness?.state==="waiting" && ["blink","turn","return"].includes(r.challenge.step);
    const warning=ready && !challengeActive && ["left","right","up","down","no_face","eyes_closed"].includes(dir);
    if(r.gazeStreak.update(warning?desc:null,now,5000,1250))record(r,"gaze","review",desc+" for at least 5 seconds");
    status(r,"gaze",ready?(measured || r.rows.gaze.observed?"active":"waiting"):"calibrating",
      ready?desc:(framing??"Look straight at the center")+" · "+r.gaze.progress+" / "+CALIBRATION,
      {sample:true,observed:measured,attention:r.gazeStreak.fired?"review":null,metrics:{calibration_frames:r.gaze.progress,last_direction:pointsList.length>1?"multiple_faces":dir}});
  }
  if(r.rows.liveness && !["unavailable","passed","inconclusive"].includes(r.rows.liveness.state)){
    if(r.rows.gaze && r.rows.gaze.state!=="unavailable" && !r.calibrated){
      status(r,"liveness","waiting","Complete gaze calibration first");
      return;
    }
    const q=r.challenge,step=q.update(p?faceMotion(p,video.videoWidth/video.videoHeight):null,now);
    const hint={baseline:"Face the camera with eyes open",blink:"Blink slowly twice ("+q.blinks+" / 2)",
      turn:"Turn toward the "+(q.side===1?"LEFT":"RIGHT")+" edge of the mirrored preview",return:"Face the camera again",
      passed:"Blink and turn completed",inconclusive:"Challenge timed out; retry in good light"};
    if(step==="passed")record(r,"liveness","info",hint[step]);
    if(step==="inconclusive")record(r,"liveness","coverage",hint[step]);
    const waiting=step!=="passed" && step!=="inconclusive";
    status(r,"liveness",waiting?"waiting":step,waiting&&!p?"Keep exactly one face in view":hint[step],
      {sample:true,observed:step==="passed",attention:step==="inconclusive"?"timeout":null,metrics:{challenge_step:step,blinks:q.blinks}});
  }
}
async function initMesh(r){
  const group=["gaze","liveness"].filter(id=>r.rows[id]?.state==="starting");
  if(!group.length)return;
  try{
    await cutoff(loadMesh(),25000,"Face model library timed out.");
    if(run!==r || !r.camera?.active)return;
    const mesh=new window.FaceMesh({locateFile:f=>MESH+f});
    r.mesh=mesh;mesh.setOptions({maxNumFaces:2,refineLandmarks:true,minDetectionConfidence:.6,minTrackingConfidence:.6});
    mesh.onResults(result=>meshResult(r,result));
    r.meshJob=mesh.initialize();await cutoff(r.meshJob,30000,"Face model timed out.");
    if(run!==r || !r.camera?.active)return;
    r.meshJob=mesh.send({image:video});await cutoff(r.meshJob,55000,"Face tracking warm-up timed out.");
    if(run!==r || !r.camera?.active)return;
    r.meshReady=true;
    group.forEach(id=>status(r,id,"waiting","Face tracking ready"));
    updateSetup();
  }catch(_){group.forEach(id=>unavailable(r,id,"Face model did not load. Check your connection and try again."));}
}
async function initObjects(r){
  if(r.rows.objects?.state!=="starting")return;
  try{
    const engine=objectEngine();r.objectWorker=engine;
    await cutoff(engine.ready,175000,"Object model timed out.");
    if(run!==r || !r.camera?.active){engine.close();return;}
    r.objects=engine;status(r,"objects","waiting","Object model ready");
  }catch(e){r.objectWorker?.close();console.warn("Object model:",e.message);unavailable(r,"objects","Object model could not finish loading or warming up. Check your connection and try again.");}
}
async function initIdentity(r,file){
  if(r.rows.identity?.state!=="starting")return;
  let photo,modelReady=false;
  try{
    const worker=identityEngine();r.identity=worker;
    await cutoff(worker.ready,75000,"Face verification model timed out.");
    modelReady=true;
    const compare=worker.sample;
    if(run!==r || !r.camera?.active)return;
    status(r,"identity","starting","Preparing the reference photo…");
    photo=await cutoff(referenceBitmap(file),25000,"Could not decode the reference photo.",late=>{late.width=0;late.height=0;});
    if(run!==r || !r.camera?.active)return;
    const found=await cutoff(compare(photo),60000,"Reference analysis took too long. Keep this tab open and try again.",
      rows=>rows.forEach(x=>x.descriptor.fill(0)));
    if(run!==r || !r.camera?.active){found.forEach(x=>x.descriptor.fill(0));return;}
    if(found.length!==1){found.forEach(x=>x.descriptor.fill(0));throw Error("Reference photo must show exactly one detectable face.");}
    if(faceHint(found[0].box,true)){
      found[0].descriptor.fill(0);
      throw Error("Use a closer reference photo with the entire face visible.");
    }
    r.referenceDescriptor=found[0].descriptor;
    r.compare=compare;
    status(r,"identity","waiting","Reference ready · face the camera");
  }catch(e){
    r.identity?.close();console.warn("Face verification:",e.message);
    const known=["Use a closer reference photo with the entire face visible.","Reference photo must show exactly one detectable face.","Use a JPEG, PNG or WebP, up to 8 MB.","Reference analysis took too long. Keep this tab open and try again.","Could not decode the reference photo."];
    const detail=modelReady?(known.includes(e.message)?e.message:"Could not analyze the reference photo. Try a clear JPEG, PNG or WebP.")
      :"Face verification model did not load. Reload this page to try again.";
    unavailable(r,"identity",detail);
  }finally{if(photo){photo.width=0;photo.height=0;}}
}
// A preview-wide alert, not a location drawn on a newer camera frame.
function syncPreview(r){
  let tone="neutral",matched=false,failure=null;
  if(run===r && !r.pending && !document.hidden && r.ids.some(id=>id!=="audio")){
    const result=previewOutcome(r.rows,r.signalTimes,performance.now(),!!objectAlert.textContent);
    const watching=r.camera?.active && !video.paused && video.readyState>=2;
    tone=watching || result.tone==="danger"?result.tone:"neutral";
    matched=!!watching && result.identityMatched;
    failure=result.identityFailure;
  }
  if(webcamPreview.dataset.previewTone!==tone)webcamPreview.dataset.previewTone=tone;
  if(identityOk.hidden===matched)identityOk.hidden=!matched;
  if(identityFailed.hidden===!!failure)identityFailed.hidden=!failure;
  if(failure && identityFailed.title!==failure){
    identityFailed.title=failure;identityFailed.setAttribute("aria-label",failure);
  }
}
function setObjectAlert(r,text=""){
  clearTimeout(r.objectAlertTimer);
  if(objectAlert.textContent!==text)objectAlert.textContent=text;
  if(text)r.objectAlertTimer=setTimeout(()=>{if(run===r)setObjectAlert(r);},1800);
  syncPreview(r);
}
const objectFlags=new Set(prohibited);
async function analyzeObjects(r,now){
  // One request in flight; take a recent frame when the worker is free.
  // Do not queue more camera frames while the worker analyzes the current one.
  if(!r.objects || r.objectsBusy || now-(r.objectAt??-Infinity)<150 || r.rows.objects.state==="unavailable")return;
  r.objectAt=now;r.objectsBusy=true;
  const epoch=r.objectEpoch;
  try{
    const det=await cutoff(r.objects.sample(video,now),35000,"Object sample timed out.");
    if(run!==r || r.rows.objects.state==="unavailable" || !r.camera?.active)return;
    if(document.hidden || video.paused || epoch!==r.objectEpoch)return;
    const latency=performance.now()-now,timing=objectTiming(latency,r.previousObjectLatency);
    r.previousObjectLatency=latency;
    if(!timing.usable){
      for(const streak of Object.values(r.objectStreaks))streak.update(null,now,0,0);
      setObjectAlert(r);
      status(r,"objects","waiting","Object analysis is too slow for this device");return;
    }
    const flags=[...new Set(det.map(x=>x.label).filter(x=>objectFlags.has(x)))].sort();
    const lag=timing.delayed?" · "+(latency/1000).toFixed(1)+" s delay":"";
    for(const label of objectFlags){
      if(r.objectStreaks[label].update(flags.includes(label)?label:null,now,450,timing.maxGap))
        record(r,"objects","review","Model detected "+label+" in consecutive samples"+lag,now);
    }
    const reviews=new Set(flags.filter(label=>r.objectStreaks[label].fired));
    const alert=objectAlertText(reviews);
    setObjectAlert(r,alert?alert+lag:"");
    const found=[...new Set(det.map(x=>x.label))].slice(0,6);
    status(r,"objects",timing.delayed?"delayed":"active",
      (found.length?found.join(", "):"No supported objects detected in this sample")+lag,
      {sample:true,observed:true,attention:reviews.size?"review":null,
        metrics:{last_latency_ms:Math.round(latency),last_detections:det.map(({label,score})=>({label,confidence:+score.toFixed(3)}))}});
  }catch(e){if(run===r){console.warn("Object inference:",e.message);r.objectWorker?.close();unavailable(r,"objects","Object inference stopped. Try a new session.");}}
  finally{r.objectsBusy=false;}
}
async function analyzeIdentity(r,now){
  if(!r.compare || r.identityBusy || now-(r.identityAt??-10000)<600 || r.rows.identity.state==="unavailable")return;
  r.identityAt=now;r.identityBusy=true;
  try{
    const found=await cutoff(r.compare(video),35000,"Face verification timed out.",
      rows=>rows.forEach(x=>x.descriptor.fill(0)));
    try{
      if(run!==r || r.rows.identity.state==="unavailable" || !r.camera?.active)return;
      if(performance.now()-now>3000){
        r.distances=[];r.identityStreak.update(null,now,0,0);
        status(r,"identity","waiting","Waiting for a fresh face sample");return;
      }
      r.facesCaptured=now;r.faceBoxes=found.map(item=>item.box);
      const hint=found.length===1?faceHint(found[0].box):null;
      r.needsPosition=!!hint || found.length!==1;
      if(hint){
        r.facePresence.update(null,now,0,0);
        r.identityStreak.update(null,now,0,0);r.distances=[];
        status(r,"identity","waiting",hint,{sample:true,metrics:{face_presence:"adjust-position",last_comparison:null,median_distance:null}});
        return;
      }
      if(found.length!==1){
        r.distances=[];r.identityStreak.update(null,now,0,0);
        const key=found.length?"multiple-faces":"no-face";
        const detail=found.length?"More than one face · comparison paused":"No face in camera · comparison paused";
        if(r.facePresence.update(key,now,1500,3000))record(r,"identity","review",detail);
        status(r,"identity","waiting",detail,{sample:true,attention:key,metrics:{face_presence:key,last_comparison:null,median_distance:null}});return;
      }
      if(r.facePresence.key && r.facePresence.fired)record(r,"identity","info","One face is visible again · comparison resumed");
      r.facePresence.update(null,now,0,0);
      if(r.previousIdentity && now-r.previousIdentity>3000)r.distances=[];
      r.previousIdentity=now;
      r.distances.push(faceDistance(r.referenceDescriptor,found[0].descriptor));
      if(r.distances.length>3)r.distances.shift();
      if(r.distances.length<3){status(r,"identity","waiting","Checking "+r.distances.length+" / 3",{sample:true,metrics:{face_presence:"one-face"}});return;}
      const d=[...r.distances].sort((a,b)=>a-b)[1];
      const latest=r.distances.at(-1);
      const match=d<=.55 && latest<=.55, mismatch=d>=.65 && latest>=.65;
      const result=match?"Reference likely matches":mismatch?"Possible reference mismatch":"Uncertain comparison";
      if(r.identityStreak.update(mismatch?"mismatch":null,now,2000,3000))record(r,"identity","review","Repeated possible reference mismatch");
      status(r,"identity",match||mismatch?"active":"inconclusive",result,
        {sample:true,observed:true,attention:r.identityStreak.fired?"review":null,metrics:{face_presence:"one-face",last_comparison:result,median_distance:+d.toFixed(3)}});
    }finally{found.forEach(x=>x.descriptor.fill(0));}
  }catch(e){console.warn("Face comparison:",e.message);r.identity?.close();unavailable(r,"identity","Face comparison stopped. Try a new session.");}
  finally{r.identityBusy=false;}
}
function scheduleFrame(r){
  if(typeof video.requestVideoFrameCallback==="function"){
    r.videoFrame=video.requestVideoFrameCallback((_,info)=>frame(r,info.mediaTime));
  }else r.animation=requestAnimationFrame(()=>frame(r,video.currentTime));
}
function cancelFrame(r){
  if(r.videoFrame!=null)video.cancelVideoFrameCallback?.(r.videoFrame);
  if(r.animation!=null)cancelAnimationFrame(r.animation);
}
function frame(r,mediaTime){
  if(run!==r || r.pending || !r.camera?.active)return;
  if(document.hidden || video.paused || video.readyState<2){
    canvas.clearRect(0,0,overlay.width,overlay.height);
    if(objectAlert.textContent)setObjectAlert(r);
  }else if(mediaTime!==r.lastTime){
    r.lastTime=mediaTime;
    const now=performance.now();
    void analyzeObjects(r,now);
    void analyzeIdentity(r,now);
    if(now-(r.meshSubmitted??-10000)>=95 && r.meshReady && !r.meshBusy && ((r.rows.gaze && r.rows.gaze.state!=="unavailable") || r.rows.liveness?.state==="waiting")){
      r.meshBusy=true;r.meshSubmitted=now;
      r.meshJob=r.mesh.send({image:video}).catch(()=>{
        r.meshReady=false;
        for(const id of ["gaze","liveness"])if(r.rows[id] && r.rows[id].state!=="passed")unavailable(r,id,"Face tracking stopped. Try a new session.");
      }).finally(()=>{r.meshBusy=false;});
    }
    draw(r);
  }
  scheduleFrame(r);
}
function mediaMessage(e,device){
  return e.name==="NotAllowedError"?device+" permission was not granted.":e.name==="NotFoundError"?device+" not found.":
    e.name==="NotReadableError"?device+" unavailable; close other apps using it.":e.message?.startsWith("No response")?e.message:device+" could not start.";
}
async function cameraRun(r,file){
  const group=r.ids.filter(id=>id!=="audio");
  if(!group.length)return;
  try{
    const stream=await cutoff(navigator.mediaDevices.getUserMedia({video:{width:{ideal:640},height:{ideal:480},facingMode:"user"},audio:false}),
      45000,"No response to the camera permission request.",release);
    if(run!==r){release(stream);return;}
    r.camera=stream;
    stream.getVideoTracks()[0].addEventListener("ended",()=>{
      if(run!==r)return;
      group.forEach(id=>{if(r.rows[id].state!=="passed")unavailable(r,id,"Camera disconnected.");});
      source.textContent="Camera disconnected";placeholder.hidden=false;guide.hidden=true;video.srcObject=null;
      cancelFrame(r);setObjectAlert(r);
      canvas.clearRect(0,0,overlay.width,overlay.height);
    },{once:true});
    video.srcObject=stream;await cutoff(video.play(),15000,"Camera preview did not start.");
    if(run!==r)return;
    source.textContent="● Live webcam · preparing checks";placeholder.hidden=true;
    setupNote.textContent="Preparing selected checks. Monitoring starts only when all are ready.";
    group.forEach(id=>status(r,id,"starting","Loading local model…"));
    // Dedicated workers isolate the object and identity runtimes from
    // the legacy face-mesh WASM loader and keep the controls responsive.
    await Promise.all([initMesh(r),initObjects(r),initIdentity(r,file)]);
  }catch(e){if(run===r){release(r.camera);video.srcObject=null;group.forEach(id=>unavailable(r,id,mediaMessage(e,"Camera")));}}
}
async function audioRun(r){
  if(!r.rows.audio)return;
  try{
    const context=new AudioContext();r.audioContext=context;
    const resumed=context.resume().catch(()=>{});
    const stream=await cutoff(navigator.mediaDevices.getUserMedia({video:false,audio:{autoGainControl:false,noiseSuppression:false,echoCancellation:false}}),
      45000,"No response to the microphone permission request.",release);
    if(run!==r){release(stream);return;}
    r.mic=stream;await cutoff(resumed,5000,"Microphone could not start.");
    if(run!==r)return;
    if(context.state!=="running")throw Error("Audio context suspended");
    const track=stream.getAudioTracks()[0],input=context.createMediaStreamSource(stream),sound=new Sound();
    let pendingReady;
    const firstReading=new Promise(resolve=>{pendingReady=resolve;});
    r.resolveAudioReady=pendingReady;
    function onLevel({rms,peak,time}){
      if(run!==r || r.rows.audio.state==="unavailable")return;
      if(track.muted || context.state!=="running" || document.hidden){sound.pause();return;}
      r.lastAudioAt=performance.now();
      if(r.pending){pendingReady();return;}
      const out=sound.level(rms,peak,time);
      if(out.flag)record(r,"audio","review",out.kind==="peak"?"Brief loud sound detected":"Sound above the calibrated background detected");
      status(r,"audio",out.ready?"active":"calibrating",out.ready?
        (out.alert?"Noise detected · ":"Sound level · ")+out.db+" dBFS":"Stay quiet · "+sound.baseline.length+" / "+sound.calibrationWindows,
        {sample:true,observed:out.ready,attention:out.alert?"noise":null,
         metrics:{last_dbfs:out.db,threshold_dbfs:out.thresholdDb??null}});
    }
    track.addEventListener("ended",()=>{if(run===r){unavailable(r,"audio","Microphone disconnected.");closeAudio(r);}},{once:true});
    status(r,"audio","starting","Preparing the microphone…");
    let fallback=null;
    try{
      await cutoff(context.audioWorklet.addModule("/static/audio-level.js"),4500,"Audio meter did not load.");
      if(run!==r)return;
      const node=new AudioWorkletNode(context,"exam-audio-level",{numberOfInputs:1,numberOfOutputs:1,outputChannelCount:[1]});
      r.audioMeter=node;node.port.onmessage=({data})=>onLevel(data);
      node.onprocessorerror=()=>{if(run===r){unavailable(r,"audio","Microphone analysis stopped.");closeAudio(r);}};
      const silent=context.createGain();silent.gain.value=0;
      input.connect(node).connect(silent).connect(context.destination);
    }catch(_){
      if(run!==r)return;
      const analyser=context.createAnalyser();analyser.fftSize=2048;
      const silent=context.createGain();silent.gain.value=0;
      input.connect(analyser).connect(silent).connect(context.destination);
      const samples=new Float32Array(analyser.fftSize);
      fallback=()=>{analyser.getFloatTimeDomainData(samples);onLevel({...Sound.measure(samples),time:context.currentTime*1000});};
    }
    r.lastAudioAt=performance.now();
    r.audioTimer=setInterval(()=>{
      if(run!==r)return;
      if(track.muted || context.state!=="running" || document.hidden){
        sound.pause();r.lastAudioAt=performance.now();
        if(r.pending)return;
        status(r,"audio","muted","Microphone analysis paused");return;
      }
      if(fallback)fallback();
      if(performance.now()-r.lastAudioAt>3000){
        unavailable(r,"audio","No microphone readings. Check your input device and start again.");closeAudio(r);
      }
    },50);
    await cutoff(firstReading,15000,"No response from the microphone meter.");
    if(run===r)status(r,"audio","waiting","Microphone ready");
  }catch(e){if(run===r){unavailable(r,"audio",mediaMessage(e,"Microphone"));closeAudio(r);}}
}
async function startRun(){
  if(run || start.disabled)return;
  const chosen=selected(),file=chosen.includes("identity")?reference.files[0]:null;
  const rows=Object.fromEntries(chosen.map(id=>[id,{module:id,method:methods[id],state:"waiting",
    detail:"Waiting for "+(id==="audio"?"microphone":"camera")+" permission…",samples:0,observed:false,metrics:{}}]));
  const r={ids:chosen,rows,pending:true,reviewCount:0,objectEpoch:0,lastTime:-1,signalTimes:{},gaze:new Gaze(),gazeStreak:new Streak(),
    objectStreaks:Object.fromEntries([...objectFlags].map(x=>[x,new Streak()])),
    identityStreak:new Streak(),facePresence:new Streak(),distances:[],challenge:new Challenge(crypto.getRandomValues(new Uint8Array(1))[0]%2?1:-1)};
  run=r;syncPreview(r);r.previewTimer=setInterval(()=>syncPreview(r),300);
  report=null;eventsList.replaceChildren();saveReport.disabled=true;
  for(const id of ids)paint(id,rows[id]);
  updateSetup();setupNote.textContent="Grant the requested permissions. The session waits for all selected checks.";
  summary.textContent="Pending · preparing "+chosen.length+" selected checks";
  if(!navigator.mediaDevices?.getUserMedia){unavailable(r,chosen[0],"Use a secure browser with camera/microphone support.");return;}
  await Promise.all([audioRun(r),cameraRun(r,file)]);
  if(run!==r)return;
  r.pending=false;r.startAt=performance.now();r.signalTimes={};
  report={schema_version:2,mode:"real-on-device",started:new Date().toISOString(),ended:null,modules:rows,events:[],omitted:0};
  reference.value="";updateSetup();
  setupNote.textContent="All selected checks are ready. Monitoring has started.";
  summary.textContent="Session in progress · "+chosen.length+" selected";
  record(r,"system","info","Live session started after preparation");
  if(r.camera?.active){
    source.textContent="● Live webcam";
    showGuide(r,"Keep your face centered and eyes open.");
    scheduleFrame(r);
  }
}
saveReport.addEventListener("click",()=>{
  if(!report?.ended)return;
  const data={...report,notice:"On-device observations only. No footage, audio, photo, or biometric template is included. Not a finding of misconduct."};
  const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:"application/json"}));
  const a=document.createElement("a");a.href=url;a.download="exam-monitor-live.json";
  document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);
});
function invalidateObjects(r){
  r.objectEpoch++;
  delete r.signalTimes.objects;
  for(const streak of Object.values(r.objectStreaks))streak.update(null,performance.now(),0,0);
  setObjectAlert(r);
}
document.addEventListener("visibilitychange",()=>{if(run){if(document.hidden)invalidateObjects(run);else syncPreview(run);}});
video.addEventListener("pause",()=>{if(run)invalidateObjects(run);});
start.addEventListener("click",startRun);
stop.addEventListener("click",()=>stopRun());
reset.addEventListener("click",()=>{
  if(!run?.meshReady || run.pending)return;
  run.gaze=new Gaze();run.gazeStreak=new Streak();run.calibrated=false;
  run.rows.gaze.observed=false;
  showGuide(run,"Keep your face centered and eyes open.");
  status(run,"gaze","calibrating","Look straight ahead · 0 / "+CALIBRATION);
  record(run,"gaze","info","Gaze recalibration requested");
});
window.addEventListener("pagehide",()=>stopRun());
updateSetup();
