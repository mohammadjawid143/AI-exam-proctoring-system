import {prohibited,faceHint,referenceFaceIssue,objectAlertText} from "./vision.mjs";
import {Gaze,CALIBRATION} from "./gaze.mjs";
import {names,methods,reportOutcome,moduleIndicator,previewOutcome,calibrationHint,Streak,Sound,Challenge,faceMotion,faceDistance,objectTiming,setupStage,deviceError,chooseObjectVariant,keepQuality,objectModelNames} from "./modules.mjs";
import {mountExam} from "./exam.mjs";
import {MESH,loadMesh,objectEngine,identityEngine,referenceBitmap,referenceIssues} from "./engines.mjs";

const el=id=>document.getElementById(id);
const [video,overlay,start,stop,reset,source,placeholder,eventsList,saveReport,summary,setupNote,reference,consent,all] =
  ["camera","overlay","start","stop","reset","source","placeholder","events","export","summary","setup-note","reference","consent","all"].map(el);
const canvas=overlay.getContext("2d"), resumeCamera=el("resume-camera"), setupStageLabel=el("setup-stage");
const webcamPreview=el("webcam-preview"),objectAlert=el("object-alert"),identityOk=el("identity-ok"),identityFailed=el("identity-failed");
const objectProfile=el("object-profile");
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
const exam=mountExam({
  refresh:updateSetup,
  log:(kind,text)=>{if(run)record(run,"exam",kind,text);},
  finish:(reason)=>stopRun(reason),
  onRecordingFinal:(status)=>{if(report?.exam)report.exam.screen_recording_status=status;},
});
const selected=()=>ids.filter(id=>choice[id].checked);
const stateLabels={off:"Not selected",waiting:"Waiting",starting:"Loading",ready:"Ready",calibrating:"Calibrating",active:"Measured",delayed:"Delayed sample",passed:"Completed",inconclusive:"Inconclusive",unavailable:"Unavailable",muted:"Input paused"};
function updateSetup(){
  const wanted=selected(), locked=!!run;
  el("reference-row").hidden=!wanted.includes("identity");
  el("object-profile-row").hidden=!wanted.includes("objects");
  objectProfile.disabled=locked;
  all.disabled=reference.disabled=consent.disabled=locked;
  for(const id of ids) choice[id].disabled=locked;
  start.disabled=locked || !exam.ready() || !wanted.length || !consent.checked || (wanted.includes("identity") && !reference.files.length);
  stop.disabled=!locked;stop.textContent=run?.pending?"Cancel setup":"Stop session";
  reset.disabled=!!run?.pending || !run?.meshReady || !wanted.includes("gaze") || run.rows.gaze.state==="unavailable";
  if(!locked && !report)for(const id of ids)paint(id,wanted.includes(id)?{state:"waiting",detail:methods[id],samples:0}:null);
  if(!locked && wanted.includes("identity") && !reference.files.length)setupNote.textContent="Choose a reference photo to run face verification.";
  else if(!locked && (!report || setupNote.textContent.startsWith("Choose")))setupNote.textContent="";
}
all.addEventListener("click",()=>{for(const id of ids)choice[id].checked=true;updateSetup();});
reference.addEventListener("change",updateSetup);
consent.addEventListener("change",updateSetup);
function phase(label,state){
  if(setupStageLabel.textContent!==label)setupStageLabel.textContent=label;
  if(setupStageLabel.dataset.stage!==state)setupStageLabel.dataset.stage=state;
}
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
  if(r.pending && !r.calibrating){
    const label="Loading · "+Object.values(r.rows).filter(item=>item.state==="ready").length+" / "+r.ids.length+" ready";
    phase(label,"loading");summary.textContent=label;
  }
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
  if(report.exam)Object.assign(report.exam,exam.summary());
  report.ended=new Date().toISOString();
  report.result=reportOutcome(Object.values(r.rows),report.events,r.reviewCount);
  summary.textContent=report.result.label+" · "+report.result.measured+" / "+report.result.selected+" modules completed · "+report.result.review+" flagged for review";
  cleanup(r);
  phase("Session finished","idle");
  setupNote.textContent="Session finished. Review each module or download the report.";
  saveReport.disabled=false;updateSetup();
}
function finishSetup(r,reason){
  cleanup(r);
  updateSetup();
  // Preserve setup errors while still letting the user retry with the same file.
  for(const [id,row] of Object.entries(r.rows))if(row.state==="unavailable")paint(id,row);
  setupNote.textContent=reason==="Session ended"?"Setup canceled. No session was started.":reason;
  phase(reason==="Session ended"?"Setup canceled":"Setup blocked",reason==="Session ended"?"idle":"blocked");
  summary.textContent="No session started.";
}
function cleanup(r){
  run=null;exam.end(!r.pending);
  cancelFrame(r);clearInterval(r.previewTimer);clearTimeout(r.readyTimer);clearTimeout(r.calibrationTimer);
  r.resolveCamera?.(false);resumeCamera.hidden=true;release(r.camera);closeAudio(r);setObjectAlert(r);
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
  if(run!==r || (r.pending && !r.calibrating) || document.hidden || video.paused)return;
  const now=performance.now(),pointsList=result.multiFaceLandmarks??[],p=pointsList.length===1?pointsList[0]:null;
  if(r.pending){
    if(!r.rows.gaze || r.calibrated)return;
    const hint=calibrationHint(p,video.videoWidth/video.videoHeight,pointsList.length);
    if(!hint)r.gaze.track(p,video.videoWidth,video.videoHeight);
    r.calibrated=r.gaze.progress===CALIBRATION;
    const detail=hint??"Keep looking at the center. Hold your head steady.";
    showGuide(r,detail);
    status(r,"gaze",r.calibrated?"ready":"calibrating",r.calibrated?"Gaze calibration complete":
      detail+" · "+r.gaze.progress+" / "+CALIBRATION,{metrics:{calibration_frames:r.gaze.progress}});
    maybeStartMonitoring(r);
    return;
  }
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
    group.forEach(id=>status(r,id,"ready","Face tracking ready"));
    updateSetup();
  }catch(_){group.forEach(id=>unavailable(r,id,"Face model did not load. Check your connection and try again."));}
}
async function initObjects(r){
  if(r.rows.objects?.state!=="starting")return;
  const auto=r.objectProfile==="auto";
  const mobile=navigator.userAgentData?.mobile===true || /Android|iPhone|iPad|iPod/i.test(navigator.userAgent) ||
    (navigator.maxTouchPoints>1 && /Mac/i.test(navigator.platform));
  const initial=chooseObjectVariant(r.objectProfile,{mobile,cores:navigator.hardwareConcurrency,
    memory:navigator.deviceMemory,saveData:navigator.connection?.saveData});
  const choices=auto && initial==="quality"?["quality","lite"]:[initial];
  for(const variant of choices){
    if(run!==r || !r.camera?.active)return;
    const model=objectModelNames[variant],probe=auto && variant==="quality";
    const fallback=variant!==initial;
    status(r,"objects","starting",(fallback?"Switching to ":probe?"Speed-checking ":"Loading ")+model+"…");
    let engine;
    try{
      engine=objectEngine(variant,probe);r.objectWorker=engine;
      const result=await cutoff(engine.ready,probe?85000:175000,"Object model timed out.");
      if(run!==r || !r.camera?.active){engine.close();return;}
      if(result?.model!==model || result.variant!==variant)throw Error("Unexpected object model");
      if(probe && !keepQuality(result.inferenceMs)){engine.close();continue;}
      r.objects=engine;r.objectVariant=variant;
      r.rows.objects.method=model+" (COCO) · phone, book, laptop, remote, TV";
      status(r,"objects","ready",model+" ready · "+(variant==="lite"?"Lightweight":"Higher accuracy"),
        {metrics:{model,profile:r.objectProfile,automatic_fallback:fallback,
          warm_inference_ms:result.inferenceMs}});
      return;
    }catch(e){engine?.close();if(run!==r)return;console.warn("Object model:",model,e.message);}
  }
  unavailable(r,"objects","Object model could not finish loading. Check your connection or try Lightweight mode.");
}
async function initIdentity(r,file){
  if(r.rows.identity?.state!=="starting")return;
  let photo,stage="decode";
  try{
    status(r,"identity","starting","Opening the reference photo on this device…");
    photo=await cutoff(referenceBitmap(file),25000,referenceIssues.corrupt,late=>{late.width=0;late.height=0;});
    if(run!==r || !r.camera?.active)return;
    stage="load";
    status(r,"identity","starting","Loading the face verification model…");
    const worker=identityEngine();r.identity=worker;
    await cutoff(worker.ready,75000,"Face verification model timed out.");
    if(run!==r || !r.camera?.active)return;
    stage="analyze";
    status(r,"identity","starting","Analyzing one face in the reference photo…");
    const compare=worker.sample;
    const found=await cutoff(compare(photo),75000,"Reference analysis took too long on this device.",
      rows=>rows.forEach(x=>x.descriptor.fill(0)));
    if(run!==r || !r.camera?.active){found.forEach(x=>x.descriptor.fill(0));return;}
    let issue;
    if(!found.length)issue="No face was detected in the photo. Try a well-lit, front-facing photo.";
    else if(found.length>1)issue="More than one face was found. Crop the photo to show only the participant.";
    else issue=referenceFaceIssue(found[0].box,photo.width,photo.height);
    if(issue){
      found.forEach(x=>x.descriptor.fill(0));worker.close();
      unavailable(r,"identity",issue);return;
    }
    r.referenceDescriptor=found[0].descriptor;
    r.compare=compare;
    status(r,"identity","ready","Reference photo checked");
  }catch(e){
    r.identity?.close();console.warn("Face verification ("+stage+"):",e.message);
    const detail=stage==="decode"?(Object.values(referenceIssues).includes(e.message)?e.message:referenceIssues.corrupt):
      stage==="load"?"Face verification model did not load. Check your connection or try desktop Chrome.":
      e.message==="Reference analysis took too long on this device."?
        e.message+" Keep this tab open or try a faster device.":
        "The photo opened, but the face model could not run on this device. Try desktop Chrome.";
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
  if(!r.objects || r.objectsBusy || now-(r.objectAt??-Infinity)<150 || now<(r.nextObjectAt??0) || r.rows.objects.state==="unavailable")return;
  r.objectAt=now;r.objectsBusy=true;
  const epoch=r.objectEpoch;
  try{
    const det=await cutoff(r.objects.sample(video,now),35000,"Object sample timed out.");
    if(run!==r || r.rows.objects.state==="unavailable" || !r.camera?.active)return;
    if(document.hidden || video.paused || epoch!==r.objectEpoch)return;
    const finished=performance.now();
    if(r.objectVariant==="lite")r.nextObjectAt=finished+Math.min(250,(finished-now)*.12);
    const latency=finished-now,timing=objectTiming(latency,r.previousObjectLatency);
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
      r.rows.objects.metrics.model+" · "+(found.length?found.join(", "):"No supported objects detected in this sample")+lag,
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
  if(run!==r || (r.pending && !r.calibrating) || !r.camera?.active)return;
  if(document.hidden || video.paused || video.readyState<2){
    canvas.clearRect(0,0,overlay.width,overlay.height);
    if(objectAlert.textContent)setObjectAlert(r);
  }else if(mediaTime!==r.lastTime){
    r.lastTime=mediaTime;
    const now=performance.now();
    if(!r.pending){void analyzeObjects(r,now);void analyzeIdentity(r,now);}
    const needMesh=r.pending?!!r.rows.gaze && !r.calibrated:
      (r.rows.gaze && r.rows.gaze.state!=="unavailable") || r.rows.liveness?.state==="waiting";
    if(now-(r.meshSubmitted??-10000)>=95 && r.meshReady && !r.meshBusy && needMesh){
      r.meshBusy=true;r.meshSubmitted=now;
      r.meshJob=r.mesh.send({image:video}).catch(()=>{
        r.meshReady=false;
        for(const id of ["gaze","liveness"])if(r.rows[id] && r.rows[id].state!=="passed")unavailable(r,id,"Face tracking stopped. Try a new session.");
      }).finally(()=>{r.meshBusy=false;});
    }
    if(!r.pending)draw(r);
  }
  scheduleFrame(r);
}
const cameraConstraints={width:{ideal:640},height:{ideal:480},facingMode:{ideal:"user"}};
const micConstraints={autoGainControl:false,noiseSuppression:false,echoCancellation:false};
async function requestMedia(r){
  const videoWanted=r.ids.some(id=>id!=="audio"),audioWanted=!!r.rows.audio;
  const get=constraints=>navigator.mediaDevices.getUserMedia(constraints);
  // Request the selected inputs together and directly from the Start gesture.
  // Overlapping microphone/camera prompts may conflict in mobile browsers.
  try{
    return await cutoff(get({video:videoWanted?cameraConstraints:false,audio:audioWanted?micConstraints:false}),
      60000,"No response to the permission request. Open this page in Chrome and allow access.",release);
  }catch(error){
    if(run!==r || error.name!=="OverconstrainedError")throw error;
    return await cutoff(get({video:videoWanted,audio:audioWanted}),60000,
      "No response to the permission request. Open this page in Chrome and allow access.",release);
  }
}
async function playCamera(r){
  video.muted=true;video.playsInline=true;video.srcObject=r.camera;
  try{await cutoff(video.play(),12000,"Camera preview did not play.");}
  catch(error){
    if(run!==r)return false;
    if(error.name!=="NotAllowedError" && error.message!=="Camera preview did not play.")throw error;
    source.textContent="Camera needs your tap";
    setupNote.textContent="Camera access is granted. Tap Resume camera to start the preview.";
    resumeCamera.hidden=false;
    return cutoff(new Promise(resolve=>{
      r.resolveCamera=resolve;
    }),45000,"Camera is allowed, but the preview did not start. Try again and tap Resume camera.")
      .finally(()=>{if(run===r)resumeCamera.hidden=true;});
  }
  return true;
}
resumeCamera.addEventListener("click",()=>{
  const r=run;if(!r?.resolveCamera)return;
  const play=video.play();
  resumeCamera.disabled=true;
  cutoff(play,10000,"Camera preview did not play.").then(()=>{
    if(run===r)r.resolveCamera(true);
  }).catch(()=>{
    if(run===r)setupNote.textContent="The preview still did not start. Close other apps using the camera and tap Resume camera again.";
  }).finally(()=>{resumeCamera.disabled=false;});
});
async function cameraRun(r,file){
  const group=r.ids.filter(id=>id!=="audio");
  if(!group.length)return;
  try{
    if(!r.camera?.getVideoTracks().length)throw new DOMException("No video track","NotFoundError");
    r.camera.getVideoTracks()[0].addEventListener("ended",()=>{
      if(run!==r)return;
      group.forEach(id=>{if(r.rows[id].state!=="passed")unavailable(r,id,"Camera disconnected.");});
      if(run!==r)return;
      source.textContent="Camera disconnected";placeholder.hidden=false;guide.hidden=true;video.srcObject=null;
      cancelFrame(r);setObjectAlert(r);
      canvas.clearRect(0,0,overlay.width,overlay.height);
    },{once:true});
    const playing=await playCamera(r);
    if(run!==r || !playing)return;
    if(video.readyState<2){
      await cutoff(new Promise(resolve=>{video.addEventListener("loadeddata",resolve,{once:true});}),
        12000,"Camera was allowed, but no video frames arrived.");
    }
    if(run!==r)return;
    source.textContent="● Live webcam · loading";placeholder.hidden=true;
    group.forEach(id=>status(r,id,"starting","Loading local model…"));
    await Promise.all([initMesh(r),initObjects(r),initIdentity(r,file)]);
  }catch(e){if(run===r){release(r.camera);video.srcObject=null;group.forEach(id=>unavailable(r,id,deviceError(e,"Camera")));}}
}
async function audioRun(r){
  if(!r.rows.audio)return;
  try{
    const context=r.audioContext,stream=r.mic;
    if(!stream?.getAudioTracks().length)throw new DOMException("No audio track","NotFoundError");
    if(!context)throw Error("This browser does not support microphone analysis.");
    await cutoff(r.audioResume,7000,"Microphone audio did not start. Try again in Chrome.");
    if(run!==r)return;
    if(context.state!=="running")throw Error("Microphone audio is paused. Try again in Chrome.");
    const track=stream.getAudioTracks()[0],input=context.createMediaStreamSource(stream),sound=new Sound();
    let pendingReady;
    const firstReading=new Promise(resolve=>{pendingReady=resolve;});
    r.resolveAudioReady=pendingReady;
    function onLevel({rms,peak,time}){
      if(run!==r || r.rows.audio.state==="unavailable")return;
      if(track.muted || context.state!=="running" || document.hidden){sound.pause();return;}
      r.lastAudioAt=performance.now();
      if(r.pending){
        pendingReady();
        if(!r.calibrating || r.audioCalibrated)return;
        const sample=sound.level(rms,peak,time);
        r.audioCalibrated=sound.threshold!==null;
        status(r,"audio",r.audioCalibrated?"ready":"calibrating",r.audioCalibrated?"Microphone calibration complete":
          "Stay quiet · "+sound.baseline.length+" / "+sound.calibrationWindows,
          {metrics:{last_dbfs:sample.db,threshold_dbfs:sound.threshold===null?null:Math.round(20*Math.log10(sound.threshold))}});
        maybeStartMonitoring(r);
        return;
      }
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
    if(run===r)status(r,"audio","ready","Microphone ready");
  }catch(e){if(run===r){unavailable(r,"audio",deviceError(e,"Microphone"));closeAudio(r);}}
}
async function startRun(){
  if(run || start.disabled)return;
  const chosen=selected(),file=chosen.includes("identity")?reference.files[0]:null;
  const rows=Object.fromEntries(chosen.map(id=>[id,{module:id,method:methods[id],state:"starting",
    detail:"Waiting for browser permission…",samples:0,observed:false,metrics:{}}]));
  const r={ids:chosen,rows,pending:true,reviewCount:0,objectProfile:objectProfile.value,objectEpoch:0,lastTime:-1,signalTimes:{},gaze:new Gaze(),gazeStreak:new Streak(),
    objectStreaks:Object.fromEntries([...objectFlags].map(x=>[x,new Streak()])),
    identityStreak:new Streak(),facePresence:new Streak(),distances:[],challenge:new Challenge(crypto.getRandomValues(new Uint8Array(1))[0]%2?1:-1)};
  run=r;exam.lock(true);syncPreview(r);r.previewTimer=setInterval(()=>syncPreview(r),300);
  report=null;eventsList.replaceChildren();saveReport.disabled=true;
  for(const id of ids)paint(id,rows[id]);
  updateSetup();setupNote.textContent="Allow camera and/or microphone if Chrome asks. If no prompt appears, check site permissions.";
  summary.textContent="Loading · 0 / "+chosen.length+" ready";phase(summary.textContent,"loading");
  if(!navigator.mediaDevices?.getUserMedia){unavailable(r,chosen[0],"Open this HTTPS page in Chrome with camera/microphone support.");return;}
  try{
    const access=requestMedia(r);
    if(rows.audio){
      try{
        const Audio=window.AudioContext??window.webkitAudioContext;
        r.audioContext=Audio?new Audio():null;
        r.audioResume=r.audioContext?.resume().catch(()=>{});
      }catch(_){/* camera access still requested from the direct click */}
    }
    const stream=await access;
    if(run!==r){release(stream);return;}
    if(stream.getVideoTracks().length)r.camera=new MediaStream(stream.getVideoTracks());
    if(stream.getAudioTracks().length)r.mic=new MediaStream(stream.getAudioTracks());
  }catch(e){
    if(run!==r)return;
    const videoWanted=chosen.some(id=>id!=="audio"),audio=!!rows.audio;
    const device=videoWanted?(audio?"Camera and microphone":"Camera"):"Microphone";
    const reason=deviceError(e,device);
    for(const id of chosen)status(r,id,"unavailable",reason);
    finishSetup(r,reason);return;
  }
  setupNote.textContent="Loading the selected checks. Keep this tab open.";
  await Promise.all([cameraRun(r,file),audioRun(r)]);
  if(run!==r)return;
  if(setupStage(r.rows)!=="ready"){
    finishSetup(r,"Some checks did not finish loading. Check their status and try again.");return;
  }
  summary.textContent="All selected checks ready";phase(summary.textContent,"ready");
  r.readyTimer=setTimeout(()=>beginCalibration(r),750);
}
function beginCalibration(r){
  if(run!==r)return;
  r.calibrating=true;
  const needsGaze=!!r.rows.gaze,needsAudio=!!r.rows.audio;
  if(needsGaze || needsAudio){
    summary.textContent="Calibrating · monitoring has not started";phase(summary.textContent,"calibrating");
    setupNote.textContent=[needsGaze?"Look at the center with eyes open.":"",needsAudio?"Stay quiet for the microphone calibration.":""].filter(Boolean).join(" ");
    if(needsGaze){status(r,"gaze","calibrating","Look straight ahead · 0 / "+CALIBRATION);showGuide(r,"Keep your face centered and eyes open.");}
    if(needsAudio)status(r,"audio","calibrating","Stay quiet · measuring background sound");
    r.calibrationTimer=setTimeout(()=>{
      if(run!==r || !r.pending)return;
      const name=needsGaze&&!r.calibrated?"gaze":"audio";
      unavailable(r,name,name==="gaze"?"Gaze calibration did not finish. Center your face in good light and try again.":"Microphone calibration did not finish. Check the microphone and try again.");
    },90000);
  }
  if(r.camera?.active)scheduleFrame(r);
  maybeStartMonitoring(r);
}
function maybeStartMonitoring(r){
  if(run!==r || !r.pending || !r.calibrating || r.examWaiting || setupStage(r.rows,r.calibrating,r.calibrated,r.audioCalibrated)!=="monitoring")return;
  clearTimeout(r.calibrationTimer);
  if(exam.config?.fullscreen){
    r.examWaiting=true;
    phase("Ready · enter fullscreen to start","ready");
    summary.textContent="Ready for exam · fullscreen required";
    setupNote.textContent="All checks are ready. Monitoring and any recording start when you enter fullscreen.";
    exam.awaitFullscreen(()=>enterMonitoring(r));
    return;
  }
  enterMonitoring(r);
}
function enterMonitoring(r){
  if(run!==r || !r.pending)return;
  let examDetails;
  try{examDetails=exam.start();}
  catch(e){finishSetup(r,"Setup failed · "+e.message);return;}
  r.pending=false;r.calibrating=false;r.startAt=performance.now();r.signalTimes={};
  report={schema_version:2,mode:"real-on-device",started:new Date().toISOString(),ended:null,modules:r.rows,events:[],omitted:0};
  if(examDetails)report.exam=examDetails;
  const waiting={gaze:"Gaze calibrated · waiting for a new frame",objects:(r.rows.objects?.metrics.model??"YOLO26")+" · waiting for a video sample",audio:"Microphone calibrated · waiting for a reading",
    identity:"Reference ready · face the camera",liveness:"Face the camera to start the liveness challenge"};
  for(const id of r.ids)status(r,id,"waiting",waiting[id]);
  reference.value="";updateSetup();
  setupNote.textContent="Selected checks are ready. Monitoring has started.";
  summary.textContent="Session in progress · "+r.ids.length+" selected";phase("Monitoring started","monitoring");
  record(r,"system","info","Live session started after preparation and calibration");
  if(r.camera?.active)source.textContent="● Live webcam";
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
window.addEventListener("pagehide",()=>{if(run)stopRun();else exam.end(false);});
exam.lock(false);
