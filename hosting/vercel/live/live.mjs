import {Gaze} from "./gaze.mjs";
const el = id => document.getElementById(id);
const [video,overlay,start,stop,reset,status,details,progress] =
  ["camera","overlay","start","stop","reset","status","details","calibration"].map(el);
const ctx=overlay.getContext("2d");
const ASSETS="https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh@0.4.1633559619/";
const labels={center:"Centered",left:"Looking left",right:"Looking right",up:"Looking up",
  down:"Looking down",no_face:"No face detected",iris_not_found:"Iris not detected",
  eyes_closed:"Eyes closed",calibrating:"Look straight ahead · calibrating"};
const [source,placeholder,frames,calLabel,eventsList,empty,saveReport] =
  ["source","placeholder","frames","calibration-label","events","empty","export"].map(el);
let run=null, report=null;
function record(label) {
  if (!report || report.events.length>=400) return;
  const row={time:new Date().toISOString(), observation:label};
  report.events.push(row);
  const entry=document.createElement("li"), time=document.createElement("time");
  time.dateTime=row.time;
  time.textContent=new Date(row.time).toLocaleTimeString();
  entry.append(time,document.createTextNode(label));
  eventsList.prepend(entry);
  if(eventsList.childElementCount>12) eventsList.lastElementChild.remove();
  empty.hidden=true;
}
function meter(value) {
  progress.value=value;
  calLabel.textContent=value+" / "+progress.max;
}
saveReport.addEventListener("click",()=>{
  if(!report || !report.ended) return;
  const exportData={mode:"real-webcam-gaze",...report,notice:"On-device observations only; this report does not determine misconduct."};
  const url=URL.createObjectURL(new Blob([JSON.stringify(exportData,null,2)],{type:"application/json"}));
  const a=document.createElement("a");
  a.href=url;
  a.download="exam-monitor-live.json";
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
});

function stopRun(message="Camera off") {
  const old=run;
  run=null;
  if (old) {
    cancelAnimationFrame(old.animation);
    clearTimeout(old.timeout);
    old.stream?.getTracks().forEach(t=>t.stop());
    if (old.mesh) Promise.resolve(old.inFlight).catch(()=>{}).then(()=>old.mesh.close()).catch(()=>{});
  }
  if(old?.opened && report && !report.ended) {
    record(message==="Camera off"?"Live camera stopped":message);
    report.ended=new Date().toISOString();
    saveReport.disabled=false;
  }
  source.textContent="Camera off";
  placeholder.hidden=false;
  video.srcObject=null;
  ctx.clearRect(0,0,overlay.width,overlay.height);
  meter(0);
  details.textContent="—";
  status.textContent=message;
  stop.disabled=reset.disabled=true;
  start.disabled=false;
}

function show(r, result) {
  if (run!==r) return;
  const points=result.multiFaceLandmarks?.[0], w=video.videoWidth, h=video.videoHeight;
  if (overlay.width!==w) overlay.width=w;
  if (overlay.height!==h) overlay.height=h;
  ctx.clearRect(0,0,w,h);
  const curr=r.gaze.track(points,w,h);
  if (points?.length>=478) {
    ctx.fillStyle="#85ffd0";
    for (const i of [468,473]) {
      ctx.beginPath();ctx.arc(points[i].x*w,points[i].y*h,4,0,2*Math.PI);ctx.fill();
    }
  }
  const label=labels[curr.direction];
  if(status.textContent!==label) status.textContent=label;
  meter(r.gaze.progress);
  details.textContent=curr.ratio==null?"—":curr.ratio.toFixed(2);
  frames.textContent=String(++report.frames);
  if (curr.direction!==r.observed || performance.now()-(r.lastResult??0)>1000) {
    r.observed=curr.direction;
    r.observedAt=performance.now();
    r.reported=false;
  }
  r.lastResult=performance.now();
  if (r.gaze.progress===progress.max && !r.calibrated) {
    r.calibrated=true;
    record("Gaze calibration completed");
  }
  if(r.calibrated && !r.reported && ["left","right","up","down","no_face","eyes_closed"].includes(r.observed)
     && performance.now()-r.observedAt>=5000) {
    r.reported=true;
    record(label+" for at least 5 seconds");
  }
}

async function startRun() {
  if (run) return;
  const r={gaze:new Gaze(),lastTime:-1};
  run=r;
  start.disabled=true;
  stop.disabled=false;
  status.textContent="Loading gaze model…";
  r.timeout=setTimeout(()=>{if(run===r) stopRun("Model did not load. Check your connection and retry.");},30000);
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error("Camera access needs a secure browser page.");
    if (typeof window.FaceMesh!=="function") throw new Error("Could not load the MediaPipe library.");
    r.mesh=new window.FaceMesh({locateFile:f=>ASSETS+f});
    r.mesh.setOptions({maxNumFaces:1,refineLandmarks:true,minDetectionConfidence:.6,minTrackingConfidence:.6});
    r.mesh.onResults(data=>show(r,data));
    r.inFlight=r.mesh.initialize();
    await r.inFlight;
    clearTimeout(r.timeout);
    if (run!==r) return;
    status.textContent="Waiting for camera permission…";
    const stream=await navigator.mediaDevices.getUserMedia({video:{width:{ideal:640},height:{ideal:480},facingMode:"user"},audio:false});
    if (run!==r) { stream.getTracks().forEach(t=>t.stop()); return; }
    r.stream=stream;
    stream.getVideoTracks().forEach(t=>t.addEventListener("ended",()=>{if(run===r)stopRun("Camera disconnected.");},{once:true}));
    video.srcObject=stream;
    await video.play();
    if (run!==r) return;
    r.opened=true;
    report={started:new Date().toISOString(),ended:null,frames:0,events:[]};
    eventsList.replaceChildren();
    frames.textContent="0";
    saveReport.disabled=true;
    placeholder.hidden=true;
    source.textContent="● Live webcam";
    record("Live camera started");
    reset.disabled=false;
    status.textContent="Looking for a face…";
    async function frame() {
      if (run!==r) return;
      try {
        if (video.readyState>=2 && video.currentTime!==r.lastTime) {
          r.lastTime=video.currentTime;
          r.inFlight=r.mesh.send({image:video});
          await r.inFlight;
        }
        if (run===r) r.animation=requestAnimationFrame(frame);
      } catch (_) {
        if(run===r) stopRun("Gaze analysis stopped. Try again.");
      }
    }
    r.animation=requestAnimationFrame(frame);
  } catch (error) {
    if(run!==r) return;
    console.warn("Could not initialize local gaze preview:", error.name);
    const reason=error.name==="NotAllowedError"?"Camera permission was not granted.":
      error.name==="NotFoundError"?"No camera was found.":
      error.name==="NotReadableError"?"The camera is unavailable. Close other apps using it.":
      "Could not start the gaze model or camera.";
    stopRun(reason);
  }
}

start.addEventListener("click",startRun);
stop.addEventListener("click",()=>stopRun());
reset.addEventListener("click",()=>{
  if(run?.opened) {
    run.gaze=new Gaze();
    run.calibrated=false;
    run.observed=null;
    meter(0);
    record("Gaze recalibration requested");
  }
});
window.addEventListener("pagehide",()=>stopRun());
