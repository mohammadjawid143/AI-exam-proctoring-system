const PREFIX="#exam=";
const MAX_LINK=18000, MAX_QUESTIONS=30, MAX_CHARS=4500;
const VIDEO_BYTES=160*1024*1024, VIDEO_TIME=45*60*1000;
const mediaTypes=["video/webm;codecs=vp8","video/webm","video/mp4"];
const el=id=>document.getElementById(id);
const release=stream=>stream?.getTracks().forEach(track=>track.stop());
const badLink=()=>Error("This exam link is incomplete or invalid. Ask the organizer for a fresh link.");
export function validateExam(data){
  if(!data || data.v!==1 || typeof data.title!=="string" || typeof data.record!=="boolean" ||
    typeof data.fullscreen!=="boolean" || !Array.isArray(data.questions))throw badLink();
  const title=data.title.trim();
  if(!title || title.length>100 || !data.questions.length || data.questions.length>MAX_QUESTIONS ||
    data.questions.some(q=>typeof q!=="string" || !q.trim() || q.length>600) ||
    data.questions.join("\n").length>MAX_CHARS)throw badLink();
  return {v:1,title,record:data.record,fullscreen:data.fullscreen,questions:data.questions.map(q=>q.trim())};
}
export function examLink(url,data){
  const target=new URL("/live?candidate=1",url),hash=PREFIX+encodeURIComponent(JSON.stringify(validateExam(data)));
  if(hash.length>MAX_LINK)throw Error("These questions make the link too long. Shorten them or use fewer questions.");
  return target.href+hash;
}
export function loadExam(hash){
  if(!hash.startsWith(PREFIX))return null;
  if(hash.length>MAX_LINK)throw badLink();
  try{return validateExam(JSON.parse(decodeURIComponent(hash.slice(PREFIX.length))));}
  catch(_){throw badLink();}
}
export function sameExamTab(surface,identity,expectedOrigin,expectedHandle){
  return surface==="browser" && !!expectedHandle &&
    identity?.origin===expectedOrigin && identity?.handle===expectedHandle;
}

function download(blob,name){
  const url=URL.createObjectURL(blob),link=document.createElement("a");
  link.href=url;link.download=name;document.body.append(link);link.click();link.remove();
  setTimeout(()=>URL.revokeObjectURL(url),5000);
}

export function mountExam({refresh,log,finish,onRecordingFinal}){
  let config,invalid=false;
  const organizer=el("exam-organizer"),panel=el("exam-preflight"),toolbar=el("exam-toolbar"),work=el("exam-questions");
  const area=el("exam-area"), allow=el("exam-allow-record"), permission=el("exam-record-permission");
  const releaseButton=el("exam-release-record");
  const enter=el("exam-enter"), returnButton=el("exam-return"), downloads=el("exam-downloads");
  const stopRecord=el("exam-stop-record"), indicator=el("exam-record-status"), answerFields=[];
  let handle=null,stream=null,recorder=null,recording=null,bytes=0,chunks=[],timer=null;
  let active=false,pendingPermission=false,entering=false,locked=false,waiting=null,recordState="not-requested";
  let recordingNotice="",ended=false,seenFullscreen=false,captureEnding=false;

  function captureIsCurrent(track=stream?.getVideoTracks()[0]){
    return track?.readyState==="live" && sameExamTab(track.getSettings?.().displaySurface,track.getCaptureHandle?.(),location.origin,handle);
  }
  const fullscreenOK=()=>document.fullscreenElement===area;
  const supportedCapture=()=>{
    const media=navigator.mediaDevices;
    return !!(media?.getDisplayMedia && media.setCaptureHandleConfig && window.MediaRecorder);
  };
  function ready(){
    return !invalid && (!config || ((!config.fullscreen || (document.fullscreenEnabled && !!area.requestFullscreen)) &&
      (!config.record || (!recorder && captureIsCurrent()))));
  }
  function playbackControls(){
    allow.hidden=!config?.record;
    allow.disabled=locked || pendingPermission || !!recorder || !supportedCapture() || captureIsCurrent();
    permission.hidden=!config?.record;
    releaseButton.hidden=!config?.record || locked || !captureIsCurrent();
    enter.hidden=!waiting;
    enter.disabled=entering;
    returnButton.hidden=!config?.fullscreen || !active || fullscreenOK();
    refresh();
  }

  try{
    config=loadExam(location.hash);
    if(!config && new URLSearchParams(location.search).get("candidate")==="1")throw badLink();
  }
  catch(e){invalid=true;panel.hidden=false;el("exam-policy").textContent=e.message;}
  if(!config && !invalid){
    organizer.hidden=false;
    if(new URLSearchParams(location.search).get("organizer")==="1")organizer.open=true;
    el("exam-creator-form").addEventListener("submit",event=>{
      event.preventDefault();
      const output=el("exam-link"),note=el("exam-creator-message");
      try{
        const questions=el("exam-draft-questions").value.split(/\r?\n/).map(x=>x.trim()).filter(Boolean);
        output.value=examLink(location.href,{v:1,title:el("exam-draft-title").value,questions,
          record:el("exam-draft-record").checked,fullscreen:el("exam-draft-fullscreen").checked});
        el("exam-link-box").hidden=false;note.textContent="Exam link ready. Try it yourself before sharing.";
      }catch(e){el("exam-link-box").hidden=true;note.textContent=e.message;}
    });
    el("exam-copy").addEventListener("click",async()=>{
      const input=el("exam-link"),note=el("exam-creator-message");
      try{await navigator.clipboard.writeText(input.value);note.textContent="Exam link copied.";}
      catch(_){input.focus();input.select();note.textContent="Select and copy this link.";}
    });
    el("exam-preview-link").addEventListener("click",()=>location.assign(el("exam-link").value));
  }

  if(config){
    panel.hidden=false;
    el("exam-policy-title").textContent=config.title;
    el("exam-question-title").textContent=config.title;
    el("exam-policy").textContent=[
      config.fullscreen?"Fullscreen required. Leaving it or switching away is logged for review; tabs are not blocked.":"",
      config.record?"Recording required. Only this exam tab is recorded, including anything shown in it such as your answers and webcam preview, without system audio. The file stays on this device.":"",
      "Choose at least one monitoring check to begin.",
    ].filter(Boolean).join(" ");
    if(config.fullscreen && (!document.fullscreenEnabled || !area.requestFullscreen))
      el("exam-unavailable").textContent="Fullscreen is not available in this browser. Ask the organizer for an accessible link or try a supported browser.";
    if(config.record){
      permission.textContent=supportedCapture()?
        "Select This Tab in the browser picker. The video is kept only until you close or reload the page, unless you download it. Limit: 45 minutes or 160 MiB.":
        "Exam tab recording is not supported here. Use desktop Chrome or Edge, or ask the organizer for a link without recording.";
    }
    config.questions.forEach((question,index)=>{
      const item=document.createElement("li"),label=document.createElement("label"),field=document.createElement("textarea");
      label.textContent=question;label.dir="auto";field.id="answer-"+(index+1);label.htmlFor=field.id;
      field.rows=3;field.maxLength=4000;field.dir="auto";field.spellcheck=false;
      field.placeholder="Your answer (optional)";item.append(label,field);
      el("exam-question-list").append(item);answerFields.push(field);
    });
  }

  function detachCapture(){
    const old=stream;stream=null;release(old);
  }
  allow.addEventListener("click",async()=>{
    if(!config?.record || pendingPermission || locked || active || recorder || !supportedCapture())return;
    pendingPermission=true;playbackControls();
    try{
      handle=crypto.randomUUID();
      navigator.mediaDevices.setCaptureHandleConfig({exposeOrigin:true,handle,permittedOrigins:[location.origin]});
      const candidate=await navigator.mediaDevices.getDisplayMedia({
        video:{frameRate:{ideal:8,max:12},width:{ideal:1280},displaySurface:"browser"},
        audio:false,preferCurrentTab:true,surfaceSwitching:"exclude",monitorTypeSurfaces:"exclude",
      });
      const track=candidate.getVideoTracks()[0];
      if(!captureIsCurrent(track)){release(candidate);throw Error("Choose This Tab (the current exam tab), not another tab, window, or display.");}
      stream=candidate;
      const ended=()=>{if(stream===candidate)loseCapture("Exam tab sharing stopped.");};
      track.addEventListener("ended",ended,{once:true});
      track.addEventListener("capturehandlechange",()=>{if(stream===candidate && !captureIsCurrent())loseCapture("The shared tab changed; recording was stopped.");});
      permission.textContent="Exam tab shared. Recording begins only when the exam starts. You can stop sharing in the browser at any time.";
    }catch(e){
      permission.textContent=e.name==="NotAllowedError"?"Screen sharing was not allowed. Allow and select This Tab to begin.":
        e.name==="InvalidStateError"?"Keep this tab open and click Allow exam tab recording again.":e.message;
    }finally{pendingPermission=false;playbackControls();}
  });

  releaseButton.addEventListener("click",()=>{
    if(locked || active)return;
    detachCapture();permission.textContent="Sharing stopped. Allow the exam tab again to continue.";playbackControls();
  });
  function loseCapture(reason){
    if(active){stopCapture(reason);}
    else{
      detachCapture();permission.textContent=reason+" Share This Tab again to continue.";
      playbackControls();
      if(locked)finish("Setup failed · "+reason+" Share This Tab again.");
    }
  }
  function stopCapture(reason){
    if(captureEnding)return;
    if(reason && recordState==="recording"){
      recordState="partial";recordingNotice=reason;indicator.textContent=reason;stopRecord.hidden=true;
      log("coverage",reason);
    }
    captureEnding=true;clearTimeout(timer);
    if(recorder?.state!=="inactive" && recorder){
      try{recorder.stop();}catch(_){detachCapture();}
    }
    detachCapture();
  }
  function startCapture(){
    if(!captureIsCurrent())throw Error("Screen sharing ended. Share This Tab again and restart.");
    // Do not retain audio even if a browser were to return an audio track.
    for(const track of stream.getAudioTracks()){track.stop();stream.removeTrack(track);}
    const mimeType=mediaTypes.find(type=>MediaRecorder.isTypeSupported?.(type));
    recorder=new MediaRecorder(stream,{...(mimeType?{mimeType}:{}),videoBitsPerSecond:450000});
    const current=recorder;
    captureEnding=false;recordState="recording";recording=null;bytes=0;chunks=[];recordingNotice="";
    current.ondataavailable=({data})=>{
      if(!data.size)return;
      if(bytes+data.size>VIDEO_BYTES){
        const reason="Recording reached the local size limit.";
        if(captureEnding){recordState="partial";recordingNotice=reason;}
        else stopCapture(reason);
        return;
      }
      chunks.push(data);bytes+=data.size;
    };
    current.onerror=()=>stopCapture("Tab recording failed in the browser.");
    current.onstop=()=>{
      clearTimeout(timer);detachCapture();
      if(recordState==="recording")recordState=bytes?"completed":"unavailable";
      if(bytes)recording=new Blob(chunks,{type:current.mimeType || chunks[0].type || "video/webm"});
      chunks=[];recorder=null;captureEnding=false;
      onRecordingFinal(recordState);
      if(ended){
        el("exam-save-video").disabled=!recording;
        el("exam-download-note").textContent=recordingNotice?recordingNotice+" Download the available portion.":
          recording?"Video is ready. Download it before closing this tab.":"No video was saved.";
      }
      playbackControls();
    };
    try{current.start(1000);}catch(e){recorder=null;recordState="unavailable";throw e;}
    timer=setTimeout(()=>stopCapture("Recording reached the local 45-minute limit."),VIDEO_TIME);
    indicator.textContent="● Recording this tab";stopRecord.hidden=false;
  }

  function awaitFullscreen(next){
    waiting=next;el("exam-enter-note").textContent="Checks are ready. Enter fullscreen to open the questions.";
    playbackControls();
  }
  enter.addEventListener("click",async()=>{
    if(!waiting || entering)return;
    const next=waiting;
    entering=true;playbackControls();
    try{
      await area.requestFullscreen();
      if(waiting!==next){if(fullscreenOK())await document.exitFullscreen();return;}
      if(!fullscreenOK())throw Error();
      waiting=null;next();
    }catch(_){
      el("exam-enter-note").textContent="Could not enter fullscreen. Tap again or try a supported browser.";
    }finally{entering=false;playbackControls();}
  });
  returnButton.addEventListener("click",async()=>{
    if(!active)return;
    try{await area.requestFullscreen();}catch(_){el("exam-focus-warning").textContent="Could not re-enter fullscreen. Try again or finish the exam.";}
  });

  document.addEventListener("fullscreenchange",()=>{
    if(!active || !config?.fullscreen)return;
    if(fullscreenOK()===seenFullscreen)return;
    seenFullscreen=fullscreenOK();
    area.classList.toggle("exam-paused",!seenFullscreen);
    el("exam-focus-warning").hidden=seenFullscreen;
    log(seenFullscreen?"info":"review",seenFullscreen?"Returned to exam fullscreen.":"Exited exam fullscreen.");
    playbackControls();
  });
  document.addEventListener("visibilitychange",()=>{
    if(active && config?.fullscreen)
      log(document.hidden?"review":"info",document.hidden?"Exam tab became hidden.":"Exam tab became visible again.");
  });
  el("exam-finish").addEventListener("click",()=>finish());
  stopRecord.addEventListener("click",()=>{
    stopCapture("Participant stopped tab recording.");stopRecord.hidden=true;
  });
  el("exam-save-video").addEventListener("click",()=>{
    if(recording)download(recording,recording.type.includes("mp4")?"exam-tab.mp4":"exam-tab.webm");
  });
  el("exam-save-answers").addEventListener("click",()=>{
    if(!config || !ended)return;
    download(new Blob([JSON.stringify({title:config.title,answers:config.questions.map((question,i)=>({
      question,answer:answerFields[i].value,
    }))},null,2)],{type:"application/json"}),"exam-answers.json");
  });

  return {config,ready,awaitFullscreen,
    lock(value){locked=value;playbackControls();},
    start(){
      if(!config)return;
      if(config.fullscreen && !fullscreenOK())throw Error("Enter fullscreen before starting the exam.");
      if(config.record)startCapture();
      else{stopRecord.hidden=true;indicator.textContent="Not recording";}
      active=true;ended=false;seenFullscreen=fullscreenOK();
      toolbar.hidden=false;work.hidden=false;downloads.hidden=true;
      el("exam-focus-warning").hidden=true;
      area.classList.add("exam-running");area.classList.remove("exam-paused");
      for(const field of answerFields)field.value="";
      playbackControls();
      return {title:config.title,fullscreen:config.fullscreen,screen_recording_requested:config.record};
    },
    summary(){
      return config?{screen_recording_status:recordState==="recording"?"finishing":recordState,
        screen_recording_device_only:config.record}:null;
    },
    end(finished){
      if(!config)return;
      const wasActive=active;
      active=false;waiting=null;locked=false;el("exam-enter-note").textContent="";
      if(config.record && !finished)permission.textContent="Share This Tab again before restarting the exam.";
      stopCapture();
      if(config.record && !recorder)captureEnding=false;
      area.classList.remove("exam-running","exam-paused");toolbar.hidden=true;work.hidden=true;
      if(fullscreenOK())document.exitFullscreen().catch(()=>{});
      if(wasActive && finished){
        ended=true;downloads.hidden=false;
        el("exam-save-video").hidden=!config.record;
        el("exam-save-video").disabled=!recording || !!recorder;
        el("exam-download-note").textContent=config.record && recorder?"Finalizing the local video…":
          "Download your files before closing the tab. Nothing is sent automatically.";
      }
      playbackControls();
    },
  };
}
