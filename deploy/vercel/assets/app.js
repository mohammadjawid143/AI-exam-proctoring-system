"use strict";
const el = id => document.getElementById(id);
const names = {gaze:"Gaze", objects:"Objects", identity:"Face", liveness:"Liveness", audio:"Audio", system:"System"};
const states = {live:"Live", starting:"Starting", stopping:"Ending", waiting:"Waiting for frames", finished:"Ended", failed:"Failed"};
const fields = ["gaze","objects","framing","identity","liveness","audio","evidence","consent"];
let selected = "", active = null, rows = [], limit = 30, busy = false, timer, requestEpoch = 0;
let userSelected = false, previewRequest = 0, previewSession = "", frameTimer, historySignature = "";
let timelineSignature = "", seenError = "";
const text = (id, value) => { el(id).textContent = value; };
function tag(id, label, state) {
  text(id, label);
  el(id).dataset.state = state;
}
function error(message) {
  text("error", message);
  el("error").hidden = !message;
}
async function api(path, body) {
  const options = body === undefined ? {} : { method:"POST", headers:{
    "Content-Type":"application/json","X-Proctor-Request":"1"
  }, body:JSON.stringify(body) };
  const response = await fetch("/api" + path, options);
  if (response.ok) return response.json();
  const payload = await response.json().catch(() => ({}));
  throw new Error(typeof payload.detail === "string" ? payload.detail :
    "Check the submitted fields and try again.");
}
function source() {
  const camera = el("mode").value === "camera";
  el("camera-options").hidden = !camera;
  el("consent").required = camera;
  if (camera && el("exam").value === "DEMO-001") el("exam").value = "EXAM-001";
  if (!camera && el("exam").value === "EXAM-001") el("exam").value = "DEMO-001";
  buttons();
  text("source-hint", camera ? "Uses devices attached to this computer. Enable only the signals you need." :
    "Demo needs no models, camera, or microphone.");
}
function buttons() {
  el("start").disabled = busy || Boolean(active);
  el("stop").disabled = busy || !active;
  text("start", el("mode").value === "camera" ? "Start camera session" : "Start demo");
}
function clearFrame() {
  if (!previewSession && el("camera").hidden) return;
  previewSession = "";
  clearTimeout(frameTimer);
  previewRequest++;
  el("camera").hidden = true;
  el("camera").removeAttribute("src");
}
function runPreview(sid) {
  if (previewSession === sid) return;
  clearFrame();
  previewSession = sid;
  const serial = ++previewRequest;
  function frame() {
    if (serial !== previewRequest || selected !== sid) return;
    const img = new Image();
    const old = el("camera");
    img.id = old.id;
    img.alt = old.alt;
    img.onload = () => {
      if (serial !== previewRequest || selected !== sid) return;
      el("camera").replaceWith(img);
      el("placeholder").hidden = true;
      frameTimer = setTimeout(frame, 250);
    };
    img.onerror = () => {
      if (serial !== previewRequest || selected !== sid) return;
      el("camera").hidden = true;
      el("placeholder").hidden = false;
      text("view-caption","A fresh preview is not available yet.");
      frameTimer = setTimeout(frame, 500);
    };
    img.src = `/api/sessions/${sid}/preview?refresh=${Date.now()}`;
  }
  frame();
}
function select(value) {
  if (selected === value) return;
  selected = value; rows = []; limit = 30; timelineSignature = "";
  clearFrame(); drawTimeline();
}
function renderHistory(sessions) {
  const signature = JSON.stringify(sessions.map(s => [s.id,s.active,s.state]));
  if (historySignature !== signature) {
    historySignature = signature;
    const entries = sessions.map(s => {
      const date = new Date(s.started).toLocaleString([], {dateStyle:"medium",timeStyle:"short"});
      return new Option(`${s.exam_id} / ${s.student_id} · ${s.mode === "demo" ? "Demo" : "Camera"} · ${date}`,s.id);
    });
    el("history").replaceChildren(new Option("No session selected",""), ...entries);
  }
  el("history").value = selected;
}
function detectorList(data) {
  const parent = el("signals");
  for (const [k, name] of Object.entries(names)) {
    if (k === "system") continue;
    let li = parent.querySelector('[data-key="'+k+'"]');
    if (!li) {
      li = document.createElement("li");
      li.dataset.key = k;
      li.append(document.createElement("strong"),document.createElement("span"),document.createElement("small"));
      li.children[0].textContent = name;
      parent.append(li);
    }
    const signal = data?.signals?.[k];
    const message = signal?.state === "unavailable" && signal.label === "Monitoring"
      ? "Detector unavailable; see timeline" : signal?.label || "Not running";
    li.dataset.state = signal?.state || "disabled";
    if(li.children[1].textContent !== message) li.children[1].textContent = message;
    if(li.children[2].textContent !== (signal?.detail || "")) li.children[2].textContent = signal?.detail || "";
  }
}
function render(state) {
  const demo = state?.mode === "demo" && state?.state === "live";
  const camera = state?.mode === "camera" && state?.state === "live";
  el("sim").hidden = !demo;
  if (demo) text("demo-caption", "No recording devices · tick " + state.live.frame);
  if (!camera) clearFrame();
  const captions = {
    starting:["Getting the monitor ready","Camera models can take time to load."],
    waiting:["Waiting for a fresh frame","This can happen during model startup or when the camera is not delivering frames."],
    stopping:["Ending the session","Waiting for records to finish writing."],
    finished:["Session ended","Use the timeline below to review saved events."],
    failed:["Capture did not complete",state?.error || "Check the event timeline and setup instructions."]
  };
  const [label, caption] = camera ? ["Loading camera preview","Waiting for the first image."] :
    captions[state?.state] || ["No session selected","Try the demo to explore without a camera."];
  el("placeholder").hidden = demo || (camera && !el("camera").hidden);
  text("view-title", label); text("view-caption", caption);
  tag("stage", (state?.mode === "demo" ? "Demo · " : "") + (states[state?.state] || "Idle"), state?.state || "idle");
  text("session-label", state ? `${state.exam_id} / ${state.student_id} · ${state.mode === "demo" ? "synthetic" : "local camera"}` :
      "Select a saved session or start a new one.");
  text("metric", camera ? `${state.live.fps} FPS · Frame ${state.live.frame}` : "");
  detectorList(state?.state === "live" ? state.live : null);
  el("exports").hidden = !state;
  if (state) {
    el("csv").href = `/api/sessions/${state.id}/export?format=csv`;
    el("json").href = `/api/sessions/${state.id}/export?format=json`;
  }
  if (camera) runPreview(state.id);
}
function drawTimeline() {
  const sev = el("severity").value, category = el("category").value;
  const filtered = rows.filter(r => (!sev || r.severity === sev) && (!category || r.category === category)).reverse();
  const count = rows.filter(r => r.severity === "warning").length;
  tag("tally", count + (count === 1 ? " flag" : " flags"), count ? "attention" : "idle");
  const signature = JSON.stringify([selected, sev, category, limit, filtered]);
  if (signature === timelineSignature) return;
  timelineSignature = signature;
  el("no-events").hidden = filtered.length > 0;
  text("no-events", !selected ? "No session selected." :
       rows.length ? "No events match the filters." : "No events recorded yet.");
  el("more").hidden = filtered.length <= limit;
  const sid = selected;
  const nodes = filtered.slice(0,limit).map(row => {
    const item = document.createElement("li");
    const head = document.createElement("div");
    head.className = "event-head";
    const type = document.createElement("span");
    type.className = "tag";
    type.dataset.state = row.severity === "warning" ? "attention" : row.severity === "error" ? "failed" : "idle";
    type.textContent = (names[row.category] || "System") + " · " +
      (row.severity === "warning" ? "Flag" : row.severity === "error" ? "Error" : "Info");
    const time = document.createElement("time");
    time.textContent = row.time;
    head.append(type,time);
    const msg = document.createElement("p");
    msg.textContent = row.message;
    item.append(head,msg);
    if (row.image) {
      const b = document.createElement("button");
      b.className = "outline"; b.type = "button"; b.textContent = "View flagged frame";
      b.addEventListener("click",() => {
        text("evidence-note", row.time + " · " + row.message);
        el("evidence-photo").src = `/api/sessions/${sid}/evidence/${encodeURIComponent(row.image)}`;
        el("evidence-dialog").showModal();
      });
      item.append(b);
    }
    return item;
  });
  el("timeline").replaceChildren(...nodes);
}
async function refresh() {
  const epoch = ++requestEpoch;
  clearTimeout(timer);
  try {
    const data = await api("/sessions");
    if (epoch !== requestEpoch) return;
    active = data.active;
    if (!userSelected) select(active || data.sessions[0]?.id || "");
    const state = data.sessions.find(s => s.id === selected);
    renderHistory(data.sessions); render(state); buttons();
    tag("connection", "Hosted FastAPI online", "ready");
    if (seenError === "offline") { error(""); seenError = ""; }
    if (state && state.state === "failed" && seenError !== state.id) {
      error(state.error || "Capture did not complete."); seenError = state.id;
    }
    if (selected && state) {
      const timeline = await api(`/sessions/${selected}/events`);
      if (epoch !== requestEpoch) return;
      rows = timeline.events;
    } else rows = [];
    drawTimeline();
  } catch (err) {
    if (epoch !== requestEpoch) return;
    tag("connection","Hosted FastAPI unavailable","failed");
    clearFrame();
    el("sim").hidden = true;
    el("placeholder").hidden = false;
    text("view-title","Disconnected from the local monitor");
    text("view-caption","The preview is hidden until communication is restored.");
    error(err.message); seenError = "offline";
  } finally {
    if (epoch === requestEpoch) timer = setTimeout(refresh, active ? 1000 : 2800);
  }
}
el("mode").addEventListener("change",source);
for (const [current,other] of [["identity","framing"],["framing","identity"]]) {
  el(current).addEventListener("change", () => {
    if (el(current).checked) el(other).checked = false;
  });
}
el("history").addEventListener("change", () => {
  userSelected = true; select(el("history").value); error(""); refresh();
});
el("severity").addEventListener("change",() => {limit=30;drawTimeline();});
el("category").addEventListener("change",() => {limit=30;drawTimeline();});
el("more").addEventListener("click",() => {limit+=30;drawTimeline();});
el("close-evidence").addEventListener("click", () => el("evidence-dialog").close());
el("evidence-dialog").addEventListener("close", () => el("evidence-photo").removeAttribute("src"));
el("setup").addEventListener("submit",async event => {
  event.preventDefault();
  if (busy || active) return;
  busy = true; buttons(); error(""); seenError = "";
  const payload = {mode:el("mode").value, exam_id:el("exam").value.trim(),
    student_id:el("candidate").value.trim(), camera_index:Number(el("camera-index").value)};
  for (const key of fields) payload[key] = el(key).checked;
  try {
    const result = await api("/sessions",payload);
    active = result.id; userSelected = true; select(result.id);
    el("consent").checked = false;
    await refresh();
  } catch (err) {error(err.message);}
  finally {busy=false;buttons();}
});
el("stop").addEventListener("click",async () => {
  if (busy || !active) return;
  busy=true;buttons();error("");
  try {await api(`/sessions/${active}/stop`,{}); await refresh();}
  catch(err) {error(err.message);}
  finally{busy=false;buttons();}
});
source(); render(null); refresh();
