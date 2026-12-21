"use strict";
// Anonymous synthetic sessions are held in memory only. No network, camera or storage APIs.
const simulation = (() => {
  const sessions = new Map();
  let active = null;
  let sequence = 0;
  const samples = [
    [3, "objects", "OBJECT_WARNING", "Simulated phone-like object in the workspace."],
    [6, "audio", "AUDIO_WARNING", "Simulated background sound above the demo threshold."],
    [9, "gaze", "GAZE_WARNING", "Simulated gaze outside the center of the screen."]
  ];
  function record(entry, category, code, severity, message, at = Date.now()) {
    entry.events.push({time:new Date(at).toISOString(), code, category, severity, message, image:null});
  }
  function advance(entry) {
    if (!entry.state.active) return;
    const elapsed = Math.max(0, Math.floor((Date.now() - entry.began) / 1000));
    entry.state.live.frame = elapsed + 1;
    for (const [after, category, code, message] of samples) {
      if (elapsed < after || entry.events.some(row => row.code === code)) continue;
      record(entry, category, code, "warning", message, entry.began + after * 1000);
      entry.state.live.signals[category] = {state:"attention", label:"Sample flag", detail:"Synthetic event"};
    }
  }
  async function api(path, body) {
    if (path === "/sessions" && !body) {
      for (const entry of sessions.values()) advance(entry);
      return {sessions:[...sessions.values()].reverse().map(entry => entry.state),active};
    }
    if (path === "/sessions" && body?.mode === "demo") {
      if (active) throw new Error("End the current demo first.");
      const began = Date.now();
      const id = "demo-" + (++sequence);
      const state = {id, mode:"demo", exam_id:"DEMO-001", student_id:"SAMPLE-" + sequence,
        state:"live", active:true, started:new Date(began).toISOString(), live:{frame:1, signals:{
          gaze:{state:"ready",label:"Simulated"},objects:{state:"ready",label:"Simulated"},
          audio:{state:"ready",label:"Simulated"},identity:{state:"disabled",label:"Not used"},
          liveness:{state:"disabled",label:"Not used"}
        }}};
      const entry = {state,began,events:[]};
      record(entry,"system","SYSTEM_START","info","Synthetic session started.",began);
      sessions.set(id,entry); active = id;
      return state;
    }
    const [, id, command] = /^\/sessions\/(demo-\d+)\/(events|stop)$/.exec(path) || [];
    const entry = sessions.get(id);
    if (!entry) throw new Error("Demo session not found.");
    advance(entry);
    if (command === "events" && !body) return {events:entry.events};
    if (command === "stop" && body && entry.state.active && id === active) {
      record(entry,"system","SYSTEM_END","info","Synthetic session ended.");
      entry.state.state = "finished";
      entry.state.active = false;
      active = null;
      return entry.state;
    }
    throw new Error("Demo action is unavailable.");
  }
  function report(id, format) {
    const entry = sessions.get(id);
    if (!entry) throw new Error("Demo session not found.");
    advance(entry);
    if (format === "json") return JSON.stringify({session:entry.state,events:entry.events,
      notice:"Synthetic data. Flags are not findings of misconduct."},null,2);
    const keys = ["time","code","category","severity","message","image"];
    const cell = v => '"' + String(v ?? "").replaceAll('"','""') + '"';
    return "\uFEFF" + [["exam_id","student_id","mode",...keys],
      ...entry.events.map(row => [entry.state.exam_id,entry.state.student_id,"demo",...keys.map(key => row[key])])]
      .map(row => row.map(cell).join(",")).join("\r\n") + "\r\n";
  }
  return {api,report};
})();
function downloadDemo(id, format) {
  const content = simulation.report(id,format);
  const mime = format === "csv" ? "text/csv;charset=utf-8" : "application/json";
  const url = URL.createObjectURL(new Blob([content],{type:mime}));
  const anchor = document.createElement("a");
  anchor.href = url; anchor.download = "exam-monitor-" + id + "." + format;
  document.body.append(anchor); anchor.click(); anchor.remove();
  setTimeout(() => URL.revokeObjectURL(url),30000);
}
