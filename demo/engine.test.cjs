const {test} = require("node:test");
const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const vm = require("node:vm");
const source = readFileSync(require("node:path").join(__dirname,"engine.js"),"utf8");

test("synthetic-only lifecycle, generated reports and isolated tabs",async () => {
  let timestamp = Date.UTC(2026,0,1);
  class TestDate extends Date {
    constructor(...args) { super(...(args.length ? args : [timestamp])); }
    static now() {return timestamp;}
  }
  const makeTab=()=>vm.runInNewContext(source+"\nsimulation", {Date:TestDate});
  const tab=makeTab();
  await assert.rejects(tab.api("/sessions",{mode:"camera"}),/not found/);
  const first=await tab.api("/sessions",{mode:"demo",student_id:"must-not-appear"});
  assert.equal(first.student_id,"SAMPLE-1");
  await assert.rejects(tab.api("/sessions",{mode:"demo"}),/End the current demo/);
  timestamp += 10000;
  const path="/sessions/"+first.id;
  assert.equal((await tab.api(path+"/events")).events.length,4);
  assert.equal((await tab.api(path+"/stop",{})).state,"finished");
  const json=JSON.parse(tab.report(first.id,"json"));
  assert.deepEqual(json.events.map(x=>x.code),
    ["SYSTEM_START","OBJECT_WARNING","AUDIO_WARNING","GAZE_WARNING","SYSTEM_END"]);
  assert.ok(json.events.every(x=>x.image===null));
  const csv=tab.report(first.id,"csv");
  assert.match(csv,/"DEMO-001","SAMPLE-1","demo"/);
  assert.match(csv,/"SYSTEM_END"/);
  assert.ok(!csv.includes("must-not-appear"));
  assert.equal((await tab.api("/sessions")).active,null);
  assert.equal((await makeTab().api("/sessions")).sessions.length,0);
});
