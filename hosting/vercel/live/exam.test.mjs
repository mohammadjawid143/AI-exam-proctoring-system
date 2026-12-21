import test from "node:test";
import assert from "node:assert/strict";
import {validateExam,examLink,loadExam,sameExamTab} from "./exam.mjs";

const demo={v:1,title:"آزمون نمونه",record:true,fullscreen:true,questions:["۱ + ۲؟","<b>Plain text</b>"]};
test("exam policy round-trips in the fragment with RTL questions",()=>{
  const url=new URL(examLink("https://example.test/live?organizer=1",demo));
  assert.equal(url.pathname,"/live");
  assert.equal(url.search,"?candidate=1");
  assert.ok(!url.search.includes("Plain"));
  assert.deepEqual(loadExam(url.hash),demo);
});
test("invalid and oversized links cannot silently start a less restricted exam",()=>{
  assert.equal(loadExam("#unrelated"),null);
  assert.throws(()=>loadExam("#exam=%ZZ"));
  assert.throws(()=>loadExam("#exam="+"q".repeat(18000)));
  assert.throws(()=>validateExam({...demo,record:"false"}));
  assert.throws(()=>validateExam({...demo,questions:[]}));
  assert.throws(()=>validateExam({...demo,questions:["x".repeat(601)]}));
  assert.throws(()=>examLink("https://example.test",{...demo,questions:Array(20).fill("آ".repeat(200))}));
});
test("capture is restricted to this exam tab, not a similarly named tab or display",()=>{
  const origin="https://exam.example",handle="specific-session-handle";
  assert.ok(sameExamTab("browser",{origin,handle},origin,handle));
  assert.ok(!sameExamTab("window",{origin,handle},origin,handle));
  assert.ok(!sameExamTab("monitor",{origin,handle},origin,handle));
  assert.ok(!sameExamTab("browser",{origin,handle:"other"},origin,handle));
  assert.ok(!sameExamTab("browser",{origin:"https://other.example",handle},origin,handle));
  assert.ok(!sameExamTab("browser",null,origin,handle));
});
