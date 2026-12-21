import test from "node:test";
import assert from "node:assert/strict";
import {faceHint,parseYolo,letterbox,prohibited,rgbTensor,SIZE,objectAlertText} from "./vision.mjs";

test("wide and portrait YOLO coordinates follow a resized video",()=>{
  const wide=letterbox(1280,720), portrait=letterbox(720,1280);
  const [phone]=parseYolo([160,230,320,410,.71,67],wide);
  assert.deepEqual(phone.box,{x:.25,y:.25,w:.25,h:.5});
  assert.equal(phone.label,"cell phone");
  const [book]=parseYolo([230,160,410,320,.71,73],portrait);
  assert.deepEqual(book.box,{x:.25,y:.25,w:.5,h:.25});
});

test("padding, weak scores, unrelated or invalid detections are ignored",()=>{
  const boxes=parseYolo([0,0,80,40,.9,67, 32,200,100,300,.21,73,
    20,200,120,400,.90,1, 32,200,100,300,NaN,63],letterbox(1280,720));
  assert.equal(boxes.length,0);
  assert.deepEqual([...prohibited].sort(),["book","cell phone","laptop","remote","tv"]);
});

test("input uses planar RGB in [0,1]",()=>{
  const n=SIZE*SIZE,pixels=new Uint8Array(n*4),input=new Float32Array(n*3);
  pixels.set([255,0,128,255]);
  rgbTensor(pixels,input);
  assert.equal(input[0],1);
  assert.equal(input[n],0);
  assert.ok(Math.abs(input[n*2]-128/255)<1e-6);
});

test("positioning checks both size and centering before comparison",()=>{
  assert.match(faceHint({x:.4,y:.4,w:.1,h:.1}),/closer/);
  assert.match(faceHint({x:.02,y:.2,w:.27,h:.5}),/center/);
  assert.equal(faceHint({x:.34,y:.2,w:.32,h:.5}),null);
});

test("webcam alert names only confirmed supported objects and lists each once",()=>{
  assert.equal(objectAlertText([]),"");
  assert.equal(objectAlertText(["person"]),"");
  assert.equal(objectAlertText(["cell phone","person","book","cell phone"]),"Detected: phone, book");
});

test("reference framing accepts a visible face in a wide portrait, not a tiny or clipped face",async()=>{
  const {referenceFaceIssue}=await import("./vision.mjs");
  assert.equal(referenceFaceIssue({x:.24,y:.32,w:.2,h:.17},500,768),null);
  assert.match(referenceFaceIssue({x:.24,y:.32,w:.04,h:.1},500,768),/too small/);
  assert.match(referenceFaceIssue({x:0,y:.32,w:.2,h:.3},500,768),/cut off/);
});
