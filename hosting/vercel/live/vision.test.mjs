import test from "node:test";
import assert from "node:assert/strict";
import {faceHint,parseYolo,letterbox,prohibited,rgbTensor,SIZE,PhoneOverlay} from "./vision.mjs";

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


const phone=(x=.35,y=.4,w=.18,h=.115)=>({label:"cell phone",score:.72,box:{x,y,w,h}});

test("a stationary landscape phone keeps its outline and red highlight through jitter and one miss",()=>{
  const overlay=new PhoneOverlay(), original=phone();
  overlay.update([original],0,70,false);
  overlay.update([phone(.357,.396,.172,.119)],500,570,true);
  overlay.update([],1000,1070,false);
  const [held]=overlay.visible(1180);
  assert.deepEqual(held.box,original.box);
  assert.equal(held.confirmed,true);
  overlay.update([phone(.346,.402)],1500,1570,false);
  assert.deepEqual(overlay.visible(1640)[0].box,original.box);
  assert.equal(overlay.visible(1640)[0].confirmed,true);
});

test("the outline follows real movement, and a disjoint move does not leave a duplicate",()=>{
  const overlay=new PhoneOverlay();
  overlay.update([phone()],0,70,false);
  overlay.update([phone(.42)],500,570,true);
  assert.equal(overlay.visible(570)[0].box.x,.35);
  const x=overlay.visible(635)[0].box.x;
  assert.ok(.38<x && x<.41);
  assert.ok(Math.abs(overlay.visible(865)[0].box.x-.42)<.001);
  overlay.update([phone(.75)],950,1020,true);
  const [moved]=overlay.visible(1040);
  assert.equal(overlay.visible(1040).length,1);
  assert.equal(moved.box.x,.75);
  assert.equal(moved.confirmed,false);
});

test("two phones do not swap outlines when model result order changes",()=>{
  const overlay=new PhoneOverlay();
  overlay.update([phone(.18),phone(.64)],0,80,false);
  overlay.update([phone(.642),phone(.176)],500,580,true);
  assert.deepEqual(overlay.visible(800).map(d=>d.box.x),[.18,.64]);
});

test("a departed phone expires after two misses or a time limit and other objects are not tracked",()=>{
  const overlay=new PhoneOverlay();
  overlay.update([phone(),{...phone(),label:"laptop"}],100,1600,false);
  assert.deepEqual(overlay.visible(1700).map(d=>d.label),["cell phone"]);
  assert.deepEqual(overlay.visible(2750),[]);
  overlay.update([phone()],3000,3100,false);
  overlay.update([],3500,3600,false);
  assert.equal(overlay.visible(3700).length,1);
  overlay.update([],4000,4100,false);
  assert.deepEqual(overlay.visible(4100),[]);
  overlay.update([phone()],5000,5100,false);
  assert.deepEqual(overlay.visible(6900),[]);
});
