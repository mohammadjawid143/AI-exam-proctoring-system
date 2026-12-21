"use strict";
class ExamAudioLevel extends AudioWorkletProcessor {
  sum=0;peak=0;count=0;
  process(inputs){
    const samples=inputs[0]?.[0];
    if(!samples?.length)return true;
    for(const x of samples){this.sum+=x*x;this.peak=Math.max(this.peak,Math.abs(x));}
    this.count+=samples.length;
    if(this.count>=sampleRate*.05){
      this.port.postMessage({rms:Math.sqrt(this.sum/this.count),peak:this.peak,time:(currentFrame+samples.length)*1000/sampleRate});
      this.sum=0;this.peak=0;this.count=0;
    }
    return true; // Input is not copied to the output.
  }
}
registerProcessor("exam-audio-level",ExamAudioLevel);
