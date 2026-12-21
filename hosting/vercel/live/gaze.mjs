// Browser port of eye_tracking/eye_tracker.py using its Iris / Face Mesh indices.
const LEFT = [[362,385,387,263,373,380],
  [362,382,381,380,374,373,390,249,263,466,388,387,386,385,384,398], [474,475,476,477]];
const RIGHT = [[33,160,158,133,153,144],
  [33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246], [469,470,471,472]];
const dist = (p,q) => Math.hypot(p[0]-q[0],p[1]-q[1]);
const mean = ns => ns.reduce((a,b)=>a+b,0)/ns.length;
const proportions = (eye, iris) => [0,1].map(i => {
  const a = eye.map(p=>p[i]), min=Math.min(...a);
  return (Math.trunc(mean(iris.map(p=>p[i])))-min)/(1+Math.max(...a)-min);
});
const mirror = d => d==="left"?"right":d==="right"?"left":d;
export const CALIBRATION = 50;
export class Gaze {
  direction = "center";
  candidate = "center";
  count = 0;
  sum = [0,0,0,0];
  progress = 0;
  smoothed = null;

  stable(value) {
    this.count = value===this.candidate ? this.count+1 : 1;
    this.candidate = value;
    if (this.count>=7) this.direction=value;
    return this.direction;
  }

  track(points, width, height) {
    if (!points || points.length < 478) {
      this.candidate = "center";
      this.count = 0;
      this.direction = points ? "iris_not_found" : "no_face";
      return {direction:this.direction};
    }
    const scale=Math.min(1,640/Math.max(width,height));
    const w=Math.trunc(width*scale), h=Math.trunc(height*scale);
    const p=i=>[Math.trunc(points[i].x*w),Math.trunc(points[i].y*h)];
    const eye = ([earIndices,outline,iris]) => {
      const a=earIndices.map(p), length=dist(a[0],a[3]);
      return {ear:length ? (dist(a[1],a[5])+dist(a[2],a[4]))/(2*length) : 0,
        iris:proportions(outline.map(p),iris.map(p)), center:[0,1].map(i=>mean(a.map(t=>t[i])))};
    };
    const l=eye(LEFT), r=eye(RIGHT), ratio=(l.ear+r.ear)/2;
    if (ratio<0.18) return {direction:this.stable("eyes_closed"),ratio};
    const nose=p(4);
    const input=[...l.iris.map((x,i)=>(x+r.iris[i])/2),
      ...l.center.map((x,i)=>(x+r.center[i])/2-nose[i])];
    this.smoothed=input.map((x,i)=>this.smoothed == null ? x : .2*x+.8*this.smoothed[i]);
    if (this.progress<CALIBRATION) {
      this.progress++;
      this.sum=this.sum.map((x,i)=>x+this.smoothed[i]);
      return {direction:"calibrating",progress:this.progress,ratio};
    }
    const [ix,iy,hx,hy]=this.smoothed.map((x,i)=>x-this.sum[i]/CALIBRATION);
    const iris=mirror(ix>.15?"right":ix<-.15?"left":iy>.14?"down":iy<-.14?"up":"center");
    const head=mirror(hy<-15?"down":hy>15?"up":hx>18?"left":hx<-18?"right":"center");
    const heading=["up","down"].includes(head)?head:
      ["left","right"].includes(iris)?iris:head!=="center"?head:iris;
    return {direction:this.stable(heading),ratio};
  }
}
