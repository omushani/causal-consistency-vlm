const fs=require('fs'),assert=require('node:assert/strict'),vm=require('node:vm');
const html=fs.readFileSync('docs/index.html','utf8');
new vm.Script([...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m=>m[1]).join('\n'));
const src=fs.readFileSync('static/photo.js','utf8');
const {transformPhoto,colorVote,shellVote}=vm.runInNewContext(src.slice(src.indexOf('function border'),src.indexOf('function estimate'))+';({transformPhoto,colorVote,shellVote})',{palette:{red:[],blue:[32,92,232],green:[],yellow:[],orange:[],purple:[],black:[],white:[],gray:[]}});
for(const [w,h] of [[80,40],[45,114],[900,600]]){
 const input=new Uint8ClampedArray(w*h*4).fill(255),mask=new Uint8Array(w*h);
 for(let i=0;i<mask.length;i++)if(i%w<w*.35 && i/w<h*.6){mask[i]=1;input[i*4+1]=input[i*4+2]=0}
 const states=transformPhoto(input,mask,w,h,'blue');
 assert.equal(states.length,4);
 for(let i=1;i<4;i++){
  const [pixels,support]=states[i];let changes=0;
  for(let j=0;j<pixels.length;j++)if(pixels[j]!==states[i-1][0][j]){
   assert.equal(support[j>>2],1);changes++
  }
  assert.ok(changes>0)
 }
 assert.ok(states[3][0].every(x=>x===255));
 assert.throws(()=>transformPhoto(input,new Uint8Array(w*h),w,h,'blue'));
}
console.log('Photo processing and standalone script checks passed.');

const worker=fs.readFileSync('static/segment-worker.js','utf8');
const {parseBoxes,resizeMask}=vm.runInNewContext(worker+';({parseBoxes,resizeMask})',{self:{}});
const boxes=parseBoxes(new Float32Array([0,0,640,426,0.1,42,160,106.5,480,319.5,0.91,41,0,0,80,100,0.4,0]),640,426,600,400);
assert.equal(boxes.length,2);
assert.equal(boxes[0].label,'cup');
assert.deepEqual(Array.from(boxes[0].rect),[150,100,450,300]);
const logits=new Float32Array(256*256*4).fill(-1);
logits.fill(1,0,256*128);
for(const [w,h] of [[60,40],[40,60]]){
 const mask=resizeMask(logits,w,h);
 assert.equal(mask.reduce((a,b)=>a+b,0),w*h/2);
 assert.equal(mask[w*h-1],0)
}
console.log('YOLO coordinate recovery and SAM mask resampling passed.');

const solid=new Uint8Array(100).fill(1);
for(const [rgb,expected] of [[[106,18,13],'red'],[[27,75,190],'blue'],[[144,144,144],'gray'],[[239,239,239],'white']]){
 const pixels=new Uint8ClampedArray(400);
 for(let i=0;i<100;i++)pixels.set([...rgb,255],4*i);
 assert.equal(colorVote(pixels,solid,10).color,expected)
}
console.log('Colour checks passed.');

const bowl=new Uint8ClampedArray(100*100*4),area=new Uint8Array(100*100).fill(1);
for(let y=0;y<100;y++)for(let x=0;x<100;x++)bowl.set(x<10||x>=90||y<10||y>=90?[134,15,12,255]:[248,151,40,255],(y*100+x)*4);
assert.equal(colorVote(bowl,area,100).color,'orange');
assert.equal(shellVote(bowl,area,100).color,'red');
console.log('Container shell check passed.');
