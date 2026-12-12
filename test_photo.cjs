const fs=require('fs'),assert=require('node:assert/strict'),vm=require('node:vm');
const html=fs.readFileSync('docs/index.html','utf8');
new vm.Script([...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m=>m[1]).join('\n'));
const src=fs.readFileSync('static/photo.js','utf8');
const {transformPhoto}=vm.runInNewContext(src.slice(src.indexOf('function border'),src.indexOf('function estimate'))+';({transformPhoto})',{palette:{blue:[32,92,232]}});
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
