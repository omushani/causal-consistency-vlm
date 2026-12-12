// Browser photo pipeline. Only the optional classifier fetches network assets.
const canvasPhoto=$('#outline'), ctxPhoto=canvasPhoto.getContext('2d',{willReadFrequently:true});
const palette={red:[215,42,37],blue:[32,92,232],green:[24,153,74],yellow:[241,207,47],orange:[238,121,31],purple:[150,67,197],black:[26,24,29],white:[243,243,243],gray:[136,136,136]};
let sourcePhoto,vertices=[],width,height,photoMode=false,modelPromise,example=false;
for(const id of ['#originalColour','#newColour']){
 for(const color of Object.keys(palette))$(id).add(new Option(color,color))
}
function border(i,w,n,visit){
 if(i%w)visit(i-1);
 if(i%w<w-1)visit(i+1);
 if(i>=w)visit(i-w);
 if(i+w<n)visit(i+w)
}
function fillRegion(rgba,mask,w){
 // Propagate background colours inward from the selection boundary.
 const out=rgba.slice(),state=mask.slice(),queue=new Int32Array(mask.length);
 let end=0;
 function enqueue(j){if(state[j]===1){state[j]=2;queue[end++]=j}}
 for(let i=0;i<mask.length;i++)if(!mask[i])border(i,w,mask.length,enqueue);
 for(let p=0;p<end;p++){
  const i=queue[p];let r=0,g=0,b=0,count=0;
  border(i,w,mask.length,j=>{
   if(state[j])enqueue(j);
   else{count++;r+=out[j*4];g+=out[j*4+1];b+=out[j*4+2]}
  });
  if(!count)throw Error('Choose a smaller outline.');
  out.set([r/count,g/count,b/count,255],4*i);state[i]=0
 }
 // Relax the interior across progressively smaller neighbourhoods.
 // Known pixels are fixed throughout. Large steps stop at the mask edge.
 const h=mask.length/w, depth=new Uint16Array(mask.length);
 for(let p=0;p<end;p++){
  const i=queue[p];
  let d=65534;
  border(i,w,mask.length,j=>{if(!mask[j]||depth[j])d=Math.min(d,depth[j])});
  depth[i]=d+1
 }
 for(let step=64;step>=1;step>>=1){
  for(let pass=0;pass<4;pass++){
   for(let p=0;p<end;p++){
    const i=queue[pass%2?p:end-1-p];
    if(depth[i]<step)continue;
    const x=i%w,y=Math.floor(i/w);
    const a=4*(x<step?i:i-step),b=4*(x+step>=w?i:i+step);
    const c=4*(y<step?i:i-step*w),d=4*(y+step>=h?i:i+step*w);
    for(let k=0;k<3;k++)out[4*i+k]=(2*out[4*i+k]+out[a+k]+out[b+k]+out[c+k]+out[d+k])/6
   }
  }
 }
 return out
}
function transformPhoto(rgba,mask,w,h,color,reconstruction=null){
 let x0=w,y0=h,x1=0,y1=0,total=0;
 const tinted=rgba.slice();
 mask.forEach((on,i)=>{
  if(!on)return;
  total++;const x=i%w,y=Math.floor(i/w),p=4*i;
  x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y);
  const light=.42+.78*(rgba[p]*.299+rgba[p+1]*.587+rgba[p+2]*.114)/255;
  for(let k=0;k<3;k++)tinted[p+k]=palette[color][k]*light
 });
 if(total<Math.max(30,mask.length*.002)||total>mask.length*.75)throw Error('Outline between 0.2% and 75% of the photo.');
 const clean=reconstruction||fillRegion(tinted,mask,w),small=clean.slice(),reduced=new Uint8Array(mask.length);
 const cx=(x0+x1)/2,cy=(y0+y1)/2;
 for(let y=y0;y<=y1;y++)for(let x=x0;x<=x1;x++){
  const sx=Math.round(cx+(x-cx)/.65),sy=Math.round(cy+(y-cy)/.65),s=sy*w+sx,i=y*w+x;
  if(sx<x0||sx>x1||sy<y0||sy>y1||!mask[s])continue;
  reduced[i]=1;small.set(tinted.subarray(s*4,s*4+4),i*4)
 }
 if(!reduced.some(Boolean))throw Error('Select a wider object.');
 const union=mask.map((v,i)=>v||reduced[i]);
 return [[rgba,new Uint8Array(mask.length)],[tinted,mask],[small,union],[clean,reduced]]
}
function colorVote(d,mask,w){
 const votes=new Float64Array(9);
 let count=0,neutral=0,light=0,dark=0,mean=0,square=0;
 const h=mask.length/w;
 for(let i=0;i<mask.length;i++){
  if(!mask[i])continue;
  const r=d[4*i]/255,g=d[4*i+1]/255,b=d[4*i+2]/255;
  const hi=Math.max(r,g,b),delta=hi-Math.min(r,g,b),lum=.299*r+.587*g+.114*b;
  const edge=i<w||i>=w*(h-1)||i%w===0||i%w===w-1||!mask[i-1]||!mask[i+1]||!mask[i-w]||!mask[i+w];
  let weight=edge?.28:1,k;
  if(delta>.095&&delta>.24*hi&&hi>.17){
   const angle=((hi===r?(g-b)/delta:hi===g?2+(b-r)/delta:4+(r-g)/delta)+6)%6*60;
   k=angle<15?0:angle<42?4:angle<72?3:angle<168?2:angle<257?1:angle<336?5:0;
   weight*=1.2+.8*delta
  }else{
   neutral++;k=lum<.21?6:lum>.81?7:8;
   if(lum<.09||lum>.94)weight*=.35
  }
  count++;light+=Number(lum>.65);dark+=Number(lum<.31);mean+=lum;square+=lum*lum;
  votes[k]+=weight
 }
 if(!count)return null;
 const names=Object.keys(palette),order=names.map((_,i)=>i).sort((a,b)=>votes[b]-votes[a]);
 const reflective=neutral/count>.88&&Math.sqrt(Math.max(0,square/count-(mean/count)**2))>.19&&Math.min(light,dark)/count>.12;
 const k=reflective?8:order[0];
 return {color:names[k],share:votes[k]/votes.reduce((a,b)=>a+b,0),reflective,runnerUp:names[order[0]===k?order[1]:order[0]]}
}
// Vote on a shell just inside the silhouette to reduce bias from a container's contents.
function shellVote(data,mask,w){
 const size=mask.length,depth=new Uint16Array(size),q=new Int32Array(size),ring=new Uint8Array(size);
 let end=0,area=0;
 for(let i=0;i<size;i++)if(mask[i]){
  area++;
  if(i<w||i>=size-w||i%w===0||i%w===w-1||!mask[i-1]||!mask[i+1]||!mask[i-w]||!mask[i+w]){
   depth[i]=1;q[end++]=i
  }
 }
 if(area<500)return null;
 const limit=Math.max(4,Math.round(Math.sqrt(area)*.065));
 for(let pos=0;pos<end;pos++){
  const i=q[pos];
  if(depth[i]>2)ring[i]=1;
  if(depth[i]<limit)border(i,w,size,j=>{
   if(mask[j]&&!depth[j]){depth[j]=depth[i]+1;q[end++]=j}
  })
 }
 return colorVote(data,ring,w)
}
function estimate(mask){
 const result=colorVote(sourcePhoto.data,mask,width);
 if(!result)return 'gray';
 const outside=/^(cup|mug|bowl|glass|wine glass|vase|pot|container|basket|bottle)$/i.test($('#objectName').value.trim())?shellVote(sourcePhoto.data,mask,width):null;
 if(outside&&outside.color!==result.color&&outside.share>=.33){
  $('#colourHelp').textContent='Outer edge looks '+outside.color+', full selection looks '+result.color+'. Check the exterior or sample a patch.';
  return outside.color
 }
 const {color,share,reflective,runnerUp}=result;
 $('#colourHelp').textContent=reflective?'Mixed highlights and shadows. Verify the neutral tone.':
  'Estimated '+color+' · '+Math.round(share*100)+'% of weighted votes. '+(share<.6?'Also sees '+runnerUp+'. Check the label or sample the object.':'Review before scoring.');
 return color
}
function pickMode(active){
 $('#pickColour').setAttribute('aria-pressed',String(active));
 if(active)$('#colourHelp').textContent='Tap a representative patch inside the outline. Avoid glare and shadows.'
}
$('#pickColour').onclick=()=>pickMode($('#pickColour').getAttribute('aria-pressed')!=='true');
function sampleColour(x,y){
 const mask=redraw(false),patch=new Uint8Array(width*height);
 if(!mask[y*width+x]){$('#editError').textContent='Choose a point inside the mask.';return}
 for(let j=Math.max(0,y-4);j<=Math.min(height-1,y+4);j++)
  for(let i=Math.max(0,x-4);i<=Math.min(width-1,x+4);i++)patch[j*width+i]=mask[j*width+i];
 $('#originalColour').value=estimate(patch);pickMode(false);
 $('#colourHelp').textContent='Sampled '+$('#originalColour').value+' from the original photo.'
}
$('#objectName').onchange=()=>{
 if(automaticMask||vertices.length>=3)$('#originalColour').value=estimate(redraw(false))
};
$('#originalColour').onchange=()=>{$('#colourHelp').textContent='Original colour set manually.';pickMode(false)};
function outlinePath(){
 ctxPhoto.beginPath();for(const v of vertices)ctxPhoto.lineTo(...v);ctxPhoto.closePath()
}
function readMask(){
 ctxPhoto.clearRect(0,0,width,height);outlinePath();ctxPhoto.fillStyle='#fff';ctxPhoto.fill();
 const rgba=ctxPhoto.getImageData(0,0,width,height).data;
 return Uint8Array.from({length:width*height},(_,i)=>Number(rgba[i*4+3]>=128))
}
function redraw(estimateColour=true){
 if(automaticMask){showSelection(automaticMask);return automaticMask}
 const mask=readMask();
 ctxPhoto.putImageData(sourcePhoto,0,0);outlinePath();
 ctxPhoto.fillStyle='#4024cc40';ctxPhoto.strokeStyle='#49ffe9';ctxPhoto.lineWidth=2;
 ctxPhoto.fill();ctxPhoto.stroke();ctxPhoto.fillStyle='#fff';
 for(const v of vertices)ctxPhoto.fillRect(v[0]-3,v[1]-3,6,6);
 $('#coverage').textContent=vertices.length+' points · '+(100*mask.reduce((a,b)=>a+b,0)/mask.length).toFixed(1)+'% selected';
 if(estimateColour&&vertices.length>=3)$('#originalColour').value=estimate(mask);
 $('#editError').textContent='';
 return mask
}
async function openPhoto(file){
 $('#photoStatus').textContent='';
 const sample=!file;
 let url;
 try{
  if(file&&file.size>16*1024*1024)throw Error('Choose a photo under 16 MB.');
  const image=new Image();image.src=sample?coffeeURL:(url=URL.createObjectURL(file));
  await image.decode();
  const scale=Math.min(1,900/Math.max(image.naturalWidth,image.naturalHeight));
  clearDetection();pickMode(false);$('#colourHelp').textContent='';$('#repairState').textContent='';
  width=canvasPhoto.width=Math.max(1,Math.round(image.naturalWidth*scale));
  height=canvasPhoto.height=Math.max(1,Math.round(image.naturalHeight*scale));
  ctxPhoto.fillStyle='white';ctxPhoto.fillRect(0,0,width,height);ctxPhoto.drawImage(image,0,0,width,height);
  sourcePhoto=ctxPhoto.getImageData(0,0,width,height);example=sample;
  vertices=sample?[[171,111],[175,86],[187,61],[207,42],[233,27],[256,20],[278,16],[307,16],[337,22],[364,34],[386,50],[401,73],[409,96],[410,120],[403,151],[394,179],[380,216],[348,247],[321,265],[316,280],[267,285],[259,276],[230,311],[207,308],[194,298],[193,277],[201,256],[214,235],[192,208],[181,179],[173,138]]:[];
  $('#objectName').value=sample?'cup':'';redraw();
  $('#newColour').value=$('#originalColour').value==='blue'?'green':'blue';
  $('#editor').showModal()
 }catch(e){$('#photoStatus').textContent=e.message+' Try a JPEG, PNG or WebP photo.'}
 finally{if(url)URL.revokeObjectURL(url)}
}
$('#choose').onclick=()=>$('#localPhoto').click();
$('#sample').onclick=()=>openPhoto(null);
$('#localPhoto').onchange=e=>{const f=e.target.files[0];if(f)openPhoto(f);e.target.value=''};
canvasPhoto.onclick=e=>{
 if(segmentBusy||repairJob)return;
 const r=canvasPhoto.getBoundingClientRect();
 if($('#pickColour').getAttribute('aria-pressed')==='true'){
  return sampleColour(Math.floor((e.clientX-r.left)*width/r.width),Math.floor((e.clientY-r.top)*height/r.height))
 }
 if(automaticMask)return;
 vertices.push([Math.round((e.clientX-r.left)*width/r.width),Math.round((e.clientY-r.top)*height/r.height)]);redraw()
};
$('#clearShape').onclick=()=>{clearDetection();pickMode(false);$('#colourHelp').textContent='';vertices=[];redraw()};
$('#undo').onclick=()=>{vertices.pop();redraw()};
$('#changeMask').onclick=()=>$('#editor').showModal();
async function installPhoto(){
 const label=$('#objectName').value.toLowerCase().trim(),from=$('#originalColour').value,to=$('#newColour').value;
 if(!/^[a-z][a-z ]{0,29}$/.test(label))throw Error('Enter an object name using English letters.');
 if(!automaticMask&&vertices.length<3)throw Error('Tap at least three points around the object.');
 if(from===to)throw Error('Pick two different colours.');
 const mask=redraw(false);
 const area=mask.reduce((a,b)=>a+b,0);
 if(area<Math.max(30,mask.length*.002)||area>mask.length*.75)throw Error('Outline between 0.2% and 75% of the photo.');
 const restored=$('#repairMethod').value==='lama'?await repair(mask):null;
 const states=transformPhoto(sourcePhoto.data,mask,width,height,to,restored);
 const target=document.createElement('canvas');target.width=width;target.height=height;
 const ctx=target.getContext('2d'),frames=[],files={};
 function encode(data){ctx.putImageData(new ImageData(data,width,height),0,0);return target.toDataURL('image/png')}
 function binary(m){const buf=new Uint8ClampedArray(4*m.length);m.forEach((v,i)=>{buf.fill(v?255:0,i*4,i*4+3);buf[i*4+3]=255});return encode(buf)}
 states.forEach(([pixels,area],i)=>{
  const prev=states[Math.max(0,i-1)][0],diff=new Uint8Array(mask.length);let changed=0;
  for(let j=0;j<diff.length;j++){
   const p=j*4;
   if(prev[p]!==pixels[p]||prev[p+1]!==pixels[p+1]||prev[p+2]!==pixels[p+2]){
    if(!area[j])throw Error('Edit exceeded its mask.');
    diff[j]=1;changed++
   }
  }
  if(i&&!changed)throw Error('No change detected. Try a different selection or colour.');
  files[i+'.png']=encode(pixels);files[i+'-mask.png']=binary(area);files[i+'-diff.png']=binary(diff);
  const answers={};
  answers['Is the '+label+' visible?']=i===3?'no':'yes';
  answers['What color is the '+label+'?']=i===3?'absent':i===0?from:to;
  frames.push({step:i,operation:['original','recolor','shrink','remove'][i],target:i?label:'',changed,answers})
 });
 if(timer)play();
 for(const k of Object.keys(results))delete results[k];
 for(const k of Object.keys(embedded))delete embedded[k];
 Object.assign(embedded,files);
 Object.assign(seq,{size:[width,height],frames,source:example?'Coffee sample':'Local photo',method:restored?'LaMa':'Boundary fill',margin:restored?Number($('#margin').value):0,outline:vertices.map(v=>v.slice()),segmentation:selectedBox?{detector:"YOLOv10n",model:"SAM 2.1 Hiera Tiny",...selectedBox}:"polygon",scale:.65});
 photoMode=true;$('#model').replaceChildren(new Option('Reference only',''));
 $('#notice').textContent='';$('#clipState').textContent='';
 $('.info').firstElementChild.textContent=seq.source+' · '+seq.method+(selectedBox?' · YOLO + SAM 2.1':'')+' · '+width+' × '+height+' px'+(example?' · Rachel Michetti, CC0':'');
 $('.info').lastElementChild.textContent='Review the edits and labels. Run CLIP or import predictions for scores.';
 document.querySelectorAll('.strip button').forEach((button,i)=>{
  button.querySelector('img').src=files[i+'.png'];
  button.querySelector('span').textContent='0'+i+'  '+['Original','Recolor','Shrink','Remove'][i]
 });
 const json=$('.links a:last-child');json.href='data:application/json;charset=utf-8,'+encodeURIComponent(JSON.stringify(seq,null,2));json.download='sequence.json';
 $('#photoTools').hidden=false;$('#resetPhoto').hidden=false;
 $('#view').value='';$('#editor').close();pick(1);
 $('.info').scrollIntoView({block:'start'})
}
let repairJob=null;
function repair(mask){
 return new Promise((resolve,reject)=>{
  const url=URL.createObjectURL(new Blob([workerSource],{type:'text/javascript'}));
  let worker;
  try{worker=new Worker(url,{type:'module'})}finally{URL.revokeObjectURL(url)}
  const controls=Array.from(document.querySelectorAll('#editor button:not(.close):not(#cancelRepair), #editor select, #editor input')).filter(c=>!c.disabled);
  controls.forEach(c=>c.disabled=true);
  $('#cancelRepair').hidden=false;
  function finish(data,err){
   worker.terminate();repairJob=null;controls.forEach(c=>c.disabled=false);$('#cancelRepair').hidden=true;
   $('#repairState').textContent='';
   if(err)reject(Error(err+' Choose Quick fill to use the offline method.'));else resolve(data)
  }
  repairJob=()=>finish(null,'Reconstruction cancelled.');
  worker.onmessage=({data})=>{
   if(data.message)$('#repairState').textContent=data.message;
   if(data.error||data.clean)finish(data.clean,data.error)
  };
  worker.onerror=e=>finish(null,e.message||'Worker failed.');
  worker.postMessage({repair:true,photo:sourcePhoto,mask,margin:Number($("#margin").value)})
 })
}
$('#cancelRepair').onclick=()=>repairJob?.();
$('#editor').addEventListener('close',()=>{repairJob?.();pickMode(false)});
$('#processPhoto').onclick=async()=>{try{await installPhoto()}catch(e){$('#editError').textContent=e.message}};
function saveLink(){
 if(!photoMode)return;
 const link=$('#png'),suffix=['-mask','-diff'].includes($('#view').value)?$('#view').value:'';
 link.href=embedded[index+suffix+'.png'];link.download='frame-'+index+suffix+'.png'
}
async function runClip(){
 const status=$('#clipState'),buttons=['#clip','#choose','#sample','#changeMask'];
 buttons.forEach(s=>$(s).disabled=true);
 try{
  status.textContent='Loading CLIP. The first download may take several minutes…';
  if(!modelPromise)modelPromise=(async()=>{
   const {pipeline,env}=await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.2');
   env.allowLocalModels=false;
   env.backends.onnx.wasm.numThreads=1;
   return pipeline('zero-shot-image-classification','Xenova/clip-vit-base-patch32',{
    device:'wasm',dtype:'q8',progress_callback:p=>{
     if(p.status==='progress'&&p.total)status.textContent='Downloading '+p.file+' · '+Math.round(p.progress)+'%'
    }
   })
  })();
  const classifier=await modelPromise,label=seq.frames[1].target;
  const lines=['step,question,prediction'];
  const choices=['yes','no',...Object.keys(palette)];
  const prompts=['a photo showing the '+label,'a scene without the '+label,...Object.keys(palette).map(c=>'a photo of a '+c+' '+label)];
  for(const f of seq.frames){
   status.textContent='Evaluating frame '+(f.step+1)+' of '+seq.frames.length+'…';
   const output=await classifier(embedded[f.step+'.png'],prompts,{hypothesis_template:'{}'});
   const ranking=output.map(row=>choices[prompts.indexOf(row.label)]);
   const exists=ranking.find(k=>k==='yes'||k==='no');
   const color=exists==='no'?'absent':ranking.find(k=>Object.hasOwn(palette,k));
   if(!exists||!color)throw Error('Unexpected classifier response.');
   lines.push(f.step+',1,'+exists,f.step+',2,'+color)
  }
  await importCSV({files:[new Blob([lines.join('\n')])]},'clip','CLIP · zero-shot');
  if(!results.clip)throw Error('The model responses could not be scored.');
  status.textContent='CLIP scored all four frames. It ranks text descriptions and treats colour as absent when presence is negative.'
 }catch(e){
  modelPromise=null;
  status.textContent='CLIP could not run. Check your connection and available memory. Photo editing and CSV scoring still work. '+e.message
 }finally{buttons.forEach(s=>$(s).disabled=false)}
}
$('#clip').onclick=runClip;

$('#repairMethod').onchange=()=>$('#marginControl').style.display=$('#repairMethod').value==='lama'?'block':'none';
