// Worker scoped to a single photo. Only public weights and the runtime are fetched.
const runtime='https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/';
const samRoot='https://huggingface.co/cstr/sam2.1-hiera-tiny-ONNX/resolve/main/';
const weights={
 YOLO:'https://huggingface.co/onnx-community/yolov10n/resolve/main/onnx/model.onnx',
 encoder:samRoot+'encoder.onnx',decoder:samRoot+'decoder.onnx'
};
const classes='person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,fire hydrant,stop sign,parking meter,bench,bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe,backpack,umbrella,handbag,tie,suitcase,frisbee,skis,snowboard,sports ball,kite,baseball bat,baseball glove,skateboard,surfboard,tennis racket,bottle,wine glass,cup,fork,knife,spoon,bowl,banana,apple,sandwich,orange,broccoli,carrot,hot dog,pizza,donut,cake,chair,couch,potted plant,bed,dining table,toilet,tv,laptop,mouse,remote,keyboard,cell phone,microwave,oven,toaster,sink,refrigerator,book,clock,vase,scissors,teddy bear,hair drier,toothbrush'.split(',');
let ort,w,h,boxes,features,decoder,stage;
function progress(message){stage=message;postMessage({message})}
async function session(name){
 progress('Loading '+(name==='YOLO'||name==='LaMa'?name:'SAM 2.1 '+name)+'…');
 const url=weights[name];
 const cache=await self.caches?.open('vlm-weights-1').catch(()=>null);
 let res=await cache?.match(url);
 if(!res){
  res=await fetch(url,{credentials:'omit'});
  if(!res.ok)throw Error(name+' HTTP '+res.status);
  if(cache)await cache.put(url,res.clone()).catch(()=>{});
 }
 const bytes=await res.arrayBuffer();
 if(bytes.byteLength<1000000){if(cache)await cache.delete(url);throw Error('Incomplete '+name+' download')}
 return ort.InferenceSession.create(bytes,{executionProviders:['wasm'],graphOptimizationLevel:'all'})
}
function preprocess(photo,n,normalize){
 const src=new OffscreenCanvas(w,h),dst=new OffscreenCanvas(n,n);
 src.getContext('2d').putImageData(photo,0,0);
 const c=dst.getContext('2d'),scale=n/Math.max(w,h);
 const rw=normalize?n:Math.round(w*scale),rh=normalize?n:Math.round(h*scale);
 c.fillStyle='#727272';c.fillRect(0,0,n,n);
 c.imageSmoothingQuality='high';c.drawImage(src,0,0,rw,rh);
 const rgb=c.getImageData(0,0,n,n).data,plane=n*n,values=new Float32Array(plane*3);
 for(let k=0;k<3;k++){
  const mean=normalize?[.485,.456,.406][k]:0,std=normalize?[.229,.224,.225][k]:1;
  for(let i=0;i<plane;i++)values[k*plane+i]=(rgb[4*i+k]/255-mean)/std
 }
 return {tensor:new ort.Tensor('float32',values,[1,3,n,n]),rw,rh}
}
function parseBoxes(data,rw,rh,width,height){
 const list=[];
 const x=a=>Math.min(width,Math.max(0,a*width/rw)),y=a=>Math.min(height,Math.max(0,a*height/rh));
 for(let i=0;i<data.length;i+=6){
  const [l,t,r,b,score,id]=data.subarray(i,i+6);
  if(score<.20||!classes[id])continue;
  const rect=[x(l),y(t),x(r),y(b)],size=(rect[2]-rect[0])*(rect[3]-rect[1])/(width*height);
  if(size>=.002&&size<=1)list.push({label:classes[id],score,rect})
 }
 return list.sort((a,b)=>b.score-a.score).slice(0,15)
}
function resizeMask(logits,width,height){
 const mask=new Uint8Array(width*height);
 for(let y=0;y<height;y++){
  const v=Math.max(0,(y+.5)*256/height-.5),top=Math.floor(v),bottom=Math.min(255,top+1),dy=v-top;
  for(let x=0;x<width;x++){
   const u=Math.max(0,(x+.5)*256/width-.5),left=Math.floor(u),right=Math.min(255,left+1),dx=u-left;
   const interp=row=>logits[row*256+left]*(1-dx)+logits[row*256+right]*dx;
   mask[y*width+x]=Number(interp(top)*(1-dy)+interp(bottom)*dy>0)
  }
 }
 return mask
}
async function detectPhoto(photo){
 w=photo.width;h=photo.height;
 progress('Starting local inference…');
 ort=await import(runtime+'ort.min.mjs');
 ort.env.wasm.wasmPaths=runtime;ort.env.wasm.numThreads=1;
 const yolo=await session('YOLO');
 const {tensor,rw,rh}=preprocess(photo,640,false);
 progress('YOLO is detecting objects…');
 const prediction=await yolo.run({images:tensor});
 boxes=parseBoxes(prediction.output0.data,rw,rh,w,h);
 await yolo.release();
 if(!boxes.length)throw Error('No confident match. Use a clearer photo or outline the object by hand.');
 postMessage({boxes});
 const encoder=await session('encoder');
 progress('SAM 2.1 is encoding your photo…');
 features=await encoder.run({image:preprocess(photo,1024,true).tensor});
 await encoder.release();
 decoder=await session('decoder')
}
async function segment(index){
 const {rect,label}=boxes[index];
 progress('SAM 2.1 is outlining the '+label+'…');
 const coords=Float32Array.from(rect,(v,k)=>v*1024/(k%2?h:w));
 const result=await decoder.run({...features,
  point_coords:new ort.Tensor('float32',coords,[1,2,2]),
  point_labels:new ort.Tensor('int64',new BigInt64Array([2n,3n]),[1,2])
 });
 const mask=resizeMask(result.mask_logits.data,w,h);
 postMessage({mask,index},[mask.buffer])
}
self.onmessage=async({data})=>{
 try{
  if(data.repair)return await reconstruct(data.photo,data.mask,data.margin);
  if(data.photo)await detectPhoto(data.photo);
  await segment(data.index||0)
 }catch(e){postMessage({error:stage+' '+e.message})}
};

// Reconstruct a background in a disposable worker. Keep unmasked pixels byte-identical.
async function reconstruct(photo,mask,margin=3){
 w=photo.width;h=photo.height;
 weights.LaMa='https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx';
 progress('Starting the local background model…');
 ort=await import(runtime+'ort.min.mjs');
 ort.env.wasm.wasmPaths=runtime;ort.env.wasm.numThreads=1;
 const net=await session('LaMa');
 const n=512,N=n*n;
 const src=new OffscreenCanvas(w,h),square=new OffscreenCanvas(n,n);
 const original=src.getContext('2d'),ctx=square.getContext('2d');
 original.putImageData(photo,0,0);
 ctx.imageSmoothingQuality='high';
 ctx.drawImage(src,0,0,n,n);
 const input=ctx.getImageData(0,0,n,n),rgb=new Float32Array(N*3),hole=new Float32Array(N);
 for(let i=0;i<N;i++){
  for(let k=0;k<3;k++)rgb[i+k*N]=input.data[i*4+k]/255;
 }
 // Give LaMa a context margin to avoid reconstructing from antialiased edges.
 for(let i=0;i<mask.length;i++)if(mask[i]){
  const x=Math.floor(i%w*n/w),y=Math.floor(Math.floor(i/w)*n/h);
  const r=Math.max(margin,Math.ceil(n/Math.min(w,h)));
  for(let v=Math.max(0,y-r);v<=Math.min(n-1,y+r);v++)
   hole.fill(1,v*n+Math.max(0,x-r),v*n+Math.min(n,x+r+1))
 }
 progress('LaMa is reconstructing the background…');
 const output=await net.run({image:new ort.Tensor('float32',rgb,[1,3,n,n]),mask:new ort.Tensor('float32',hole,[1,1,n,n])});
 const filled=output[net.outputNames[0]].data;
 if(filled.length!==3*N)throw Error('Unexpected output size');
 let peak=0;
 for(const value of filled)peak=Math.max(peak,value);
 if(!Number.isFinite(peak)||peak<=0)throw Error('Invalid reconstruction');
 const scale=peak<=1.01?255:1;
 for(let i=0;i<N;i++)for(let k=0;k<3;k++)input.data[4*i+k]=filled[i+k*N]*scale;
 ctx.putImageData(input,0,0);
 original.drawImage(square,0,0,w,h);
 const image=original.getImageData(0,0,w,h).data;
 for(let i=0;i<mask.length;i++)if(mask[i])for(let k=0;k<3;k++)photo.data[i*4+k]=image[i*4+k];
 await net.release();
 postMessage({clean:photo.data},[photo.data.buffer])
}
