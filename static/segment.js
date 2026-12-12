let segmentWorker=null,automaticMask=null,detections=[],selectedBox=null,segmentBusy=false;
function busySegmentation(busy){
 segmentBusy=busy;
 for(const selector of ['#processPhoto','#clearShape','#undo','#targets','#autoSegment'])$(selector).disabled=busy;
 $('#cancelSegment').hidden=!busy;
 $('#outline').style.pointerEvents=busy?'none':'auto'
}
function clearDetection(){
 if(segmentWorker)segmentWorker.terminate();
 segmentWorker=null;detections=[];selectedBox=null;automaticMask=null;
 $('#targets').replaceChildren();$('#targetLabel').hidden=true;$('#segmentState').textContent='';
 busySegmentation(false)
}
function stopDetection(reason){
 clearDetection();$('#segmentState').textContent=reason;redraw(false)
}
function showSelection(mask){
 const preview=new ImageData(sourcePhoto.data.slice(),width,height);
 let count=0;
 mask.forEach((v,i)=>{
  if(!v)return;
  count++;
  const edge=!mask[i-1]||!mask[i+1]||!mask[i-width]||!mask[i+width];
  for(let k=0;k<3;k++){
   const j=4*i+k;
   preview.data[j]=edge?[57,255,206][k]:preview.data[j]*.68+[74,58,236][k]*.32
  }
 });
 ctxPhoto.putImageData(preview,0,0);
 $('#coverage').textContent='SAM 2.1 · '+(100*count/mask.length).toFixed(1)+'% selected';
 $('#editError').textContent='';
 return count
}
function automaticSelection(){
 clearDetection();pickMode(false);
 busySegmentation(true);
 $('#segmentState').textContent='Starting YOLO…';
 const url=URL.createObjectURL(new Blob([workerSource],{type:'text/javascript'}));
 try{
  const worker=segmentWorker=new Worker(url,{type:'module'});
  worker.onerror=event=>{if(worker===segmentWorker)stopDetection(event.message||'Worker unavailable. Try manual selection.')};
  worker.onmessage=({data})=>{
   if(worker!==segmentWorker)return;
   if(data.error){stopDetection(data.error+' You can still select manually.');return}
   if(data.message)$('#segmentState').textContent=data.message;
   if(data.boxes){
    detections=data.boxes;
    $('#targets').replaceChildren(...detections.map((box,i)=>new Option((i+1)+'. '+box.label+' · '+Math.round(box.score*100)+'%',i)));
    $('#targetLabel').hidden=false
   }
   if(data.mask){
    busySegmentation(false);
    const object=detections[data.index];
    const count=data.mask.reduce((a,b)=>a+b,0);
    if(count<Math.max(30,data.mask.length*.002)||count>data.mask.length*.75){
     automaticMask=null;selectedBox=null;vertices=[];redraw(false);
     $('#segmentState').textContent='Mask size outside the editable range. Choose another detection or draw manually.';return
    }
    vertices=[];automaticMask=data.mask;selectedBox=object;showSelection(automaticMask);
    $('#objectName').value=object.label;
    $('#originalColour').value=estimate(automaticMask);
    if($('#newColour').value===$('#originalColour').value)$('#newColour').value=$('#originalColour').value==='blue'?'green':'blue';
    $('#segmentState').textContent='YOLO detected '+detections.length+' object(s). Check the highlighted mask and estimated colour.';
    $('#undo').disabled=true
   }
  };
  worker.postMessage({photo:sourcePhoto})
 }catch(e){stopDetection(e.message)}finally{URL.revokeObjectURL(url)}
}
$('#autoSegment').onclick=automaticSelection;
$('#cancelSegment').onclick=()=>stopDetection('Automatic selection cancelled.');
$('#targets').onchange=e=>{
 if(!segmentWorker||segmentBusy)return;
 busySegmentation(true);segmentWorker.postMessage({index:Number(e.target.value)})
};
$('#editor').addEventListener('close',()=>{
 if(segmentBusy)stopDetection('Automatic selection cancelled.')
});
