const $=s=>document.querySelector(s), base='/files/'+encodeURIComponent(run)+'/';
let index=0,timer,pts=[],img=new Image();
const labels={CA:'Counterfactual accuracy',ES:'Evidence sensitivity',CC:'Causal consistency',HR:'Hallucination rate proxy'};
const pct=v=>v&&v[1]?Math.round(100*v[0]/v[1])+'%':'—';
function pick(i){index=i;paint()}
function splitFrame(){
 const x=$('#wipe').value;
 $('#before').style.clipPath='inset(0 '+(100-x)+'% 0 0)';
 $('#divider').style.left=x+'%';
}
document.addEventListener('keydown',e=>{
 if($('dialog[open]')||/INPUT|SELECT|TEXTAREA/.test(e.target.tagName))return;
 if(['ArrowRight','ArrowLeft'].includes(e.key)){
   if(timer)play();
   pick((index+(e.key==='ArrowRight'?1:-1)+seq.frames.length)%seq.frames.length)
 }
});
function play(){
 if(timer){clearInterval(timer);timer=null;$('#play').textContent='▶ Play sequence';return}
 pick(0);$('#play').textContent='Ⅱ Pause';
 timer=setInterval(()=>{pick(index+1);if(index===seq.frames.length-1)play()},1400)
}
function paint(){
 const key=$('#model').value,res=results[key],f=seq.frames[index];
 if(typeof saveLink==='function')saveLink();
 $('#step').textContent='0'+index+'   '+f.operation[0].toUpperCase()+f.operation.slice(1)+' '+f.target;
 const view=$('#view'), compare=index>0&&view.value==='compare';
 $('#prevOption').disabled=index===0;
 if(!index&&view.value==='compare')view.value='';
 for(const el of ['#before','#divider','#wipe'])$(el).hidden=!compare;
 if(compare){$('#before').src=base+(index-1)+'.png';splitFrame()}
 $('#hero').src=base+index+(compare?'':view.value)+'.png';
 $('#hero').alt='Step '+index+' '+f.operation+' '+f.target;
 $('#pixels').textContent=index?f.changed.toLocaleString()+' pixels changed · '+(100*f.changed/seq.size[0]/seq.size[1]).toFixed(2)+'% of frame':'Original image · no edits';
 document.querySelectorAll('.strip button').forEach((b,i)=>b.classList.toggle('active',index===i));
 $('#metrics').innerHTML=Object.entries(labels).map(([k,label])=>{
 const v=res?.metrics[k];return '<article><div>'+label+'</div><b>'+pct(v)+'</b> <small>'+k+' &nbsp; '+(v?v.join(' / '):'')+'</small></article>'}).join('');
 const rows=res?.rows.filter(r=>r.step===index)||[];
 $('#count').textContent=res?rows.filter(r=>r.correct).length+' / '+rows.length+' correct':'Reference';
 $('#answers').replaceChildren();
 Object.entries(f.answers).forEach(([q,a],i)=>{
 const r=rows[i],box=document.createElement('div');box.className='answer';
 box.innerHTML='<small></small><h3></h3><div>Expected <b></b> &nbsp; Predicted <b></b></div>';
 box.querySelector('small').textContent='Q'+(i+1)+'  /  '+(!index?'Baseline':seq.frames[index-1].answers[q]===a?'Should stay':'Should change');
 box.querySelector('h3').textContent=q;
 const bs=box.querySelectorAll('b');bs[0].textContent=a;bs[1].textContent=r?r.raw||'(empty)':'—';
 bs[1].className=r?r.correct?'good':'bad':'';
 $('#answers').append(box)
 });
 $('#csv').hidden=!res;$('#csv').href=base+key+'.csv';
 if(key==='custom'||key==='clip'){$('#csv').href=csvURL(res.rows);$('#csv').download='my-scores.csv'}
 $('#compare').replaceChildren();
 if(res){
 const table=document.createElement('table'),names=Object.keys(res.metrics);
 const add=vals=>{let tr=table.insertRow();vals.forEach(v=>tr.insertCell().textContent=v)};
 add(['Evaluator',...names]);Object.values(results).forEach(r=>add([r.model,...names.map(n=>pct(r.metrics[n]))]));
 $('#compare').append(table)
 }
}
function csvURL(rows){
 const keys=Object.keys(rows[0]);
 const lines=rows.map(row=>keys.map(k=>'"'+String(row[k]??'').replaceAll('"','""')+'"').join(','));
 return 'data:text/csv;charset=utf-8,'+encodeURIComponent([keys.join(','),...lines].join('\r\n'))
}
function templateCSV(){
 const a=document.createElement('a');
 a.href=csvURL(seq.frames.flatMap(f=>Object.keys(f.answers).map((q,i)=>({step:f.step,question:i+1,prediction:'answer'}))));
 a.download='predictions.csv';a.click()
}
async function importCSV(input,id='custom',title='My predictions'){
 try{
  if(!input.files.length)return;
  if(input.files[0].size>65536)throw Error('Choose a template under 64 KB.');
  const lines=(await input.files[0].text()).trim().replaceAll('"','').toLowerCase().split(/\r?\n/);
  if(lines.shift()!=='step,question,prediction')throw Error('Use the downloaded template with its original header.');
  const rows=[],prev={},metrics={CA:[0,0],ES:[0,0],CC:[0,0],HR:[0,0],Stability:[0,0],Invalid:[0,0]};
  function add(k,v){metrics[k][0]+=Number(v);metrics[k][1]++}
  for(const f of seq.frames){
   Object.entries(f.answers).forEach(([question,expected],i)=>{
    const cols=(lines.shift()||'').split(',').map(v=>v.trim());
    const raw=cols[2]||'', answer=raw.replace('grey','gray');
    const choices=question.startsWith('Is')?'yes no':question.startsWith('Which')?'left right absent':'red green blue yellow orange purple black white gray absent';
    if(cols.length!==3||cols[0]!==String(f.step)||cols[1]!==String(i+1)||!choices.split(' ').includes(answer))throw Error('Check step '+f.step+', Q'+(i+1)+'. Allowed answers: '+choices);
    const correct=answer===expected, old=prev[question];
    const row={step:f.step,question,expected,raw,answer,correct};
    add('CA',correct);add('HR',!correct&&!['no','absent'].includes(answer));add('Invalid',0);
    if(old){
     add('CC',old.correct&&correct);
     if(old.expected!==expected)add('ES',old.answer!==answer);
     else add('Stability',old.correct&&correct)
    }
    prev[question]=row;rows.push(row)
   })
  }
  if(lines.length)throw Error('Remove extra rows from the CSV.');
  results[id]={model:title,rows,metrics};
  if(!Array.from($('#model').options).some(o=>o.value===id))$('#model').add(new Option(title,id));
  $('#model').value=id;paint();$('#notice').textContent=rows.length+' predictions scored locally.'
 }catch(e){$('#notice').textContent=e.message}
 finally{input.value=''}
}
$('#upload form')?.addEventListener('submit',e=>{
 const f=e.currentTarget;
 if(!f.elements.auto.checked&&(pts.length<3||f.elements.variant.value==='3')){
  e.preventDefault();$('#feedback').textContent=pts.length<3?'Mark at least three outline points or choose automatic detection.':'Replacement needs automatic detection and two objects.'
 }
});
function preview(el){
 if(!el.files[0])return;
 img.onload=()=>{pts=[];$('#canvas').height=500*img.height/img.width;draw()};
 img.src=URL.createObjectURL(el.files[0])
}
function draw(){
 const c=$('#canvas'),ctx=c.getContext('2d');
 if(!img.naturalWidth)return;
 ctx.drawImage(img,0,0,c.width,c.height);ctx.beginPath();
 pts.forEach(([x,y])=>ctx.lineTo(x*c.width,y*c.height));
 ctx.closePath();ctx.strokeStyle='#14fdd7';ctx.lineWidth=2;ctx.stroke();ctx.fillStyle='#14fdd750';ctx.fill();
 pts.forEach(([x,y])=>ctx.fillRect(x*c.width-3,y*c.height-3,6,6));
 $('[name=points]').value=JSON.stringify(pts)
}
$('#canvas').onclick=e=>{const b=e.target.getBoundingClientRect();pts.push([(e.clientX-b.x)/b.width,(e.clientY-b.y)/b.height]);draw()};
paint()

