"""Models see only the current image and question. Scoring is a separate pass."""
import re, json, csv, functools
from PIL import Image
import numpy as np
from scenes import street,COLORS

MODELS={'smol256':'HuggingFaceTB/SmolVLM-256M-Instruct',
        'smol500':'HuggingFaceTB/SmolVLM-500M-Instruct','blip':'Salesforce/blip-vqa-base'}

def features(im):
    return np.asarray(im.resize((32,18))).flatten()

@functools.lru_cache(1)
def train():
    from sklearn.ensemble import ExtraTreesClassifier
    X,Y=[],[]
    for seed in range(100,260):
        hue=['red','blue','yellow','green'][seed%4]
        umbrella=bool(seed&4)
        right=bool(seed&8)
        X.append(features(street(seed,hue,umbrella,right)[0]))
        Y.append(['yes' if umbrella else 'no',hue,'right' if right else 'left'])
    return ExtraTreesClassifier(n_estimators=64,random_state=42).fit(X,Y)

def load_model(key):
    if key=='trees':
        clf=train()
        def predict(im,q):
            idx=next(i for i,n in enumerate(('umbrella','car','person')) if n in q)
            return str(clf.predict([features(im)])[0,idx])
        return predict
    import torch
    from transformers import AutoProcessor,AutoModelForImageTextToText,BlipForQuestionAnswering
    device='cuda' if torch.cuda.is_available() else 'cpu'
    name=MODELS[key]
    processor=AutoProcessor.from_pretrained(name)
    cls=BlipForQuestionAnswering if key=='blip' else AutoModelForImageTextToText
    model=cls.from_pretrained(name,torch_dtype=torch.float16 if device=='cuda' else torch.float32).to(device).eval()
    @torch.inference_mode()
    def answer(im,q):
        prompt=q
        if key!='blip':
            options='yes or no' if q.startswith('Is') else ('left, right or absent' if q.startswith('Which') else ', '.join(COLORS)+' or absent')
            msg=[dict(role='user',content=[dict(type='image'),dict(type='text',text=q+' Answer with one word: '+options+'.')])]
            prompt=processor.apply_chat_template(msg,add_generation_prompt=True)
        inputs=processor(text=prompt,images=im if key=='blip' else [im],return_tensors='pt')
        batch={k:v.to(device=device,dtype=model.dtype if v.is_floating_point() else v.dtype) for k,v in inputs.items()}
        ids=model.generate(**batch,max_new_tokens=12,do_sample=False)
        if key!='blip': ids=ids[:,batch['input_ids'].shape[1]:]
        return processor.batch_decode(ids,skip_special_tokens=True)[0].strip()
    return answer

def normalize(raw,q):
    vocab=['yes','no'] if q.startswith('Is') else (['left','right','absent'] if q.startswith('Which') else list(COLORS)+['absent'])
    words=re.findall('[a-z]+',raw.lower().replace('grey','gray'))
    return words[0] if len(words)==1 and words[0] in vocab else '?'

def score(sequence,outputs):
    rows=[]
    prev={}
    if len(outputs)!=len(sequence['frames']): raise ValueError('Missing frame')
    for frame,pred in zip(sequence['frames'],outputs):
        for q,truth in frame['answers'].items():
            raw=pred[q]
            ans=normalize(raw,q)
            row=dict(step=frame['step'],question=q,expected=truth,raw=raw,answer=ans,correct=int(ans==truth),
                     unsupported=int(ans!='?' and ans!=truth and ans not in ('no','absent')),
                     invalid=int(ans=='?'),required=None,changed=None,consistent=None)
            if q in prev:
                old=prev[q]
                row.update(required=int(old['expected']!=truth),
                           changed=int('?' not in (ans,old['answer']) and old['answer']!=ans),
                           consistent=int(old['correct'] and row['correct']))
            prev[q]=row
            rows.append(row)
    return rows

def counts(rows):
    groups={'CA':[],'ES':[],'CC':[],'HR':[],'Stability':[],'Invalid':[]}
    for r in rows:
        for name,k in [('CA','correct'),('HR','unsupported'),('Invalid','invalid')]: groups[name].append(r[k])
        if r['required'] is not None:
            groups['CC'].append(r['consistent'])
            if r['required']: groups['ES'].append(r['changed'])
            else: groups['Stability'].append(int(not r['changed'] and r['consistent']))
    return {k:[sum(v),len(v)] for k,v in groups.items()}

def save(folder,key,sequence,outputs):
    rows=score(sequence,outputs)
    result=dict(model=MODELS.get(key,key),metrics=counts(rows),rows=rows)
    tmp=folder/(key+'.tmp')
    tmp.write_text(json.dumps(result,indent=2))
    tmp.replace(folder/(key+'.json'))
    with (folder/(key+'.csv')).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return result

def infer(folder,key,predict):
    seq=json.loads((folder/'sequence.json').read_text())
    if key in ['trees','frozen'] and seq['source']!='synthetic': raise ValueError('Street baselines require synthetic data')
    outputs=[]
    for f in seq['frames']:
        with Image.open(folder/(str(f['step'])+'.png')) as im:
            outputs.append(outputs[0].copy() if key=='frozen' and outputs else
                           {q:predict(im,q) for q in f['answers']})
    return save(folder,key,seq,outputs)

def report(root,folders):
    totals={}
    for folder in folders:
        for file in folder.glob('*.json'):
            if file.stem=='sequence': continue
            result=json.loads(file.read_text())
            group=totals.setdefault(result['model'],{})
            for k,(n,d) in result['metrics'].items():
                a,b=group.get(k,(0,0))
                group[k]=(a+n,b+d)
    with (root/'summary.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['model','metric','numerator','denominator','score'])
        for name,metrics in totals.items():
            print(name)
            for k,(n,d) in metrics.items():
                value=round(n/d,5) if d else 'NA'
                print(' ',k,value,'(%s/%s)'%(n,d))
                w.writerow([name,k,n,d,value])

