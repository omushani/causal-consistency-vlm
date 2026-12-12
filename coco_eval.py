"""Batched validation of paired CLIP models on sequential COCO edits."""
import argparse, json, random, csv, hashlib
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from PIL import Image, ImageDraw, ImageColor
from engine import estimate_color, erase
from scenes import COLORS, download
from evaluate import score, counts

MODELS={'openai':'openai/clip-vit-base-patch32','laion':'laion/CLIP-ViT-B-32-laion2B-s34B-b79K'}
SEED=753
def sources(root,limit):
    meta=json.loads((root/'annotations/instances_val2017.json').read_text())
    labels={c['id']:c['name'] for c in meta['categories']}
    groups=defaultdict(list)
    for a in meta['annotations']: groups[a['image_id']].append(a)
    images=sorted(meta['images'],key=lambda i:i['id'])
    random.Random(SEED).shuffle(images)
    accepted=0
    for rec in images:
        anns=groups[rec['id']]
        freq=Counter(a['category_id'] for a in anns)
        size=(rec['width'],rec['height'])
        for ann in sorted(anns,key=lambda a:-a['area']):
            if ann['iscrowd'] or freq[ann['category_id']]!=1: continue
            if not .015<=ann['area']/(size[0]*size[1])<=.32: continue
            m=Image.new('L',size)
            for poly in ann['segmentation']: ImageDraw.Draw(m).polygon(poly,fill=255)
            with Image.open(root/'val2017'/rec['file_name']) as f: im=f.convert('RGB')
            im.thumbnail((448,448))
            m=m.resize(im.size,0)
            if not m.getbbox(): continue
            label,share=estimate_color(im,m)
            yield rec['id'],ann['id'],labels[ann['category_id']],im,m,label,share
            accepted+=1
            if accepted>=limit:return
            break
    raise RuntimeError(f'Only {accepted} eligible images')

def states(im,m,label,fill='opencv'):
    # Three cyclic paths through a common set of states. Retain the original texture.
    hues=[c for c in ('red','blue','green','purple') if c!=label][:3]
    images=[im]
    cur=im
    matte=np.asarray(m)>0
    shading=.72+.38*np.asarray(im.convert('L'))/255
    for c in hues:
        rgb=np.array(ImageColor.getrgb(COLORS[c]))
        tint=Image.fromarray(np.clip(shading[:,:,None]*rgb,0,255).astype('uint8'))
        cur=Image.composite(tint,cur,m)
        images.append(cur)
    images.append(erase(cur,m,fill))
    for changed in images[1:]:
        delta=np.any(np.asarray(changed)!=np.asarray(im),axis=2)
        if delta[~matte].any() or not delta.any():raise ValueError('Edit integrity check failed')
    return images,[label,*hues,'absent']

PATHS=[[0,1,2,4],[0,2,3,4],[0,3,1,4]]
def measure(truth,preds):
    rows=[]
    for path in PATHS:
        frames=[dict(step=j,answers={'Is it present?':'no' if k==4 else 'yes','What color?':truth[k]}) for j,k in enumerate(path)]
        outputs=[{'Is it present?':preds[k][0],'What color?':preds[k][1]} for k in path]
        rows.extend(score({'frames':frames},outputs))
    return counts(rows)

def run(root,out,limit,key):
    import torch, transformers, cv2
    from transformers import CLIPModel,CLIPProcessor
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    if not (root/'annotations/instances_val2017.json').exists() or len(list((root/'val2017').glob('*.jpg')))<5000:
        download(root)
    model_id=MODELS[key]
    print('Loading',model_id,flush=True)
    processor=CLIPProcessor.from_pretrained(model_id,use_fast=False)
    model=CLIPModel.from_pretrained(model_id).eval()
    print('Model ready',model.config._commit_hash,flush=True)
    cache={}
    def classify(batch):
        pixels=processor(images=[im for s in batch for im in s[-2]],return_tensors='pt')['pixel_values']
        embeddings=torch.nn.functional.normalize(model.get_image_features(pixel_values=pixels),dim=-1)
        for s,features in zip(batch,embeddings.split(5)):
            image_id,ann_id,name,share,_,truth=s
            if name not in cache:
                prompts=['a photo showing the '+name,'a scene without the '+name]+['a photo of a '+c+' '+name for c in COLORS]
                enc=processor(text=prompts,padding=True,return_tensors='pt')
                cache[name]=torch.nn.functional.normalize(model.get_text_features(**enc),dim=-1)
            scores=features@cache[name].T
            preds=[['yes',list(COLORS)[int(v[2:].argmax())]] if v[0]>v[1] else ['no','absent'] for v in scores]
            yield dict(image=image_id,annotation=ann_id,category=name,share=round(share,5),truth=truth,predictions=preds,metrics=measure(truth,preds))
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    with torch.inference_mode(), (out/'observations.jsonl').open('w') as log:
        batch=[]
        for iid,aid,name,im,m,orig,share in sources(root,limit):
            batch.append((iid,aid,name,share,*states(im,m,orig)))
            if len(batch)==4 or len(rows)+len(batch)==limit:
                for row in classify(batch):
                    rows.append(row);log.write(json.dumps(row)+'\n')
                batch.clear()
                if len(rows)%100==0 or len(rows)==4:print('Evaluated',len(rows),flush=True)
    assert len(set(r['image'] for r in rows))==limit
    totals={k:np.sum([r['metrics'][k] for r in rows],axis=0).tolist() for k in rows[0]['metrics']}
    summary=dict(model=model_id,revision=model.config._commit_hash,images=limit,paths=PATHS,trajectories=3*limit,
                 seed=SEED,unique_states=limit*5,metrics=totals,low_colour_support=sum(r['share']<.5 for r in rows),
                 sample_hash=hashlib.sha256(str([(r['image'],r['annotation']) for r in rows]).encode()).hexdigest(),
                 torch=torch.__version__,transformers=transformers.__version__,opencv=cv2.__version__)
    print('COCO_RESULT '+json.dumps(summary),flush=True)
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    with (out/'scores.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['metric','numerator','denominator','ratio'])
        for k,(n,d) in totals.items():w.writerow([k,n,d,n/d if d else ''])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',choices=MODELS,default='openai')
    p.add_argument('--limit',type=int,default=1000)
    p.add_argument('--data',type=Path,default=Path('data'))
    a=p.parse_args()
    run(a.data,Path('results')/a.model,a.limit,a.model)
