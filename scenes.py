"""Controlled raster stimuli with known instance masks, plus real scene readers."""
from PIL import Image, ImageDraw, ImageOps
from pathlib import Path
import numpy as np
import random, json, functools

COLORS = dict(red='#e43d36', blue='#2265e8', green='#15965c', yellow='#f7bb22',
              orange='#f47824', purple='#954bc7', black='#171b22', white='#efeeee', gray='#858585')

def street(seed=0, car='red', umbrella=True, right=True):
    rng=random.Random(seed)
    im=Image.new('RGB',(640,360),'#b9e2f3')
    d=ImageDraw.Draw(im)
    d.ellipse((466,25,538,97),'#ffdc87')
    for x,y in [(55,43),(285,66),(542,90)]:
        for i in range(3):
            d.ellipse((x+i*19,y-(i%2)*9,x+i*19+40,y+22),'#ecf7fa')
    for x in range(-8,640,65):
        y=rng.randrange(104,183)
        d.rectangle((x,y,x+64,230),rng.choice(['#9ebec9','#98b7c5','#8eaeba']))
        for j in range(y+10,218,21):
            for k in range(x+8,x+54,16): d.rectangle((k,j,k+8,j+11),'#cce2e5')
    d.rectangle((0,207,640,260),'#d4d8d3')
    d.rectangle((0,254,640,360),'#465466')
    for i in range(0,640,91): d.rectangle((i,331,i+54,337),'#d1dbdc')
    masks={}
    def layer(name,dx):
        obj=Image.new('RGBA',im.size)
        def finish():
            shifted=Image.new('RGBA',im.size)
            shifted.paste(obj,(dx,0))
            masks[name]=shifted.getchannel('A')
            im.paste(shifted,(0,0),masks[name])
        return ImageDraw.Draw(obj),finish
    if umbrella:
        p,end=layer('umbrella',rng.randint(-18,18))
        p.line((105,91,105,224),'#3c3444',6)
        p.arc((84,211,108,236),0,180,'#3c3444',5)
        p.pieslice((31,78,179,211),180,360,'#8141b7')
        p.pieslice((65,78,145,211),180,360,'#b271df')
        for x in [31,80,129]: p.pieslice((x,134,x+49,156),0,180,'#8139b8')
        end()
    p,end=layer('car',rng.randint(-12,12))
    c=COLORS[car]
    p.polygon([(232,234),(270,185),(368,185),(407,232)],c)
    p.polygon([(252,225),(278,193),(311,193),(311,225)],'#25344b')
    p.polygon([(320,193),(363,193),(389,225),(320,225)],'#25344b')
    p.rounded_rectangle((205,228,448,286),15,c)
    p.rounded_rectangle((423,239,445,251),4,'#ffe898')
    for x in [257,397]:
        p.ellipse((x-23,262,x+23,308),'#192233')
        p.ellipse((x-11,274,x+11,296),'#d3d5dd')
    end()
    p,end=layer('person',(0 if right else -460)+rng.randint(-14,14))
    p.line((545,201,531,264),'#183455',14)
    p.line((547,201,562,264),'#183455',14)
    p.line((515,199,540,152,576,195),'#ec9037',12)
    p.rounded_rectangle((525,145,565,211),10,'#f9b738')
    p.ellipse((527,106,562,144),'#94523d')
    p.pieslice((525,102,563,133),180,360,'#2e2431')
    end()
    return im,masks

def photo(path):
    with Image.open(path) as src:
        im=ImageOps.exif_transpose(src).convert('RGB')
        im.thumbnail((800,800))
        return im

@functools.lru_cache(1)
def detectors():
    from ultralytics import YOLO, SAM
    return YOLO('yolo11n.pt'),SAM('sam2_t.pt')

def detect(im):
    yolo,sam=detectors()
    result=yolo.predict(im,conf=.35,verbose=False)[0]
    objects={}
    for b in result.boxes:
        name=result.names[int(b.cls.item())]
        box=b.xyxy[0].cpu().tolist()
        seg=sam.predict(im,bboxes=[box],verbose=False)[0]
        if seg.masks is None: continue
        m=Image.fromarray((seg.masks.data[0].cpu().numpy()>.5).astype('uint8')*255).resize(im.size,0)
        if m.getbbox(): objects[name]=Image.fromarray(np.maximum(np.asarray(objects.get(name,m)),np.asarray(m)))
    return objects

def coco(root, use_detector=False):
    root=Path(root)
    data=json.loads((root/'annotations/instances_val2017.json').read_text())
    labels={c['id']:c['name'] for c in data['categories']}
    groups={}
    for a in data['annotations']:
        groups.setdefault(a['image_id'],[]).append(a)
    for record in sorted(data['images'],key=lambda r:r['id']):
        path=root/'val2017'/record['file_name']
        if not path.exists(): continue
        im=photo(path)
        if use_detector:
            yield path.stem,im,detect(im)
            continue
        masks={}
        skip=set()
        for a in groups.get(record['id'],[]):
            name=labels[a['category_id']]
            if a['iscrowd'] or not isinstance(a['segmentation'],list):
                skip.add(name)
                continue
            m=masks.setdefault(name,Image.new('L',(record['width'],record['height'])))
            for poly in a['segmentation']:
                ImageDraw.Draw(m).polygon(poly,fill=255)
        yield path.stem,im,{k:v.resize(im.size,0) for k,v in masks.items() if k not in skip}

def download(root):
    from urllib.request import urlretrieve
    from zipfile import ZipFile
    import shutil
    root=Path(root)
    root.mkdir(parents=True,exist_ok=True)
    for key,folder in [('annotations/annotations_trainval2017','annotations'),('zips/val2017','val2017')]:
        archive=root/(folder+'.zip')
        if not archive.exists():
            print('Downloading',key,flush=True)
            partial=archive.with_suffix('.part')
            from urllib.error import URLError
            for url in ['https://s3.amazonaws.com/images.cocodataset.org/'+key+'.zip',
                        'https://images.cocodataset.org/'+key+'.zip',
                        'https://huggingface.co/datasets/pcuenq/coco-2017-mirror/resolve/main/'+key.split('/')[-1]+'.zip']:
                try:
                    urlretrieve(url,partial)
                    if __import__('zipfile').is_zipfile(partial): break
                except (URLError,OSError) as e:
                    print('Download failed:',e,flush=True)
            else: raise RuntimeError('COCO archives unavailable')
            if not __import__('zipfile').is_zipfile(partial):
                raise ValueError('Invalid download. Supply extracted COCO files manually.')
            partial.replace(archive)
        with ZipFile(archive) as z:
            for info in z.infolist():
                if info.filename=='annotations/instances_val2017.json' or (info.filename.startswith('val2017/') and info.filename.endswith('.jpg')):
                    out=root/folder/Path(info.filename).name
                    out.parent.mkdir(exist_ok=True)
                    with z.open(info) as src,out.open('wb') as dst: shutil.copyfileobj(src,dst)

