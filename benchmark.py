from pathlib import Path
import argparse
from scenes import street,coco,photo,detect,download
from engine import DEMO,generate,plan
from evaluate import MODELS,load_model,infer,report

def demo(root):
    for i,c in enumerate(['red','green','yellow']):
        folder=root/f'street-{i+1:02d}'
        generate(folder,*street(i,c),DEMO,'nearest','synthetic')
        for k in ['trees','frozen']: infer(folder,k,load_model('trees'))

def build(root,items,limit,variants,method,source):
    count=0
    for name,im,masks in items:
        accepted=False
        for v in range(variants):
            folder=root/f'{name}-v{v+1}'
            if (folder/'sequence.json').exists():
                accepted=True
                continue
            try:
                generate(folder,im,masks,plan(im,masks,v),method,source)
                accepted=True
            except ValueError as e: print(name,v,'skipped',e)
        if accepted:
            count+=1
            print('Prepared',count,name,flush=True)
            if count>=limit: break
    print('Source images accepted:',count)
    if not count: raise SystemExit('No eligible images. Check input paths, masks or detector.')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['demo','download','coco','photos','evaluate','report'])
    p.add_argument('--root',type=Path,default=Path('runs'))
    p.add_argument('--data',type=Path,default=Path('data'))
    p.add_argument('--limit',type=int,default=5)
    p.add_argument('--variants',type=int,choices=[1,2,3,4],default=3)
    p.add_argument('--masks',choices=['coco','sam'],default='coco')
    p.add_argument('--fill',choices=['opencv','nearest'],default='opencv')
    p.add_argument('--models',nargs='+',choices=list(MODELS),default=[])
    p.add_argument('--force',action='store_true')
    a=p.parse_args()
    root=a.root
    if a.action=='download': return download(a.data)
    if a.action=='demo': demo(root)
    if a.action=='coco': build(root,coco(a.data,a.masks=='sam'),a.limit,a.variants,a.fill,'COCO '+a.masks)
    if a.action=='photos':
        def photos():
            for path in sorted(a.data.iterdir()):
                if path.suffix.lower() in ['.jpg','.jpeg','.png','.webp']:
                    im=photo(path)
                    yield path.stem,im,detect(im)
        build(root,photos(),a.limit,a.variants,a.fill,'YOLO + SAM 2')
    folders=sorted(f.parent for f in root.glob('*/sequence.json'))
    if not folders: p.error('Generate sequences first')
    if a.action=='evaluate' and not a.models: p.error('Specify --models')
    for key in a.models:
        predict=None
        for folder in folders:
            if (folder/(key+'.json')).exists() and not a.force: continue
            print(key,folder,flush=True)
            if predict is None: predict=load_model(key)
            infer(folder,key,predict)
        del predict
    report(root,folders)

if __name__=='__main__': main()

