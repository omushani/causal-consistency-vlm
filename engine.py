from PIL import Image, ImageColor, ImageOps, ImageChops
import numpy as np
from scenes import COLORS
import json

def estimate_color(im,m):
    """Estimate a colour inside the mask, reducing boundary, glare and shadow bias."""
    from PIL import ImageFilter
    core=m.filter(ImageFilter.MinFilter(3))
    if np.count_nonzero(core)<.45*np.count_nonzero(m): core=m
    p=np.asarray(im)[np.asarray(core)>0].astype(np.float32)/255
    if not len(p): raise ValueError('Empty colour mask')
    high=p.max(axis=1)
    low=p.min(axis=1)
    delta=high-low
    r,g,b=p.T
    hue=np.select([r==high,g==high],[(g-b),(b-r)],default=r-g)/np.maximum(delta,1e-6)
    hue=(hue+np.select([r==high,g==high],[0,2],default=4))%6*60
    lum=p@np.array([.299,.587,.114],dtype=np.float32)
    chroma=(delta>.095)&(delta>.24*high)&(high>.17)
    bins=np.select([hue<15,hue<42,hue<72,hue<168,hue<257,hue<336],
                   [0,4,3,2,1,5],default=0)
    bins=np.where(chroma,bins,np.where(lum<.21,6,np.where(lum>.81,7,8)))
    weights=np.where(chroma,1.2+.8*delta,np.where((lum<.09)|(lum>.94),.35,1.))
    votes=np.bincount(bins,weights=weights,minlength=9)
    key=int(votes.argmax())
    # Reflective neutrals can span both extremes without a dominant hue.
    if chroma.mean()<.12 and lum.std()>.19 and (lum<.31).mean()>.12 and (lum>.65).mean()>.12:
        key=8
    return list(COLORS)[key],float(votes[key]/votes.sum())

def color(im,m):
    return estimate_color(im,m)[0]

def side(m):
    return 'left' if np.nonzero(np.asarray(m))[1].mean()<m.width/2 else 'right'

def erase(im,m,method):
    if method=='opencv':
        import cv2
        # Give the solver a narrow guard band, but composite only inside the true mask.
        pixels=np.array(im)
        matte=np.array(m)
        guard=cv2.dilate(matte,np.ones((3,3),np.uint8))
        if guard.all(): guard=matte
        telea=cv2.inpaint(pixels,guard,3,cv2.INPAINT_TELEA)
        ns=cv2.inpaint(pixels,guard,5,cv2.INPAINT_NS)
        blend=cv2.addWeighted(telea,.45,ns,.55,0)
        restored=Image.fromarray(cv2.bilateralFilter(blend,5,25,3))
    else:
        from scipy.ndimage import distance_transform_edt
        ix=distance_transform_edt(np.asarray(m)>0,return_distances=False,return_indices=True)
        restored=Image.fromarray(np.asarray(im)[tuple(ix)])
    return Image.composite(restored,im,m)

def shift(m,others):
    x,y,r,b=m.getbbox()
    sign=1 if side(m)=='left' else -1
    for dx in [round(sign*m.width*.72),round(m.width-x-r),-x if sign<0 else m.width-r,round(sign*m.width*.5)]:
        if x+dx<0 or r+dx>m.width: continue
        moved=Image.new('L',m.size)
        moved.paste(m,(dx,0))
        if side(moved)!=side(m) and not ImageChops.multiply(moved,others).getbbox():
            return dx
    raise ValueError('No free space across the centre')

def edit(im,m,op,method,others,donor=None):
    x,y,r,b=m.getbbox()
    arg={}
    updated=m
    if op=='replace':
        if donor is None: raise ValueError('A second category is required')
        label,mask=donor
        box=mask.getbbox()
        patch=im.crop(box)
        scale=min((r-x)/patch.width,(b-y)/patch.height)
        size=(max(1,round(patch.width*scale)),max(1,round(patch.height*scale)))
        alpha=mask.crop(box).resize(size,0)
        pos=(x+(r-x-size[0])//2,b-size[1])
        addition=Image.new('L',im.size)
        addition.paste(alpha,pos)
        if not addition.getbbox() or ImageChops.multiply(addition,others).getbbox():
            raise ValueError('Replacement collision')
        out=erase(im,m,method)
        out.paste(patch.resize(size),pos,alpha)
        arg={'donor':label,'position':pos,'size':size}
        return out,Image.new('L',im.size),arg,addition
    if op=='remove':
        out=erase(im,m,method)
        updated=Image.new('L',im.size)
    elif op=='recolor':
        hue='blue' if color(im,m)!='blue' else 'red'
        arg={'color':hue}
        rgb=np.array(ImageColor.getrgb(COLORS[hue]))
        shading=.72+.38*np.asarray(im.convert('L'))/255
        fill=Image.fromarray(np.clip(shading[:,:,None]*rgb,0,255).astype('uint8'))
        out=Image.composite(fill,im,m)
    elif op=='occlude':
        cover=m.copy()
        cover.paste(0,(x,(y+b)//2,r,b))
        out=Image.composite(Image.new('RGB',im.size,'#888888'),im,cover)
        updated=ImageChops.subtract(m,cover)
        arg={'covered':'upper half of box'}
    else:
        out=erase(im,m,method)
        patch=im.crop((x,y,r,b))
        alpha=m.crop((x,y,r,b))
        if op=='displace':
            dx=shift(m,others)
            arg={'dx':dx}
            x+=dx
        elif op=='shrink':
            size=(max(1,int((r-x)*.65)),max(1,int((b-y)*.65)))
            x+=(r-x-size[0])//2
            y=b-size[1]
            patch=patch.resize(size)
            alpha=alpha.resize(size,0)
            arg={'scale':.65}
        elif op=='flip':
            patch=ImageOps.mirror(patch)
            alpha=ImageOps.mirror(alpha)
        else: raise ValueError(op)
        updated=Image.new('L',im.size)
        updated.paste(alpha,(x,y))
        if ImageChops.multiply(updated,others).getbbox(): raise ValueError('Collision')
        out.paste(patch,(x,y),alpha)
    return out,updated,arg,None

def plan(im,masks,variant):
    valid=sorted((k for k,m in masks.items() if .008<np.mean(np.asarray(m)>0)<.48),
                 key=lambda k:-np.count_nonzero(np.asarray(masks[k])))
    if not valid: raise ValueError('No suitable target')
    target=valid[variant%len(valid)]
    control=next((k for k in valid if k!=target and not ImageChops.multiply(masks[k],masks[target]).getbbox()),None)
    questions=[('presence',target),('color',target)]
    if control: questions.append(('presence',control))
    def action(op): return (op,target)
    if variant==3:
        if not control: raise ValueError('Replacement requires two separate categories')
        ops=['shrink','recolor','replace']
    elif variant%3==0: ops=['recolor','occlude','remove']
    elif variant%3==1: ops=['shrink','recolor','remove']
    else: ops=['flip','recolor','remove']
    if variant==0:
        try:
            shift(masks[target],union(im,masks,target))
            ops[1]='displace'
            questions.append(('side',target))
        except ValueError: pass
    return questions,list(map(action,ops))

def union(im,masks,exclude):
    result=Image.new('L',im.size)
    for key,m in masks.items():
        if key!=exclude: result=ImageChops.lighter(result,m)
    return result

DEMO=([('presence','umbrella'),('color','car'),('side','person')],
      [('remove','umbrella'),('recolor','car'),('displace','person')])

def qa(im,masks,questions):
    answers={}
    for kind,name in questions:
        m=masks[name]
        if kind=='presence':
            answers[f'Is there a {name} in the image?' if name[0] not in 'aeiou' else f'Is there an {name} in the image?']='yes' if m.getbbox() else 'no'
        elif kind=='color':
            answers[f'What color is the {name}?']=color(im,m) if m.getbbox() else 'absent'
        else:
            answers[f'Which side is the {name} on, left or right?']=side(m) if m.getbbox() else 'absent'
    return answers

def generate(folder,im,masks,script,method,source):
    folder.mkdir(parents=True,exist_ok=True)
    questions,ops=script
    masks=masks.copy()
    frames=[]
    for i,(op,name) in enumerate([('original','')]+ops):
        prev=im
        args={}
        allowed=Image.new('L',im.size)
        if i:
            old=masks[name]
            donor=None
            if op=='replace':
                label=next(k for kind,k in questions if k!=name)
                donor=(label,masks[label])
            im,new,args,addition=edit(im,old,op,method,union(im,masks,name),donor)
            masks[name]=new
            allowed=ImageChops.lighter(old,new)
            if addition is not None:
                masks[label]=ImageChops.lighter(masks[label],addition)
                allowed=ImageChops.lighter(allowed,addition)
        diff=Image.fromarray((np.any(np.asarray(prev)!=np.asarray(im),axis=2)*255).astype('uint8'))
        if i and not diff.getbbox(): raise ValueError('Empty intervention')
        if ImageChops.subtract(diff,allowed).getbbox(): raise AssertionError('Context changed')
        im.save(folder/f'{i}.png')
        allowed.save(folder/f'{i}-mask.png')
        diff.save(folder/f'{i}-diff.png')
        for key in {q[1] for q in questions}: masks[key].save(folder/f'{i}-{key.replace(" ","_")}.png')
        frames.append(dict(step=i,operation=op,target=name,parameters=args,changed=int(np.count_nonzero(diff)),
                           answers=qa(im,masks,questions)))
    manifest=dict(source=source,method=method,size=im.size,frames=frames)
    (folder/'sequence.json').write_text(json.dumps(manifest,indent=2))
    return manifest

