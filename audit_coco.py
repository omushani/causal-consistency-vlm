"""Reproduce the published totals from archived predictions, without model downloads."""
import csv, hashlib, json, zipfile
from pathlib import Path
import numpy as np
from coco_eval import measure, PATHS

root=Path(__file__).resolve().parent/'docs'
models=['openai','laion']
names=['OpenAI CLIP','LAION CLIP']
keys=['CA','ES','CC','HR','Stability']
summary={}
samples=[]
scores=[]
for key in models:
    with zipfile.ZipFile(root/f'coco-{key}.zip') as z:
        assert z.testzip() is None
        meta=json.loads(z.read('summary.json'))
        rows=[json.loads(line) for line in z.read('observations.jsonl').splitlines()]
    ids=[(r['image'],r['annotation']) for r in rows]
    assert len(rows)==len(set(i for i,_ in ids))==1000
    assert hashlib.sha256(str(ids).encode()).hexdigest()==meta['sample_hash']
    assert meta['paths']==PATHS
    samples.append([(r['image'],r['annotation'],r['truth']) for r in rows])
    for r in rows:
        assert measure(r['truth'],r['predictions'])==r['metrics']
    for k,totals in meta['metrics'].items():
        assert np.sum([r['metrics'][k] for r in rows],axis=0).tolist()==totals
    scores.append(np.array([[r['metrics'][k][0]/r['metrics'][k][1] for k in keys] for r in rows]))
    meta['presence_before']=sum(r['predictions'][0][0]=='yes' for r in rows)
    meta['presence_after']=sum(r['predictions'][4][0]=='yes' for r in rows)
    meta['correct_removal_pairs']=sum(r['predictions'][0][0]=='yes' and r['predictions'][4][0]=='no' for r in rows)
    meta['categories']=len(set(r['category'] for r in rows))
    meta['colour_edits_correct']=sum(r['predictions'][i][1]==r['truth'][i] for r in rows for i in (1,2,3))
    summary[key]=meta
assert samples[0]==samples[1]
# Source photos are the sampling unit. Resample the same image IDs in both models.
rng=np.random.default_rng(753)
diff=scores[0]-scores[1]
draws=np.array([diff[rng.integers(0,len(diff),len(diff))].mean(0) for _ in range(2000)])
intervals=np.percentile(draws,[2.5,97.5],axis=0)
with (root/'benchmark.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['metric','OpenAI numerator','LAION numerator','denominator','OpenAI %','LAION %','OpenAI minus LAION (pp)','95% lower (pp)','95% upper (pp)'])
    for i,k in enumerate(keys):
        a,d=summary['openai']['metrics'][k]
        b,e=summary['laion']['metrics'][k]
        assert d==e
        writer.writerow([k,a,b,d,*[round(100*x,3) for x in [a/d,b/d,(a-b)/d,*intervals[:,i]]]])
(root/'benchmark.json').write_text(json.dumps(summary,indent=2))
print((root/'benchmark.csv').read_text())
for key,m in summary.items():print(key,list(m.items())[-5:])
