"""Predict fourth single tap given 0..3 prior panels, on held-out song families within train."""
from audio_probe import records, Path, json, hashlib, out, defaultdict
from inspect_library import inspect
from motifs import probe
from collections import Counter
import numpy as np
def extract():
    buckets=defaultdict(list)
    for rs in records():
        for r in rs:
            res=inspect({'path':r['chart_path']})
            assert res
            _,f,_,_,hz,_=res
            times=sorted(f)
            fold=int(hashlib.sha256(r['group_id'].encode()).hexdigest(),16)%5
            for a,b,c,d in zip(times,times[1:],times[2:],times[3:]):
                gaps=(b-a,c-b,d-c)
                if max(gaps)>hz*.2 or max(gaps)-min(gaps)>2: continue
                w=(a,b,c,d)
                if any(len(f[t])!=1 or f[t][0][1] for t in w): continue
                buckets[r['track']+'_'+r['difficulty_slot']].append([fold,*[f[t][0][0] for t in w]])
    return buckets
def score(bucket):
    x=np.asarray(bucket)
    masks={k:np.array([probe(tuple(row[1:]))[j] for row in bucket]) for k,j in [('line4',0),('square4',1),('lr4',3)]}
    masks['all']=np.ones(len(x),bool)
    prob=np.zeros((len(x),4,16))
    for fold in range(5):
        test=x[:,0]==fold
        prior=np.full((test.sum(),16),1/16)
        ctx=np.zeros(len(x),int)
        for n in range(4):
            if n: ctx=ctx*16+x[:,4-n]
            count=np.bincount(ctx[~test]*16+x[~test,4],minlength=16**(n+1)).reshape(-1,16)[ctx[test]]
            prior=(count+16*prior)/(count.sum(1,keepdims=True)+16)
            prob[test,n]=prior
    report={}
    for k,mask in masks.items():
        if not mask.any(): continue
        pr=prob[mask]
        targets=x[mask,4]
        report[k]=dict(n=int(mask.sum()),top1=(pr.argmax(2)==targets[:,None]).mean(0).tolist(),bits=(-np.log2(pr[np.arange(len(pr)),:,targets])).mean(0).tolist())
    predicted=prob.argmax(2)
    report['line_top1_counts']=[sum(probe(tuple(row[1:4])+(p,))[0] for row,p in zip(bucket,col)) for col in predicted.T]
    return report
if __name__=='__main__':
    result={k:score(b) for k,b in extract().items()}
    (out/'continuation.json').write_text(json.dumps(result,indent=2))
    print(result['tap_EXT'])
