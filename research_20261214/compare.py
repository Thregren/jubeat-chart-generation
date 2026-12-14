"""Small diagnostic on audio-level planning, no chart generation or saved models."""
from pathlib import Path
from collections import defaultdict
import json,hashlib
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import ExtraTreesRegressor
out=Path(__file__).resolve().parent
def evaluate(rows,folds):
    bpm=np.array([i['bpm'] for i in rows])
    audio=np.asarray([i['x'] for i in rows])
    y=np.array([i['levels'] for i in rows])
    g=np.array([i['group'] for i in rows])
    assert np.isfinite(audio).all() and np.isfinite(bpm).all()
    f=np.array([folds[i] for i in g])
    x={'median':None,'tempo':bpm[:,None],'audio':audio,'both':np.c_[audio,bpm]}
    pred={k:np.full_like(y,np.nan) for k in x}
    for j in range(5):
        test=f==j
        for k,v in x.items():
            if v is None: pred[k][test]=np.median(y[~test],axis=0)
            else:
                reg=ExtraTreesRegressor(n_estimators=120,min_samples_leaf=8,random_state=20261214,n_jobs=2)
                pred[k][test]=reg.fit(v[~test],y[~test]).predict(v[test])
    avg=y.mean(1)
    err={k:abs(y-p) for k,p in pred.items()}
    report=dict(n=len(y),groups=len(set(g)),fold_n=np.bincount(f).tolist(),feature_n=audio.shape[1],bpm_corr=float(spearmanr(bpm,avg).statistic))
    for k,p in pred.items():
        assert np.isfinite(p).all()
        report[k]=dict(mae=err[k].mean(0).tolist(),mean=float(err[k].mean()),corr=None if k=='median' else float(spearmanr(p.mean(1),avg).statistic))
    rng=np.random.default_rng(20261214)
    _,idx=np.unique(g,return_inverse=True)
    sizes=np.bincount(idx)
    samples=rng.integers(len(sizes),size=(2000,len(sizes)))
    for left,right in [('tempo','audio'),('tempo','both'),('median','audio'),('audio','both')]:
        delta=(err[left]-err[right]).mean(1)
        total=np.bincount(idx,weights=delta)
        boot=total[samples].sum(1)/sizes[samples].sum(1)
        report[left+'_minus_'+right]=[float(delta.mean()),*np.percentile(boot,[2.5,97.5]).tolist()]
    bl,bh=np.percentile(bpm,[25,75])
    yl,yh=np.percentile(avg,[25,75])
    report['quartiles']=[bl,bh,yl,yh]
    # Supplemental diagnostics added before fitting. Quartiles depend on the complete train subset.
    ends=(avg<=yl)|(avg>=yh)
    for k,p in pred.items():
        report[k]['extremes_auc']=float(roc_auc_score(avg[ends]>=yh,p[ends].mean(1)))
        report[k]['within_one_all_three']=float((err[k].max(1)<=1).mean())
    report['tempo_range']=[float(bpm.min()),float(bpm.max())]
    for label,mask in [('easy',avg<=yl),('hard',avg>=yh),('fast_easy',(avg<=yl)&(bpm>=bh)),('slow_hard',(avg>=yh)&(bpm<=bl))]:
        report[label]=dict(n=int(mask.sum()),mae={k:float(e[mask].mean()) for k,e in err.items()} if mask.any() else {},actual=avg[mask].mean() if mask.any() else None,pred_mean={k:float(p[mask].mean()) for k,p in pred.items()} if mask.any() else {})
    return report
def main():
    data=list(map(json.loads,(out/'acoustic_features.jsonl').read_text().splitlines()))
    assert len(data)==1143
    valid=[i for i in data if i['match']]
    parent={i['group']:i['group'] for i in valid}
    def root(a):
        while a!=parent[a]: a=parent[a]
        return a
    seen={}
    for i in valid:
        a=root(i['group']); b=root(seen.setdefault(i['sha'],a))
        parent[max(a,b)]=min(a,b)
    for i in valid: i['group']=root(i['group'])
    folds={i['group']:int(hashlib.sha256(i['group'].encode()).hexdigest(),16)%5 for i in valid}
    result=dict(unmatched=len(data)-len(valid),groups=len(folds))
    by_hash=defaultdict(list)
    for item in valid: by_hash[item['sha']].append(item)
    duplicates=[v for v in by_hash.values() if len(v)>1]
    pairs=[(a,b) for v in duplicates for a in v for b in v if a['track']=='tap' and b['track']=='hold']
    diff=np.array([np.subtract(b['levels'],a['levels']) for a,b in pairs])
    result['paired']=dict(repeated_sha=len(duplicates),tap_hold_pairs=len(pairs),different=int(np.any(diff!=0,axis=1).sum()),lower=(diff<0).sum(0).tolist(),equal=(diff==0).sum(0).tolist(),higher=(diff>0).sum(0).tolist(),median_abs=np.median(abs(diff),axis=0).tolist())
    for mode in ['tap','hold']:
        result[mode]=evaluate([i for i in valid if i['track']==mode],folds)
    (out/'style_results.json').write_text(json.dumps(result,indent=2))
    print(result)
if __name__=='__main__': main()
