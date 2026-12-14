"""Slot order is always BSC, ADV, EXT. Percentiles are empirical nearest ranks."""
import math,json
from collections import Counter
from pathlib import Path
slots=('BSC','ADV','EXT')
def pct(xs):
    v=sorted(xs)
    return [v[math.ceil(len(v)*q/100)-1] for q in [1e-8,10,50,90,100]] if v else []
def summarize(sets):
    levels=[tuple(float(c['level']) for c in s) for s in sets if all(c.get('level') and c.get('playable') and not c.get('uncertain') for c in s)]
    return dict(n=len(sets),levels_n=len(levels),level_ranges=list(map(pct,zip(*levels))),levels_strictly_increasing=sum(b<a<e for b,a,e in levels),most_common=Counter('/'.join(map(str,t)) for t in levels).most_common(5),heads_ranges=[pct([s[i]['notes'] for s in sets]) for i in range(3)],holds_ranges=[pct([s[i]['holds'] for s in sets]) for i in range(3)],by_ext={str(k):[len(arr),*list(map(pct,zip(*arr)))] for k in range(7,11) if (arr:=[l for l in levels if int(l[2])==k])})
def sets_for(rows):
    full=[]
    for s in rows:
        d={c['slot']:c for c in s['charts']}
        if set(d)==set(slots) and all(d[k]['holds'] is not None for k in slots):
            full.append([d[k] for k in slots])
    pattern=Counter(''.join(str(int(c['holds']>0)) for c in s) for s in full)
    return dict(rows=len(rows),full=len(full),pattern=pattern,tap=summarize([s for s in full if not any(c['holds'] for c in s)]),hold=summarize([s for s in full if all(c['holds'] for c in s)]))
def analyze(out,arcade,use,old):
    train=[s for s in arcade if all((r:=old.get(c['path'])) and r['split']=='train' and r['status']=='PROVISIONAL' and r['source']['layer']=='official' and str(c['level'])==r['level'] and c['exists'] for c in s['charts'])]
    report={'arcade':sets_for(arcade),'train':sets_for(train),'mobile':sets_for([s for s in use if s['kind'].startswith('mobile/')])}
    (out/'sets.json').write_text(json.dumps(report,indent=2))
    for s in use:
        if 0<sum(bool(c['holds']) for c in s['charts'])<3:
            print(s['charts'][0]['path'],[(c['slot'],c['level'],c['holds']) for c in s['charts']],old.get(s['charts'][0]['path'],{}).get('split'),flush=True)
