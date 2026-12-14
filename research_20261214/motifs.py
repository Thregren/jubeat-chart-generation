"""Train-only descriptive probes. Null permutations are never used as training examples."""
from collections import Counter,defaultdict
from bisect import bisect_right
from random import Random
from statistics import mean
import json
LINES=set()
BOXES=set()
for i in range(4):
    for t in (tuple(i*4+j for j in range(4)),tuple(i+j*4 for j in range(4))):
        LINES.update((t,t[::-1]))
for p in range(16):
    if p%4<3 and p//4<3:
        t=(p,p+1,p+5,p+4)
        for i in range(4):
            u=t[i:]+t[:i]
            BOXES.update((u,u[::-1]))
def probe(p):
    a,b,c,d=p
    return (p in LINES,p in BOXES,a==c and b==d and a!=b,(a%4<2)==(c%4<2)!=(b%4<2)==(d%4<2))
def run(results,out):
    names=['line4','square4','abab','lr4']
    rng=Random(20261214)
    agg=defaultdict(Counter)
    null=defaultdict(lambda:[Counter() for _ in range(10)])
    mixed={r[0]['song_path'] for r in results if r and r[0]['track']=='hold'} & {r[0]['song_path'] for r in results if r and r[0]['track']=='tap'}
    sets=defaultdict(set)
    for res in results:
        if res: sets[res[0]['song_path']].add(res[0]['difficulty_slot'])
    for res in results:
        if not res: continue
        r,f,nt,g,hz,bars=res
        if r['song_path'] in mixed or len(sets[r['song_path']])!=3: continue
        k=r['track']+'_'+r['difficulty_slot']
        stats=agg[k]
        stats['charts']+=1
        times=sorted(f)
        block=defaultdict(list)
        panels={}
        per=Counter()
        for t in times:
            x=f[t]
            if len(x)==2:
                a,b=[i for i,j in x]
                if sorted([abs(a%4-b%4),abs(a//4-b//4)])==[1,2]: per['knight']+=1
            if len(x)==1 and not x[0][1]:
                panels[t]=x[0][0]
                block[bisect_right(bars,t)].append(t)
        windows=[]
        for a,b,c,d in zip(times,times[1:],times[2:],times[3:]):
            if a not in panels or b not in panels or c not in panels or d not in panels: continue
            gaps=(b-a,c-b,d-c)
            if max(gaps)<=hz*.2 and max(gaps)-min(gaps)<=2:
                windows.append((a,b,c,d))
        stats['windows']+=len(windows)
        if windows: stats['with_windows']+=1
        for rep in range(11):
            perm=panels.copy()
            if rep:
                for ts in block.values():
                    if len(ts)<2: continue
                    vs=[panels[t] for t in ts]
                    rng.shuffle(vs)
                    perm.update(zip(ts,vs))
            dst=null[k][rep-1] if rep else per
            for w in windows:
                for name,hit in zip(names,probe(tuple(perm[t] for t in w))):
                    if hit: dst[name]+=1
        stats.update(per)
        for name in per: stats['has_'+name]+=1
    for k,v in agg.items():
        for name in names: v['shuffled_'+name]=mean(x[name] for x in null[k])
    (out/'motifs.json').write_text(json.dumps(agg,indent=2,sort_keys=True))
if __name__=='__main__':
    assert probe((0,1,2,3))[0] and probe((12,8,4,0))[0]
    assert probe((0,1,5,4))[1] and not probe((2,3,4,5))[0]
    assert probe((0,3,0,3))[2:] == (True,True)
    assert not probe((0,1,0,1))[3]
