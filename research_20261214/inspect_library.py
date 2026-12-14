"""Only read the library. Inspect events only for prior provisional arcade train rows."""
import json, hashlib, unicodedata, os
from pathlib import Path
from collections import Counter, defaultdict
from statistics import median
from concurrent.futures import ThreadPoolExecutor
out=Path(__file__).resolve().parent
config = out.parent / "local_paths.json"
paths = json.loads(config.read_text()) if config.is_file() else {}

def input_path(name):
    value = os.environ.get(name) or paths.get(name)
    if not value:
        raise SystemExit(f"Set {name} in the environment or local_paths.json (see README).")
    return Path(value).expanduser().resolve()

base = input_path("JUBEAT_LIBRARY")
def key(p): return unicodedata.normalize('NFC',str(p))
with input_path("JUBEAT_MANIFEST").open(encoding="utf-8") as manifest:
    old = {key(r["chart_path"]): r for r in map(json.loads, manifest)}

def read(p):
    s=json.loads(p.read_bytes())
    src=s.get('source') or {}
    a=(s.get('audio') or {}).get('bgm') or {}
    audio=base/a['cache'] if a.get('cache') else p.parent/(a.get('path') or '-')
    kind='/'.join(str(src.get(k)) for k in ('platform','layer','kind'))
    chart=[]
    for d,c in (s.get('charts') or {}).items():
        if not isinstance(c,dict): continue
        path=p.parent/'charts'/(d+'.events.json')
        chart.append(dict(slot=d,uncertain=c.get('levelKnown') is False or c.get('levelProvisional') is True or c.get('levelType') in ('design_target','structural_estimate'),path=key(path),exists=path.is_file(),level=c.get('level'),playable=c.get('playable'),notes=c.get('notes'),holds=c.get('holds'),sha=c.get('gameplay_sha256')))
    return dict(root=p.relative_to(base).parts[0],kind=kind,bgm=audio.is_file(),duration=a.get('duration'),charts=chart)
def inspect(c):
    r=old[c['path']]
    raw=Path(c['path']).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=r['chart_sha256']: return None
    data=json.loads(raw)
    frames=defaultdict(list)
    tempo=set()
    grid=Counter()
    for e in data['events']:
        cmd=e['command']
        if cmd in ('PLAY','LONG'): frames[e['tick']].append((e['value']&15,int(cmd=='LONG')))
        if cmd=='TEMPO': tempo.add(e['value'])
        grid[cmd]+=1
    bars=sorted({e['tick'] for e in data['events'] if e['command']=='MEASURE'})
    assert sum(map(len,frames.values()))==r['head_count']
    assert sum(b for x in frames.values() for a,b in x)==r['hold_count']
    return r,frames,len(tempo),grid,data['tick_hz'],bars
def summary(rows):
    cc=[c for s in rows for c in s['charts']]
    return dict(songs=len(rows),bgm=sum(s['bgm'] for s in rows),charts=len(cc),event_files=sum(c['exists'] for c in cc),marked_playable=sum(bool(c['playable']) for c in cc),hold_charts=sum(bool(c['holds']) for c in cc),heads_metadata=sum(c['notes'] or 0 for c in cc),holds_metadata=sum(c['holds'] or 0 for c in cc),known_hashes=len(set(c['sha'] for c in cc if c['sha'])),matched_old_paths=sum(c['path'] in old for c in cc))
if __name__=='__main__':
    assert base.is_dir()
    with ThreadPoolExecutor(5) as pool:
        files=sorted(base.glob('*/*/*/song.json'))
        print('song files',len(files),flush=True)
        rows=list(pool.map(read,files))
        use=[s for s in rows if s['root'] not in {'自制谱','音乐魔方'}]
        arcade=[s for s in use if s['kind'] in {'arcade/official/release_package','arcade/official/update_package'}]
        from set_stats import analyze
        analyze(out,arcade,use,old)
        report={'all':summary(rows),'excluding_custom_cube':summary(use),'arcade':summary(arcade),'sources':{k:summary([s for s in use if s['kind']==k]) for k in sorted(set(s['kind'] for s in use))}}
        (out/'inventory.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
        print(report,flush=True)
        select=[c for s in arcade for c in s['charts'] if c['exists'] and (r:=old.get(c['path'])) and r['split']=='train' and r['status']=='PROVISIONAL' and r['source']['layer']=='official' and str(c['level'])==r['level']]
        results=list(pool.map(inspect,select))
    from motifs import run
    run(results,out)
    groups=set()
    songs=defaultdict(dict)
    slots=defaultdict(list)
    counts=Counter()
    sizes=Counter()
    vocab=defaultdict(Counter)
    for result in results:
        if not result: continue
        r,f,nt,g,hz,bars=result
        groups.add(r['group_id'])
        counts.update(dict(charts=1,hold_charts=int(r['track']=='hold'),heads=r['head_count'],holds=r['hold_count'],multi_tempo=int(nt>1),grid=int(all(g[k] for k in ('TEMPO','HAKU','MEASURE'))),hz300=int(hz==300),over_four=int(max(map(len,f.values()))>4)))
        slot=r['difficulty_slot']
        songs[r['song_path']][slot]=f
        songs[r['song_path']][slot+'_bars']=bars
        sizes.update(map(len,f.values()))
        slots[slot].append([len(f),sum(len(x)>=3 for x in f.values())/len(f),sum(map(len,f.values()))])
        for x in f.values(): vocab[len(x)][tuple(sorted(a for a,b in x))]+=1
    pairs={}
    for a,b in [('BSC','EXT'),('ADV','EXT')]:
        timing=[]; shape=[]; same_size=[]; within=[]; control=[]
        for s in songs.values():
            if a not in s or b not in s: continue
            shared=s[a].keys()&s[b].keys()
            equal=[t for t in shared if len(s[a][t])==len(s[b][t])]
            if equal: same_size.append(sum({i for i,j in s[a][t]}=={i for i,j in s[b][t]} for t in equal)/len(equal))
            bars=s[a+'_bars']
            if len(bars)>=3 and bars==s[b+'_bars']:
                from bisect import bisect_right
                matches=shifted=n=0
                for t in s[a]:
                    i=bisect_right(bars,t)-1
                    if not 0<=i<len(bars)-2: continue
                    l,m,h=bars[i:i+3]
                    if abs((h-m)-(m-l))>2: continue
                    u=m+round((t-l)*(h-m)/(m-l))
                    n+=1
                    matches+=any(t+j in s[b] for j in range(-2,3))
                    shifted+=any(u+j in s[b] for j in range(-2,3))
                if n:
                    within.append(matches/n)
                    control.append(shifted/n)
            timing.append(len(shared)/len(s[a]))
            if shared: shape.append(sum({i for i,j in s[a][t]}=={i for i,j in s[b][t]} for t in shared)/len(shared))
        pairs[a+'_'+b]=dict(pairs=len(timing),median_shared_fraction=median(timing),nonempty=len(shape),median_same_mask_given_shared=median(shape),equal_size_pairs=len(same_size),median_same_mask_given_shared_equal_size=median(same_size),bar_pairs=len(within),same_bar=median(within),next_bar=median(control))
    report=dict(selected=len(select),hash_mismatch=results.count(None),groups=len(groups),songs=len(songs),counts=counts,frames=sum(sizes.values()),sizes=sizes,unique_shapes={k:len(v) for k,v in vocab.items()},slots={k:[len(v),*map(median,zip(*v))] for k,v in slots.items()},pairs=pairs)
    (out/'training_stats.json').write_text(json.dumps(report,indent=2))
    print(report)
