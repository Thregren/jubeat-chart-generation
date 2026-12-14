"""Audio-only descriptors, plus separate chart-tempo diagnostic. Reads only provisional train."""
from inspect_library import old,out,Path,defaultdict,hashlib,json,ThreadPoolExecutor
import numpy as np
import subprocess
from scipy.signal import find_peaks, correlate
def features(raw):
    audio=subprocess.run(['ffmpeg','-v','error','-i','pipe:0','-ac','1','-ar','16000','-f','f32le','pipe:1'],input=raw,stdout=subprocess.PIPE,check=True).stdout
    x=np.frombuffer(audio,'<f4')
    frames=np.lib.stride_tricks.sliding_window_view(x,512)[::160]
    mag=np.abs(np.fft.rfft(frames*np.hanning(512).astype('f'),axis=1)).astype('f')
    mag/=np.percentile(mag.max(1),95)+1e-7
    spec=np.log1p(100*mag)
    bands=np.array([spec[:,i:j].mean(1) for i,j in [(1,4),(4,9),(9,20),(20,45),(45,100),(100,180),(180,256)]])
    flux=np.maximum(0,np.diff(spec,axis=0)).mean(1)
    low=np.maximum(0,np.diff(spec[:,:7],axis=0)).mean(1)
    high=np.maximum(0,np.diff(spec[:,80:],axis=0)).mean(1)
    vals=[]
    def stats(y):
        vals.extend([y.mean(),y.std(),*np.percentile(y,[10,50,90])])
    for y in [*bands,mag.mean(1),flux,low,high]:
        stats(y)
        for size in [100,400]: stats(y[:len(y)//size*size].reshape(-1,size).mean(1))
    for y in [flux,low,high]:
        z=y-y.mean()
        ac=correlate(z,z,mode='full',method='fft')[len(z)-1:len(z)+200]
        ac=ac/(ac[0]+1e-9)
        for i,j in [(6,12),(12,20),(20,30),(30,50),(50,80),(80,120),(120,200)]:
            vals.extend([i+int(ac[i:j].argmax()),ac[i:j].max()])
        for threshold in (.5,1,2):
            pos=find_peaks(y,prominence=threshold*y.std(),distance=6)[0]
            vals.append(len(pos)*100/len(y))
            stats(np.diff(pos) if len(pos)>1 else np.array([0]))
            stats(np.histogram(pos,bins=np.arange(0,len(y),400))[0])
    return list(map(float,vals))
def records():
    sets=defaultdict(dict)
    for r in old.values():
        if r['split']=='train' and r['status']=='PROVISIONAL' and r['source']['layer']=='official' and r['source']['platform']=='arcade':
            sets[r['song_path']][r['difficulty_slot']]=r
    for p,d in sorted(sets.items()):
        if not Path(p).is_file() or set(d)!={'BSC','ADV','EXT'}: continue
        rs=[d[k] for k in ('BSC','ADV','EXT')]
        if len({r['track'] for r in rs})!=1: continue
        s=json.loads(Path(p).read_bytes())
        if any(str(s['charts'][r['difficulty_slot']]['level'])!=r['level'] for r in rs): continue
        assert len({r['group_id'] for r in rs})==len({r['audio_sha256'] for r in rs})==1
        yield rs
def extract(rs):
    r=rs[-1]
    b=Path(r['audio_path']).read_bytes()
    digest=hashlib.sha256(b).hexdigest()
    e=Path(r['chart_path']).read_bytes()
    assert hashlib.sha256(e).hexdigest()==r['chart_sha256']
    data=json.loads(e)['events']
    tempos=[(a['tick'],a['value']) for a in data if a['command']=='TEMPO']
    end=max(a['tick'] for a in data)
    weights=defaultdict(int)
    for (t,v),(u,_) in zip(tempos,tempos[1:]+[(end,0)]): weights[v]+=u-t
    bpm=60e6/max(weights,key=weights.get)
    return dict(group=r['group_id'],track=r['track'],name=r['title'],levels=[float(x['level']) for x in rs],bpm=bpm,match=digest==r['audio_sha256'],sha=digest,x=features(b))
if __name__=='__main__':
    cache=out/'acoustic_features.jsonl'
    previous=list(map(json.loads,cache.read_text().splitlines())) if cache.exists() else []
    all_records=list(records())
    for rs,item in zip(all_records,previous):
        assert rs[-1]['group_id']==item['group'] and rs[-1]['title']==item['name'] and [float(r['level']) for r in rs]==item['levels']
    jobs=all_records[len(previous):]
    print(len(jobs),flush=True)
    with ThreadPoolExecutor(3) as pool,cache.open('a') as file:
        for i,item in enumerate(pool.map(extract,jobs)):
            file.write(json.dumps(item,ensure_ascii=False)+'\n')
            file.flush()
            if i%100==0: print(i,item['match'],flush=True)
