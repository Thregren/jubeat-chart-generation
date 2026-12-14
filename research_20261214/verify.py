"""Check the recorded diagnostic counts without refitting any model."""
from pathlib import Path
from collections import Counter
import json, math
root=Path(__file__).resolve().parent
def load(name):
    return json.loads((root/(name+'.json')).read_text())
s=load('sets')
inv=load('inventory')
tr=load('training_stats')
for source in s.values():
    assert sum(source['pattern'].values())==source['full']
    for code,name in [('000','tap'),('111','hold')]:
        assert source['pattern'][code]==source[name]['n']
        assert all(sorted(q)==q for q in source[name]['level_ranges'])
assert inv['arcade']['charts']==s['arcade']['full']*3
assert inv['arcade']['hold_charts']==sum(k.count('1')*v for k,v in s['arcade']['pattern'].items())
assert sum(tr['sizes'].values())==tr['frames']
assert sum(int(k)*v for k,v in tr['sizes'].items())==tr['counts']['heads']
assert tr['hash_mismatch']==0 and tr['songs']==s['train']['full']
m=load('motifs')
c=load('continuation')
p=load('pattern_results')
for k,x in m.items():
    assert x['charts']==s['train'][k.split('_')[0]]['n']
    assert x['windows']==c[k]['all']['n']
    for label,field in [('square4','square'),('line4','line'),('lr4','lr')]:
        assert x[label]==c[k][label]['n']==p[k]['reference'][field]
    assert math.isclose(c[k]['all']['top1'][3],p[k]['counts']['top1'])
print('inventory, sets, events, motifs, conditional predictions checked')
if (root/'style_results.json').exists():
    a=load('style_results')
    rows=list(map(json.loads,(root/'acoustic_features.jsonl').read_text().splitlines()))
    assert len(rows)==sum(s['train'][k]['n'] for k in ('tap','hold'))
    assert len(rows)==a['tap']['n']+a['hold']['n']+a['unmatched']
    for mode in ('tap','hold'):
        z=a[mode]
        assert sum(z['fold_n'])==z['n'] and min(z['fold_n'])>0
        for model in ('audio','tempo','median','both'):
            assert math.isclose(sum(z[model]['mae'])/3,z[model]['mean'])
        for label in ('tempo_minus_audio','tempo_minus_both','median_minus_audio','audio_minus_both'):
            u,v=label.split('_minus_')
            assert math.isclose(z[u]['mean']-z[v]['mean'],z[label][0])
    print('style sample sizes, folds, MAE and differences checked')
