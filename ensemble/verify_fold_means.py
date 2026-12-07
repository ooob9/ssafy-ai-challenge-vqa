"""Recompute canonical means from supplied fold probabilities; no adapters needed."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
R=Path(__file__).resolve().parent

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    assert len(rows)==6714 and len({r['id'] for r in rows})==6714
    return {r['id']:r for r in rows}

def array(d,ids):
    a=np.array([[float(d[i]['p_'+c]) for c in 'abcd'] for i in ids],dtype=np.float64)
    assert np.isfinite(a).all() and (a>=0).all() and np.allclose(a.sum(1),1,atol=1e-5)
    return a/a.sum(1,keepdims=True)

ids=list(read(R/'CHAMP80_GQ20_EXPLORATORY_submission.csv'));report={}
for tag,suf in [('gemma','st1120'),('qwen','px1400000')]:
    aa=[]
    for k in range(5):
        d=R/'fold_probabilities'/tag/f'fold_{k}';p=d/f'test_prob_fold{k}_{suf}.csv'
        meta=json.loads((d/'test_metadata.json').read_text(encoding='utf-8'))
        assert hashlib.sha256(p.read_bytes()).hexdigest()==meta['file_sha256']
        rows=read(p);assert set(rows)==set(ids);aa.append(array(rows,ids))
    mean=np.stack(aa).mean(0)
    ref=read(R/f'new_{tag}_mean5_probabilities.csv')
    saved=np.array([[float(ref[i]['p_'+c]) for c in 'abcd'] for i in ids])
    delta=float(np.abs(mean-saved).max());assert delta<=1e-12
    report[tag]={'folds':5,'rows':len(ids),'max_absolute_difference':delta}
(R/'fold_mean_check.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
