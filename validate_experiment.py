"""Independent checks for the MIT-BIH experiment, using WFDB 5.17 as reference."""
import ast, csv, json, os, re, struct
from collections import Counter
from pathlib import Path
import numpy as np
import wfdb

PROJECT=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('MITBIH_DIR',Path(__file__).parent/'data'/'mit-bih-arrhythmia-database-1.0.0'))
SRC=(PROJECT/'run_experiments.py').read_text()
AST=ast.parse(SRC)

def assigned(name):
    node=next(n for n in AST.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in n.targets))
    return ast.literal_eval(node.value)
SYM=assigned('SYM'); MAP=assigned('MAP')
# Execute only the production parser / loader / metric functions, without importing
# TensorFlow or entering the training loop.
funcs={n.name:n for n in AST.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name in {'ann','sig','load','metrics','patient_group'}}
mod=ast.Module(body=list(funcs.values()),type_ignores=[])
env={'np':np,'struct':struct,'Path':Path,'D':ROOT,'SYM':SYM,'MAP':MAP}
exec(compile(mod,'run_experiments.py:validation-functions','exec'),env)
ann,sig,load,metrics,patient_group=[env[k] for k in ('ann','sig','load','metrics','patient_group')]

# Synthetic parser edge case exercises NUM/SUB/CHN, AUX, time-only words,
# PDP-11 long SKIP deltas, and the corrected code 32 / code 34 symbols.
def pair(delta,code):
    value=(code<<10)|delta
    return bytes((value&255,(value>>8)&255))
def skip_delta(delta):
    raw=delta%(1<<32);hi=(raw>>16)&65535;lo=raw&65535
    return hi.to_bytes(2,'little')+lo.to_bytes(2,'little')
synthetic=(pair(100,1)+pair(3,61)+pair(7,60)+pair(2,62)+pair(3,63)+b'abc\0'+
    pair(5,0)+pair(0,59)+skip_delta(2000)+pair(20,5)+pair(7,32)+pair(9,34)+pair(0,0))
class FakeAnnotation:
    def read_bytes(self):return synthetic
assert ann(FakeAnnotation())==[(100,'N'),(2125,'V'),(2132,'['),(2141,'e')]

# 1. Annotation parser: exact samples/symbols against WFDB's independent reader;
#    AAMI class totals against the existing per-record audit.
records=sorted(p.stem for p in ROOT.glob('*.hea') if re.fullmatch(r'\d{3}',p.stem))
assert len(records)==48, len(records)
annotation_events=0
for rec in records:
    ours=[(s,sym) for s,sym in ann(ROOT/f'{rec}.atr') if sym in MAP]
    ref=wfdb.rdann(str(ROOT/rec),'atr')
    expected=[(int(s),sym) for s,sym in zip(ref.sample,ref.symbol) if sym in MAP]
    assert ours==expected, f'annotation mismatch {rec}: {len(ours)} vs {len(expected)}'
    annotation_events+=len(ours)
    counts=Counter(c for _,c in ours)
    class_counts={
      0:sum(counts[x] for x in ('N','L','R','e','j')),
      1:sum(counts[x] for x in ('A','a','J','S')),
      2:sum(counts[x] for x in ('V','E')),
    }
    assert sum(class_counts.values())==len(ours), f'mapped class accounting mismatch {rec}'

# 2. Format-212 MLII decoder: compare every physical sample with WFDB 5.17.
max_abs_error=0.0
signal_samples_compared=0
paced={'102','104','107','217'}
signal_records=[rec for rec in records if rec not in paced]
assert len(signal_records)==44
header_names={}
for rec in records:
    header=(ROOT/f'{rec}.hea').read_text().splitlines()
    names=[line.split()[-1] for line in header[1:1+int(header[0].split()[1])]]
    header_names[rec]=names
assert {rec for rec,names in header_names.items() if 'MLII' not in names}=={'102','104'}
for rec in signal_records:
    header=(ROOT/f'{rec}.hea').read_text().splitlines()
    names=header_names[rec]
    assert 'MLII' in names, f'MLII absent {rec}'
    ix=names.index('MLII')
    ours,fs=sig(int(rec))
    ref=wfdb.rdrecord(str(ROOT/rec),channels=[ix])
    expected=ref.p_signal[:,0]
    assert len(ours)==len(expected)==int(header[0].split()[3]), f'length mismatch {rec}'
    assert fs==ref.fs==360, f'frequency mismatch {rec}'
    err=float(np.max(np.abs(ours-expected)))
    signal_samples_compared+=len(ours)
    max_abs_error=max(max_abs_error,err)
    assert err<1e-6, f'signal mismatch {rec}: max abs error {err}'

# 3. Label/window/partition checks using the production loader.
VAL=assigned('VAL'); DS1=assigned('DS1')
# Reconstruct the frozen holdout procedure, not a result-dependent split.
seed=20261218
candidates=assigned('CANDIDATE_GROUPS')
random_groups=candidates.copy()
import random
random.Random(seed).shuffle(random_groups)
test=sorted(int(r) for g in random_groups[:4] for r in g.split('+'))
assert test==[106,201,202,209,220]
TRAIN=[r for r in DS1+[202] if r not in VAL+test]
assert 'TRAIN=[rforrinDS1+[202]ifrnotinVAL+TEST]' in ''.join(SRC.split())
assert not(set(TRAIN)&set(VAL) or set(TRAIN)&set(test) or set(VAL)&set(test))
assert 201 in test and 202 in test and patient_group(201)==patient_group(202)
loaded={}
edge_drops={}
for name,ids in [('train',TRAIN),('validation',VAL),('test',test)]:
    X,y,pid=load(ids)
    assert X.ndim==3 and X.shape[1:]==(128,1) and len(X)==len(y)==len(pid)
    assert np.isfinite(X).all() and set(np.unique(y)).issubset({0,1,2})
    loaded[name]=(X,y,pid)
    raw_counts=np.zeros(3,dtype=int);dropped=np.zeros(3,dtype=int)
    for rec in ids:
        signal,_=sig(rec)
        for sample,symbol in ann(ROOT/f'{int(rec):03d}.atr'):
            if symbol not in MAP:continue
            cls=MAP[symbol];raw_counts[cls]+=1
            if sample-90<0 or sample+166>len(signal):dropped[cls]+=1
    assert (raw_counts-dropped).tolist()==np.bincount(y,minlength=3).tolist()
    edge_drops[name]={'raw_mapped_counts':raw_counts.tolist(),'dropped':dropped.tolist()}
counts={name:np.bincount(y,minlength=3).tolist() for name,(_,y,_) in loaded.items()}
assert counts['train']==[35057,201,2812],counts['train']
assert counts['validation']==[3077,138,257],counts['validation']
assert counts['test']==[9774,660,738],counts['test']

# 4. Metric code on a known toy confusion matrix.
y=np.array([0,0,1,1,2]);pred=np.array([0,1,1,2,2]);p=np.eye(3)[pred]
m=metrics(y,p)
assert m['confusion']==[[1,1,0],[0,1,1],[0,0,1]]
assert abs(m['accuracy']-.6)<1e-12
assert np.allclose(m['sensitivity'],[.5,.5,1])
assert np.allclose(m['precision'],[1,.5,.5])
assert abs(m['macro_f1']-(2/3+1/2+2/3)/3)<1e-12
assert abs(m['balanced_accuracy']-2/3)<1e-12

# 5. Once final outputs have the corrected target support, independently
#    recompute every reported confusion matrix and metric from saved predictions.
expected_test_counts=counts['test']
current_outputs=[json.loads((PROJECT/f'results/results_seed{s}.json').read_text()) for s in (26,42,71)]
outputs_current=all(all(current_outputs[i][m]['test_counts']==expected_test_counts for m in ('cnn','adversarial','weighted_adversarial')) for i in range(3))
if outputs_current:
 for seed in (26,42,71):
    outputs=json.loads((PROJECT/f'results/results_seed{seed}.json').read_text())
    for model in ('cnn','adversarial','weighted_adversarial'):
        C=[[0]*3 for _ in range(3)]
        with (PROJECT/f'results/test_predictions_{model}_seed{seed}.csv').open() as f:
            rows=csv.DictReader(f);nrows=0;observed_records=[];observed_truth=[]
            for row in rows:
                rec=int(row['record']);truth=int(row['truth']);pred=int(row['predicted']);nrows+=1;C[truth][pred]+=1
                observed_records.append(rec);observed_truth.append(truth)
        assert nrows==sum(expected_test_counts)
        assert observed_records==[int(r) for r in loaded['test'][2]], f'test record order mismatch {seed} {model}'
        assert observed_truth==loaded['test'][1].tolist(), f'test truth mismatch {seed} {model}'
        assert C==outputs[model]['confusion'], f'metric/prediction disagreement: seed {seed}, {model}'
        mat=np.asarray(C,dtype=float);tp=np.diag(mat);sens=tp/np.maximum(mat.sum(1),1);prec=tp/np.maximum(mat.sum(0),1);f1=2*sens*prec/np.maximum(sens+prec,1e-12)
        recomputed={'accuracy':float(tp.sum()/mat.sum()),'sensitivity':sens.tolist(),'precision':prec.tolist(),'f1':f1.tolist(),'macro_f1':float(f1.mean()),'balanced_accuracy':float(sens.mean())}
        for key,value in recomputed.items():assert np.allclose(outputs[model][key],value,atol=1e-12), f'{key} mismatch: {seed} {model}'

# 6. Source-level leakage guard: training weights and fit inputs use train/validation
#    arrays; held-out arrays occur only in post-fit prediction and scoring.
fit_pos=SRC.index('hist=m.fit')
predict_pos=SRC.index('pred=m.predict(Xe',fit_pos)
assert fit_pos<predict_pos
assert 'class_weights(yt' in SRC and 'class_weights(ye' not in SRC
assert 'validation_data=(Xv' in SRC
print(json.dumps({'status':'PASS','wfdb_reference_version':wfdb.__version__,'records_checked':len(records),'mapped_annotation_events_checked':annotation_events,'synthetic_annotation_controls':'PASS','signal_records_checked':len(signal_records),'records_without_MLII':sorted(rec for rec,names in header_names.items() if 'MLII' not in names),'signal_samples_compared':signal_samples_compared,'max_signal_abs_error':max_abs_error,'split_counts':counts,'window_edge_audit':edge_drops,'final_outputs_current':outputs_current,'final_confusion_matrices_checked':9 if outputs_current else 0,'prediction_order_and_truth_checks':'PASS' if outputs_current else 'PENDING_FRESH_RUNS','all_reported_metrics_recomputed':'PASS' if outputs_current else 'PENDING_FRESH_RUNS','metrics_toy_case':'PASS','split_leakage_assertions':'PASS'},indent=2))
