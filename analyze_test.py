"""Focused held-out patient analysis and paired patient-cluster bootstrap."""
import csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np

PROJECT=Path(__file__).resolve().parent
RESULTS=PROJECT/'results'
METHODS=('cnn','adversarial','weighted_adversarial')
SEEDS=(26,42,71)
def patient(record): return 'patient_201_202' if int(record) in (201,202) else str(record)
def scores(C):
    C=np.asarray(C,dtype=float);tp=np.diag(C);support=C.sum(axis=1);predicted=C.sum(axis=0)
    sens=tp/np.maximum(support,1);prec=tp/np.maximum(predicted,1)
    f1=2*sens*prec/np.maximum(sens+prec,1e-12)
    return {'accuracy':float(tp.sum()/max(C.sum(),1)),'sensitivity':sens.tolist(),
        'precision':prec.tolist(),'f1':f1.tolist(),'macro_f1':float(f1.mean()),
        'balanced_accuracy':float(sens.mean()),'support':support.astype(int).tolist(),
        'predicted_support':predicted.astype(int).tolist()}

predictions={};truth_reference=None;records_reference=None
for seed in SEEDS:
    predictions[seed]={}
    for method in METHODS:
        with (RESULTS/f'test_predictions_{method}_seed{seed}.csv').open() as f:
            rows=list(csv.DictReader(f))
        rec=np.array([int(r['record']) for r in rows]);truth=np.array([int(r['truth']) for r in rows]);pred=np.array([int(r['predicted']) for r in rows])
        assert len(truth)==len(pred)==11172 and set(np.unique(truth))<=set(range(3)) and set(np.unique(pred))<=set(range(3))
        if truth_reference is None:truth_reference=truth;records_reference=rec
        assert np.array_equal(truth,truth_reference) and np.array_equal(rec,records_reference),f'different test rows: {seed}/{method}'
        predictions[seed][method]=(rec,truth,pred)

# Per-record results expose the patient-level challenge and distinguish a record
# with no true S support from a true zero-sensitivity result.
per_record=[];per_group=defaultdict(dict)
for rec_id in sorted(np.unique(records_reference)):
    mask=records_reference==rec_id;support=np.bincount(truth_reference[mask],minlength=3)
    item={'record':int(rec_id),'patient_group':patient(rec_id),'support':support.tolist(),'methods':{}}
    for method in METHODS:
        per_seed=[]
        for seed in SEEDS:
            rec,truth,pred=predictions[seed][method];m=rec==rec_id;C=np.zeros((3,3),int)
            np.add.at(C,(truth[m],pred[m]),1);met=scores(C)
            per_seed.append({'sensitivity':met['sensitivity'][1] if support[1] else None,
                'precision':met['precision'][1],'f1':met['f1'][1],
                'false_s_alerts':int(C[0,1]+C[2,1]),'missed_s':int(C[1,0]+C[1,2]),
                'v_sensitivity':met['sensitivity'][2] if support[2] else None,
                'missed_v':int(C[2,0]+C[2,1]),'false_v_alerts':int(C[0,2]+C[1,2]),
                'confusion':C.tolist()})
        defined=[x['sensitivity'] for x in per_seed if x['sensitivity'] is not None]
        v_defined=[x['v_sensitivity'] for x in per_seed if x['v_sensitivity'] is not None]
        item['methods'][method]={'s_sensitivity_mean':float(np.mean(defined)) if defined else None,
            's_sensitivity_sd':float(np.std(defined,ddof=1)) if len(defined)>1 else None,
            's_precision_mean':float(np.mean([x['precision'] for x in per_seed])),
            'false_s_alerts_mean':float(np.mean([x['false_s_alerts'] for x in per_seed])),
            'missed_s_mean':float(np.mean([x['missed_s'] for x in per_seed])),
            'v_sensitivity_mean':float(np.mean(v_defined)) if v_defined else None,
            'v_sensitivity_sd':float(np.std(v_defined,ddof=1)) if len(v_defined)>1 else None,
            'missed_v_mean':float(np.mean([x['missed_v'] for x in per_seed])),
            'false_v_alerts_mean':float(np.mean([x['false_v_alerts'] for x in per_seed])),
            'per_seed':per_seed}
    per_record.append(item)

group_names=sorted({patient(int(r)) for r in np.unique(records_reference)})
cluster_mats={}
for seed in SEEDS:
    cluster_mats[seed]={}
    for method in METHODS:
        rec,truth,pred=predictions[seed][method];cluster_mats[seed][method]={}
        for g in group_names:
            mask=np.array([patient(int(x))==g for x in rec]);C=np.zeros((3,3),int)
            np.add.at(C,(truth[mask],pred[mask]),1);cluster_mats[seed][method][g]=C

RNG_SEED=20261219;B=10000;rng=np.random.default_rng(RNG_SEED);deltas=defaultdict(list)
# A single resampled patient-group set is shared by every method and seed. The
# confusion matrices pool the three independent fits, preserving paired rows
# and avoiding treating the same patient as several bootstrap units.
pooled_group_mats={m:{g:sum((cluster_mats[s][m][g] for s in SEEDS),start=np.zeros((3,3),int))
                      for g in group_names} for m in METHODS}
for _ in range(B):
    chosen=rng.choice(group_names,size=len(group_names),replace=True)
    vals={m:scores(sum((pooled_group_mats[m][g] for g in chosen),start=np.zeros((3,3),int)))
          for m in METHODS}
    for comp in ('cnn','adversarial'):
        deltas[f'macro_f1_weighted_minus_{comp}'].append(vals['weighted_adversarial']['macro_f1']-vals[comp]['macro_f1'])
        deltas[f's_sensitivity_weighted_minus_{comp}'].append(vals['weighted_adversarial']['sensitivity'][1]-vals[comp]['sensitivity'][1])

bootstrap={}
for key,values in deltas.items():
    a=np.asarray(values)
    bootstrap[key]={'mean':float(a.mean()),'median':float(np.median(a)),
        'percentile_95_interval':[float(np.quantile(a,.025)),float(np.quantile(a,.975))],
        'replicates':len(a)}

support=np.bincount(truth_reference,minlength=3)
out={'test_records':sorted(map(int,np.unique(records_reference))),
    'test_patient_groups':group_names,'patient_group_count':len(group_names),
    'test_counts':support.tolist(),'test_prevalence':(support/support.sum()).tolist(),
    'per_record':per_record,'bootstrap':{'seed':RNG_SEED,'resamples':B,
        'seeds_pooled_in_confusion_counts':list(SEEDS),
        'unit':'patient group, with records 201 and 202 resampled together',
        'note':'Only four test patient groups are available; percentile intervals are exploratory and fragile.',
        'paired_method_differences':bootstrap}}
(RESULTS/'focused_test_analysis.json').write_text(json.dumps(out,indent=2))
print(json.dumps({'test_counts':out['test_counts'],'test_prevalence':out['test_prevalence'],
    'patient_groups':group_names,'bootstrap':bootstrap},indent=2))
