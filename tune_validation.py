"""Bounded validation-only tuning; this script never loads held-out test waveforms or labels."""
import ast, json, os, random, struct, time
from pathlib import Path
import numpy as np
import tensorflow as tf

PROJECT=Path(__file__).resolve().parent
SOURCE=(PROJECT/'run_experiments.py').read_text()
TREE=ast.parse(SOURCE)
def assigned(name):
    node=next(n for n in TREE.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in n.targets))
    return ast.literal_eval(node.value)
DATA=Path(os.environ.get('MITBIH_DIR',Path(__file__).parent/'data'/'mit-bih-arrhythmia-database-1.0.0'))
BASE_SEED=20261218
groups=assigned('CANDIDATE_GROUPS').copy();random.Random(BASE_SEED).shuffle(groups)
test_ids=sorted(int(r) for g in groups[:4] for r in g.split('+'))
val_ids=assigned('VAL')
train_ids=[r for r in assigned('DS1')+[202] if r not in val_ids+test_ids]

# Execute only feature/data/model helpers from the production source. The main
# experiment loop, which reads the held-out arrays, is deliberately excluded.
names={'ann','sig','load','metrics','patient_group','GR','model','ValMacroF1'}
functions=[n for n in TREE.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
env={'np':np,'struct':struct,'Path':Path,'D':DATA,'SYM':assigned('SYM'),'MAP':assigned('MAP'),'tf':tf}
exec(compile(ast.Module(body=functions,type_ignores=[]),str(PROJECT/'run_experiments.py'),'exec'),env)
Xt,yt,pt=env['load'](train_ids)
Xv,yv,pv=env['load'](val_ids)
env['DOMAIN_NAMES']=sorted({env['patient_group'](r) for r in pt})
domain_index={name:i for i,name in enumerate(env['DOMAIN_NAMES'])}

# Verify the production gradient-reversal layer changes only the encoder
# gradient, with the expected sign and scale.
probe=tf.Variable([2.0])
with tf.GradientTape() as tape: probe_loss=tf.reduce_sum(env['GR'](.05)(probe)*3.0)
probe_gradient=tape.gradient(probe_loss,probe).numpy()
assert np.allclose(probe_gradient,[-.15],atol=1e-7),probe_gradient

def weights_for(y,kind):
    counts=np.bincount(y,minlength=3).astype(float);n=float(len(y))
    if kind=='inverse':w=n/(3*np.maximum(counts,1))
    elif kind=='sqrt_inverse':
        w=np.sqrt(n/np.maximum(counts,1));w=w/w.mean()
    else:raise ValueError(kind)
    return {i:float(w[i]) for i in range(3)}

LR=[1e-3,3e-4]
LAMBDAS=[.001,.005,.01] # published setting and neighboring strengths
search={
 'cnn':[{'learning_rate':lr,'dropout':drop} for lr in LR for drop in (0.,.25)],
 'adversarial':[{'learning_rate':lr,'adv_lambda':lam} for lr in LR for lam in LAMBDAS],
 'weighted_adversarial':[{'learning_rate':lr,'adv_lambda':lam,'class_weight':weight} for lr in LR for lam in LAMBDAS for weight in ('inverse','sqrt_inverse')],
}
SEEDS=[26,42,71]
MAX_EPOCHS=15;BATCH=256;PATIENCE=3
results=[]
start_all=time.time()
for method,configs in search.items():
    for ci,cfg in enumerate(configs):
        for seed in SEEDS:
            start=time.time();random.seed(seed);np.random.seed(seed);tf.random.set_seed(seed);tf.keras.backend.clear_session()
            adversary=method!='cnn';weighted=method=='weighted_adversarial'
            m=env['model'](adversary,learning_rate=cfg['learning_rate'],dropout=cfg.get('dropout',0.),adv_lambda=cfg.get('adv_lambda',.005))
            cb=env['ValMacroF1'](Xv,yv,patience=PATIENCE)
            if adversary:
                train_domain=np.array([domain_index[env['patient_group'](r)] for r in pt])
                val_domain=np.zeros(len(pv),dtype=int)
                cw=weights_for(yt,cfg['class_weight']) if weighted else None
                sw=np.array([cw[int(k)] for k in yt]) if weighted else np.ones(len(yt))
                hist=m.fit(Xt,[yt,train_domain],sample_weight=[sw,np.ones(len(yt))],
                    validation_data=(Xv,[yv,val_domain],[np.ones(len(yv)),np.zeros(len(yv))]),
                    epochs=MAX_EPOCHS,batch_size=BATCH,verbose=0,callbacks=[cb])
            else:
                hist=m.fit(Xt,yt,validation_data=(Xv,yv),epochs=MAX_EPOCHS,batch_size=BATCH,
                    verbose=0,class_weight=None,callbacks=[cb])
            q=m.predict(Xv,verbose=0);q=q[0] if isinstance(q,(list,tuple)) else q
            met=env['metrics'](yv,q)
            results.append({'method':method,'config_index':ci,'config':cfg,'seed':seed,
                'best_callback_val_macro_f1':cb.best,'recomputed_val_macro_f1':met['macro_f1'],
                'val_s_sensitivity':met['sensitivity'][1],'val_s_f1':met['f1'][1],
                'val_macro_f1_final_weights':met['macro_f1'],'selected_epoch':cb.best_epoch,
                'epochs_run':len(hist.history['loss']),'seconds':round(time.time()-start,2)})
            print(method,ci,seed,'best',round(cb.best,4),'Srec',round(met['sensitivity'][1],4),
                  'epoch',cb.best_epoch,'seconds',round(time.time()-start,1),flush=True)

summary={}
for method in search:
    grouped=[]
    for ci,cfg in enumerate(search[method]):
        trials=[r for r in results if r['method']==method and r['config_index']==ci]
        macro=np.array([r['best_callback_val_macro_f1'] for r in trials])
        s_f1=np.array([r['val_s_f1'] for r in trials]);s_rec=np.array([r['val_s_sensitivity'] for r in trials])
        grouped.append({'config_index':ci,'config':cfg,'mean_val_macro_f1':float(macro.mean()),
            'sd_val_macro_f1':float(macro.std(ddof=1)),'mean_val_s_f1':float(s_f1.mean()),
            'mean_val_s_sensitivity':float(s_rec.mean()),'mean_selected_epoch':float(np.mean([r['selected_epoch'] for r in trials]))})
    # Primary selection: highest mean validation macro-F1. Ties: S F1, then S
    # sensitivity, then smaller adversarial coefficient / simpler weight scheme.
    winner=max(grouped,key=lambda r:(r['mean_val_macro_f1'],r['mean_val_s_f1'],r['mean_val_s_sensitivity'],-r['config'].get('adv_lambda',0)))
    summary[method]={'selected':winner,'all_configs':grouped}

out={'protocol':'train/validation only; final test records were not loaded',
     'train_records':train_ids,'validation_records':val_ids,'excluded_test_ids_used_only_to_define_train_ids':test_ids,
     'train_counts':np.bincount(yt,minlength=3).tolist(),'validation_counts':np.bincount(yv,minlength=3).tolist(),
     'search':{'learning_rates':LR,'adversarial_lambdas':LAMBDAS,'dropout_values':[0.,.25],
       'class_weight_schemes':['inverse','sqrt_inverse'],'seeds':SEEDS,'max_epochs':MAX_EPOCHS,
       'batch_size':BATCH,'patience':PATIENCE,'configs':sum(map(len,search.values())),
       'runs':len(results),'maximum_epoch_runs':len(results)*MAX_EPOCHS},
     'gradient_reversal_probe':{'expected_gradient':[-.15],'observed_gradient':probe_gradient.tolist(),'status':'PASS'},
     'summary':summary,'trials':results,'wall_seconds':round(time.time()-start_all,2)}
(PROJECT/'results/validation_tuning.json').write_text(json.dumps(out,indent=2))
selected={m:summary[m]['selected']['config'] for m in summary}
(PROJECT/'results/selected_configs.json').write_text(json.dumps(selected,indent=2))
print('TUNING_COMPLETE',json.dumps({'selected':selected,'wall_seconds':out['wall_seconds']},indent=2),flush=True)
