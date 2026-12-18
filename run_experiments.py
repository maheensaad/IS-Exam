import os,struct,glob,csv,json,random,sys
os.environ['TF_CPP_MIN_LOG_LEVEL']='2'
import numpy as np
import tensorflow as tf
from pathlib import Path
D=Path(os.environ.get('MITBIH_DIR',Path(__file__).parent/'data'/'mit-bih-arrhythmia-database-1.0.0')); OUT=Path(__file__).parent/'results';OUT.mkdir(exist_ok=True)
SEED=int(sys.argv[1]) if len(sys.argv)>1 else 26
random.seed(SEED);np.random.seed(SEED);tf.random.set_seed(SEED)
# AAMI 3 class, records excluding paced; patient-corrected split matching colloquium.
DS1=[101,106,108,109,112,114,115,116,118,119,122,124,201,203,205,207,208,209,215,220,223,230]
# The exploratory DS2 holdout was retired after data-debugging access. Freeze the final
# patient-grouped holdout from eligible development candidate groups with this seed.
HOLDOUT_SEED=20261218
CANDIDATE_GROUPS=['101','106','108','112','114','115','116','118','122','201+202','205','207','208','209','215','220','223','230']
shuffled_groups=CANDIDATE_GROUPS.copy(); random.Random(HOLDOUT_SEED).shuffle(shuffled_groups)
LOCKED_GROUPS=shuffled_groups[:4]
assert set(LOCKED_GROUPS)=={'201+202','209','220','106'}
TEST=sorted(int(rec) for group in LOCKED_GROUPS for rec in group.split('+'))
VAL=[124,207] # development-only validation groups, selected to cover rare S and V support; 201/202 remain together in test
TRAIN=[r for r in DS1+[202] if r not in VAL+TEST]
SYM={1:'N',2:'L',3:'R',4:'a',5:'V',6:'F',7:'J',8:'A',9:'S',10:'E',11:'j',13:'Q',32:'[',34:'e'}
MAP={'N':0,'L':0,'R':0,'e':0,'j':0,'A':1,'a':1,'J':1,'S':1,'V':2,'E':2}

def ann(path):
 b=path.read_bytes();p=0;s=0;out=[]
 while p+1<len(b):
  w=b[p]|(b[p+1]<<8);p+=2;c=(w>>10)&63;inc=w&1023
  if c==0:s+=inc
  elif c==59:
   # WFDB SKIP stores a signed 32-bit *time difference* as two
   # little-endian 16-bit words, high word first (PDP-11 long format).
   hi=int.from_bytes(b[p:p+2],'little');lo=int.from_bytes(b[p+2:p+4],'little');delta=(hi<<16)|lo
   if delta>=2**31:delta-=2**32
   s+=delta;p+=4
  elif c in (60,61,62):pass # NUM/SUB/CHN values are in this pair's I bits
  elif c==63:p+=inc+(inc%2)
  else:
   s+=inc
   if c in SYM: out.append((s,SYM[c]))
 return out

def sig(rec):
 h=(D/f'{rec}.hea').read_text().splitlines(); first=h[0].split(); ns=int(first[1]);fs=float(first[2]); nsamp=int(first[3]); names=[]; gain=[]; baseline=[]
 for ln in h[1:1+ns]:
  z=ln.split(); names.append(z[-1]); g=z[2].split('/')[0];gain.append(float(g) if g else 200); baseline.append(float(z[4]) if len(z)>4 else 0)
 if 'MLII' not in names:raise ValueError(f'MLII not present in eligible record {rec}: {names}')
 ix=names.index('MLII')
 raw=np.fromfile(D/f'{rec}.dat',dtype=np.uint8)
 # format 212, pair packed 12-bit samples, channel interleaved
 n=(len(raw)//3)*2; a=raw[:(n//2)*3].reshape(-1,3).astype(np.int32)
 x1=a[:,0]+((a[:,1]&15)<<8);x2=a[:,2]+((a[:,1]&240)<<4)
 x1=np.where(x1>=2048,x1-4096,x1);x2=np.where(x2>=2048,x2-4096,x2)
 vals=np.stack([x1,x2],axis=1).reshape(-1)[:nsamp*ns]
 vals=vals.reshape(-1,ns)[:,ix]
 gi=gain[ix] if gain[ix]>0 else 200
 return (vals-baseline[ix])/gi,fs

def load(records):
 X=[];y=[];pid=[]
 for rec in records:
  x,fs=sig(rec); anns=ann(D/f'{rec}.atr'); peaks=[(s,c) for s,c in anns if c in MAP]
  if len(peaks)<2:continue
  for i,(s,c) in enumerate(peaks):
   # fixed 128-sample beat window, resampled from 256 samples at 360 Hz
   lo=s-90; hi=s+166
   if lo<0 or hi>len(x):continue
   beat=np.interp(np.linspace(0,255,128),np.arange(256),x[lo:hi]).astype('float32')
   beat=(beat-np.mean(beat))/(np.std(beat)+1e-6)
   X.append(beat);y.append(MAP[c]);pid.append(rec)
 return np.array(X)[...,None],np.array(y),np.array(pid)

print('Loading train/val/test data',flush=True)
Xt,yt,pt=load(TRAIN); Xv,yv,pv=load(VAL); Xe,ye,pe=load(TEST)
print('counts',len(yt),len(yv),len(ye),np.bincount(ye,minlength=3),flush=True)
assert not (set(TRAIN)&set(VAL) or set(TRAIN)&set(TEST) or set(VAL)&set(TEST))
assert 201 in TEST and 202 in TEST and 201 not in TRAIN+VAL and 202 not in TRAIN+VAL
for split_x,split_y in ((Xt,yt),(Xv,yv),(Xe,ye)):
 assert len(split_x)==len(split_y) and split_x.shape[1:]==(128,1)
 assert np.isfinite(split_x).all() and set(np.unique(split_y)).issubset({0,1,2})
# Compact, documented CNN approximations; adversarial head predicts subject identity through gradient reversal.
class GR(tf.keras.layers.Layer):
 def __init__(self,l=0.):super().__init__();self.l=l
 def call(self,x):
  l=self.l
  @tf.custom_gradient
  def rev(z):return z,lambda dy:-l*dy
  return rev(x)
def model(adversary=False,weights=None,learning_rate=1e-3,dropout=0.,adv_lambda=.005):
 inp=tf.keras.Input((128,1)); z=tf.keras.layers.Conv1D(16,7,padding='same',activation='relu')(inp);z=tf.keras.layers.MaxPool1D(2)(z);z=tf.keras.layers.Conv1D(32,5,padding='same',activation='relu')(z);z=tf.keras.layers.GlobalAveragePooling1D()(z);z=tf.keras.layers.Dense(32,activation='relu')(z)
 if dropout:z=tf.keras.layers.Dropout(dropout)(z)
 cls=tf.keras.layers.Dense(3,activation='softmax',name='class')(z)
 if adversary:
  dom=tf.keras.layers.Dense(len(DOMAIN_NAMES),activation='softmax',name='domain')(GR(adv_lambda/.1)(z));m=tf.keras.Model(inp,[cls,dom]);m.compile(tf.keras.optimizers.Adam(learning_rate),loss=['sparse_categorical_crossentropy','sparse_categorical_crossentropy'],loss_weights=[1,.1],metrics={'class':'accuracy'})
 else:m=tf.keras.Model(inp,cls);m.compile(tf.keras.optimizers.Adam(learning_rate),loss='sparse_categorical_crossentropy',metrics=['accuracy'])
 return m

def metrics(y,p):
 pred=p.argmax(1);C=np.zeros((3,3),int)
 for a,b in zip(y,pred):C[a,b]+=1
 sens=np.diag(C)/np.maximum(C.sum(1),1);prec=np.diag(C)/np.maximum(C.sum(0),1);f1=2*sens*prec/np.maximum(sens+prec,1e-12)
 return {'confusion':C.tolist(),'sensitivity':sens.tolist(),'precision':prec.tolist(),'f1':f1.tolist(),'macro_f1':float(f1.mean()),'balanced_accuracy':float(sens.mean()),'accuracy':float(np.mean(pred==y))}
def patient_group(rec): return 'patient_201_202' if int(rec) in (201,202) else str(int(rec))
DOMAIN_NAMES=sorted({patient_group(r) for r in pt})
DOMAIN_INDEX={name:i for i,name in enumerate(DOMAIN_NAMES)}
class ValMacroF1(tf.keras.callbacks.Callback):
 def __init__(self,x,y,patience=3):
  super().__init__();self.x=x;self.y=y;self.patience=patience;self.best=-1;self.wait=0;self.best_epoch=0;self.best_weights=None
 def on_epoch_end(self,epoch,logs=None):
  q=self.model.predict(self.x,verbose=0);q=q[0] if isinstance(q,(list,tuple)) else q
  score=metrics(self.y,q)['macro_f1']
  if score>self.best+1e-8:
   self.best=score;self.wait=0;self.best_epoch=epoch+1;self.best_weights=self.model.get_weights()
  else:
   self.wait+=1
   if self.wait>=self.patience:self.model.stop_training=True
 def on_train_end(self,logs=None):
  if self.best_weights is not None:self.model.set_weights(self.best_weights)
results={}; predictions={}
RUN_CONFIGS=json.loads(Path(os.environ['MITBIH_CONFIG_JSON']).read_text()) if os.environ.get('MITBIH_CONFIG_JSON') else {}
def class_weights(y,kind='inverse'):
 counts=np.bincount(y,minlength=3).astype(float);n=float(len(y))
 if kind=='inverse':raw=n/(3*np.maximum(counts,1))
 elif kind=='sqrt_inverse':
  raw=np.sqrt(n/np.maximum(counts,1));raw=raw/raw.mean()
 else:raise ValueError(f'unknown class-weight scheme: {kind}')
 return {i:float(raw[i]) for i in range(3)}
for name,adv,wtd in [('cnn',False,False),('adversarial',True,False),('weighted_adversarial',True,True)]:
 cfg=RUN_CONFIGS.get(name,{});print('fit',name,cfg,flush=True);m=model(adv,learning_rate=cfg.get('learning_rate',1e-3),dropout=cfg.get('dropout',0.),adv_lambda=cfg.get('adv_lambda',.005))
 if adv:
  trdom=np.array([DOMAIN_INDEX[patient_group(r)] for r in pt]); vdom=np.zeros(len(pv),int)
  # class weights in training only
  cw=class_weights(yt,cfg.get('class_weight','inverse')) if wtd else None
  sw=cw; swarr=np.array([sw[int(k)] for k in yt]) if sw else np.ones(len(yt)); cb=ValMacroF1(Xv,yv); hist=m.fit(Xt,[yt,trdom],sample_weight=[swarr,np.ones(len(yt))],validation_data=(Xv,[yv,vdom],[np.ones(len(yv)),np.zeros(len(yv))]),epochs=15,batch_size=256,verbose=0,callbacks=[cb])
  pred=m.predict(Xe,verbose=0)[0]
 else:
  cw=class_weights(yt,cfg.get('class_weight','inverse')) if wtd else None
  cb=ValMacroF1(Xv,yv); hist=m.fit(Xt,yt,validation_data=(Xv,yv),epochs=15,batch_size=256,verbose=0,class_weight=cw,callbacks=[cb])
  pred=m.predict(Xe,verbose=0)
 predictions[name]=pred.argmax(1)
 met=metrics(ye,pred);met['epochs']=len(hist.history['loss']);met['selected_epoch']=cb.best_epoch;met['best_val_macro_f1']=cb.best;met['train_counts']=np.bincount(yt,minlength=3).tolist();met['test_counts']=np.bincount(ye,minlength=3).tolist();met['config']=cfg;results[name]=met
 m.save(OUT/f'{name}_seed{SEED}.keras'); print(name,met,flush=True)
(OUT/f'results_seed{SEED}.json').write_text(json.dumps(results,indent=2))
for name, predicted in predictions.items():
 with open(OUT/f'test_predictions_{name}_seed{SEED}.csv','w') as f:
  w=csv.writer(f);w.writerow(['record','truth','predicted']);
  for r,a,b in zip(pe,ye,predicted):w.writerow([int(r),int(a),int(b)])
