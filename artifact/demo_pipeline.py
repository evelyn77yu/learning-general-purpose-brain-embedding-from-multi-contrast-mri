"""Pedagogical multi-contrast pipeline on explicitly SYNTHETIC volumes, CPU only.
No patient data, RadFM weights, clinical validation or realistic MRI is produced.
The alignment step uses a known synthetic shift, not an estimated registration.
"""
from pathlib import Path
import argparse,json,sys
import numpy as np
from scipy.ndimage import shift,zoom,gaussian_filter
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold,GridSearchCV
from sklearn.metrics import balanced_accuracy_score

def run(out):
 out.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(20261107);n=40;size=20
 grid=np.stack(np.meshgrid(*[np.linspace(-1,1,size)]*3,indexing='ij'))
 radius=np.sqrt((grid**2).sum(0));mask=radius<.85
 core=np.exp(-((radius/.45)**2));ring=np.exp(-((radius-.60)/.13)**2)
 volumes=[];labels=[];before=[];after=[]
 known_shift=(1.,-1.,0.)
 for i in range(n):
  y=i%2;amp=1+.12*y+rng.normal(0,.05)
  t1=(amp*core+.3*ring)*mask;t2=(.45*amp*core+ring)*mask;flair=(.65*amp*core+.7*ring)*mask
  v=np.array([a+rng.normal(0,.02,a.shape)*mask for a in (t1,t2,flair)])
  mis=shift(v[1],known_shift,order=1,mode='constant');aligned=shift(mis,tuple(-x for x in known_shift),order=1,mode='constant')
  before.append(float(np.mean((mis-v[1])**2)));after.append(float(np.mean((aligned-v[1])**2)));v[1]=aligned
  # Fixed geometry/brain mask is known from this synthetic construction.
  bias=1+.15*grid[0];v=v*bias;v=v/bias
  norm=[]
  for a in v:
   z=(a-a[mask].mean())/(a[mask].std()+1e-8);z[~mask]=0
   norm.append(zoom(gaussian_filter(z,.5),.5,order=1))
  volumes.append(norm);labels.append(y)
 X=np.array(volumes,dtype=np.float32);y=np.array(labels)
 np.savez_compressed(out/'synthetic_multicontrast.npz',volumes=X,synthetic_label=y,known_shift=known_shift)
 # PCA is an educational shared low-dimensional representation fitted WITHIN folds.
 features=X.mean(1).reshape(n,-1);outer=StratifiedKFold(5,shuffle=True,random_state=20261107);scores=[]
 for tr,te in outer.split(features,y):
  pipe=make_pipeline(StandardScaler(),PCA(n_components=4,svd_solver='full'),LogisticRegression(max_iter=2000))
  inner=StratifiedKFold(3,shuffle=True,random_state=20261108)
  model=GridSearchCV(pipe,{'logisticregression__C':[.01,.1,1]},cv=inner,scoring='balanced_accuracy').fit(features[tr],y[tr])
  scores.append(float(balanced_accuracy_score(y[te],model.predict(features[te]))))
 result={'scope':'synthetic teaching example only; not a clinical result or RadFM replication','n_synthetic_subjects':n,'input_shape':list(X.shape),
  'geometry':'fixed identity axes; known shift applied then reversed; not estimated registration','alignment_MSE_before':float(np.mean(before)),
  'alignment_MSE_after':float(np.mean(after)),'nested_probe_BA_folds':scores,'nested_probe_BA_mean':float(np.mean(scores)),
  'transform_scope':'scaler and PCA fitted within each inner and outer training fold','python':sys.version.split()[0], 'numpy':np.__version__}
 assert X.shape==(40,3,10,10,10) and np.isfinite(X).all()
 assert result['alignment_MSE_after']<result['alignment_MSE_before']
 (out/'demo_result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path('demo_output'));run(p.parse_args().out)
