"""Exploratory evaluation of learned estimators on the TAWOS task table (not wired into the pipeline).
Target: log1p(timespent_hours). Features: event_count, status_changes, log1p(span_hours), n_links.
Repeated 5-fold CV x 5 repeats. Models: mean baseline, Ridge, XGBoost, simplified ANFIS (numpy)."""
import csv, json, os, numpy as np
from sklearn.model_selection import RepeatedKFold
from sklearn.linear_model import Ridge
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor
P=os.path.join(os.environ.get('TAWOS_DIR','tawos_extracted'),'tawos_tasks_and_links.csv')
X=[];y=[]
for r in csv.DictReader(open(P)):
    try: ts=float(r['timespent_hours'] or 0)
    except: ts=0
    if ts<=0: continue
    nl=len([k for k in (r['linked_keys'] or '').replace(';',',').split(',') if k.strip()])
    X.append([float(r['event_count'] or 0),float(r['status_changes'] or 0),np.log1p(max(float(r['span_hours'] or 0),0)),nl]); y.append(np.log1p(ts))
X=np.array(X);y=np.array(y);print('n',len(y),'y mean',y.mean(),'sd',y.std())

class ANFIS:
    """First-order Sugeno; K rules with Gaussian MFs centred by k-means on standardised inputs, widths from cluster spread;
    consequents (linear) solved by ridge least squares (hybrid-learning forward pass only; premise parameters not back-propagated)."""
    def __init__(s,k=6,lam=1.0): s.k=k;s.lam=lam
    def _w(s,Z):
        d=(Z[:,None,:]-s.c[None])/s.s[None]; w=np.exp(-0.5*(d**2).sum(2)); return w/(w.sum(1,keepdims=True)+1e-12)
    def _design(s,Z):
        w=s._w(Z); A=np.hstack([Z,np.ones((len(Z),1))]); return (w[:,:,None]*A[:,None,:]).reshape(len(Z),-1)
    def fit(s,X,y):
        s.sc=StandardScaler().fit(X); Z=s.sc.transform(X)
        km=KMeans(s.k,n_init=5,random_state=0).fit(Z); s.c=km.cluster_centers_
        s.s=np.array([Z[km.labels_==i].std(0)+0.3 if (km.labels_==i).sum()>2 else np.ones(Z.shape[1]) for i in range(s.k)])
        D=s._design(Z); s.th=np.linalg.solve(D.T@D+s.lam*np.eye(D.shape[1]),D.T@y); return s
    def predict(s,X): return s._design(s.sc.transform(X))@s.th
models={'Mean baseline':lambda:None,'Ridge':lambda:Ridge(1.0),
 'XGBoost':lambda:XGBRegressor(n_estimators=200,max_depth=3,learning_rate=0.05,subsample=0.8,random_state=0,n_jobs=1),
 'ANFIS (simplified, 6 rules)':lambda:ANFIS(6)}
res={k:{'MAE':[],'RMSE':[],'R2':[]} for k in models}
for tr,te in RepeatedKFold(n_splits=5,n_repeats=5,random_state=42).split(X):
    for k,f in models.items():
        if k=='Mean baseline': p=np.full(len(te),y[tr].mean())
        else: m=f().fit(X[tr],y[tr]); p=m.predict(X[te])
        res[k]['MAE'].append(mean_absolute_error(y[te],p)); res[k]['RMSE'].append(mean_squared_error(y[te],p)**.5); res[k]['R2'].append(r2_score(y[te],p))
out={'n':len(y),'folds':25,'models':{k:{m:[float(np.mean(v)),float(np.std(v))] for m,v in d.items()} for k,d in res.items()}}
# XGBoost feature importance on full data
xg=XGBRegressor(n_estimators=200,max_depth=3,learning_rate=0.05,subsample=0.8,random_state=0,n_jobs=1).fit(X,y)
out['xgb_importance']=dict(zip(['event_count','status_changes','log_span_hours','n_links'],[float(v) for v in xg.feature_importances_]))
json.dump(out,open('risk_models.json','w'),indent=1)
for k,d in out['models'].items(): print(k,{m:f'{v[0]:.3f}±{v[1]:.3f}' for m,v in d.items()})
print(out['xgb_importance'])
