import json, collections, glob, numpy as np
from scipy import stats
O='/home/claude/work/fix/out/'
def load(fns):
    g=collections.defaultdict(dict)
    for fn in fns:
        for r in json.load(open(fn)):
            if 'policy' in r: g[(r['policy'],r['iters'])][r['seed']]=r
    return g
M=load([O+'tawos_main.json',O+'tawos_main_b.json'])
LR={c:load([O+f'lr_risk_{c}.json']) for c in ('xgb','anfis','kan','hybrid')}
RR=collections.defaultdict(list)
for fn in glob.glob(O+'rr_[0-9]*.json'):
    for r in json.load(open(fn)):
        if r.get('policy')=='risk': RR[r['iters']].append(r['p85'])
def arr(g,k): return np.array([g[k][s]['p85'] for s in sorted(g[k])])
def ci(a): return a.mean(), a.std(ddof=1), 1.96*a.std(ddof=1)/len(a)**.5
IT=(2,10,25,40)
if __name__=='__main__':
    print('seeds',len(M[('ml',2)]),'rr',{k:len(v) for k,v in RR.items()})
    b=arr(M,('baseline',0)); print('baseline',ci(b))
    for p in ('ml','risk','cp','cr','crx'):
        print(p,[round(arr(M,(p,i)).mean(),1) for i in IT])
    for c in LR: print(c,[round(arr(LR[c],('risk',i)).mean(),1) for i in IT])
    for i in IT: 
        a=np.array(RR[i]); print('rnd',i,len(a),round(a.mean(),1),a.min(),a.max())
