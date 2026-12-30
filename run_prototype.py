import random, json, io, contextlib, statistics as st
import adaptive_pipeline as ap
tasks=[{"id":1,"name":"Architecture Blueprint","opt":15,"ml":20,"pess":30,"deps":[]},
{"id":2,"name":"Core Pipeline Engine","opt":30,"ml":45,"pess":65,"deps":[1]},
{"id":3,"name":"Dashboard Interface","opt":15,"ml":25,"pess":40,"deps":[1]},
{"id":4,"name":"System Integration","opt":25,"ml":35,"pess":55,"deps":[2,3]},
{"id":5,"name":"Risk Model Validation","opt":20,"ml":30,"pess":50,"deps":[2]}]
app=ap.build_adaptive_pipeline()
def run(seed,target=100.0):
    random.seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        r=app.invoke({"raw_tasks":[dict(t,deps=list(t['deps'])) for t in tasks],"simulation_runs":500,"iteration_count":0,"dag_metrics":{},"risk_report":"","optimization_log":[]})
    return r
out={}
r=run(42); out['seed42']={'log':r['optimization_log'],'report':r['risk_report'],'iters':r['iteration_count']}
print(r['optimization_log'])
init=[];fin=[];it=[]
for s in range(1,31):
    r=run(s); lg=r['optimization_log']
    import re
    p=[float(re.search(r'\(([\d.]+) hrs\)',x).group(1)) for x in lg if 'breached' in x]
    f=float(re.search(r'([\d.]+) hours',r['risk_report']).group(1))
    init.append(p[0] if p else f); fin.append(f); it.append(r['iteration_count'])
out['n30']={'init_mean':st.mean(init),'init_sd':st.stdev(init),'fin_mean':st.mean(fin),'fin_sd':st.stdev(fin),'iters':it,'init':init,'fin':fin}
print({k:v for k,v in out['n30'].items() if k not in('init','fin')})
import os
os.makedirs('out',exist_ok=True)
json.dump(out,open('out/proto.json','w'))