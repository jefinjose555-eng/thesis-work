"""Learned task-risk scores for the 100-task TAWOS subgraph (supplementary).
Target: log(1 + time spent) of issues that have a logged time and are NOT among the 100 subgraph tasks.
Features: event_count, status_changes, log(1+span_hours), n_links.  Models: XGBoost, simplified ANFIS, compact KAN-style net.
Output: learned_risk.csv (rank-based risk in [0.05, 0.99] per model and a hybrid = mean of the three ranks) and learned_risk_cv.json."""
import csv, json, os, numpy as np
from sklearn.model_selection import RepeatedKFold
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
from xgboost import XGBRegressor
D = os.environ.get('TAWOS_DIR', 'tawos_extracted')
def feats(r):
    nl = len([k for k in (r['linked_keys'] or '').replace(';', ',').split(',') if k.strip()])
    return [float(r['event_count'] or 0), float(r['status_changes'] or 0), np.log1p(max(float(r['span_hours'] or 0), 0)), nl]
sub = {r['issue_id'] for r in csv.DictReader(open(f'{D}/dag_pert_ready/tasks_pert.csv'))}
tasks = [r['task_id'] for r in csv.DictReader(open(f'{D}/dag_pert_ready/tasks_pert.csv'))]
X, y, Xt, tid = [], [], {}, {}
for r in csv.DictReader(open(f'{D}/tawos_tasks_and_links.csv')):
    ts = float(r['timespent_hours'] or 0)
    if r['issue_id'] in sub: Xt[r['issue_id']] = feats(r)
    elif ts > 0: X.append(feats(r)); y.append(np.log1p(ts))
X, y = np.array(X), np.array(y)
order = [r['issue_id'] for r in csv.DictReader(open(f'{D}/dag_pert_ready/tasks_pert.csv'))]
XT = np.array([Xt[i] for i in order]); print('train n', len(y), 'subgraph tasks', len(XT))

class ANFIS:
    def __init__(s, k=6, lam=1.0): s.k = k; s.lam = lam
    def _w(s, Z):
        d = (Z[:, None, :] - s.c[None]) / s.s[None]; w = np.exp(-0.5 * (d ** 2).sum(2)); return w / (w.sum(1, keepdims=True) + 1e-12)
    def _design(s, Z):
        w = s._w(Z); A = np.hstack([Z, np.ones((len(Z), 1))]); return (w[:, :, None] * A[:, None, :]).reshape(len(Z), -1)
    def fit(s, X, y):
        s.sc = StandardScaler().fit(X); Z = s.sc.transform(X)
        km = KMeans(s.k, n_init=5, random_state=0).fit(Z); s.c = km.cluster_centers_
        s.s = np.array([Z[km.labels_ == i].std(0) + 0.3 if (km.labels_ == i).sum() > 2 else np.ones(Z.shape[1]) for i in range(s.k)])
        Dm = s._design(Z); s.th = np.linalg.solve(Dm.T @ Dm + s.lam * np.eye(Dm.shape[1]), Dm.T @ y); return s
    def predict(s, X): return s._design(s.sc.transform(X)) @ s.th

class KANLite:
    """KAN-style network [4, H, 1]: every edge carries a learnable piecewise-linear function (K knots on [-1, 1]);
    node = sum of incoming edge functions; trained with Adam (H=3 hidden nodes, K=5 knots; chosen by a small search on the same CV folds, so its R2 is slightly optimistic). Not the B-spline KAN of Liu et al. (2024)."""
    def __init__(s, H=3, K=5, epochs=800, lr=0.02, smooth=1e-3, seed=0): s.H, s.K, s.ep, s.lr, s.sm, s.seed = H, K, epochs, lr, smooth, seed
    def _eval(s, C, x):
        t = (np.clip(x, -1, 1) + 1) / 2 * (s.K - 1); i = np.minimum(t.astype(int), s.K - 2); w = t - i; return i, w
    def _fwd(s, Z):
        n = len(Z); z = np.zeros((n, s.H))
        s.I = []; 
        for a in range(Z.shape[1]):
            i, w = s._eval(None, Z[:, a]); s.I.append((i, w))
            z += s.C1[a][:, i].T * (1 - w)[:, None] + s.C1[a][:, i + 1].T * w[:, None]
        u = np.tanh(z); s.u = u; s.z = z
        i2 = np.minimum(((u + 1) / 2 * (s.K - 1)).astype(int), s.K - 2); w2 = ((u + 1) / 2 * (s.K - 1)) - i2
        s.I2 = (i2, w2); out = s.b.copy() * np.ones(n)
        for j in range(s.H): out += s.C2[j][i2[:, j]] * (1 - w2[:, j]) + s.C2[j][i2[:, j] + 1] * w2[:, j]
        return out
    def fit(s, X, y):
        rng = np.random.RandomState(s.seed); s.sc = StandardScaler().fit(X); Z = np.clip(s.sc.transform(X) / 3, -1, 1)
        s.ym = y.mean(); yc = y - s.ym; n, d = Z.shape
        s.C1 = [rng.normal(0, 0.3, (s.H, s.K)) for _ in range(d)]; s.C2 = rng.normal(0, 0.3, (s.H, s.K)); s.b = np.array(0.0)
        P = s.C1 + [s.C2, s.b]; M = [np.zeros_like(p) for p in P]; V = [np.zeros_like(p) for p in P]; h = 2 / (s.K - 1)
        for t in range(1, s.ep + 1):
            out = s._fwd(Z); g = 2 * (out - yc) / n
            G1 = [np.zeros_like(c) for c in s.C1]; G2 = np.zeros_like(s.C2); gb = np.array(g.sum())
            i2, w2 = s.I2; du = np.zeros((n, s.H))
            for j in range(s.H):
                np.add.at(G2[j], i2[:, j], g * (1 - w2[:, j])); np.add.at(G2[j], i2[:, j] + 1, g * w2[:, j])
                du[:, j] = g * (s.C2[j][i2[:, j] + 1] - s.C2[j][i2[:, j]]) / (h / 2)
            dz = du * (1 - s.u ** 2)
            for a in range(d):
                i, w = s.I[a]
                for j in range(s.H):
                    np.add.at(G1[a][j], i, dz[:, j] * (1 - w)); np.add.at(G1[a][j], i + 1, dz[:, j] * w)
            Gs = G1 + [G2, gb]
            for k, (p, gk) in enumerate(zip(P, Gs)):
                M[k] = 0.9 * M[k] + 0.1 * gk; V[k] = 0.999 * V[k] + 0.001 * gk ** 2
                upd = s.lr * (M[k] / (1 - 0.9 ** t)) / (np.sqrt(V[k] / (1 - 0.999 ** t)) + 1e-8)
                if p.ndim: p -= upd
                else: s.b = s.b - upd; P[-1] = s.b
        return s
    def predict(s, X): return s._fwd(np.clip(s.sc.transform(X) / 3, -1, 1)) + s.ym

mk = {'XGBoost': lambda: XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=0, n_jobs=1),
      'ANFIS (simplified)': lambda: ANFIS(6), 'KAN-style (compact)': lambda: KANLite()}
cv = {k: {'R2': [], 'MAE': []} for k in mk}
for tr, te in RepeatedKFold(n_splits=5, n_repeats=2, random_state=42).split(X):
    for k, f in mk.items():
        p = f().fit(X[tr], y[tr]).predict(X[te]); cv[k]['R2'].append(r2_score(y[te], p)); cv[k]['MAE'].append(mean_absolute_error(y[te], p))
res = {k: {m: [float(np.mean(v)), float(np.std(v))] for m, v in d.items()} for k, d in cv.items()}
for k, d in res.items(): print(k, {m: f'{v[0]:.3f}+-{v[1]:.3f}' for m, v in d.items()})
pred = {k: f().fit(X, y).predict(XT) for k, f in mk.items()}
def rank(a): r = np.argsort(np.argsort(a)).astype(float) / (len(a) - 1); return 0.05 + 0.94 * r
rk = {k: rank(v) for k, v in pred.items()}; hyb = np.mean([rk[k] for k in rk], axis=0)
with open('learned_risk.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['task_id', 'issue_id', 'pred_log_hours_xgb', 'pred_log_hours_anfis', 'pred_log_hours_kan', 'risk_xgb', 'risk_anfis', 'risk_kan', 'risk_hybrid'])
    for n, t in enumerate(tasks):
        w.writerow([t, order[n]] + [round(float(pred[k][n]), 4) for k in mk] + [round(float(rk[k][n]), 4) for k in mk] + [round(float(hyb[n]), 4)])
cor = np.corrcoef([rk['XGBoost'], rk['ANFIS (simplified)'], rk['KAN-style (compact)'], hyb])
json.dump({'train_n': int(len(y)), 'folds': 10, 'cv': res, 'rank_corr_xgb_anfis_kan_hybrid': cor.round(3).tolist()}, open('learned_risk_cv.json', 'w'), indent=1)
print('rank corr', cor.round(2).tolist())