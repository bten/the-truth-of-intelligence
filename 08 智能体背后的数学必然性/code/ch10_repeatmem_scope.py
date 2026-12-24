"""3.1.6 RepeatMem: 范围完备查询的布尔倒排覆盖与成本权衡（教学验算）。
来源 arXiv:2612.34253
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(20261224)
S = 2000                                     # session 数
K = 30                                       # 键数
keys = [set(rng.choice(K, size=rng.integers(1, 5), replace=False).tolist()) for _ in range(S)]
# 倒排表 key -> session 集合
inv = {k: set(i for i in range(S) if k in keys[i]) for k in range(K)}

# 范围完备查询：布尔选择程序导出范围条件，要求覆盖所有命中 session
queries = []
for q in range(40):
    k1, k2, k3 = rng.choice(K, 3, replace=False)
    queries.append((k1, k2, k3))
def truth(q):
    k1, k2, k3 = q
    return set(i for i in range(S) if (k1 in keys[i]) and ((k2 in keys[i]) or (k3 in keys[i])))

# 三种检索策略：全扫描 / 级联(top-1 向量后扩展) / 范围感知倒排并集
def cascade(q, beam=8):
    k1, k2, k3 = q
    # 仅按第 1 个键的向量相似度取 beam 个候选，再扩展邻域
    ranked = sorted(inv[k1], key=lambda i: -len(keys[i] & {k1, k2, k3}))[:beam]
    return set(ranked), S + beam           # 全扫描向量打分 + beam 扩展成本

def scope_aware(q):
    k1, k2, k3 = q
    cand = inv[k1] & (inv[k2] | inv[k3])
    cost = len(inv[k1]) + len(inv[k2]) + len(inv[k3])
    return cand, cost

recall_full, recall_casc, recall_scope = [], [], []
cost_full, cost_casc, cost_scope = [], [], []
for q in queries:
    t = truth(q)
    recall_full.append(1.0); cost_full.append(S)
    c, cost = cascade(q); recall_casc.append(len(c & t) / max(len(t), 1)); cost_casc.append(cost)
    c, cost = scope_aware(q); recall_scope.append(len(c & t) / max(len(t), 1)); cost_scope.append(cost)
assert np.mean(recall_scope) == 1.0 and np.mean(recall_full) == 1.0
assert np.mean(recall_casc) < 0.85
assert np.mean(cost_scope) < 0.35 * S

# 键特异性排序：IDF 型权重让稀有键命中排前
def idf(k): return float(np.log(S / (len(inv[k]) + 1)))
def rank_scores(q, use_idf=True):
    k1, k2, k3 = q
    out = []
    for i in truth(q):
        hit = (k1 in keys[i]) + (k2 in keys[i]) + (k3 in keys[i])
        w = sum(idf(k) for k in (k1, k2, k3) if k in keys[i]) if use_idf else hit
        out.append((i, w))
    return [i for i, _ in sorted(out, key=lambda x: -x[1])]
# 用"高特异性键命中占比"作为排序质量代理
def specificity_precision(q, ranked, top=10):
    qkeys = set(q)
    w = {k: idf(k) for k in qkeys}
    top_w = sum(w[k] for i in ranked[:top] for k in (keys[i] & qkeys))
    all_w = sum(w[k] for i in ranked for k in (keys[i] & qkeys))
    return top_w / max(all_w, 1e-9)
spec_idf = np.mean([specificity_precision(q, rank_scores(q, True)) for q in queries])
spec_uni = np.mean([specificity_precision(q, rank_scores(q, False)) for q in queries])
assert spec_idf > spec_uni

fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), layout='constrained')
axes[0].bar(['full scan', 'cascade', 'scope-aware'], [np.mean(recall_full), np.mean(recall_casc), np.mean(recall_scope)],
            color=['#777777', '#db753a', '#166075'])
axes[0].set(ylim=(0, 1.05), ylabel='Recall (scope-complete)', title='(a) Coverage guarantee')
axes[0].grid(alpha=.3, axis='y')
axes[1].scatter(cost_casc, recall_casc, s=18, color='#db753a', label='cascade')
axes[1].scatter(cost_scope, recall_scope, s=18, color='#166075', label='scope-aware')
axes[1].set(xlabel='Retrieval cost (scanned sessions)', ylabel='Recall', title='(b) Cost-recall Pareto')
axes[1].legend(); axes[1].grid(alpha=.3)

fig.savefig(Path(__file__).with_name('fig_08_10_repeatmem_scope.png'), dpi=150)
print('[OK] recall full/cascade/scope:', round(np.mean(recall_full), 3), round(np.mean(recall_casc), 3), round(np.mean(recall_scope), 3))
print('[OK] mean cost scope:', round(np.mean(cost_scope), 1), 'vs full', S)
print('[OK] IDF ranking specificity:', round(spec_idf, 3), '>', round(spec_uni, 3))
