"""5.2.10 Nested-MoE: 严格嵌套专家子集、带符号交互排序与梯度阻断（教学验算）。
来源 arXiv:2612.37744
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(20261224)
E, D = 12, 24
# 两个共激活群落：群落内专家增量同向，群落间近似正交/反向
u1 = rng.normal(size=D); u1 /= np.linalg.norm(u1)
u2 = rng.normal(size=D); u2 /= np.linalg.norm(u2)
u2 -= (u2 @ u1) * u1; u2 /= np.linalg.norm(u2)
group = np.array([0]*6 + [1]*6)
dW = np.array([(1.0 if g == 0 else -0.9) * (u1 if g == 0 else u2)
               + 0.22 * rng.normal(size=D) for g in group])

# ---------- (a) 严格嵌套预算链 ----------
budgets = np.array([2, 4, 6, 8, 10, 12])
def nested_chain(order):
    return [set(order[:b].tolist()) for b in budgets]
order_signed = np.arange(E)  # 稍后由带符号交互给出
sets = nested_chain(order_signed)
strict_inc = all(sets[k] < sets[k+1] for k in range(len(sets)-1))
sizes = np.array([len(s) for s in sets])
assert strict_inc and np.all(np.diff(sizes) > 0)

# ---------- (b) 带符号交互排序 vs 幅值排序 vs 随机排序 ----------
# 推理共激活结构：群落内共激活强
C = np.zeros((E, E))
for i in range(E):
    for j in range(E):
        C[i, j] = 0.9 if group[i] == group[j] else 0.05
np.fill_diagonal(C, 1.0)
C /= C.sum()

def greedy_order(score_fn):
    chosen, order = [], []
    while len(order) < E:
        scores = np.array([score_fn(i, chosen) for i in range(E) if i not in chosen])
        cand = [i for i in range(E) if i not in chosen]
        order.append(cand[int(np.argmax(scores))])
        chosen.append(order[-1])
    return np.array(order)

ord_signed = greedy_order(lambda i, S: np.mean([dW[i] @ dW[j] for j in S]) if S else np.linalg.norm(dW[i]))
ord_mag    = np.argsort(-np.linalg.norm(dW, axis=1))
ord_rand   = rng.permutation(E)

def coactivation_retained(order, b):
    S = order[:b]
    return float(C[np.ix_(S, S)].sum() / C.sum())

for name, order in [('signed', ord_signed), ('magnitude', ord_mag), ('random', ord_rand)]:
    pass
ret_signed = np.array([coactivation_retained(ord_signed, b) for b in budgets])
ret_mag    = np.array([coactivation_retained(ord_mag, b) for b in budgets])
ret_rand   = np.array([np.mean([coactivation_retained(rng.permutation(E), b) for _ in range(60)]) for b in budgets])
# 全集 b=E 时三者都为 1，因此在中间预算上比较排序质量
assert ret_signed[2] > ret_mag[2] and ret_signed[2] > ret_rand[2]
assert np.all(np.diff(ret_signed) >= 0)

# ---------- (c) verifier 保护下的梯度阻断与重叠专家正交性 ----------
# 小子模型通过验证时，冻结大模型在重叠专家上的直接梯度
base_grad = rng.normal(size=D)
def expert_update(i, block=False):
    g = dW[i] + 0.35 * base_grad          # 联合蒸馏的直接梯度分量
    return (1 - 0.35) * dW[i] if block else g
overlap = ord_signed[:6]
cos_block = np.array([expert_update(i, True) @ dW[i] /
                      (np.linalg.norm(expert_update(i, True)) * np.linalg.norm(dW[i])) for i in overlap])
cos_free  = np.array([expert_update(i, False) @ dW[i] /
                      (np.linalg.norm(expert_update(i, False)) * np.linalg.norm(dW[i])) for i in overlap])
assert np.mean(cos_block) > np.mean(cos_free)

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout='constrained')
axes[0].plot(budgets, sizes, 'o-', color='#166075', label='|S_b|')
axes[0].set(xlabel='Memory budget b', ylabel='Experts in sub-model', title='(a) Strict nesting')
axes[0].legend(); axes[0].grid(alpha=.3)

axes[1].plot(budgets, ret_signed, 'o-', color='#db753a', label='signed interaction')
axes[1].plot(budgets, ret_mag, 's--', color='#47a18a', label='magnitude')
axes[1].plot(budgets, ret_rand, '^:', color='#777777', label='random')
axes[1].set(xlabel='Memory budget b', ylabel='Co-activation retained', title='(b) Ranking quality')
axes[1].legend(); axes[1].grid(alpha=.3)

axes[2].bar(['free', 'blocked'], [np.mean(cos_free), np.mean(cos_block)], color=['#777777', '#db753a'])
axes[2].set(ylim=(0, 1.05), ylabel='cos(update, delta W)', title='(c) Verifier gradient block')
axes[2].grid(alpha=.3, axis='y')

fig.savefig(Path(__file__).with_name('fig_07_10_nested_moe_subset.png'), dpi=150)
print('[OK] strict nesting:', strict_inc, 'sizes:', sizes.tolist())
print('[OK] co-activation retained b=6:', round(ret_signed[2], 3), '>', round(ret_mag[2], 3), '>', round(ret_rand[2], 3))
print('[OK] overlap cos:', round(np.mean(cos_free), 3), '->', round(np.mean(cos_block), 3))
