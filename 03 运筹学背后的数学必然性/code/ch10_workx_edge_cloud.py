"""5.2.10 WorkX: 端云路由的隐私-成本-延迟在线对偶与增量上下文（教学验算）。
来源 arXiv:2612.36899
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(20261224)
T = 120
priv = rng.uniform(0, 1, T)                  # 隐私敏感度
comp = rng.uniform(0, 1, T)                  # 推理复杂度
tol = rng.uniform(0, 1, T)                   # 延迟容忍
c_cloud = 0.4 + 2.5 * comp                   # 云 token 成本
e_local = 0.8 + 1.8 * comp + 0.9 * (1 - tol) # 端侧算力/时延成本
priv_risk = 0.8 * priv                       # 上云隐私代价

# 拉格朗日松弛：上云的净收益 gain_i = e_local_i + mu*heat_i - c_cloud_i - rho*priv_risk_i
# 单位云 token 净收益 score_i = gain_i / c_cloud_i；预算 B 下的阈值即云 token 的影子价格 lam*
def scores(mu, rho=1.0):
    return (e_local + mu * 0.8 - c_cloud - rho * priv_risk) / c_cloud

def route_by_price(lam, mu, rho=1.0):
    return scores(mu, rho) > lam

B = 0.42 * c_cloud.sum()                     # 预算：只允许 42% 云 token
s0 = scores(0.0)
order = np.argsort(-s0)
dec_dual = np.zeros(T, dtype=bool)
cum = 0.0
for i in order:
    if cum + c_cloud[i] <= B:
        dec_dual[i] = True; cum += c_cloud[i]
lam_star = float(s0[order[dec_dual.sum()]])  # 边际阈值（被拒绝的最高出价）
assert np.allclose(cum, (dec_dual * c_cloud).sum())
dec_all_cloud = np.ones(T, dtype=bool)
dec_naive = comp > 0.50                      # 朴素策略：复杂任务一律上云
cloud_all, cloud_naive, cloud_dual = [c_cloud[d].sum() for d in (dec_all_cloud, dec_naive, dec_dual)]
assert cloud_dual <= B * 1.001
assert cloud_dual < cloud_all and cloud_dual < cloud_naive
saving = 1 - cloud_dual / cloud_all
assert saving > 0.40

# 热约束：mu 上升（设备变热/节流）→ 端侧等效成本上升 → 更多请求上云
mus = np.linspace(0, 2.5, 11)
cloud_mu = np.array([float(c_cloud[route_by_price(lam_star * 0.4, mu)].sum() / c_cloud.sum()) for mu in mus])
assert cloud_mu[-1] > cloud_mu[0]

# 共享执行历史下的增量上下文：每轮新增 O(1)，累计 O(T)；重发则 O(T^2)
Ts = np.arange(1, T + 1)
inc_cost = np.cumsum(np.ones(T)) * 120       # 每轮仅增量 120 token
resend_cost = 120 * Ts * (Ts + 1) / 2        # 每轮重发全部历史
assert resend_cost[-1] / inc_cost[-1] > 50

fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout='constrained')
axes[0].bar(['all cloud', 'complexity', 'online dual'], [cloud_all, cloud_naive, cloud_dual],
            color=['#999999', '#db753a', '#166075'])
axes[0].axhline(B, ls='--', color='#333333', label='Budget B')
axes[0].set(ylabel='Cloud tokens', title='(a) Budget-constrained routing')
axes[0].legend(); axes[0].grid(alpha=.3, axis='y')
axes[1].plot(mus, cloud_mu, 'o-', color='#db753a')
axes[1].set(xlabel='Thermal shadow price mu', ylabel='Cloud share', title='(b) Thermal feedback')
axes[1].grid(alpha=.3)
axes[2].plot(Ts, inc_cost / 1e6, color='#166075', label='shared incremental')
axes[2].plot(Ts, resend_cost / 1e6, color='#db753a', label='full resend')
axes[2].set(xlabel='Turn T', ylabel='Cumulative context (M tok)', title='(c) O(T) vs O(T^2)')
axes[2].legend(); axes[2].grid(alpha=.3)

fig.savefig(Path(__file__).with_name('fig_03_10_workx_edge_cloud.png'), dpi=150)
print('[OK] cloud token saving:', round(saving * 100, 1), '% (dual price lam=', round(lam_star, 3), ')')
print('[OK] thermal mu 0->2.5 cloud share:', round(cloud_mu[0], 3), '->', round(cloud_mu[-1], 3))
print('[OK] incremental vs resend ratio:', round(resend_cost[-1] / inc_cost[-1], 1))
