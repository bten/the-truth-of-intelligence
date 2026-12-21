# -*- coding: utf-8 -*-
"""10.21 数值示意：KL 约束鲁棒 OT 的简化二类别模型

论文：Yu, Chen, Damoulas, Kaski, Caprio (2026), arXiv:2612.11935。
本脚本不是论文定理或实验的认证复现，只用二类别网格展示集合嵌套与 min 的方向：
外近似可行集更大，给出较小的下界候选；内近似可行集更小，给出较大的上界候选。
网格数值不是严格认证界；有限样本覆盖试验也只针对脚本假设的噪声模型。
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm, mathtext

HERE = os.path.dirname(os.path.abspath(__file__))
cn = next((fm.FontProperties(family=n) for n in ['SimHei', 'Microsoft YaHei', 'DejaVu Sans'] if os.path.exists(fm.findfont(fm.FontProperties(family=n)))), None)
plt.rcParams['font.sans-serif'] = [cn.get_name() if cn else 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
mathtext.fontset = 'dejavusans'
rng = np.random.default_rng(11935)

def kl(p, q):
    p, q = np.asarray(p, float), np.asarray(q, float)
    m = p > 0
    return float(np.sum(p[m] * np.log(p[m] / q[m])))

def ot_2d(p, q, cost):
    """二类别平衡 OT：2x2 耦合由 t∈[lo,hi] 决定，目标关于 t 仿射，取端点即可。"""
    p0, q0 = p[0], q[0]
    lo, hi = max(0.0, p0 + q0 - 1), min(p0, q0)
    ts = np.array([lo, hi])
    pi = np.stack([np.stack([ts, p0 - ts], axis=1), np.stack([q0 - ts, 1 - p0 - q0 + ts], axis=1)], axis=1)
    return float(np.min(np.sum(pi * cost[None], axis=(1, 2))))

print("=== KL-ROT 二类别数值示意（非认证复现）===")
p_true = np.array([0.6, 0.4]); eta = 0.1; n = 2000; delta = 0.1; p_min = 0.2
p_obs_model = (1 - eta) * p_true + eta * np.array([0.5, 0.5])
r_kl = 2.0 * np.sqrt(np.log(2 / delta) / (2 * n)) / p_min
cover = 0; N_sim = 500
for _ in range(N_sim):
    cnt = rng.multinomial(n, p_obs_model)
    p_obs = np.clip((cnt / n - eta * 0.5) / (1 - eta), 1e-6, 1)
    p_obs /= p_obs.sum()
    cover += kl(p_true, p_obs) <= r_kl
cover_rate = cover / N_sim
print(f"[覆盖示意] 设定半径 r={r_kl:.4f}，该简化模型中 500 次覆盖 {cover_rate:.3f}")
assert cover_rate >= 0.90, "脚本的保守设定应覆盖至少 90%"

q0 = 0.7; r = 0.02
ts = np.linspace(0.01, 0.99, 20000)
vals = 1 - ts
p_grid = np.stack([ts, vals], axis=1)
kl_vals = p_grid[:, 0] * np.log(p_grid[:, 0] / q0) + p_grid[:, 1] * np.log(p_grid[:, 1] / (1 - q0))
in_ball = kl_vals <= r
t_lo, t_hi = ts[in_ball].min(), ts[in_ball].max()
# 污染表示 q'=(1-rho)q+rho u (u∈[0,1]) 给出端点区间 [q(1-rho), q(1-rho)+rho]
rho_in, rho_out = 0.02, 0.35
lv_in = (q0 * (1 - rho_in), q0 * (1 - rho_in) + rho_in)
lv_out = (q0 * (1 - rho_out), q0 * (1 - rho_out) + rho_out)
assert lv_in[0] >= t_lo - 1e-3 and lv_in[1] <= t_hi + 1e-3
assert lv_out[0] <= t_lo + 1e-3 and lv_out[1] >= t_hi - 1e-3
print(f"[集合嵌套] KL 球 p0∈[{t_lo:.3f},{t_hi:.3f}]，LV内⊂KL⊂LV外")

cost = np.array([[0.0, 1.2], [0.8, 0.0]])
q_target = np.array([0.4, 0.6])
def robust_ot_grid(interval):
    vals = [ot_2d(np.array([t, 1 - t]), q_target, cost) for t in np.linspace(*interval, 401)]
    return float(min(vals))
rot_outer = robust_ot_grid(lv_out)  # 大集合，inf 更小，给出下界候选
rot_kl = robust_ot_grid((t_lo, t_hi))
rot_inner = robust_ot_grid(lv_in)   # 小集合，inf 更大，给出上界候选
assert rot_outer <= rot_kl + 1e-6 and rot_kl <= rot_inner + 1e-6
print(f"[方向示意] 外近似下界候选={rot_outer:.4f} ≤ KL={rot_kl:.4f} ≤ 内近似上界候选={rot_inner:.4f}（均为网格近似）")

ns = np.array([100, 300, 600, 1200, 2400]); coverages = []
for nn in ns:
    r = 2.0 * np.sqrt(np.log(2 / delta) / (2 * nn)) / p_min
    c = 0
    for _ in range(300):
        cnt = rng.multinomial(nn, p_obs_model)
        p_obs = np.clip((cnt / nn - eta * 0.5) / (1 - eta), 1e-6, 1); p_obs /= p_obs.sum()
        c += kl(p_true, p_obs) <= r
    coverages.append(c / 300)
print(f"[覆盖示意] n:100→2400 = {coverages[0]:.2f}→{coverages[-1]:.2f}")

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
axes[0].bar(['LV内', 'KL歧义球', 'LV外'], [lv_in[1]-lv_in[0], t_hi-t_lo, lv_out[1]-lv_out[0]], color=['#27ae60','#2980b9','#c0392b'], alpha=0.8)
axes[0].set_ylabel('边缘区间宽度'); axes[0].set_title('集合嵌套（示意）')
axes[1].plot(ns, coverages, 'o-', color='#2980b9')
axes[1].axhline(0.9, color='gray', ls='--', alpha=0.6); axes[1].set_xlabel('样本量 $n$'); axes[1].set_ylim(0.8,1.02); axes[1].set_ylabel('经验覆盖率'); axes[1].set_title('简化噪声模型的覆盖试验')
axes[2].bar(['外近似\n(较大集合)', 'KL球', '内近似\n(较小集合)'], [rot_outer, rot_kl, rot_inner], color=['#27ae60','#95a5a6','#c0392b'], alpha=0.85)
axes[2].set_ylabel('鲁棒OT代价'); axes[2].set_title('min 方向的网格近似')
plt.tight_layout(); plt.savefig(os.path.join(HERE, 'fig_10_kl_robust_ot_certified_bounds.png'), dpi=120)
print("数值示意完成；图已保存")
