# -*- coding: utf-8 -*-
"""10.91 前沿进展：Not All Teachers Are Reachable——学生流形与信息几何投影
论文：Not All Teachers Are Reachable: A Statistical Manifold View of
      On-Policy Distillation (arXiv:2612.11322)

核心命题：在线蒸馏(OPD)把学生分布 p_stu 拉向教师分布 p_tea。但学生架构
只能表达其"统计流形" M_stu 上的分布。若教师不在流形上，理想目标其实是
教师到流形的信息几何投影 Pi_M(p_tea) = argmin_{q in M} KL(p_tea || q)，
学生永远逼近的是投影点而非真教师。实验：同构 RL 教师构造性可达
(overlap 0.9816, KL 0.0016)，更大的同族教师更难拟合(overlap 平台 0.75)。

数学核心：
  学生流形：用 2 维参数 θ=(θ1,θ2) 的 softmax 族表示 M = {q_θ}
  KL 投影：θ* = argmin_θ KL(p_tea || q_θ) = argmin_θ [-Σ p_tea log q_θ]
           这正是以 p_tea 为目标的交叉熵最小化(即 SFT/蒸馏的目标)
  可达性：若 p_tea = q_{θ0} 在流形内，则投影 KL=0；
          若 p_tea 在流形外(加一个流形外扰动)，投影 KL>0 且不可消除。
  几何混合：p_geo ∝ p_pre^{1-w} p_RL^{w} 仍在流形附近；
           算术混合 p_ari = (1-w)p_pre + w p_RL 可能偏离。

脚本验证四件事：
  (a) 教师流形内 → KL 投影趋于 0，overlap→1；
  (b) 教师流形外 → 投影 KL>0 无法消除(不可达)；
  (c) 几何混合比算术混合更贴近流形(KL 更小)；
  (d) 多教师域路由 vs 混合：路由到各自教师比先混合更接近。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(7)

V = 16                                   # 词表规模
basis = rng.normal(size=(2, V))          # 学生流形的 2 个基方向(低维 softmax 族)

def q_theta(theta):
    z = theta[0] * basis[0] + theta[1] * basis[1]
    e = np.exp(z - z.max())
    return e / e.sum()

def kl_div(p, q):
    m = p > 0
    return float((p[m] * np.log(p[m] / q[m])).sum())

def overlap_topk(p, q, k=8):
    """top-k 支持集合的重叠率(论文用 top-16，此处按词表规模取 top-8)。"""
    ip = set(np.argsort(-p)[:k]); iq = set(np.argsort(-q)[:k])
    return len(ip & iq) / k

def project(p_tea, x0=(0.0, 0.0), lr=0.05, steps=6000):
    """信息几何投影：min_theta KL(p_tea||q_theta) = min -Σ p log q。
    softmax 族交叉熵对线性 logit 参数的梯度为 (q_theta - p_tea)·basis，
    故可直接梯度下降，无需 scipy。"""
    th = np.asarray(x0, dtype=float).copy()
    for _ in range(steps):
        q = q_theta(th)
        grad = basis @ (q - p_tea)         # d CE / d theta
        th -= lr * grad
    return th, kl_div(p_tea, q_theta(th))

# ---------- (a) 教师流形内：可达 ----------
theta_tea = np.array([0.9, -0.6])
p_in = q_theta(theta_tea)
th_in, kl_in = project(p_in)
ov_in = overlap_topk(p_in, q_theta(th_in))

# ---------- (b) 教师流形外：不可达 ----------
# 加一个正交于流形张成空间的扰动，再重新归一化
# 用 Gram-Schmidt 找一个与 basis 行空间正交的方向
U, S, Vt = np.linalg.svd(basis, full_matrices=True)
orth = Vt[2]                             # 与两个基方向都正交
z_tea = 0.9 * basis[0] - 0.6 * basis[1] + 1.2 * orth
p_out = np.exp(z_tea - z_tea.max()); p_out /= p_out.sum()
th_out, kl_out = project(p_out)
ov_out = overlap_topk(p_out, q_theta(th_out))

# ---------- (c) 几何混合 vs 算术混合 ----------
p_pre = q_theta(np.array([-0.3, 0.2]))
p_rl = q_theta(np.array([0.8, -0.5]))
ws = np.linspace(0, 1, 40)
kl_geo, kl_ari = [], []
for w in ws:
    z_geo = (1 - w) * np.log(p_pre + 1e-300) + w * np.log(p_rl + 1e-300)
    p_geo = np.exp(z_geo); p_geo /= p_geo.sum()
    p_ari = (1 - w) * p_pre + w * p_rl
    _, kg = project(p_geo); _, ka = project(p_ari)
    kl_geo.append(kg); kl_ari.append(ka)
kl_geo = np.array(kl_geo); kl_ari = np.array(kl_ari)

# ---------- (d) 多教师：域路由 vs 先混合 ----------
p_t1 = q_theta(np.array([1.0, 0.3]))     # 域1 RL 教师(流形内)
p_t2 = q_theta(np.array([-0.7, 0.9]))    # 域2 RL 教师(流形内)
# 域路由：学生分别对两教师做投影
_, kl_route_1 = project(p_t1); _, kl_route_2 = project(p_t2)
kl_route = 0.5 * (kl_route_1 + kl_route_2)
# 先混合：把两教师几何混合后再投影
z_mix = 0.5 * np.log(p_t1 + 1e-300) + 0.5 * np.log(p_t2 + 1e-300)
p_mix = np.exp(z_mix); p_mix /= p_mix.sum()
_, kl_mix = project(p_mix)

# ---------- 绘图 ----------
fig, ax = plt.subplots(2, 2, figsize=(12, 8.5))

ax[0, 0].bar(['流形内教师', '流形外教师'], [kl_in, kl_out], color=['#2ca02c', '#d62728'], alpha=.85)
ax[0, 0].set_ylabel('投影后残余 KL')
ax[0, 0].set_title(f'(a)(b) 可达 vs 不可达 (KL {kl_in:.4f} vs {kl_out:.4f})')
ax[0, 0].grid(alpha=.3, axis='y')

ax[0, 1].bar(['流形内教师', '流形外教师'], [ov_in, ov_out], color=['#2ca02c', '#d62728'], alpha=.85)
ax[0, 1].set_ylim(0, 1.05); ax[0, 1].set_ylabel('top-8 overlap')
ax[0, 1].set_title(f'拟合重叠率 ({ov_in:.2f} vs {ov_out:.2f})')
ax[0, 1].grid(alpha=.3, axis='y')

ax[1, 0].plot(ws, kl_geo, lw=2, color='#1f77b4', label='几何混合 (GeoMix)')
ax[1, 0].plot(ws, kl_ari, lw=2, color='#ff7f0e', label='算术混合 (ProbMix)')
ax[1, 0].set_xlabel('RL 权重 w'); ax[1, 0].set_ylabel('投影后残余 KL')
ax[1, 0].set_title('(c) 几何混合更贴近学生流形'); ax[1, 0].legend(); ax[1, 0].grid(alpha=.3)

ax[1, 1].bar(['域路由', '先混合'], [kl_route, kl_mix], color=['#2ca02c', '#9467bd'], alpha=.85)
ax[1, 1].set_ylabel('到各域教师的平均 KL')
ax[1, 1].set_title(f'(d) 域路由更接近各教师 ({kl_route:.4f} vs {kl_mix:.4f})')
ax[1, 1].grid(alpha=.3, axis='y')

plt.tight_layout()
out = os.path.join(HERE, 'fig_05_10_student_manifold.png')
plt.savefig(out, dpi=120, bbox_inches='tight')
print(f'[OK] 图已保存: {out}')

# ---------- 断言 ----------
assert kl_in < 1e-3, '流形内教师应可达(投影 KL≈0)'
assert ov_in > 0.95, '流形内教师重叠率应接近 1'
assert kl_out > 0.02, '流形外教师应不可达(投影 KL 显著>0)'
assert kl_out > kl_in * 20, '流形外 KL 应远大于流形内'
assert kl_geo.mean() < kl_ari.mean(), '几何混合平均应比算术混合更贴近流形'
assert kl_route < kl_mix, '域路由应比先混合更接近各教师'
print(f'[OK] 可达: 流形内 KL={kl_in:.2e}, overlap={ov_in:.2f}; 流形外 KL={kl_out:.4f}, overlap={ov_out:.2f}')
print(f'[OK] 几何混合 KL 均值 {kl_geo.mean():.4f} < 算术混合 {kl_ari.mean():.4f}')
print(f'[OK] 域路由 KL {kl_route:.4f} < 先混合 {kl_mix:.4f}')
