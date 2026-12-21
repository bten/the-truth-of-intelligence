# -*- coding: utf-8 -*-
"""黎曼流匹配：方差地板与一维路径的简化示意

论文：Cai, Zhao, Liu, Straight Flows on Curved Spaces: Optimal Couplings and
Spectral Chords for Riemannian Flow Matching, arXiv:2612.10304 (2026-12)。
本脚本不实现 RFM、不训练网络、不计算 Laplace-Beltrami 谱弦。
仅计算：1) 已知起点时终点确定性/独立耦合的条件方差示意；2) 一维配对代价；
3) 圆周上弧长与多绕一周的固定步数差（纯几何，不是论文的生成步数实验）。
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

HERE = os.path.dirname(os.path.abspath(__file__))
cn = fm.FontProperties(family='Microsoft YaHei') if os.path.exists('C:/Windows/Fonts/msyh.ttc') else fm.FontProperties(family='DejaVu Sans')
plt.rcParams['font.sans-serif'] = [cn.get_name(), 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
rng = np.random.default_rng(10304)
print("=== 黎曼流匹配：条件方差与配对示意（非论文复现）===")

n = 20000
T = lambda x: 0.2 + 0.6 * x ** 2          # 单调变换
X = rng.uniform(0, 1, n)
Y = T(X)                                   # 终点由起点唯一确定
Y_ind = T(rng.uniform(0, 1, n))            # 与 Y 同边际，但与 X 独立

def conditional_variance(x, y, n_bins=40):
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(x, edges) - 1, 0, n_bins - 1)
    tot = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.sum() > 5:
            tot += m.sum() * np.var(y[m])
    return tot / n

floor_ot = conditional_variance(X, Y)
floor_ind = conditional_variance(X, Y_ind)
print(f"[条件方差示意] Y=T(X) 分箱估计={floor_ot:.6f}；同边际独立 Y=T(U)={floor_ind:.6f}；Var(Y)={np.var(Y):.6f}")

m = 400
xs = np.sort(rng.uniform(0, 1, m)); ys = np.sort(rng.uniform(0.2, 0.8, m))
cost_ot = np.mean((xs - ys) ** 2)
cost_rand = np.mean((xs - ys[rng.permutation(m)]) ** 2)
print(f"[一维配对] 单调配对={cost_ot:.5f}，随机配对={cost_rand:.5f}")

a, b, step = 0.2, 2.0, 0.05
geo_arc = abs(b - a); detour_arc = geo_arc + 2 * np.pi
steps_geodesic = int(np.ceil(geo_arc / step)); steps_detour = int(np.ceil(detour_arc / step))
print(f"[圆周步数示意] 较短弧 {steps_geodesic} 步，多绕一周 {steps_detour} 步，比值={steps_detour/steps_geodesic:.2f}（不是谱弦训练加速比）")

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
idx = np.argsort(X)[::100]
axes[0].scatter(X[idx], Y[idx], s=8, alpha=.6, label='确定性终点 Y=T(X)')
axes[0].scatter(X[idx], Y_ind[idx], s=8, alpha=.3, label='独立同边际 Y=T(U)')
axes[0].set_xlabel('起点 x'); axes[0].set_ylabel('终点 y'); axes[0].legend(fontsize=7)
axes[0].set_title(f'已知起点的条件方差估计\n确定性={floor_ot:.4f}，独立={floor_ind:.4f}')
axes[1].plot(xs, ys, 'o-', ms=3, label='单调配对')
axes[1].plot(xs, ys[rng.permutation(m)], '.', ms=3, alpha=.4, label='随机配对')
axes[1].set_title(f'一维配对代价\n单调 {cost_ot:.4f} < 随机 {cost_rand:.4f}'); axes[1].legend(fontsize=8)
axes[2].bar(['较短圆弧', '多绕一周'], [steps_geodesic, steps_detour], color=['#2980b9', '#c0392b'], alpha=.85)
axes[2].set_ylabel('固定步长下步数示意'); axes[2].set_title(f'圆周路径长度差（比值 {steps_detour/steps_geodesic:.1f}×）')
plt.tight_layout(); plt.savefig(os.path.join(HERE, 'fig_08_riemannian_flow_matching.png'), dpi=120)
print("条件方差、配对和圆周步数的简化示意已绘制")
