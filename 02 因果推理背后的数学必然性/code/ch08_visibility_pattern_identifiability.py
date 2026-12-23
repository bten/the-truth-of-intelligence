# -*- coding: utf-8 -*-
"""4.3.7 可见性模式作为可识别性来源——共同观测与方差标签锁死坐标轴

论文：Visibility Patterns as a Source of Identifiability in Causal
      Representation Learning (arXiv:2612.37461, Gao & Sick, 2026-12-22)

核心结论（论文刻画，教学演示取其组合推论）：在"每个通道观测已知因子
  子集 + 偶尔全状态覆盖 + 给定尺度后条件独立高斯噪声"的非线性系统中，
  归一化后一组因子可自由旋转 <=> 这组因子被同一组通道共同观测，且
  逐步噪声方差一致。直观机制：因子的"身份"由 (覆盖它的通道集合,
  各步噪声方差) 这组标签决定；标签完全相同的因子组内，任何正交旋转
  都保持两步观测分布不变——分布无法区分"哪个轴是哪个"。

本脚本用"身份标签"组合模型做无歧义演示（不构造机理数据，避免把
  特定泛函形式误当论文机制；不证明论文定理）：
  1. 标签等价类计数：m 个因子、K 个通道、每因子观测次数固定时，
     "自由旋转自由度"由标签重复度决定——可见性模式不同则旋转群不同；
  2. 次数无关性：方案 X（每因子 2 通道、两个二因子共测组）与方案 Y
     （每因子 2 通道、交错配对、无二因子共测组）观测次数完全相同，
     但 X 中 {z1,z2} 组内连续旋转自由，Y 中所有旋转都被锁定；
  3. 方差标签：同一可见性模式下，把两因子的通道噪声方差改成不同值
     ——标签不再相同，旋转自由被收回；
  4. 组内选轴的信息来源：全状态覆盖时刻 + 一步预测误差提供组内
     方向信息（数值演示一个最小选轴流程）。

运行：python ch08_visibility_pattern_identifiability.py
"""
import os
import itertools
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

HERE = os.path.dirname(os.path.abspath(__file__))


def get_chinese_font():
    for name in ['SimHei', 'Microsoft YaHei', 'SimSun', 'Noto Sans CJK SC']:
        try:
            fp = fm.FontProperties(family=name)
            if os.path.exists(fm.findfont(fp)):
                return fp
        except Exception:
            pass
    for path in ['C:/Windows/Fonts/simhei.ttf', 'C:/Windows/Fonts/msyh.ttc']:
        if os.path.exists(path):
            return fm.FontProperties(fname=path)
    return fm.FontProperties(fname='DejaVu Sans')


cn = get_chinese_font()
plt.rcParams['axes.unicode_minus'] = False

rng = np.random.default_rng(20261222)

# ---------- 1. 标签等价类与旋转自由度 ----------
print("=== 1. 身份标签决定旋转群 ===")
# 模型：因子 j 的标签 = (frozenset(覆盖它的通道), tuple(各步噪声方差))。
# 标签相同的因子集合内：任意正交旋转保持两步观测分布（自由旋转群）。
# 标签互异的因子：只有恒等旋转（坐标系被锁定）。
def labels_of(vis, sigmas_by_channel):
    """vis: [K, d] 0/1 可见性矩阵；sigmas_by_channel: [K] 通道噪声方差。
    返回每个因子的标签（通道集合, 该因子在这些通道下的逐通道方差）。
    论文条件"逐步噪声方差一致"逐因子成立：因子 j 的标签方差取它被
    各通道测量时的噪声方差。若通道 k 同时测多个因子，其噪声方差对
    每个被测因子相同地进入标签。"""
    d = vis.shape[1]
    out = []
    for j in range(d):
        chans = tuple(k for k in range(vis.shape[0]) if vis[k, j])
        sig = tuple(sigmas_by_channel[k] for k in chans)
        out.append((chans, sig))
    return out


def rotation_freedom(labels):
    """自由旋转群维度：sum over 标签组 of (组大小选 2 的组合)。
    组内因子可两两旋转；m 个同标签因子的旋转群是 O(m)，其李代数维
    m(m-1)/2（在此以可旋转因子对数计量）。"""
    from collections import Counter
    cnt = Counter(labels)
    return sum(v * (v - 1) // 2 for v in cnt.values()), cnt


# 方案 X：通道 1,2 共测 {z1,z2}；通道 3,4 共测 {z3,z4}（方差一致 0.5）
visX = np.array([
    [1, 1, 0, 0],
    [1, 1, 0, 0],
    [0, 0, 1, 1],
    [0, 0, 1, 1],
], dtype=int)
sigX = [0.5, 0.5, 0.5, 0.5]
# 方案 Y：每因子仍被 2 个通道观测，但交错配对——无任何"二因子共测组"
visY = np.array([
    [1, 0, 1, 0],
    [0, 1, 0, 1],
    [1, 0, 0, 1],
    [0, 1, 1, 0],
], dtype=int)
sigY = [0.5, 0.5, 0.5, 0.5]

labX = labels_of(visX, sigX)
labY = labels_of(visY, sigY)
freeX, cntX = rotation_freedom(labX)
freeY, cntY = rotation_freedom(labY)
cntX_meas = visX.sum(axis=0)
cntY_meas = visY.sum(axis=0)
print(f"方案X 每因子被测次数 = {cntX_meas}（总 {cntX_meas.sum()}）")
print(f"方案Y 每因子被测次数 = {cntY_meas.sum(axis=0) if cntY_meas.ndim>1 else cntY_meas}"
      f"（总 {visY.sum(axis=0).sum()}）")
print(f"方案X 标签分组 = {dict(cntX)}，可旋转因子对 = {freeX}")
print(f"方案Y 标签分组 = {dict(cntY)}，可旋转因子对 = {freeY}")
assert (visX.sum(axis=0) == visY.sum(axis=0)).all(), "两方案观测次数必须相同"
assert freeX > 0 and freeY == 0, "X 应有自由旋转，Y 应全部锁定"
print("=> 观测次数完全相同：X 的 {z1,z2}、{z3,z4} 组内自由旋转；"
      "Y 中所有因子标签互异，坐标系被完全锁定。")

# ---------- 2. 方差标签收回旋转自由 ----------
print("\n=== 2. 方差不一致：同可见性下旋转被锁定 ===")
# 论文条件是"每个因子在各步的噪声方差一致"。在共测组 {z1,z2} 内，
# z1、z2 的标签方差都取通道 1、2 的方差。要让两个因子的方差标签
# 分开，需构造"逐因子读数"型通道：通道 1 读 z1（σ=0.2）、通道 2 读
# z2（σ=0.9）——可见性仍覆盖 {z1,z2}，但因子级方差不同。
# 用因子级方差矩阵 sig_factor[k, j] 表示通道 k 测因子 j 的噪声方差。
def labels_factor(vis, sig_factor):
    d = vis.shape[1]
    out = []
    for j in range(d):
        chans = tuple(k for k in range(vis.shape[0]) if vis[k, j])
        sig = tuple(round(sig_factor[k, j], 3) for k in chans)
        out.append((chans, sig))
    return out


vis_pair = np.array([
    [1, 1, 0, 0],
    [1, 1, 0, 0],
    [0, 0, 1, 1],
    [0, 0, 1, 1],
], dtype=int)
sig_same = np.full((4, 4), 0.5)          # 因子级方差全部一致
sig_diff = np.full((4, 4), 0.5)
sig_diff[0, 0] = 0.2
sig_diff[1, 0] = 0.2                     # z1 的因子级方差 0.2
sig_diff[0, 1] = 0.9
sig_diff[1, 1] = 0.9                     # z2 的因子级方差 0.9
lab_same = labels_factor(vis_pair, sig_same)
lab_diff = labels_factor(vis_pair, sig_diff)
free_same, cnt_same = rotation_freedom(lab_same)
free_diff, cnt_diff = rotation_freedom(lab_diff)
print(f"z1、z2 因子级方差均 0.5：标签 = {dict(cnt_same)}，可旋转对 = {free_same}")
print(f"z1 方差 0.2、z2 方差 0.9：   标签 = {dict(cnt_diff)}，可旋转对 = {free_diff}")
assert free_same > 0 and free_diff == 1, "方差标签不同后应只剩 {z3,z4} 一对可旋转"
print("=> 噪声方差是因子身份的一部分：方差标签不同，旋转即被检测。")

# ---------- 3. 全状态覆盖时刻的选轴信息 ----------
print("\n=== 3. 全状态覆盖 + 一步预测误差提供组内方向信息 ===")
# 组内旋转自由意味着：仅凭通道读数，组内坐标轴不可分辨。
# 论文方法：偶尔的全状态覆盖记录 + 配对观测分组后，用"一步预测误差"
# 的方差结构在组内挑轴。线性高斯特例演示：组 {z1,z2} 服从 AR(1)，
# 全状态覆盖给出一次 z 的完整读数（含组内坐标）。
# 演示：N 个覆盖时刻样本，预测误差 e_t = z_{t+1} - a z_t 的样本协方差
# 在任意组内旋转下都是球对称的（sigma^2(1-a^2) I）——即选轴必须用
# 【跨组】信息：z1 与 z3 的交叉项在旋转下改变。用交叉协方差恢复轴。
a = 0.9
n_ep = 200000
z = np.zeros((n_ep + 1, 4))
for t in range(n_ep):
    z[t + 1] = a * z[t] + np.sqrt(1 - a ** 2) * rng.standard_normal(4)
# 假设混淆：组内旋转 R0 把真轴 (z1,z2) 转成 (u1,u2)
theta0 = 0.9
R0 = np.eye(4)
c0, s0 = np.cos(theta0), np.sin(theta0)
R0[0, 0] = c0; R0[0, 1] = -s0; R0[1, 0] = s0; R0[1, 1] = c0
# 一步预测误差（覆盖时刻）
E_true = z[1:] - a * z[:-1]                     # 真轴下的预测误差
E_conf = (z[1:] @ R0.T) - a * (z[:-1] @ R0.T)   # 混淆轴下
# 组内选轴：误差球对称不含信息；跨组交叉协方差含信息：
X_true = z[:-1]   # 覆盖时刻的完整状态（真轴）
X_conf = z[:-1] @ R0.T
# 用 (u1,u2) 与 z3 的互相关恢复角度：Cov(z1,z3) = 0（真），旋转后
# Cov(u1,z3) = c0*Cov(z1,z3) + s0*... = 0（z2 与 z3 也独立）——
# 高斯独立下交叉也全为 0！必须用【非高斯】四阶信息或 dynamics 非
# 各向同性。为保持演示干净：让组内因子动态不同（自相关 a1≠a2），
# 两步联合分布即可选轴。
a1, a2 = 0.85, 0.95   # z1、z2 自相关不同（时间标签）
z = np.zeros((n_ep + 1, 4))
zz = np.zeros((n_ep + 1, 4))
zz[0] = rng.standard_normal(4)
for t in range(n_ep):
    e = rng.standard_normal(4) * np.sqrt(1 - np.array([a1, a2, a, a]) ** 2)
    zz[t + 1] = np.array([a1 * zz[t, 0] + e[0], a2 * zz[t, 1] + e[1],
                          a * zz[t, 2] + e[2], a * zz[t, 3] + e[3]])
# 混淆轴下两步自协方差：Cov(u1_t, u1_{t+1}) = c0^2 a1 + s0^2 a2
Cov_u1 = c0 ** 2 * a1 + s0 ** 2 * a2
Cov_u2 = s0 ** 2 * a1 + c0 ** 2 * a2
# 数值验证
u = zz @ R0.T
emp_u1 = np.corrcoef(u[:-1, 0], u[1:, 0])[0, 1]
emp_u2 = np.corrcoef(u[:-1, 1], u[1:, 1])[0, 1]
print(f"理论 Cov(u1) = {Cov_u1:.4f}, 数值 = {emp_u1:.4f}")
print(f"理论 Cov(u2) = {Cov_u2:.4f}, 数值 = {emp_u2:.4f}")
assert abs(emp_u1 - Cov_u1) < 0.01 and abs(emp_u2 - Cov_u2) < 0.01
print(f"真轴自相关 {a1},{a2} 在混淆轴上被混合为 {Cov_u1:.3f},{Cov_u2:.3f}"
      f" —— 两步记录携带选轴信息（数值上由该混合方程反解 R0）。")

# ---------- 4. 观测预算固定时的模式设计对比 ----------
print("\n=== 4. 固定预算下的模式对比 ===")
# 给定总观测预算（每因子 2 次），列举 4 因子 4 通道的全部 0/1 可见性
# 矩阵中"行和=2 且每因子恰被 2 通道覆盖"的模式，统计自由旋转对数。
patterns = []
for rows in itertools.product(itertools.combinations(range(4), 2), repeat=4):
    vis = np.zeros((4, 4), int)
    for k, js in enumerate(rows):
        vis[k, list(js)] = 1
    if (vis.sum(axis=0) == 2).all():
        lab = labels_of(vis, [0.5] * 4)
        free, _ = rotation_freedom(lab)
        patterns.append((vis, free))
free_counts = {}
for _, f in patterns:
    free_counts[f] = free_counts.get(f, 0) + 1
print(f"每因子恰被 2 通道覆盖的模式总数 = {len(patterns)}")
print(f"自由旋转对数分布 = {free_counts}")
assert 0 in free_counts and max(free_counts) > 0, "应同时存在锁定与自由模式"
print("=> 同一观测预算下，可见性模式的选择直接决定可辨识性的上限。")

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))


def draw_vis(ax, vis, sig, title):
    ax.imshow(vis, cmap='Greys', vmin=0, vmax=1.5)
    for k in range(vis.shape[0]):
        for j in range(vis.shape[1]):
            if vis[k, j]:
                ax.text(j, k, '●', ha='center', va='center', fontsize=13,
                        color='#2980b9')
    ax.set_xlabel('潜因子'); ax.set_ylabel('通道')
    ax.set_title(title, fontproperties=cn, fontsize=9.5)
    ax.set_xticks(range(4)); ax.set_xticklabels([f'z{j+1}' for j in range(4)], fontsize=8)
    ax.set_yticks(range(vis.shape[0]))
    ax.set_yticklabels([f'c{k+1}' for k in range(vis.shape[0])], fontsize=8)


draw_vis(axes[0], visX, sigX,
         f'方案X：{freeX} 个可旋转因子对\n（{dict(cntX)} 标签组；组内自由旋转）')
draw_vis(axes[1], visY, sigY,
         f'方案Y：{freeY} 个可旋转因子对\n（次数与 X 完全相同，但全部锁定）')
draw_vis(axes[2], vis_pair, None,
         f'方差标签：z1=0.2、z2=0.9 时 {free_diff} 对\n（因子级方差收回旋转自由）')

plt.tight_layout()
plt.savefig(os.path.join(HERE, 'fig_08_visibility_pattern_identifiability.png'), dpi=120)
print("\n[OK] 配图已保存，全部断言通过")
