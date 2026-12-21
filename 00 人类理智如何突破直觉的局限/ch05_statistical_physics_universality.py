# -*- coding: utf-8 -*-
"""10.12 统计物理视角：理想化极限与标度（数值示意）
论文：Deep Learning Theory through the Lens of Statistical Physics (arXiv:2611.09138)

核心思想：
把大规模神经网络视为高维强耦合系统，用统计物理概念组织问题：
  1. 相变与临界性只是部分模型中的类比，并非本脚本的验证对象；
  2. 自由能视角联系损失地貌与配分函数；
  3. 普适性需要在明确的随机矩阵或宽度极限模型类中考察。

本脚本仅数值示意两种理想化的极限现象，不能代替一般定理：
  A. 随机矩阵谱的 Wigner 半圆律（不同元素分布 -> 同一极限谱）；
  B. 一层随机特征核：宽度增大时相对涨落约按 1/sqrt(width) 衰减（不是完整 NTK 训练）。
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os


def get_chinese_font():
    for name in ['SimHei', 'Microsoft YaHei', 'SimSun', 'Noto Sans CJK SC', 'Source Han Sans SC']:
        try:
            fp = fm.FontProperties(family=name)
            if os.path.exists(fm.findfont(fp)):
                return fp
        except Exception:
            pass
    for path in ['C:/Windows/Fonts/simhei.ttf', 'C:/Windows/Fonts/msyh.ttc']:
        if os.path.exists(path):
            return fm.FontProperties(fname=path)
    return fm.FontProperties(family='DejaVu Sans')


cn = get_chinese_font()
plt.rcParams['font.sans-serif'] = [cn.get_name(), 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(2611091)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# ---------- A. Wigner 半圆律：普适性 ----------
ax = axes[0]
N = 400
distributions = {
    '高斯': rng.standard_normal((N, N)),
    '均匀': rng.uniform(-np.sqrt(3), np.sqrt(3), (N, N)),
    '±1 (Rademacher)': rng.choice([-1, 1], (N, N)),
}
for name, M in distributions.items():
    W = (M + M.T) / np.sqrt(2 * N)   # 方差归一化
    eig = np.linalg.eigvalsh(W)
    ax.hist(eig, bins=60, density=True, alpha=.5, histtype='step', lw=2, label=name)
x = np.linspace(-2, 2, 300)
semi = np.where(np.abs(x) <= 2, np.sqrt(4 - x**2) / (2 * np.pi), 0)
ax.plot(x, semi, 'k--', lw=2.5, label='Wigner 半圆律')
ax.set_title('(A) 谱的普适性：三种元素分布收敛到同一半圆律')
ax.set_xlabel('特征值'); ax.set_ylabel('密度'); ax.legend(fontsize=8); ax.grid(alpha=.3)

# ---------- B. 一层随机特征核：宽度与蒙特卡洛涨落示意 ----------
ax = axes[1]
D = 32                      # 输入维度
xs = rng.standard_normal((6, D))
xs /= np.linalg.norm(xs, axis=1, keepdims=True)
widths = [8, 32, 128, 512, 2048]
n_trial = 12
fluct = []
for W in widths:
    grams = []
    for _ in range(n_trial):
        A = rng.standard_normal((D, W)) / np.sqrt(D)
        B = rng.standard_normal((D, W)) / np.sqrt(D)
        K = (xs @ A) @ (xs @ A).T / W + (xs @ B) @ (xs @ B).T / W
        grams.append(K)
    grams = np.array(grams)
    # 用核矩阵相对标准差度量"涨落"，理论上 ~ 1/sqrt(width)
    fluct.append(grams.std(axis=0).mean() / grams.mean(axis=0).mean())
fluct = np.array(fluct)
widths_arr = np.array(widths)
ax.loglog(widths_arr, fluct, 'o-', color='#d62728', lw=2, label='核涨落 (实测)')
ax.loglog(widths_arr, 0.6 / np.sqrt(widths_arr), '--', color='#1f77b4', lw=2, label='$1/\\sqrt{W}$ 参考')
ax.set_title('(B) 随机特征核：宽度增大，相对涨落约按 $1/\\sqrt{W}$ 衰减')
ax.set_xlabel('网络宽度 W'); ax.set_ylabel('核矩阵相对涨落'); ax.legend(); ax.grid(alpha=.3)

# 数值斜率
slope = np.polyfit(np.log(widths_arr[1:]), np.log(fluct[1:]), 1)[0]
plt.tight_layout()
out = os.path.join(HERE, 'fig_00_05_statphys_universality.png')
plt.savefig(out, dpi=120, bbox_inches='tight')
print(f'[OK] 图已保存: {out}')
print(f'核涨落衰减斜率 = {slope:.3f} (理论 -0.5)')
