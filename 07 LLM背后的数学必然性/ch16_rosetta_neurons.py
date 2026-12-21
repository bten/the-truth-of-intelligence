# -*- coding: utf-8 -*-
"""16.15 前沿进展：Rosetta Neurons 的缩放律——通用特征数量亚线性、占比收缩

来源：BAIR, "Scaling Laws for Rosetta Neurons: Universality, Superposition,
      and Specialization", 2026-12-14
      https://bair.berkeley.edu/blog/2026/12/14/rosetta-neuron-scaling/

核心命题：
  跨独立训练模型复现的 Rosetta 神经元数量满足 |R|=c·x^α，α≈0.5–0.7（亚线性），
  拟合 R²≈0.99；由于 α<1，其占神经元总池的比例随规模收缩。
  理论上：叠加机制 + 特征重要性幂律 w_r=C r^{-β}(β>1)，最优隔离度由 water-filling
  给出 s*(r;N)=[(r0(N)/r)^β -1]_+，可检测前沿 R_τ(N)=Θ(N^{1/β})。

本脚本数值核验：
  1. |R|=c·x^α 拟合，α<1 时占比 |R|/(2x) 单调下降；
  2. water-filling 最优隔离度 s*(r) 与截断前沿 r0(N)；
  3. 由权重 w_r 与预算 κN 求解 s*，验证 R_τ∝N^{1/β}。
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os


def get_chinese_font():
    for name in ['SimHei', 'Microsoft YaHei', 'SimSun']:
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
OUT = os.path.dirname(os.path.abspath(__file__))

# 1) 缩放律 |R|=c x^α
c, alpha = 0.6, 0.6  # 拟合示意（论文 α≈0.5-0.7）
x = np.logspace(7, 10.5, 40)  # 神经元总数（两模型平均）
R = c * x ** alpha
frac = R / (2 * x)
print(f"α={alpha}: x由1e7到1e10, |R|占比 {frac[0]:.4f} -> {frac[-1]:.4f} (单调下降)")

# 2) water-filling：max sum w_r log(1+s_r) s.t. sum s_r <= κN
beta = 2.3   # 特征重要性幂律指数 >1
kappa = 1.0
r = np.arange(1, 20001)
w = r ** (-beta)

N = 20000
budget = kappa * N
# 对偶：最优 s_r = max(w_r/λ - 1, 0)。用二分找 λ 使 sum s = budget
lo, hi = 1e-12, 1.0
for _ in range(80):
    mid = (lo + hi) / 2
    s = np.maximum(w / mid - 1, 0)
    if s.sum() > budget:
        lo = mid
    else:
        hi = mid
lam = (lo + hi) / 2
s = np.maximum(w / lam - 1, 0)
r0 = int(np.sum(s > 0))
print(f"β={beta}, N={N}: 截断前沿 r0={r0}, 理论 r0∝N^(1/β)={N**(1/beta):.0f}")
print(f"预算利用率 sum(s)={s.sum():.1f}/{budget:.1f}")

# 3) R_τ ∝ N^{1/β} 的斜率
Ns = np.logspace(3, 6, 25)
r0s = []
for N_ in Ns:
    budget_ = kappa * N_
    lo, hi = 1e-12, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        s_ = np.maximum(w / mid - 1, 0)
        if s_.sum() > budget_:
            lo = mid
        else:
            hi = mid
    lam_ = (lo + hi) / 2
    r0s.append(np.sum(w / lam_ - 1 > 0))
r0s = np.array(r0s)
slope = np.polyfit(np.log10(Ns), np.log10(r0s), 1)[0]
print(f"R_τ 对 N 的 log-log 斜率 = {slope:.3f} (理论 1/β={1/beta:.3f})")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

ax[0].loglog(x, R, label=f'|R|=c x^{alpha}')
ax[0].loglog(x, 2 * x, ls='--', label='总神经元 2x')
ax[0].set_xlabel('神经元总数 x'); ax[0].set_ylabel('Rosetta 神经元数')
ax[0].set_title('亚线性增长：α<1')
ax[0].legend(fontsize=9); ax[0].grid(alpha=0.3)

ax[1].plot(r[:2000], s[:2000], lw=2)
ax[1].axvline(r0, color='r', ls='--', label=f'r0={r0}')
ax[1].set_xlabel('特征排序 r'); ax[1].set_ylabel('最优隔离度 s*(r)')
ax[1].set_title('water-filling 最优隔离度')
ax[1].legend(fontsize=9); ax[1].grid(alpha=0.3)

ax[2].loglog(Ns, r0s, 'o-', ms=4)
ax[2].loglog(Ns, Ns ** (1 / beta), ls='--', label=f'斜率 1/β={1/beta:.3f}')
ax[2].set_xlabel('神经元数 N'); ax[2].set_ylabel('可检测前沿 R_τ')
ax[2].set_title(f'R_τ∝N^{{1/β}}，拟合斜率 {slope:.3f}')
ax[2].legend(fontsize=9); ax[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig_07_16_rosetta_neurons.png'), dpi=150)
plt.close()
print('saved fig_07_16_rosetta_neurons.png')
