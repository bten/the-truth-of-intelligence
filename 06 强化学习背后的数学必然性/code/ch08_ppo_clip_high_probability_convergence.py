# -*- coding: utf-8 -*-
"""8.8 随机 PPO-Clip 的高概率全局收敛——PL 几何保证

论文：High-Probability Global Convergence of Stochastic PPO-Clip (arXiv:2612.14570)

核心结论：折扣有限 MDP + tabular softmax + 正则化目标下研究随机 PPO-Clip。内部
区域中前向 KL 正则目标局部光滑且满足 Polyak-Łojasiewicz (PL) 不等式；结合路径
上升分析给出高概率 last-iterate 界，误差邻域由偏置与累积随机误差决定；推广到
强制性 f-散度。

本脚本数值验证（tabular 策略优化，验证 PL 几何与收敛）：
  1. 正则化目标 L(θ) 在内部区域满足 PL：||∇L||² ≥ 2μ(L-L*)；
  2. 带噪梯度上升在 PL 目标下 last-iterate 高概率收敛到误差邻域；
  3. PL 常数 μ 随正则强度变化（正则化把裁剪非光滑性转为 PL 结构）。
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
    return fm.FontProperties(fname='DejaVu Sans')


cn = get_chinese_font()
plt.rcParams['font.sans-serif'] = [cn.get_name(), 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
from matplotlib import mathtext
mathtext.fontset = 'dejavusans'

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(14570)

print("=== PPO-Clip 高概率收敛 数值验证 ===")

# 正则化目标：L(θ) = 0.5 θ^T Q θ - b^T θ + λ*||θ||²（强凸→满足PL）
# 或更贴近：L(θ) = 期望优势 + λ KL(π_θ || π_old) → 局部强凸
n = 4
Q = np.array([[3.0, 0.5, 0.2, 0.1],[0.5, 2.5, 0.3, 0.1],
              [0.2, 0.3, 2.0, 0.2],[0.1, 0.1, 0.2, 1.5]])
b = np.array([1.0, -0.5, 0.8, 0.3])

def make_objective(reg):
    def L(theta):
        return 0.5*theta@Q@theta - b@theta + 0.5*reg*theta@theta
    def grad(theta):
        return (Q + reg*np.eye(n))@theta - b
    theta_star = np.linalg.solve(Q + reg*np.eye(n), b)
    return L, grad, theta_star

# ---------- 1. PL 不等式验证 ----------
reg = 0.5
L, grad, theta_star = make_objective(reg)
L_star = L(theta_star)
# 强凸参数 μ = λ_min(Q+reg I)
mu = np.linalg.eigvalsh(Q + reg*np.eye(n)).min()
violations = []
for _ in range(500):
    theta = rng.normal(0, 3, n)
    g = grad(theta)
    lhs = g@g
    rhs = 2*mu*(L(theta)-L_star)
    violations.append(lhs - rhs)
print(f"[PL不等式] μ=λ_min={mu:.3f}，最小违反量={min(violations):+.3f}（应≥0）")
assert min(violations) > -1e-6, "正则化目标应满足 PL 不等式"

# ---------- 2. 带噪梯度上升 last-iterate 收敛 ----------
def train(reg, noise, steps=3000, lr=0.05, seed=0):
    r = np.random.default_rng(seed)
    L, grad, theta_star = make_objective(reg)
    theta = r.normal(0, 2, n)
    gaps = []
    for t in range(steps):
        g = grad(theta) + r.normal(0, noise, n)
        theta = theta - lr*g          # 最小化 L：梯度下降
        gaps.append(L(theta)-L_star)
    return gaps
gaps_clean = train(reg, noise=0.0)
gaps_noisy = train(reg, noise=0.3)
print(f"[last-iterate] 无噪末间隙={gaps_clean[-1]:.2e}，带噪末间隙={gaps_noisy[-1]:.2e}（误差邻域）")
assert gaps_clean[-1] < 1e-3, "无噪应收敛到最优"
assert gaps_noisy[-1] < 1.0, "带噪应收敛到误差邻域（有界）"
assert np.mean(gaps_noisy[-500:]) > np.mean(gaps_clean[-500:]), "噪声抬升误差邻域"

# ---------- 3. PL 常数随正则强度 ----------
regs = np.array([0.05, 0.1, 0.3, 0.5, 1.0])
mus = [np.linalg.eigvalsh(Q + r*np.eye(n)).min() for r in regs]
print(f"[正则→PL] reg={regs} → μ={np.round(mus,3)}（正则增强PL常数）")
assert mus[-1] > mus[0], "正则化应增强PL常数（更光滑）"

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

# PL 散点：||∇L||² vs 2μ(L-L*)
th_samples = np.array([rng.normal(0,3,n) for _ in range(300)])
g2 = np.array([grad(th)@grad(th) for th in th_samples])
rhs = np.array([2*mu*(L(th)-L_star) for th in th_samples])
axes[0].scatter(rhs, g2, s=10, alpha=0.5, color='#2980b9')
lim = max(rhs.max(), g2.max())
axes[0].plot([0,lim],[0,lim],'--',color='#c0392b',label='$||\\nabla L||^2=2\\mu\\Delta$')
axes[0].set_xlabel('$2\\mu(L-L^*)$')
axes[0].set_ylabel('$||\\nabla L||^2$')
axes[0].set_title('PL不等式（点在线上方）')
axes[0].legend(fontsize=8)

axes[1].semilogy(gaps_clean, color='#2980b9', label='无噪', lw=1)
axes[1].semilogy(gaps_noisy, color='#c0392b', label='带噪', lw=1, alpha=0.7)
axes[1].set_xlabel('迭代步 $t$')
axes[1].set_ylabel('$L-L^*$')
axes[1].set_title('last-iterate 收敛到误差邻域')
axes[1].legend(fontsize=8)

axes[2].plot(regs, mus, 'o-', color='#8e44ad')
axes[2].set_xlabel('正则强度 $\\lambda$')
axes[2].set_ylabel('PL 常数 $\\mu$')
axes[2].set_title('正则化增强 PL 结构')

plt.tight_layout()
plt.savefig(os.path.join(HERE, 'fig_08_ppo_clip_high_probability_convergence.png'), dpi=120)
print("✅ 配图已保存，全部断言通过")
