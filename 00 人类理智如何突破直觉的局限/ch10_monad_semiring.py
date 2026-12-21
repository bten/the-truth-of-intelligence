# -*- coding: utf-8 -*-
"""10.18 单子与半环上的统计模型：统计—学习大一统的范畴论版本
论文：Statistical Models over Monads and Semirings (arXiv:2612.13292)

核心：统计模型 = Giry 单子 Kleisli 范畴中的态射；把概率半环 R>=0 换成
热带半环 T=([0,inf],min,+)，统计模型就变成带经验风险最小化的学习模型，
正则项即先验；Maslov 去量化 -beta^{-1} log 是把二者相连的松态射。

本脚本数值验证：
  1. 去量化 -beta^{-1} log sum exp(-beta E_i) 在 beta->inf 时收敛到 min E_i
     （配分函数 -> 基态能量，log-sum-exp 是 softmax 的log）；
  2. 概率半环上的"概率和"经去量化 -> 热带半环上的 min（乘积->加、和->min）；
  3. 先验 p(theta) 经去量化变成正则项 -beta^{-1} log p(theta)：
     Gaussian 先验 -> L2 正则，Laplace 先验 -> L1 正则。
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

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(1892)


def logsumexp(a, beta):
    m = a.min()
    return m + np.log(np.sum(np.exp(-beta * (a - m)))) / (-beta) if beta > 0 else np.nan


# --- 1. 去量化：配分函数 -> 基态能量 ---
E = np.array([0.3, 1.2, 0.7, 2.5, 0.1, 1.8])
betas = np.logspace(0, 3, 60)
free_energy = np.array([-(1.0 / b) * np.log(np.sum(np.exp(-b * E))) for b in betas])
ground = E.min()
print("=== 单子/半环 数值验证 ===")
print(f"[去量化] beta=1: F={free_energy[0]:.4f}, beta=1000: F={free_energy[-1]:.4f}, 基态 minE={ground:.4f}")
assert abs(free_energy[-1] - ground) < 1e-6, "beta->inf 应收敛到基态能量"

# --- 2. 概率半环的和/积 -> 热带半环的 min/加 ---
p = np.array([0.5, 0.3, 0.2])   # 概率（R>=0 半环，和为1）
cost = np.array([1.0, 4.0, 2.0])
proba_expect = p @ cost                       # 概率半环：期望
tropical = np.min(cost)                        # 热带半环：min
# 去量化 -beta^{-1} log sum_i p_i exp(-beta c_i) -> min c_i (p_i>0)
b = 2000
c0 = cost.min()
bridge = c0 - (1.0 / b) * np.log(np.sum(p * np.exp(-b * (cost - c0))))
print(f"[半环桥] 概率期望={proba_expect:.4f}，热带 min={tropical:.4f}，去量化桥={bridge:.4f}")
assert abs(bridge - tropical) < 1e-3, "去量化应把概率期望映到热带 min"

# --- 3. 先验 -> 正则：Gaussian -> L2，Laplace -> L1 ---
theta = np.linspace(-3, 3, 7)                 # 候选参数
beta = 2                                      # log 域恒等且避免下溢
# 玻尔兹曼形式先验：pi_beta(theta) ∝ exp(-beta * R(theta))
prior_gauss = np.exp(-beta * theta ** 2 / 2)  # Gaussian -> R = theta^2/2
prior_laplace = np.exp(-beta * np.abs(theta)) # Laplace  -> R = |theta|
reg_l2 = -(1.0 / beta) * np.log(prior_gauss + 1e-300)
reg_l1 = -(1.0 / beta) * np.log(prior_laplace + 1e-300)
theory_l2 = theta ** 2 / 2                    # L2 正则
theory_l1 = np.abs(theta)                     # L1 正则
err_l2 = np.max(np.abs(reg_l2 - theory_l2))
err_l1 = np.max(np.abs(reg_l1 - theory_l1))
print(f"[先验->正则] Gaussian->L2 最大误差={err_l2:.2e}，Laplace->L1 最大误差={err_l1:.2e}")
assert err_l2 < 1e-2 and err_l1 < 1e-2, "去量化应把先验映为对应正则"

# --- 可视化 ---
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

axes[0].plot(betas, free_energy, color='#c0392b', label='$F_\\beta$（去量化）')
axes[0].axhline(ground, ls='--', color='gray', label=f'基态 min E={ground}')
axes[0].set_xscale('log')
axes[0].set_xlabel('$\\beta$')
axes[0].set_ylabel('自由能')
axes[0].set_title('去量化：$\\beta\\to\\infty$ 收敛到基态')
axes[0].legend()

axes[1].bar(['概率期望\n(R>=0)', '去量化桥', '热带 min\n(T)'],
            [proba_expect, bridge, tropical], color=['#7f8c8d', '#2980b9', '#27ae60'])
axes[1].set_title('半环切换：概率和 -> 热带 min')

axes[2].plot(theta, reg_l2, 'o-', color='#2980b9', label='Gaussian→L2 $\\theta^2/2$')
axes[2].plot(theta, reg_l1, 's-', color='#e67e22', label='Laplace→L1 $|\\theta|$')
axes[2].set_title('先验经去量化变成正则项')
axes[2].set_xlabel('$\\theta$')
axes[2].set_ylabel('正则')
axes[2].legend()

plt.tight_layout()
out = os.path.join(HERE, 'fig_00_10_monad_semiring.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
print(f"已保存：{out}")
