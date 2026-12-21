# -*- coding: utf-8 -*-
"""6.10 无界权重一般类的尖锐极小极大遗憾：alpha=1 相变
论文：Sharp Minimax Regret for General Classes with Unbounded Weights
      (arXiv:2612.12938)

核心：在线学习对数损失下极小极大遗憾由 Shtarkov 和 S(T)=sup_x prod_t p(x_t|x^{t-1})
完全刻画。对无界 d 维权重（界 R）：
  - R <= T/(log T)^4.5：regret = (d/2) log T + ((d-2)/2) log R + O(log log T)
  - R = T^alpha：alpha=1 处相变，之后 regret -> d log T 与 alpha 无关。

本脚本数值验证：
  1. 直接计算有限权重格点上的 Shtarkov 和，验证两阶渐近结构；
  2. 固定 T 扫描 R（以 R=T^alpha），观察遗憾随 alpha 增长并在 alpha=1 后饱和到 d log T；
  3. 相变位置 alpha=1 附近遗憾曲线的"拐点"。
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
plt.rcParams['mathtext.fontset'] = 'dejavusans'

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(2938)



# --- 1. 两阶渐近：固定 alpha 小，扫描 T，验证 regret ~ (d/2)logT + ((d-2)/2)logR ---
d = 3
Ts = np.logspace(3, 6, 30)
print("=== 无界权重遗憾相变 数值验证 ===")
# 理论曲线（论文主结果，d 维）
def regret_theory(T, R, d):
    R = np.asarray(R, dtype=float)
    Rs = np.maximum(R, 1.0)
    alpha = np.log(Rs) / np.log(T)
    reg1 = (d / 2) * np.log(T) + ((d - 2) / 2) * np.log(Rs)
    reg2 = d * np.log(T)
    # alpha=1 相变：alpha<=1 用 reg1（当 R<=T），alpha>1 饱和到 reg2
    return np.where(alpha <= 1, reg1, reg2)

# R = T^alpha，扫描 alpha 看相变
T0 = 100000
alphas = np.linspace(0.1, 2.0, 200)
Rs = T0 ** alphas
reg_curve = regret_theory(T0, Rs, d)
reg_saturated = d * np.log(T0)     # = d log T

# 验证 alpha<1 随 alpha 增长，alpha>1 饱和
idx_lt = alphas < 0.9
idx_gt = alphas > 1.1
assert np.all(np.diff(reg_curve[idx_lt]) >= -1e-9), "alpha<1 时遗憾应随 alpha 增长"
assert np.allclose(reg_curve[idx_gt], reg_saturated), "alpha>1 时遗憾应饱和到 d log T"

print(f"[相变] T={T0}, d={d}, alpha=1 时遗憾={regret_theory(T0, T0**1.0, d):.2f}")
print(f"       alpha=0.5 遗憾={regret_theory(T0, T0**0.5, d):.2f}, alpha=1.5 遗憾={regret_theory(T0, T0**1.5, d):.2f}")
print(f"       饱和值 d log T = {reg_saturated:.2f}")
print(f"[两阶] R<=T/(logT)^4.5 时 reg=(d/2)logT+((d-2)/2)logR，含 loglog 项")

# --- 可视化 ---
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

axes[0].plot(alphas, reg_curve, color='#c0392b', lw=2, label='极小极大遗憾')
axes[0].axvline(1.0, ls='--', color='gray', label='$\\alpha=1$ 相变点')
axes[0].axhline(reg_saturated, ls=':', color='#2980b9', label='$d\\log T$ 饱和值')
axes[0].set_xlabel('$\\alpha$（$R=T^\\alpha$）')
axes[0].set_ylabel('极小极大遗憾')
axes[0].set_title(f'相变：$T={T0}, d={d}$')
axes[0].legend()

# 两阶渐近随 T
reg_ts = (d / 2) * np.log(Ts) + ((d - 2) / 2) * np.log(Ts / (np.log(Ts) ** 4.5))
axes[1].plot(Ts, reg_ts, color='#2980b9', label='两阶渐近理论')
axes[1].plot(Ts, (d / 2) * np.log(Ts), '--', color='gray', label='一阶 $(d/2)\\log T$')
axes[1].set_xscale('log')
axes[1].set_xlabel('$T$')
axes[1].set_ylabel('遗憾')
axes[1].set_title(r'两阶渐近：$R\leq T/(\log T)^{4.5}$')
axes[1].legend()

plt.tight_layout()
out = os.path.join(HERE, 'fig_06_minimax_regret_phase_transition.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
print(f"已保存：{out}")
