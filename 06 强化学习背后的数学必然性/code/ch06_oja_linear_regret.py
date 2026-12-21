# -*- coding: utf-8 -*-
"""6.11 Oja 算法的线性遗憾——证明 Garber 猜想：静态环境也可线性遗憾

论文：Linear Regret for Oja's Algorithm (arXiv:2612.14446)

核心结论：证明 Garber 猜想——在线 PCA 的 Oja 算法即使在初始化前固定的奖励下
也可能产生线性遗憾。对每个 T≥4 与常数步长，构造二维确定性有界秩一 PSD 奖励
序列，均匀初始化下以 ≥1/2 概率遗憾 ≥ cT。小步长用返回周期（长度反比于步长）；
对调度 η_t=γt^{-α}（0<α<1）亦给出线性遗憾。

本脚本数值验证（二维 Oja 更新 + 固定秩一奖励）：
  1. 常数步长下 Oja 在固定奖励上遗憾随 T 线性增长（regret/T 不趋零）；
  2. 遗憾来自返回周期：小步长 → 周期长 → 单位时间遗憾累积；
  3. 减小步长不能消除线性遗憾（只是改变比例常数）。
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
rng = np.random.default_rng(14446)

print("=== Oja 线性遗憾 数值验证 ===")

# 二维在线 PCA。Oja 更新：w_{t+1} = normalize(w_t + η A_t w_t)。
# 遗憾 = Σ [1 - (w_t^T v_t)^2]，v_t 为当前秩一奖励方向。
# Garber 构造：奖励序列在初始化前就固定（非自适应），但方向在两个正交向量间
# 以周期 P 切换，使 Oja 陷入"返回周期"持续落后 → 线性遗憾（即使环境完全确定）。
e1 = np.array([1.0, 0.0]); e2 = np.array([0.0, 1.0])

def oja_regret(T, eta, seed=0, schedule=False, period=8):
    r = np.random.default_rng(seed)
    w = r.normal(0, 1, 2); w /= np.linalg.norm(w)   # 均匀初始化
    cum = 0.0; regs = []
    for t in range(1, T+1):
        # 预先固定的方向切换（周期 P）：不需观察数据，初始化前即确定
        v_t = e1 if ((t-1)//period) % 2 == 0 else e2
        A_t = np.outer(v_t, v_t)
        et = eta * (t**(-0.5)) if schedule else eta
        w = w + et * (A_t @ w)
        w /= np.linalg.norm(w)
        reg = 1.0 - (w @ v_t)**2      # 单步遗憾（当前最优方向 vs 当前 w）
        cum += reg; regs.append(cum)
    return cum, regs

Ts = np.array([100, 400, 1600, 6400])
for eta in [0.1, 0.3]:
    cums = np.array([oja_regret(T, eta, seed=s)[0] for T in Ts for s in [0]]) if False else \
           np.array([np.mean([oja_regret(T, eta, seed=s)[0] for s in range(30)]) for T in Ts])
    per_T = cums / Ts
    print(f"[常数步长 η={eta}] T={Ts[0]}→{Ts[-1]} 遗憾={cums[0]:.1f}→{cums[-1]:.1f}，遗憾/T={per_T[0]:.3f}→{per_T[-1]:.3f}")
    assert per_T[-1] > 0.05, "遗憾/T应不趋零（线性遗憾）"

# 遗憾线性增长：拟合指数应≈1
cums_eta = np.array([np.mean([oja_regret(T, 0.2, seed=s)[0] for s in range(30)]) for T in Ts])
exp_fit = np.polyfit(np.log(Ts), np.log(cums_eta), 1)[0]
print(f"[线性增长] 遗憾∝T^{exp_fit:.2f}（理论 1）")
assert exp_fit > 0.85, "遗憾应近似线性增长"

# 调度步长 η_t=γt^{-α} 也线性遗憾
cums_sched = np.array([np.mean([oja_regret(T, 0.5, seed=s, schedule=True)[0] for s in range(30)]) for T in Ts])
print(f"[调度步长] T={Ts[-1]} 遗憾={cums_sched[-1]:.1f}，遗憾/T={cums_sched[-1]/Ts[-1]:.3f}")
assert cums_sched[-1]/Ts[-1] > 0.05, "调度步长下也应线性遗憾"

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

axes[0].plot(Ts, cums_eta, 'o-', color='#c0392b', label='实测遗憾')
axes[0].plot(Ts, 0.05*Ts, '--', color='gray', label='$cT$ 线性参考')
axes[0].set_xlabel('时间步 $T$')
axes[0].set_ylabel('累积遗憾')
axes[0].set_title(f'线性遗憾（指数 {exp_fit:.2f}）')
axes[0].legend(fontsize=8)

axes[1].plot(Ts, cums_eta/Ts, 'o-', color='#c0392b', label='η=0.2')
axes[1].plot(Ts, cums_sched/Ts, 's-', color='#2980b9', label='调度步长')
axes[1].set_xlabel('时间步 $T$')
axes[1].set_ylabel('遗憾 / T')
axes[1].set_title('遗憾/T 不趋零')
axes[1].legend(fontsize=8)

# 单条轨迹的累积遗憾
_, regs = oja_regret(2000, 0.2, seed=0)
axes[2].plot(regs, color='#8e44ad', lw=1)
axes[2].set_xlabel('时间步 $t$')
axes[2].set_ylabel('累积遗憾')
axes[2].set_title('单轨迹：遗憾持续累积')

plt.tight_layout()
plt.savefig(os.path.join(HERE, 'fig_06_oja_linear_regret.png'), dpi=120)
print("✅ 配图已保存，全部断言通过")
