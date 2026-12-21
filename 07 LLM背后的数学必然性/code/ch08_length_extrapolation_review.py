# -*- coding: utf-8 -*-
"""
"复盘"长度外推技术：转圈视角、位置内插的局部失真与 YaRN 的定量核验
  - 训练阶段每个频率 θ_i 在单位圆上转过的圈数 r_i = θ_i L_train / 2π；
  - r_i > 1 的维度整圈都被训练过，不会 OOD；r_i < 1 的维度只训练过一段弧；
  - YaRN：θ'_i = [γ_i + (1-γ_i) L_train / L_test] θ_i，把测试相位压回训练弧内。

参考：苏剑林《Transformer升级之路：16、"复盘"长度外推技术》
      https://spaces.ac.cn/archives/9948

运行：python ch08_length_extrapolation_review.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

d = 128
L_tr, L_te = 2048, 8192
base = 10000.0
idx = np.arange(d // 2)
theta = base ** (-2.0 * idx / d)

# ---------- 1. 转圈视角：每个频率训练期转过的圈数 ----------
turns_tr = theta * L_tr / (2.0 * np.pi)
turns_te = theta * L_te / (2.0 * np.pi)
print("=== 转圈视角（d=%d, 训练 %d, 测试 %d）===" % (d, L_tr, L_te))
print(f"最快维度 θ0 = {theta[0]:.4f}，训练期转 {turns_tr[0]:.1f} 圈（整圆覆盖）")
print(f"最慢维度 θ63 = {theta[-1]:.3e}，周期 {2*np.pi/theta[-1]:.0f} tokens，"
      f"训练期只转 {turns_tr[-1]:.4f} 圈")
n_under = int((turns_tr < 1).sum())
print(f"训练期转不满一圈的维度：{n_under}/{d//2}")

# ---------- 2. YaRN 的分段频率改写 ----------
tau = 32.0
gamma = np.clip((turns_tr - 1.0) / (tau - 1.0), 0.0, 1.0)
theta_yarn = (gamma + (1.0 - gamma) * L_tr / L_te) * theta
print("\n=== YaRN 分段改写（τ=%.0f）===" % tau)
print(f"γ=1 原样保留 {int((gamma >= 1).sum())} 维，γ=0 完全内插 "
      f"{int((gamma <= 0).sum())} 维，过渡区 {int(((gamma > 0) & (gamma < 1)).sum())} 维")

full = gamma <= 0.0
phase_err = np.max(np.abs(theta_yarn[full] * L_te - theta[full] * L_tr))
print(f"完全内插维度满足 θ'L_te = θL_tr，最大误差 {phase_err:.3e} rad")

# 越界量：测试相位超出"训练覆盖弧"的部分（训练期已转满一圈的维度无越界）
def exceedance(th_test):
    arc = theta * L_tr                              # 训练走过的弧长（原始频率）
    e = np.maximum(0.0, th_test * L_te - arc)       # 测试相位多出来的部分
    return np.where(arc < 2.0 * np.pi, e, 0.0)      # 整圆已覆盖则不算越界

ex_before = exceedance(theta)
ex_after = exceedance(theta_yarn)
print(f"越界相位总量：改前 {ex_before.sum():.3f} rad，改后 {ex_after.max():.3e} rad")
print(f"改前越界的维度数 {int((ex_before > 1e-12).sum())}，改后 {int((ex_after > 1e-12).sum())}")

# ---------- 3. 位置内插的局部失真 ----------
s = L_te / L_tr
theta_pi = theta / s
far_phase = -np.sort(-theta)[:1] * L_te
print("\n=== 位置内插 PI（缩放因子 s=%.0f）===" % s)
for lag in (1, 2):
    print(f"相邻距离 lag={lag}：原始相位差 {theta[0]*lag:.3f} rad，"
          f"内插后 {theta_pi[0]*lag:.3f} rad")
print(f"PI 把 %d 个位置压进 %d 个训练槽位，远端看似不越界，局部分辨率降为 1/%.0f"
      % (L_te, L_tr, s))

# ---------- 4. ReRoPE：远端相对位置被截断到窗口 w ----------
w = 512
lags = np.arange(L_te)
print("\n=== ReRoPE/Leaky ReRoPE（窗口 w=%d）===" % w)
print(f"直接外推的最大相对距离 {L_te-1}，ReRoPE 把它压到 {w-1}")
pairs = L_te * (L_te - 1) / 2
far_pairs = (L_te - w) * (L_te - w + 1) / 2
print(f"落在窗口外的 token 对占比 {far_pairs/pairs:.4f}（这些位置共享同一个相位）")
k = 8.0
pos_leaky = np.where(lags < w, lags, w + (lags - w) / k)
print(f"Leaky(k={k:.0f}) 在 lag=8191 处的等效位置 {pos_leaky[-1]:.2f}，"
      f"仅为原值的 {pos_leaky[-1]/(L_te-1):.3f}")

# ---------- 5. 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

ax = axes[0]
ax.semilogy(idx, turns_tr, "o-", ms=3, label="训练期圈数 $r_i$")
ax.axhline(1.0, color="C3", ls="--", lw=1, label="$r=1$（整圆边界）")
ax.axhline(tau, color="C2", ls=":", lw=1, label=r"$\tau=32$（充分训练）")
ax.axvspan(41, 63, color="C3", alpha=0.08)
ax.set_xlabel("频率维度序号 $i$")
ax.set_ylabel("圈数 $r_i=\\theta_i L_{train}/2\\pi$")
ax.set_title("低频维度训练期转不满一圈")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

ax = axes[1]
ax.semilogy(idx, turns_tr, "o-", ms=3, label="训练期 $r_i$")
ax.semilogy(idx, turns_te, "s-", ms=3, label="直接外推 $4r_i$")
ax.semilogy(idx, theta_yarn * L_te / (2 * np.pi), "^-", ms=3, label="YaRN 后")
ax.axhline(1.0, color="k", ls="--", lw=1)
ax.set_xlabel("频率维度序号 $i$")
ax.set_ylabel("测试期圈数（以圈计）")
ax.set_title("YaRN 把测试圈数压回训练范围")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

plt.tight_layout()
plt.savefig("fig_07_08_length_extrapolation_review.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_08_length_extrapolation_review.png")
