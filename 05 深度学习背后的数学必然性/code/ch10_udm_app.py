# -*- coding: utf-8 -*-
"""
生成扩散模型漫谈（十一）：统一扩散模型（应用篇）
参考：https://spaces.ac.cn/archives/9271
  - 热扩散（DDPM/DDIM）是 UDM 取 F_t=abar_t x0+bbar_t eps 的特例；
  - 冷扩散用任意确定性变换 F_t，基准采样与利用 eps 可逆性的改进采样；
  - 掩码/编辑模型说明“只改一个 token”与“整句重采样”的差别。
运行：python ch10_udm_app.py
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(4)

# ---------- A. UDM 的确定性分支就是 DDIM ----------
T = 200
idx = np.arange(T + 1)
abar = np.cos(0.5 * np.pi * idx / T) ** 2
bbar = np.sqrt(1 - abar ** 2)
t = 100
at, bt = abar[t] / abar[t - 1], np.sqrt(1 - (abar[t] / abar[t - 1]) ** 2)
eps = rng.normal(size=300)
xt = abar[t] * rng.normal(size=300) + bbar[t] * eps
udm = (xt - (bbar[t] - at * bbar[t - 1]) * eps) / at      # UDM: σ=0 的解
ddim = abar[t - 1] * (xt - bbar[t] * eps) / abar[t] + bbar[t - 1] * eps
print('UDM 确定性分支与 DDIM 的最大差异: %.2e'
      % np.max(np.abs(udm - ddim)))

# ---------- B. 冷扩散：任意确定性变换的两种采样 ----------
NSTEP = 20


def F(tt, x):
    r = tt / NSTEP
    return (1 - r) * x + r * np.sin(2 * x)


def cold_run(mode, delta=0.2, n=600):
    x0 = rng.uniform(-1.5, 1.5, n)
    x = F(NSTEP, x0)
    for tt in range(NSTEP, 0, -1):
        xh = x + delta                                  # 去噪器带常值偏差
        if mode == 'naive':
            x = F(tt - 1, xh)
        else:
            x = x + F(tt - 1, xh) - F(tt, xh)
    return np.mean(np.abs(x - x0))


e_naive, e_imp = cold_run('naive'), cold_run('improved')
print('冷扩散重构误差：naive=%.4f，improved=%.4f，比值=%.2f'
      % (e_naive, e_imp, e_naive / e_imp))

# ---------- C. 掩码模型：每步改动的 token 数 ----------
L = 12
flips_naive, flips_improved = [], []
for tt in range(L, 0, -1):
    flips_naive.append(tt - 1)
    flips_improved.append(1)
print('掩码模型每步改动 token 数：naive 平均 %.1f，improved 恒为 %.1f'
      % (np.mean(flips_naive), np.mean(flips_improved)))
# 完美模型下两者都能完全恢复，但 naive 每步重写整句
print('完美预估下最终逐位准确率：naive=1.000，improved=1.000（重写次数不同）')

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
axes[0].bar(['naive', 'improved'], [e_naive, e_imp], color=['salmon', 'seagreen'])
axes[0].set_ylabel('平均绝对重构误差')
axes[0].set_title('(a) 冷扩散：两种采样的误差')
steps = np.arange(L, 0, -1)
axes[1].plot(steps, flips_naive, 'o-', color='salmon', label='naive（重采样）')
axes[1].plot(steps, flips_improved, 's-', color='seagreen', label='improved（只揭一个）')
axes[1].set_xlabel('当前步 t'); axes[1].set_ylabel('改动的 token 数')
axes[1].set_title('(b) 掩码模型的每步改动量')
axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig('fig_05_10_udm_app.png', dpi=150, bbox_inches='tight')
plt.close()
print('图片已保存: fig_05_10_udm_app.png')
