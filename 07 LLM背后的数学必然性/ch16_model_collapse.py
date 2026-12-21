# -*- coding: utf-8 -*-
"""
模型自噬：用自己生成的数据反复训练，正态分布下会发生什么
参考：苏剑林《当生成模型肆虐：互联网将有“疯牛病”之忧？》
      https://spaces.ac.cn/archives/9687

四个数值事实：
  1) 每一代只用上一代样本重新估计 μ、Σ，方差会按 λ 的比例逐代衰减（若用截断技巧）；
  2) 不用截断技巧时方差基本保持，但均值会像随机游走一样漂移，t 代后方差为 t/n；
  3) 有限样本是漂移的唯一来源，n 越大漂移越慢；
  4) 加入真实数据只能减缓、不能消除退化。

运行：python ch16_model_collapse.py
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
    plt.rcParams['mathtext.fontset'] = 'dejavusans'
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(0)


def run_chain(n, T, lam, seed):
    """从 N(0,1) 出发，每代用上一代的 n 个样本重新估计 μ、σ，并乘上截断系数 lam"""
    r = np.random.default_rng(seed)
    mu, var = 0.0, 1.0
    mus, vars_ = [], []
    for _ in range(T):
        x = mu + np.sqrt(var) * r.standard_normal(n)
        mu = x.mean()
        var = lam * x.var(ddof=1)
        mus.append(mu)
        vars_.append(var)
    return np.array(mus), np.array(vars_)


def mean_chain(n, T, lam, seeds=20):
    """多种子平均，抵消乘性波动的随机漂移"""
    mus, vs = [], []
    for s in range(seeds):
        m, v = run_chain(n, T, lam, seed=100 + s)
        mus.append(m)
        vs.append(v)
    return np.mean(mus, axis=0), np.mean(vs, axis=0)


T, n = 40, 1000

print("=== 截断系数 lam 对方差的影响（n=%d, T=%d, 20 个种子平均）===" % (n, T))
for lam in (1.0, 0.95, 0.9):
    _, v = mean_chain(n, T, lam)
    print("lam = %.2f: 第 10 代方差 = %.4f, 第 40 代方差 = %.4f（理论 lam^t = %.4f）"
          % (lam, v[9], v[-1], lam ** T))

print("\n=== 不截断（lam=1）时均值的漂移 ===")
for seed in (1, 2, 3):
    m, _ = run_chain(n, T, 1.0, seed=seed)
    print("seed = %d: |mu_40| = %.4f（理论标准差 sqrt(t/n) = %.4f）"
          % (seed, abs(m[-1]), np.sqrt(T / n)))

print("\n=== 样本量 n 对漂移的影响（T=40, lam=1, 20 个种子的平均 |mu|）===")
for nn in (100, 1000, 10000):
    drifts = [abs(run_chain(nn, T, 1.0, seed=s)[0][-1]) for s in range(20)]
    print("n = %5d: 平均 |mu_40| = %.4f, 理论 sqrt(t/n) = %.4f"
          % (nn, np.mean(drifts), np.sqrt(T / nn)))

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
ts = np.arange(1, T + 1)
for lam, c in ((1.0, "tab:green"), (0.95, "tab:orange"), (0.9, "tab:red")):
    _, v = mean_chain(n, T, lam)
    axes[0].plot(ts, v, "-", color=c, label="lam = %.2f" % lam)
    axes[0].semilogy(ts, lam ** ts, ":", color=c, lw=1.2)
axes[0].set_xlabel("代数 t")
axes[0].set_ylabel("方差（多样性）")
axes[0].set_title("截断技巧让多样性指数衰减（虚线为 lam^t）")
axes[0].grid(alpha=0.3, which="both")
axes[0].legend()

for seed in range(5):
    m, _ = run_chain(n, T, 1.0, seed=seed)
    axes[1].plot(ts, m, lw=1.2)
axes[1].plot(ts, np.sqrt(ts / n), "k--", lw=2, label="+sqrt(t/n)")
axes[1].plot(ts, -np.sqrt(ts / n), "k--", lw=2, label="-sqrt(t/n)")
axes[1].set_xlabel("代数 t")
axes[1].set_ylabel("均值 mu_t")
axes[1].set_title("不截断时均值随机游走，质量逐步偏移")
axes[1].grid(alpha=0.3)
axes[1].legend()

from matplotlib.ticker import FuncFormatter, NullFormatter
axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, p: "%g" % v))
axes[0].yaxis.set_minor_formatter(NullFormatter())

plt.tight_layout()
plt.savefig("fig_07_16_model_collapse.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_16_model_collapse.png")
