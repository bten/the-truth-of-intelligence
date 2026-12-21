# -*- coding: utf-8 -*-
"""
Seq2Seq 为什么"根本停不下来"：把 <eos> 写成风险率
（苏剑林《如何应对Seq2Seq中的"根本停不下来"问题？》 https://spaces.ac.cn/archives/7500）

设 h_t 为解码器隐状态，风险率（hazard）h_t = p(<eos> | y_<t, x)，则
长度 T 的生存函数为

    S_t = P(T > t) = prod_{i<=t} (1 - h_i).

两个结构性事实：

1) 若 ||h_t|| <= B，则由 p = softmax(Wh+b) 得

       h_t >= e^{-||w||B} / (e^{-||w||B} + (V-1)e^{||w||B})
            ~ e^{-2||w||B} / V,

   于是 S_t <= (1-eps)^t，T 几乎必然有限，但期望长度 ~ V e^{2||w||B}，
   随隐状态界指数爆炸——"能停"与"实际会停"是两件事。

2) ICML 2020 的自截断构造令 h_t = 1 - a_t、a_t = sigma_t a_{t-1}，
   于是 S_t = prod_{i<=t} sigma_i，若 sigma_i <= 1-eps，则

       S_t <= (1-eps)^{t+1},  P(T > t) < 1/2 当 t > ln2 / (-ln(1-eps)).

本脚本验证这两条：几何尾、自截断的显式界、界的保守程度，
以及"有界隐向量"隐含的 eps 有多小。

运行：python ch18_termination_hazard.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"
try:
    fm.fontManager.addfont("C:/Windows/Fonts/simhei.ttf")
    plt.rcParams["font.sans-serif"] = ["SimHei"]
except Exception:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

rng = np.random.default_rng(7500)
out_dir = os.path.dirname(os.path.abspath(__file__))

N_SIM = 200000
T_MAX = 2000


def sample_stop(sigmas, n, rng, t_max=None):
    """按生存函数 S_t = prod sigma_i 做逆变换采样，返回截断的停步时间"""
    if t_max is None:
        t_max = len(sigmas)
    U = rng.random(n)
    S = 1.0
    T = np.full(n, t_max + 1)
    done = np.zeros(n, dtype=bool)
    for t, s in enumerate(sigmas[:t_max], start=1):
        S *= s
        hit = (~done) & (U >= S)
        T[hit] = t
        done |= hit
        if done.all():
            break
    return T


eps0 = 0.01

# 1) 恒定风险率：几何尾
sig_const = np.full(T_MAX, 1.0 - eps0)
T_const = sample_stop(sig_const, N_SIM, rng)

# 2) 随机风险率 sigma_t ~ U[1-eps0, 1]（保证 sigma_t >= 1-eps0）
sig_rand = 1.0 - eps0 * rng.uniform(0, 1, size=T_MAX)
T_rand = sample_stop(sig_rand, N_SIM, rng)

# 3) 递增风险率：h_t = eps0 * (1 + t/20)，封顶 0.9
h_grow = np.minimum(0.9, eps0 * (1.0 + np.arange(T_MAX) / 20.0))
sig_grow = 1.0 - h_grow
T_grow = sample_stop(sig_grow, N_SIM, rng)

# 生存函数的正演值
def survival(sigmas, t_grid):
    out = []
    for t in t_grid:
        out.append(np.prod(sigmas[:t]))
    return np.array(out)

t_grid = np.array([0, 10, 25, 50, 69, 100, 200, 500])
S_const = survival(sig_const, t_grid)
S_bound = (1 - eps0) ** t_grid
S_rand = survival(sig_rand, t_grid)
S_grow = survival(sig_grow, t_grid)


def q(T, p):
    return int(np.quantile(T, p))


print("=== <eos> 风险率与停步时间（模拟 %d 条）===" % N_SIM)
print("恒定 h=0.01：均值 %.2f，中位 %d，90%% 分位 %d，99%% 分位 %d"
      % (T_const.mean(), q(T_const, 0.5), q(T_const, 0.9), q(T_const, 0.99)))
print("恒定 h：P(T>500) 模拟 %.5f，理论 %.5f"
      % ((T_const > 500).mean(), (1 - eps0) ** 501))
print("生存函数最大偏差 max|S_emp - (1-eps)^t| = %.4f"
      % max(abs((T_const > t).mean() - (1 - eps0) ** t) for t in [10, 25, 50, 69, 100, 200]))
print("随机 sigma~U[0.99,1]：均值 %.2f，中位 %d，90%% 分位 %d"
      % (T_rand.mean(), q(T_rand, 0.5), q(T_rand, 0.9)))
print("随机 sigma 的实际 S_100 = %.4f，最坏界 0.99^100 = %.4f"
      % ((T_rand > 100).mean(), 0.99 ** 100))
print("递增 h_t=0.01(1+t/20)：均值 %.2f，中位 %d，99%% 分位 %d，P(T>100)=%.4f"
      % (T_grow.mean(), q(T_grow, 0.5), q(T_grow, 0.99), (T_grow > 100).mean()))
print("t 上界 ln2/(-ln0.99) = %.2f；t 上界 ln0.001/ln0.99 = %.2f"
      % (np.log(2) / -np.log(0.99), np.log(0.001) / np.log(0.99)))

# 有界隐向量隐含的 eps
V = 1000
Bs = np.array([2.0, 5.0, 10.0, 20.0])
eps_min = np.exp(-2 * Bs) / V
print("V=1000, ||w||=1：B=2/5/10/20 时 eps_min = "
      + " / ".join("%.2e" % e for e in eps_min))
print("对应期望长度 1/eps = " + " / ".join("%.2e" % (1 / e) for e in eps_min))

# ----------------------------------------------------------------------
# 绘图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))

ax = axes[0]
ts = np.arange(1, 501)
ax.semilogy(ts, survival(sig_const, ts), color="#2b6cb0", lw=2, label="理论 $S_t=(1-\\epsilon)^t$")
ax.semilogy(ts, [(T_const > t).mean() for t in ts], "o", ms=2.5, color="#c53030",
            label="模拟（恒定 $h=0.01$）")
ax.semilogy(ts, survival(sig_rand, ts), color="#2f855a", lw=2, label="随机 $\\sigma_t$")
ax.semilogy(ts, survival(sig_grow, ts), color="#b7791f", lw=2, label="递增 $h_t$")
ax.set_xlabel("步数 $t$"); ax.set_ylabel("$P(T>t)$")
ax.set_title("停不下来的长度是几何尾，斜率由风险率决定")
ax.set_yticks([1e-3, 1e-2, 1e-1, 1])
ax.set_yticklabels(["1e-3", "1e-2", "1e-1", "1"])
ax.minorticks_off()
ax.legend(fontsize=8); ax.grid(alpha=0.25)

ax = axes[1]
epss = np.logspace(-3, -0.3, 20)
med = [np.log(0.5) / np.log(1 - e) for e in epss]
mean = [1.0 / e for e in epss]
ax.loglog(epss, mean, "o-", ms=3, color="#2b6cb0", label="均值 $1/\\epsilon$")
ax.loglog(epss, med, "s-", ms=3, color="#c53030", label="中位 $\\ln2/(-\\ln(1-\\epsilon))$")
ax.set_xlabel("风险率下界 $\\epsilon$"); ax.set_ylabel("停步时间")
ax.set_title("同一个 $\\epsilon$ 决定整条尾")
ax.legend(fontsize=9); ax.grid(alpha=0.25)
ax.set_xticks([1e-3, 1e-2, 1e-1]); ax.set_xticklabels(["1e-3", "1e-2", "1e-1"])
ax.set_yticks([1, 1e1, 1e2, 1e3, 1e4])
ax.set_yticklabels(["1", "1e1", "1e2", "1e3", "1e4"])
ax.minorticks_off()

ax = axes[2]
BB = np.linspace(0, 20, 200)
ax.semilogy(BB, 1.0 / (np.exp(-2 * BB) / V), color="#2f855a", lw=2)
ax.semilogy(Bs, 1 / eps_min, "o", color="#c53030", ms=6)
for B, e in zip(Bs, eps_min):
    ax.annotate("$B=%g$: $\\epsilon\\approx%.1e$" % (B, e), xy=(B, 1 / e),
                xytext=(B - 1.5, 1 / e * 3), fontsize=8)
ax.set_xlabel("隐状态界 $\\|h\\|\\leq B$（$\\|w\\|=1$, $V=1000$）")
ax.set_ylabel("期望停步时间 $1/\\epsilon$")
ax.set_title("有界隐向量只给出指数小的 $\\epsilon$")
ax.grid(alpha=0.25, which="both")
ax.set_yticks([1e2, 1e6, 1e10, 1e14, 1e18])
ax.set_yticklabels(["1e2", "1e6", "1e10", "1e14", "1e18"])
ax.minorticks_off()

plt.tight_layout()
fig_path = os.path.join(out_dir, "fig_07_18_termination_hazard.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close()
print("图已保存：fig_07_18_termination_hazard.png")
