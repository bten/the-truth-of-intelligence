# -*- coding: utf-8 -*-
"""
级联抑制：判别器特征的正交分解与谱约束
（苏剑林《级联抑制：提升GAN表现的一种简单有效的方法》 https://spaces.ac.cn/archives/7105）

GAN 判别器把图片编码成向量 v，再用内积 D(x)=<v,w1> 打分。内积只看见 v 在 w1
上的投影，与 w1 垂直的分量被完全忽略。级联抑制把这个残差再拿去做下一次判别：
    D_k = <v_k, w_k>,   v_{k+1} = v_k - <v_k,w_k> w_k / ||w_k||^2 = P_k^perp v_k,
其中 P_k^perp = I - w_k w_k^T/||w_k||^2 是正交投影算子（对称、幂等）。

于是必然有：
1) 勾股恒等式 ||v_{k+1}||^2 = ||v_k||^2 - D_k^2/||w_k||^2；
2) 逐层求和不留余项：Σ_k D_k^2/||w_k||^2 = ||v_0||^2 - ||v_N||^2 <= ||v_0||^2，
   即 N 个打分能看见的总能量被特征范数封顶（Bessel）；
3) 完全重复的视角零贡献：若 w_k=w_j（j<k），则 v_k 已与 w_k 正交，D_k=0。
   但非正交投影不是 Gram-Schmidt：w_k=w_i+w_j 时残差会重新长出早先方向，
   D_k 一般不为零——真正封顶的是维数 d，而不是线性相关的代数秩。

随机单位方向下 E[cos^2(v_k,w_k)] = 1/d，故 E||v_N||^2 = (1-1/d)^N ||v_0||^2：
每层平均只削掉特征能量的 1/d，捕获常数比例需要 N=Theta(d) 个视角。

本脚本验证勾股恒等式、Bessel 上限、重复视角的零贡献、非正交视角的非零贡献，
以及随机方向下残差范数的几何衰减率。

运行：python ch10_cascading_rejection.py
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

rng = np.random.default_rng(7105)
out_dir = os.path.dirname(os.path.abspath(__file__))


def cascade(v, W):
    """返回 (D 列表, 每步后的残差范数, 每步余弦)。"""
    Ds, norms, cosines = [], [np.linalg.norm(v)], []
    vk = v.copy()
    for w in W:
        ww = w @ w
        D = vk @ w
        cosines.append(abs(D) / (np.linalg.norm(vk) * np.sqrt(ww) + 1e-30))
        Ds.append(D)
        vk = vk - D * w / ww
        norms.append(np.linalg.norm(vk))
    return np.array(Ds), np.array(norms), np.array(cosines)


d, N = 64, 8
v0 = rng.normal(size=d)
v0 /= np.linalg.norm(v0)
W = rng.normal(size=(N, d))

Ds, norms, cosines = cascade(v0, W)

# 勾股恒等式
pyth = np.abs(norms[1:] ** 2 - (norms[:-1] ** 2 - Ds ** 2 / np.sum(W ** 2, axis=1)))
# Bessel 上限
captured = np.sum(Ds ** 2 / np.sum(W ** 2, axis=1))
bessel_ratio = captured / (v0 @ v0)

print("=== 正交分解的恒等式 ===")
print("勾股恒等式最大偏差：%.3e" % pyth.max())
print("Bessel 比 Σ D_k^2/||w_k||^2 / ||v||^2 = %.6f" % bessel_ratio)

# 平均意义下的能量捕获率
captured_trials = []
for _ in range(2000):
    vv = rng.normal(size=d)
    vv /= np.linalg.norm(vv)
    DD, _, _ = cascade(vv, W)
    captured_trials.append(np.sum(DD ** 2 / np.sum(W ** 2, axis=1)) / (vv @ vv))
print("2000 次平均的捕获率：%.6f（理论 1-(1-1/d)^N = %.6f）"
      % (np.mean(captured_trials), 1.0 - (1.0 - 1.0 / d) ** N))
print("首步余弦 |cos|=%.6f，末步余弦 |cos|=%.6f" % (cosines[0], cosines[-1]))

# 线性相关的视角
W_dep = np.vstack([W[0], W[0], W[1], W[0] + W[1]])
Ds_dep, norms_dep, _ = cascade(v0, W_dep)
print("\n=== 重复与线性相关视角 ===")
print("w2=w1：D_2 = %.3e（残差已与 w1 正交，重复视角零贡献）" % Ds_dep[1])
print("w4=w1+w3：D_4 = %.6f（非正交投影不是 Gram-Schmidt，残差会重新长出早先方向）"
      % Ds_dep[3])

# 随机方向下的残差能量衰减：E||v_N||^2/||v||^2 = (1-1/d)^N
trials = 2000
print("\n=== 残差能量衰减（%d 次平均） ===" % trials)
for dd in [8, 32, 64]:
    ratios = []
    for _ in range(trials):
        vv = rng.normal(size=dd)
        vv /= np.linalg.norm(vv)
        WW = rng.normal(size=(dd // 2, dd))
        _, nn, _ = cascade(vv, WW)
        ratios.append((nn[-1] / nn[0]) ** 2)
    theory = (1.0 - 1.0 / dd) ** (dd // 2)
    print("d=%d, N=%d：实测残差能量比 %.6f，理论 (1-1/d)^N = %.6f"
          % (dd, dd // 2, np.mean(ratios), theory))

# 单视角 vs 级联可见能量
print("\n=== 单视角 vs 级联 ===")
print("单个随机方向期望可见能量 1/d = %.6f" % (1.0 / d))
print("%d 个方向级联的平均可见能量 = %.6f（理论 %.6f）"
      % (N, np.mean(captured_trials), 1.0 - (1.0 - 1.0 / d) ** N))

# ----------------------------------------------------------------------
# 绘图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

ax = axes[0]
steps = np.arange(N + 1)
for dd, color in [(8, "#2b6cb0"), (32, "#c53030"), (64, "#2f855a")]:
    mean_curve = np.zeros(N + 1)
    for _ in range(500):
        vv = rng.normal(size=dd)
        vv /= np.linalg.norm(vv)
        WW = rng.normal(size=(N, dd))
        _, nn, _ = cascade(vv, WW)
        mean_curve += (nn / nn[0]) ** 2
    mean_curve /= 500
    ax.plot(steps, mean_curve, "o-", ms=3, color=color, label="d=%d 实测" % dd)
    ax.plot(steps, (1.0 - 1.0 / dd) ** steps, "--", lw=1, color=color)
ax.set_xlabel("级联层数 $k$")
ax.set_ylabel("残差能量比 $\\|v_k\\|^2/\\|v_0\\|^2$")
ax.set_title("每层只削掉 $1/d$ 的能量")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

ax = axes[1]
ax.bar(np.arange(1, N + 1), cosines, color="#805ad5", width=0.55)
ax.set_xlabel("层 $k$")
ax.set_ylabel("$|\\cos(v_{k-1},w_k)|$")
ax.set_title("残差与后续视角的夹角")
ax.grid(alpha=0.25, axis="y")

ax = axes[2]
ks = np.arange(1, N + 1)
cum = np.zeros(N)
for _ in range(300):
    vv = rng.normal(size=d)
    vv /= np.linalg.norm(vv)
    DD, nn, _ = cascade(vv, W)
    cum += 1.0 - nn[1:] ** 2 / (vv @ vv)
cum /= 300
ax.plot(ks, cum, "o-", ms=3, color="#2b6cb0", label="实测累计捕获率")
ax.plot(ks, 1.0 - (1.0 - 1.0 / d) ** ks, "--", color="#c53030", lw=1.5,
        label="期望 $1-(1-1/d)^k$")
ax.axhline(1.0, color="gray", ls=":", lw=1)
ax.set_xlabel("层数 $k$")
ax.set_ylabel("累计 $\\sum D_j^2/\\|w_j\\|^2$ / $\\|v\\|^2$")
ax.set_title("能量捕获受特征维数 $d$ 约束")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

plt.tight_layout()
fig_path = os.path.join(out_dir, "fig_05_10_cascading_rejection.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close()
print("\n图已保存：fig_05_10_cascading_rejection.png")
