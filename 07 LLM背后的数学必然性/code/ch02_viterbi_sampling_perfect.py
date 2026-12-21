# -*- coding: utf-8 -*-
"""
随机分词再探：水塘采样如何把 Viterbi Sampling 变成完美采样
参考：苏剑林《随机分词再探：从Viterbi Sampling到完美采样算法》
      https://spaces.ac.cn/archives/9811

四个数值事实：
  1) 旧版“逐次二选一”把多选一拆成多步比较，先到者被反复稀释；
     三种等分方案下，实测概率为 1/4、1/4、1/2，而不是各 1/3；
  2) 新版改为与“累积概率”比较（水塘采样），实测回到 1/3、1/3、1/3；
  3) 对数空间用 logsumexp 累积 Z，与直接求和得到的归一化因子一致；
  4) 得分不等时，新版的经验分布与 e^{αs}/Z 的理论分布吻合，旧版不吻合。

运行：python ch02_viterbi_sampling_perfect.py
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


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def old_sample(scores, alpha):
    """旧版：每步与当前被选者的得分比较"""
    chosen = 0
    for i in range(1, len(scores)):
        p = 1.0 / (1.0 + np.exp(-alpha * (scores[i] - scores[chosen])))
        if rng.random() < p:
            chosen = i
    return chosen


def new_sample(scores, alpha):
    """新版：与累积 Z 比较（对数空间的水塘采样）"""
    zlog = -np.inf
    chosen = 0
    for i, s in enumerate(scores):
        z = alpha * s
        if not np.isfinite(zlog):
            p, zlog = 1.0, z
        else:
            p = 1.0 / (1.0 + np.exp(zlog - z))
            zlog = np.logaddexp(zlog, z)
        if rng.random() < p:
            chosen = i
    return chosen


def empirical(sampler, scores, alpha, trials=200000):
    cnt = np.zeros(len(scores))
    for _ in range(trials):
        cnt[sampler(scores, alpha)] += 1
    return cnt / trials


# ---------- 1. 三种等分方案 ----------
s_eq = np.array([0.0, 0.0, 0.0])
exact = softmax(s_eq)
old = empirical(old_sample, s_eq, 1.0)
new = empirical(new_sample, s_eq, 1.0)
print("=== 三种得分相同的切分方案（alpha=1, 200000 次）===")
print("理论概率      ：%.4f  %.4f  %.4f" % tuple(exact))
print("旧版 Viterbi Sampling：%.4f  %.4f  %.4f" % tuple(old))
print("新版（水塘）  ：%.4f  %.4f  %.4f" % tuple(new))

# ---------- 2. 得分不等 ----------
s_ne = np.array([0.5, 0.0, -0.6])
exact2 = softmax(s_ne)
old2 = empirical(old_sample, s_ne, 1.0)
new2 = empirical(new_sample, s_ne, 1.0)
print("\n=== 得分不等 (0.5, 0.0, -0.6) ===")
print("理论概率      ：%.4f  %.4f  %.4f" % tuple(exact2))
print("旧版          ：%.4f  %.4f  %.4f" % tuple(old2))
print("新版          ：%.4f  %.4f  %.4f" % tuple(new2))
print("新版与理论的最大偏差 = %.4f，旧版最大偏差 = %.4f"
      % (np.abs(new2 - exact2).max(), np.abs(old2 - exact2).max()))

# ---------- 3. logsumexp 与直接求和的一致性 ----------
zs = rng.standard_normal(500) * 5
zlog = -np.inf
for z in zs:
    zlog = np.logaddexp(zlog, z)
direct = np.log(np.exp(zs - zs.max()).sum()) + zs.max()
print("\n=== 累积归一化因子（500 个随机得分）===")
print("logsumexp 累积 = %.10f，直接求和 = %.10f，偏差 = %.2e"
      % (zlog, direct, abs(zlog - direct)))

# ---------- 4. 温度的影响 ----------
print("\n=== alpha 对分布的影响（等分方案）===")
alphas = [0.0, 0.5, 1.0, 2.0, 5.0]
for a in alphas:
    cnt = np.zeros(3)
    for _ in range(20000):
        cnt[new_sample(s_eq, a)] += 1
    cnt /= cnt.sum()
    print("alpha = %.1f：新版频率 = %.4f %.4f %.4f" % (a, *cnt))

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
x = np.arange(3)
w = 0.25
axes[0].bar(x - w, exact, w, label="理论 e^{as}/Z")
axes[0].bar(x, old, w, label="旧版逐次二选一")
axes[0].bar(x + w, new, w, label="新版本塘采样")
axes[0].set_xticks(x)
axes[0].set_xticklabels(["方案 1", "方案 2", "方案 3"])
axes[0].set_ylabel("采样频率")
axes[0].set_title("等分方案：旧版偏向后来者")
axes[0].legend()
axes[0].grid(alpha=0.3, axis="y")

alphas = np.array([0.0, 0.25, 0.5, 1.0, 2.0, 4.0])
pbest_new, pbest_old = [], []
for a in alphas:
    c1, c2 = np.zeros(3), np.zeros(3)
    for _ in range(20000):
        c1[new_sample(s_ne, a)] += 1
        c2[old_sample(s_ne, a)] += 1
    pbest_new.append(c1[0] / c1.sum())
    pbest_old.append(c2[0] / c2.sum())
axes[1].plot(alphas, pbest_new, "o-", label="新版")
axes[1].plot(alphas, pbest_old, "s--", label="旧版")
axes[1].axhline(1 / 3, color="gray", ls=":", label="均匀基线 1/3")
axes[1].set_xlabel("alpha")
axes[1].set_ylabel("最优方案被采到的频率")
axes[1].set_title("温度升高时趋于均匀，降低时趋于确定")
axes[1].grid(alpha=0.3)
axes[1].legend()

plt.tight_layout()
plt.savefig("fig_07_02_viterbi_sampling_perfect.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_02_viterbi_sampling_perfect.png")
