# -*- coding: utf-8 -*-
"""
NBCE 的补充分析：为什么标准朴素贝叶斯会随 Context 数增多而"乱码"
  - 预测分布只在头部可信，尾部是任意的；
  - (β+1)avg logp - β logp0 中，-β logp0 会给"先验概率极低"的尾部 token 巨大加分；
  - 取最小熵者（不做减法）不受影响；Top-P 截断（把尾部压平）也能修复。

参考：苏剑林《关于NBCE方法的一些补充说明和分析》
      https://spaces.ac.cn/archives/9632

运行：python ch08_nbce_supplement.py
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

rng = np.random.default_rng(1)
V, HEAD = 128, 8
T_STAR, DISTRACT = 3, 4
TRIALS = 2000
PROB_SUPPORT = 0.65


def log_softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def make_logits(n):
    """头部 8 个 token 可信；其余（尾部）是 -14 附近的任意噪声。"""
    z = rng.normal(0.0, 0.3, (TRIALS, n, V))
    z[..., HEAD:] += -14.0 + 2.5 * rng.normal(size=(TRIALS, n, V - HEAD))
    z[..., T_STAR] += 1.0
    z[..., DISTRACT] += 0.4
    support = (rng.random((TRIALS, n)) < PROB_SUPPORT)
    rows = np.arange(TRIALS)[:, None]
    cols = np.arange(n)[None, :]
    z[rows, cols, T_STAR] += 2.5 * support
    return z


def make_prior():
    """无 Context 时的先验分布：头部略偏爱 DISTRACT，尾部同样是噪声。"""
    z = rng.normal(0.0, 0.3, (TRIALS, V))
    z[:, HEAD:] += -14.0 + 2.5 * rng.normal(size=(TRIALS, V - HEAD))
    z[:, T_STAR] += 0.5
    z[:, DISTRACT] += 1.5
    return z


def top_p_clip(z, keep=8):
    """把第 keep 名之后的 logits 全部压平到该名次的水平（Top-P 截断的近似）。"""
    out = np.sort(z, axis=-1)[..., -keep][..., None]
    return np.maximum(z, out)


z0 = make_prior()
lp0 = log_softmax(z0)
lpc0 = log_softmax(top_p_clip(z0))


def entropy(logp):
    return -np.sum(np.exp(logp) * logp, axis=-1)


def accuracy(score):
    return float(np.mean(np.argmax(score, axis=-1) == T_STAR))


print("=== 头尾 logit 的量级（n=4）===")
z = make_logits(4)
lp = log_softmax(z)
print(f"头部 token 平均 logp = {lp[..., :HEAD].mean():.3f}，"
      f"尾部平均 logp = {lp[..., HEAD:].mean():.3f}")
print(f"尾部与头部相差 {lp[..., HEAD:].mean() - lp[..., :HEAD].mean():.1f} 量级，"
      "乘以 beta 后足以淹没头部")

print("\n=== 三种聚合方式的命中率 ===")
print(f"{'n':>4} {'标准NB':>8} {'最小熵':>8} {'Top-P+NB':>9}")
ns = [1, 2, 4, 8, 16, 32]
acc_nb, acc_ent, acc_clip = [], [], []
for n in ns:
    z = make_logits(n)
    lp = log_softmax(z)
    avg = lp.mean(axis=1)
    beta = n - 1
    nb = (beta + 1) * avg - beta * lp0
    best = np.argmin(entropy(lp), axis=-1)
    ent = lp[np.arange(TRIALS), best]
    clip = top_p_clip(z)
    lpc = log_softmax(clip)
    avgc = lpc.mean(axis=1)
    nbc = (beta + 1) * avgc - beta * lpc0
    acc_nb.append(accuracy(nb))
    acc_ent.append(accuracy(ent))
    acc_clip.append(accuracy(nbc))
    print(f"{n:>4} {acc_nb[-1]:>8.4f} {acc_ent[-1]:>8.4f} {acc_clip[-1]:>9.4f}")

print("\n=== 无穷与跳转 ===")
print("Top-P 后 logp = -inf 时 (-inf)-(-inf) 无定义，需特判为 P[logp(T|S)]")
print("给上一步选中的 Context 加 -eta：只有新熵比旧熵小 eta 以上才跳转")

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

ax = axes[0]
ax.plot(ns, acc_nb, "o-", label="标准 NB（$\\beta=n-1$）")
ax.plot(ns, acc_ent, "s-", label="最小熵 Pooling")
ax.plot(ns, acc_clip, "^-", label="Top-P 截断 + NB")
ax.set_xlabel("Context 段数 $n$")
ax.set_ylabel("命中率")
ax.set_title("尾部放大使标准 NB 随 $n$ 崩溃")
ax.set_ylim(-0.02, 1.05)
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
lp_orig = log_softmax(z0)
lp_clip = log_softmax(top_p_clip(z0))
order = np.argsort(lp_orig[0])
ax.plot(np.arange(V), lp_orig[0][order], lw=1.2, label="原始 logp")
ax.plot(np.arange(V), lp_clip[0][order], lw=1.2, label="Top-P 截断后")
ax.set_xlabel("token（按 logp 升序）")
ax.set_ylabel("log p")
ax.set_title("尾部被压平后不再有任意加分")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_07_08_nbce_supplement.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_08_nbce_supplement.png")
