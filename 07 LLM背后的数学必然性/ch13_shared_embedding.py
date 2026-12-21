# -*- coding: utf-8 -*-
"""
输出端共享 Embedding：初始损失为什么远大于 log n，以及四种对策
参考：苏剑林《语言模型输出端共享Embedding的重新探索》
      https://spaces.ac.cn/archives/9698

四个数值事实：
  1) 共享 Embedding 时初始损失约为 log(e^{d*sigma} + n - 1)，被对角项主导；
  2) sigma = 1/sqrt(d) 时 d*sigma = sqrt(d)，损失远大于均匀分布的 log n；
  3) 把 sigma 改为 (log n)/d，初始损失回落到 log n 量级；
  4) 加正交投影或做维度打乱，可让对角项趋近 0，效果等同于不共享。

运行：python ch13_shared_embedding.py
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


def init_loss(W, mode="tied", P=None):
    """残差分支为零时，模型输出即归一化后的 embedding，据此计算初始损失"""
    n, d = W.shape
    Wn = W / np.linalg.norm(W, axis=1, keepdims=True) * np.sqrt(d)
    if mode == "tied":
        logits = Wn @ W.T
    elif mode == "proj":
        logits = (Wn @ P) @ W.T
    elif mode == "shuffle":
        h = d // 2
        Wp = np.concatenate([Wn[:, h:], Wn[:, :h]], axis=1)
        logits = Wp @ W.T
    else:                                          # untied：独立矩阵
        V = rng.standard_normal((n, d)) * W.std()
        logits = Wn @ V.T
    target = (np.arange(n) + 1) % n                # 保证 j != i
    logZ = np.log(np.exp(logits).sum(1))
    return np.mean(logZ - logits[np.arange(n), target])


n, d = 2048, 256
sigma0 = 1 / np.sqrt(d)
W = rng.standard_normal((n, d)) * sigma0
P = np.linalg.qr(rng.standard_normal((d, d)))[0]   # 随机正交投影

print("=== 初始损失（n=%d, d=%d, 均匀分布下界 log n = %.4f）===" % (n, d, np.log(n)))
losses = {}
for name, kw in (("共享", dict(mode="tied")), ("正交投影", dict(mode="proj", P=P)),
                 ("维度打乱", dict(mode="shuffle")), ("不共享", dict(mode="untied"))):
    losses[name] = init_loss(W, **kw)
    print("%s：损失 = %.4f" % (name, losses[name]))
print("理论共享损失 log(e^{d*sigma} + n - 1) = %.4f（d*sigma = %.4f）"
      % (np.log(np.exp(d * sigma0) + n - 1), d * sigma0))

# ---------- 调整初始化标准差 ----------
print("\n=== 缩小初始化标准差：sigma 从 1/sqrt(d) 到 (log n)/d ===")
for s in (sigma0, sigma0 / 2, 2 * np.log(n) / d, np.log(n) / d):
    Ws = rng.standard_normal((n, d)) * s
    print("sigma = %.6f: 实测损失 = %.4f, 理论 log(e^{d*sigma}+n-1) = %.4f"
          % (s, init_loss(Ws), np.log(np.exp(d * s) + n - 1)))

# ---------- 统计量核对 ----------
print("\n=== 基础近似（sigma = 1/sqrt(d)）===")
print("E||w||^2 = d*sigma^2 = %.4f，实测平均 ||w||^2 = %.4f" % (d * sigma0 ** 2, (W ** 2).sum(1).mean()))
Wi, Wj = W[:1000], W[1000:2000]
dots = (Wi * Wj).sum(1)
print("E[w·v] = %.4f（实测均值 %.4f），方差 = d*sigma^4 = %.3e（实测 %.3e）"
      % (0.0, dots.mean(), d * sigma0 ** 4, dots.var()))

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
names = list(losses.keys())
vals = [losses[k] for k in names]
axes[0].bar(names, vals, color=["tab:red", "tab:blue", "tab:green", "tab:gray"])
axes[0].axhline(np.log(n), color="k", ls="--", label="log n = %.2f" % np.log(n))
axes[0].set_ylabel("初始交叉熵损失")
axes[0].set_title("共享 Embedding 的初始损失被对角项拉高")
axes[0].set_ylim(0, max(vals) * 1.15)
axes[0].grid(alpha=0.3, axis="y")
axes[0].legend()

ss = np.logspace(-3, -1, 60)
curve = [np.log(np.exp(d * s / 1.0) + n - 1) for s in ss]
axes[1].semilogx(ss, curve, "b-", label="理论 log(e^{d*sigma}+n-1)")
axes[1].axhline(np.log(n), color="k", ls="--", label="log n")
axes[1].axvline(np.log(n) / d, color="r", ls=":", label="sigma = log n / d")
axes[1].set_xlabel("初始化标准差 sigma")
axes[1].set_ylabel("初始损失")
axes[1].set_title("最小的可用初始化标准差")
axes[1].set_ylim(0, 35)
axes[1].grid(alpha=0.3)
axes[1].legend()

from matplotlib.ticker import FuncFormatter, NullFormatter
axes[1].xaxis.set_major_formatter(FuncFormatter(lambda v, p: "%g" % v))
axes[1].xaxis.set_minor_formatter(NullFormatter())

plt.tight_layout()
plt.savefig("fig_07_13_shared_embedding.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_13_shared_embedding.png")
