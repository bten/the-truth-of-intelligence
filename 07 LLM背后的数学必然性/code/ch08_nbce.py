# -*- coding: utf-8 -*-
"""
NBCE：用朴素贝叶斯把 n 段 Context 的预测"投票"起来
  - p(T|S_1..S_n) ∝ Π_k p(T|S_k) / p(T)^(n-1)；
  - 取 β=n-1 时即标准朴素贝叶斯；β 可调，(β+1) 加权 Context、-β 抵扣先验；
  - 减去先验使模型更依赖 Context，等价于 context-aware decoding。

参考：苏剑林《NBCE：使用朴素贝叶斯扩展LLM的Context处理长度》
      https://spaces.ac.cn/archives/9617

运行：python ch08_nbce.py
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

rng = np.random.default_rng(0)
V = 64
T_STAR, HALLUC = 5, 17
TRials = 3000
n_ctx = np.array([1, 2, 4, 8, 16])


def log_softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def simulate(n):
    """返回 logp0 与 n 段 Context 的 logp(T|S_k)，形状 (trials, ...)。"""
    g = np.zeros((TRials, V))
    g[:, T_STAR] = 2.5
    g[:, HALLUC] = 3.2                       # 先验偏爱"幻觉"答案
    logp0 = log_softmax(g)
    hs = np.full((TRials, n), T_STAR)
    flip = rng.random((TRials, n)) > 0.7
    hs[flip] = rng.integers(0, V, size=flip.sum())
    ev = np.zeros((TRials, n, V))
    rows = np.arange(TRials)[:, None]
    cols = np.arange(n)[None, :]
    ev[rows, cols, hs] = 1.2
    logpk = log_softmax(g[:, None, :] + ev)
    return logp0, logpk


def accuracy(score):
    return float(np.mean(np.argmax(score, axis=-1) == T_STAR))


print("=== 先验本身就会答错（幻觉）===")
logp0, logpk = simulate(1)
print(f"无 Context 时 argmax 命中率 = {accuracy(logp0):.4f}"
      f"（先验偏爱 token {HALLUC}）")

print("\n=== NBCE 聚合（逐 token 打分后取 argmax）===")
print(f"{'n':>4} {'beta=0':>9} {'beta=n-1':>10} {'beta=2':>9} {'beta=4':>9}")
curve = {0: [], 1: [], 2: [], 4: []}
for n in n_ctx:
    logp0, logpk = simulate(int(n))
    avg = logpk.mean(axis=1)
    acc0 = accuracy(avg)
    acc1 = accuracy((n - 1 + 1) * avg - (n - 1) * logp0)
    acc2 = accuracy(3.0 * avg - 2.0 * logp0)
    acc4 = accuracy(5.0 * avg - 4.0 * logp0)
    curve[0].append(acc0)
    curve[1].append(acc1)
    curve[2].append(acc2)
    curve[4].append(acc4)
    print(f"{n:>4} {acc0:>9.4f} {acc1:>10.4f} {acc2:>9.4f} {acc4:>9.4f}")

# 线性成本：n 段 Context 可以同 batch
print("\n=== 成本 ===")
for n in (4, 8, 16):
    print(f"n={n:>2}: 需要 {n} 次前向（可并行），显存与 n 成正比，"
          f"单段长度可保持在训练长度内")

# 单例展示：正确 token 与幻觉 token 的合成得分
logp0, logpk = simulate(8)
avg = logpk.mean(axis=1)
score = 8.0 * avg - 7.0 * logp0
print("\n=== 单个样本的得分（n=8, beta=7）===")
print(f"正确 token 得分 {score[0, T_STAR]:.3f}，幻觉 token 得分 "
      f"{score[0, HALLUC]:.3f}")

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

ax = axes[0]
for b, lab in ((0, r"$\beta=0$（纯平均）"), (1, r"$\beta=n-1$"),
               (2, r"$\beta=2$"), (4, r"$\beta=4$")):
    ax.plot(n_ctx, curve[b], "o-", label=lab)
ax.set_xlabel("Context 段数 $n$")
ax.set_ylabel("命中率")
ax.set_title("减去先验后，Context 越多越准")
ax.set_ylim(0, 1.05)
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
xs = np.arange(V)
ax.bar(xs - 0.2, np.exp(logp0[0]), width=0.4, label="无 Context 先验")
ax.bar(xs + 0.2, np.exp(avg[0]), width=0.4, label="Context 平均")
ax.set_xlim(0, 30)
ax.set_xlabel("token id")
ax.set_ylabel("概率")
ax.set_title("先验押错、Context 纠正（n=8）")
ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig("fig_07_08_nbce.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_08_nbce.png")
