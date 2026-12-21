# -*- coding: utf-8 -*-
"""
HWFA：用 (L-1) 层 Window Attention 换平移不变性，再用 1 层 Full Attention 换全局依赖
  - 堆叠 L 层、窗口 w 的感受野：R = (w-1)L + 1；
  - 约束 (w-1)(L-1)+1 <= N 时，感受野被训练长度完全覆盖，模型获得平移不变性；
  - 最后一层 Full Attention 对近似独立同分布的特征做加权平均，方差按 1/n 收缩。

参考：苏剑林《Transformer升级之路：9、一种全局长度外推的新思路》
      https://spaces.ac.cn/archives/9603

运行：python ch08_hwfa.py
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
L, N = 24, 512

print("=== Window Attention 的堆叠感受野 ===")
for w in (8, 16, 24, 32):
    R = (w - 1) * (L - 1) + 1
    print(f"w={w:>2}: 感受野 {R:>4}，占训练长度 N={N} 的 {R / N * 100:5.1f}%"
          f"{'（超出，违反 alpha<=1）' if R > N else ''}")
w_max = 1 + (N - 1) / (L - 1)
print(f"alpha=1 时的最大窗口 {w_max:.1f}；原文取 w=16，alpha = {346 / N:.3f} <= 3/4")

# ---------- 独立同分布特征的平均：方差按 1/n 收缩 ----------
print("\n=== 最后一层 Full Attention 的平均效应 ===")
for n in (512, 1024, 2048, 4096):
    eps = rng.normal(size=(20000, n))
    print(f"n={n:>4}: 均值的标准差 {eps.mean(axis=1).std():.5f}，"
          f"理论 1/sqrt(n) = {1 / np.sqrt(n):.5f}")

# ---------- 缩放保持注意力的有效集中度 ----------
d = 64
print("\n=== 注意力集中度 vs 长度（d=64，随机 q,k，logit 放大 2 倍）===")
print(f"{'n':>5} {'scale=1 熵':>11} {'scale=sqrt':>11} {'scale=1 pmax':>13} "
      f"{'sqrt pmax':>10}")
H1, H2, P1, P2 = [], [], [], []
ns = np.array([512, 1024, 2048, 4096])
for n in ns:
    Q = rng.normal(size=(200, d))
    K = rng.normal(size=(200, n, d))
    logits = 2.0 * np.einsum("id,ind->in", Q, K) / np.sqrt(d)
    h1 = h2 = p1 = p2 = 0.0
    for row in logits:
        for scale, tag in ((1.0, 1), (np.sqrt(np.log(n)), 2)):
            z = row * scale
            p = np.exp(z - z.max())
            p /= p.sum()
            if tag == 1:
                h1 += -np.sum(p * np.log(p + 1e-30)) / len(logits)
                p1 += p.max() / len(logits)
            else:
                h2 += -np.sum(p * np.log(p + 1e-30)) / len(logits)
                p2 += p.max() / len(logits)
    H1.append(h1)
    H2.append(h2)
    P1.append(p1)
    P2.append(p2)
    print(f"{n:>5} {h1:>11.3f} {h2:>11.3f} {p1:>13.4f} {p2:>10.4f}")
print("不缩放时最大注意力概率按 1/n 衰减（注意力被摊薄）；"
      "sqrt(log n) 缩放让它基本不变")

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

ax = axes[0]
ws = np.arange(4, 41)
ax.plot(ws, (ws - 1) * (L - 1) + 1, lw=1.5, label="堆叠感受野")
ax.axhline(N, color="C3", ls="--", lw=1, label="训练长度 $N=512$")
ax.axvline(16, color="C2", ls=":", lw=1, label="$w=16$")
ax.set_xlabel("窗口 $w$")
ax.set_ylabel("感受野")
ax.set_title("感受野必须被训练长度覆盖")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
ax.loglog(ns, P1, "o-", label="scale=1")
ax.loglog(ns, P2, "s-", label="$\\sqrt{\\log n}$ 缩放")
ax.set_xlabel("序列长度 $n$")
ax.set_ylabel("平均最大注意力概率 $p_{\\max}$")
ax.set_title("$\\sqrt{\\log n}$ 缩放让注意力不随长度摊薄")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

plt.tight_layout()
plt.savefig("fig_07_08_hwfa.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_08_hwfa.png")
