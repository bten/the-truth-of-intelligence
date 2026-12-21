"""PET：把分类改写成完形填空，为什么小样本下反而更稳。

MLM 版：p(y|x) ∝ p(v_y | pattern(x)) / p(v_y | pattern)，只多估一个阈值（1 个参数）；
分类头版：p(y|x) = softmax(W h(x) + b)，要估 d+1 个参数。
小样本时两者的估计误差分别是 O(1/sqrt(n)) 与 O(sqrt(d/n))：

    边界误差 = sqrt(d/n)  vs  sqrt(2-2*alpha)（预训练方向与真方向的夹角决定的下限）

所以存在一个交叉点 n* ≈ d/(2-2α)：样本少于它就该用 PET，多于它分类头才会赢。
本脚本在 d=64 的线性任务上把这条曲线跑出来，并核对先验修正（除以 p(v_y|pattern)）。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

d = 64
ALPHA = 0.7                       # 预训练分数方向与真实边界的余弦
w_true = rng.normal(size=d)
w_true /= np.linalg.norm(w_true)
u = rng.normal(size=d)
u -= u @ w_true * w_true
u /= np.linalg.norm(u)
w_pre = ALPHA * w_true + np.sqrt(1 - ALPHA ** 2) * u


def draw(n):
    x = rng.normal(size=(n, d))
    y = (x @ w_true > 0).astype(float)
    return x, y


def fit_head(x, y, lam=1e-2, iters=800, lr=0.2):
    w = np.zeros(d)
    b = 0.0
    n = len(y)
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(x @ w + b)))
        g = p - y
        w -= lr * (x.T @ g / n + lam * w)
        b -= lr * g.mean()
    return w, b


def best_threshold(s, y):
    """一维阈值：按 s 排序后找最小经验风险的切点，等价于 1 个参数的估计。"""
    order = np.argsort(s)
    s_sorted, y_sorted = s[order], y[order]
    # 预测 1 于 s > t：错误 = 前缀里的正例（被预测为 0）+ 后缀里的负例
    pos_in_prefix = np.cumsum(y_sorted)
    neg_total = np.sum(1 - y_sorted)
    neg_in_prefix = np.cumsum(1 - y_sorted)
    err = pos_in_prefix + (neg_total - neg_in_prefix)
    k = int(np.argmin(err))
    return s_sorted[k]


# ---------- 1. 小样本交叉点 ----------
xtest, ytest = draw(20000)
s_test = xtest @ w_pre
ns = [8, 16, 32, 64, 128, 256, 512]
reps = 60
acc_pet, acc_head, dist_head = [], [], []
for n in ns:
    a1, a2, d2 = [], [], []
    for _ in range(reps):
        x, y = draw(n)
        t = best_threshold(x @ w_pre, y)
        a1.append(np.mean((s_test > t) == ytest))
        w, b = fit_head(x, y)
        a2.append(np.mean((xtest @ w + b > 0) == ytest))
        d2.append(np.linalg.norm(w / max(np.linalg.norm(w), 1e-12) - w_true))
    acc_pet.append(np.mean(a1))
    acc_head.append(np.mean(a2))
    dist_head.append(np.mean(d2))
    print(f"n={n:4d}: PET acc={np.mean(a1):.4f}  head acc={np.mean(a2):.4f}  "
          f"head dist={np.mean(d2):.4f}  PET dist={np.sqrt(2-2*ALPHA):.4f}")

# ---------- 2. 先验修正 ----------
n = 64
x, y = draw(n)
t0 = best_threshold(x @ w_pre, y)
x_big, y_big = draw(20000)
m_hat = np.mean((x_big @ w_pre)[y_big == 1])   # E[s | y=1]，用无标签池估计
print(f"balanced threshold={t0:.4f}, m_hat={m_hat:.4f}")

pool_x, pool_y = draw(200000)
for pi in [0.5, 0.3, 0.2, 0.1]:
    keep = np.ones(len(pool_y), bool)
    pos_idx = np.where(pool_y == 1)[0]
    neg_idx = np.where(pool_y == 0)[0]
    n_pos = int(len(neg_idx) * pi / (1 - pi))
    sel = np.r_[pos_idx[:n_pos], neg_idx]
    xq, yq = pool_x[sel], pool_y[sel]
    sq = xq @ w_pre
    shift = np.log((1 - pi) / pi) / (2 * m_hat)
    a_raw = np.mean((sq > t0) == yq)
    a_cor = np.mean((sq > t0 + shift) == yq)
    print(f"pi={pi:.2f}: threshold shift={shift:+.4f}  raw acc={a_raw:.4f}  "
          f"corrected acc={a_cor:.4f}")

# ---------- 3. 边界误差的两种标度 ----------
print(f"PET irreducible distance = sqrt(2-2a) = {np.sqrt(2-2*ALPHA):.4f}")
print(f"theory crossing n* = d/(2-2a) = {d/(2-2*ALPHA):.1f}")

# ---------- 作图 ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

ax = axes[0]
ax.semilogx(ns, acc_pet, "o-", label="PET (1 param)")
ax.semilogx(ns, acc_head, "s-", label=f"linear head ({d+1} params)")
ax.set_xlabel("labeled samples n")
ax.set_ylabel("test accuracy")
ax.set_title("few-shot: fewer parameters is better")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

ax = axes[1]
pis = []
raw, cor = [], []
for pi in [0.5, 0.4, 0.3, 0.2, 0.1]:
    keep = np.ones(len(pool_y), bool)
    pos_idx = np.where(pool_y == 1)[0]
    neg_idx = np.where(pool_y == 0)[0]
    n_pos = int(len(neg_idx) * pi / (1 - pi))
    sel = np.r_[pos_idx[:n_pos], neg_idx]
    xq, yq = pool_x[sel], pool_y[sel]
    sq = xq @ w_pre
    shift = np.log((1 - pi) / pi) / (2 * m_hat)
    pis.append(pi)
    raw.append(np.mean((sq > t0) == yq))
    cor.append(np.mean((sq > t0 + shift) == yq))
ax.plot(pis, raw, "o-", label="without prior correction")
ax.plot(pis, cor, "s-", label=r"$t_0+\log\frac{1-\pi}{\pi}/(2\hat m)$")
ax.invert_xaxis()
ax.set_xlabel("test positive rate $\\pi$")
ax.set_ylabel("accuracy")
ax.set_title("dividing by $p(v_y|pattern)$ fixes the shift")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[2]
ax.loglog(ns, dist_head, "s-", label="estimated head boundary")
ax.loglog(ns, np.sqrt(d / np.array(ns)) * dist_head[0] / np.sqrt(d / ns[0]) * 0.9,
          "k--", lw=1, label=r"$O(\sqrt{d/n})$")
ax.axhline(np.sqrt(2 - 2 * ALPHA), color="tab:red", ls=":", lw=1.2,
           label=r"PET: $\sqrt{2-2\alpha}$ (fixed)")
ax.set_xlabel("labeled samples n")
ax.set_ylabel(r"$\|\hat w - w^*\|$")
ax.set_title("two error scalings")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

plt.tight_layout()
plt.savefig("fig_07_14_pet_mlm_fewshot.png", dpi=150, bbox_inches="tight")
print("saved fig_07_14_pet_mlm_fewshot.png")
