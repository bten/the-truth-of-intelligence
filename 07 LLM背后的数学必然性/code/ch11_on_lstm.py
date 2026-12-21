# -*- coding: utf-8 -*-
"""ON-LSTM：cumax 门与分区间更新的等价性

验证：
1. 用 cumsum 构造的主遗忘门/主输入门，与分段更新公式逐元素等价；
2. cumax 的层级估计 d = n+1 - sum(f_tilde) 等于 softmax 的期望层级；
3. 层级越高的神经元越不容易被输入覆盖，因而保留更久。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(3)


def softmax(x):
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


def hard_gates(n, df, di):
    """df, di 为 1-based 层级。返回 0/1 的主遗忘门与主输入门。"""
    f_tilde = np.array([1.0 if (k + 1) >= df else 0.0 for k in range(n)])
    i_tilde = np.array([1.0 if (k + 1) <= di else 0.0 for k in range(n)])
    return f_tilde, i_tilde


def soft_gates(n, df, di, scale):
    """用尖锐 softmax 近似 one-hot，再 cumsum。"""
    idx = np.arange(n) + 1
    logits_f = -scale * (idx - df) ** 2
    logits_i = -scale * (idx - di) ** 2
    f_tilde = np.cumsum(softmax(logits_f))
    i_tilde = np.cumsum(softmax(logits_i)[::-1])[::-1]
    return f_tilde, i_tilde


def update(c_prev, c_hat, f, i, f_tilde, i_tilde):
    omega = f_tilde * i_tilde
    return (omega * (f * c_prev + i * c_hat)
            + (f_tilde - omega) * c_prev
            + (i_tilde - omega) * c_hat)


# ---------- 1. 硬门：cumsum 形式 vs 分段公式 ----------
n = 8
df, di = 3, 5
c_prev = rng.normal(size=n)
c_hat = rng.normal(size=n)
f = rng.random(n)
i = rng.random(n)

f_tilde, i_tilde = hard_gates(n, df, di)
c_cum = update(c_prev, c_hat, f, i, f_tilde, i_tilde)

c_piece = np.empty(n)
for k in range(n):
    level = k + 1
    if level < df:
        c_piece[k] = c_hat[k]
    elif level <= di:
        c_piece[k] = f[k] * c_prev[k] + i[k] * c_hat[k]
    else:
        c_piece[k] = c_prev[k]

print("硬门 cumsum 与分段公式最大误差 =", f"{np.abs(c_cum-c_piece).max():.3e}")
print("f_tilde =", np.round(f_tilde, 3))
print("i_tilde =", np.round(i_tilde, 3))

# ---------- 2. 软门逼近与层级估计 ----------
for scale in [1.0, 5.0, 20.0]:
    fs, is_ = soft_gates(n, df, di, scale)
    err = max(np.abs(fs - f_tilde).max(), np.abs(is_ - i_tilde).max())
    d_est = n + 1 - fs.sum()
    print(f"scale={scale:5.1f}: 门逼近误差 = {err:.3e}, 层级估计 = {d_est:.6f}")

# 任意 softmax 分布上的层级恒等式
p = softmax(rng.normal(size=n))
d_from_p = np.sum((np.arange(n) + 1) * p)
f_from_p = np.cumsum(p)
d_from_f = n + 1 - f_from_p.sum()
print("层级恒等式误差 =", f"{abs(d_from_p-d_from_f):.3e}")
print("期望层级 =", f"{d_from_p:.8f}", " n+1-sum =", f"{d_from_f:.8f}")

# ---------- 3. 保留时间：高层更难被覆盖 ----------
n2 = 16
T = 2000
levels = rng.integers(1, n2 + 1, size=T)
overwrite = np.zeros(n2)
for t in range(T):
    overwrite += (levels[t] >= np.arange(1, n2 + 1))
frac = overwrite / T
print("位置 1 被覆盖频率 =", f"{frac[0]:.6f}", " 理论 =", f"{(n2-0)/n2:.6f}")
print("位置 8 被覆盖频率 =", f"{frac[7]:.6f}", " 理论 =", f"{(n2-7)/n2:.6f}")
print("位置 16 被覆盖频率 =", f"{frac[-1]:.6f}", " 理论 =", f"{1/n2:.6f}")

# 层次析出：在层级序列上递归取最大值切分
level_seq = np.array([0.2, 0.9, 0.5, 0.8, 0.1])
splits = []


def parse(lo, hi):
    if hi - lo <= 1:
        return
    mid = lo + int(np.argmax(level_seq[lo:hi]))
    splits.append(int(mid))
    parse(lo, mid)
    parse(mid + 1, hi)


parse(0, len(level_seq))
print("层次析出的切分位置 =", splits)

# ---------- 4. 作图 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

ax = axes[0]
ax.step(np.arange(1, n + 1), f_tilde, where="mid", label="master forget")
ax.step(np.arange(1, n + 1), i_tilde, where="mid", label="master input")
ax.fill_between(np.arange(1, n + 1), 0, f_tilde * i_tilde, step="mid",
                alpha=0.25, label="intersection")
ax.set_xlabel("neuron index (low -> high level)")
ax.set_ylabel("gate value")
ax.set_title("ON-LSTM: ordered gates")
ax.legend()
ax.grid(True, alpha=0.3)

ax = axes[1]
ax.bar(np.arange(1, n2 + 1), frac, color="tab:green", alpha=0.75)
ax.plot(np.arange(1, n2 + 1), (n2 - np.arange(1, n2 + 1) + 1) / n2,
        "k--", lw=1.5, label="theory (n-k+1)/n")
ax.set_xlabel("neuron index")
ax.set_ylabel("overwrite frequency")
ax.set_title("higher level survives longer")
ax.legend()
ax.grid(True, axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("fig_07_11_on_lstm.png", dpi=150, bbox_inches="tight")
print("saved fig_07_11_on_lstm.png")
