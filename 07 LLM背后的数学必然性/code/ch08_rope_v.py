"""
第二类旋转位置编码（VO-RoPE）：把 RoPE 加到 Value 上
参考：苏剑林《Transformer升级之路：19、第二类旋转位置编码》
      https://spaces.ac.cn/archives/10862

  标准 RoPE（QK-RoPE）：s_ij = (R_i q_i)·(R_j k_j) = q_i·R_{j-i} k_j
  直接旋转 V：o_i = sum_j a_ij R_j v_j          —— 依赖绝对位置 j
  输出再逆旋转：o_i = R_i^T sum_j a_ij R_j v_j
                    = sum_j a_ij R_{j-i} v_j     —— 恢复相对性（VO-RoPE）

复 decay 特例：a_ij = γ^{i-j}  ⇒  o_i = sum_{j<=i} (γ e^{-Iθ})^{i-j} v_j

运行：python ch08_rope_v.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

d, base, T = 16, 10000.0, 48
theta = base ** (-np.arange(0, d, 2) / d)     # 8 个旋转频率


def rope(x, pos):
    """对相邻两维做旋转；pos 可为负数，等价于逆旋转。"""
    x = np.asarray(x, dtype=float)
    ang = np.asarray(pos, dtype=float)[..., None] * theta
    c, s = np.cos(ang), np.sin(ang)
    out = np.empty_like(x)
    out[..., 0::2] = x[..., 0::2] * c - x[..., 1::2] * s
    out[..., 1::2] = x[..., 0::2] * s + x[..., 1::2] * c
    return out


def softmax(Z):
    Z = Z - Z.max(axis=-1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=-1, keepdims=True)


Q = rng.standard_normal((T, d))
K = rng.standard_normal((T, d))
V = rng.standard_normal((T, d))


def attention(mode, offset=0):
    pos = np.arange(T) + offset
    A = softmax(rope(Q, pos) @ rope(K, pos).T)      # QK-RoPE 的打分
    if mode == "v":                                 # 只旋转 V
        return A @ rope(V, pos), A
    if mode == "vo":                                # VO-RoPE：输出端逆旋转
        return rope(A @ rope(V, pos), -pos), A
    return A @ V, A                                 # 标准 QK-RoPE


print("=== 整体平移 17 个位置后的输出变化 ===")
shift_err = {}
for mode, name in [("qk", "QK-RoPE"), ("vo", "VO-RoPE"), ("v", "V-RoPE")]:
    o0, _ = attention(mode, 0)
    o1, _ = attention(mode, 17)
    shift_err[mode] = np.linalg.norm(o0 - o1) / np.linalg.norm(o0)
    print(f"{name:>8}: 相对变化 = {shift_err[mode]:.3e}")

# 双重旋转 vs 直接乘 R_{j-i}
o_vo, A = attention("vo")
o_direct = np.zeros_like(V)
for i in range(T):
    for j in range(T):
        o_direct[i] += A[i, j] * rope(V[j], j - i)
err_direct = np.linalg.norm(o_vo - o_direct) / np.linalg.norm(o_vo)
print(f"\n双重旋转 vs 直接 R_(j-i) 加权：相对误差 = {err_direct:.3e}")

# 复数 decay 线性 RNN：递归 vs 闭式
gamma, omega = 0.9, 0.5
vc = rng.standard_normal(T) + 1j * rng.standard_normal(T)
z_rec = np.zeros(T, dtype=complex)
for i in range(T):
    z_rec[i] = (vc[i] if i == 0 else gamma * np.exp(-1j * omega) * z_rec[i - 1] + vc[i])
z_closed = np.array([sum((gamma * np.exp(-1j * omega)) ** (i - j) * vc[j]
                         for j in range(i + 1)) for i in range(T)])
err_rnn = np.linalg.norm(z_rec - z_closed) / np.linalg.norm(z_closed)
print(f"复数 decay 递归 vs 闭式：相对误差 = {err_rnn:.3e}")
print(f"lag=64 时核的模长 gamma^64 = {gamma ** 64:.3e}")

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

ax = axes[0]
names = ["QK-RoPE", "VO-RoPE", "V-RoPE"]
vals = [shift_err["qk"], shift_err["vo"], shift_err["v"]]
bars = ax.bar(names, vals, color=["tab:blue", "tab:green", "tab:red"])
ax.set_yscale("log")
ax.set_ylabel("relative change under a shift of 17")
ax.set_title("Only the output-side inverse rotation restores relativity")
ax.grid(alpha=0.3, axis="y")
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v * 1.6, f"{v:.1e}",
            ha="center", fontsize=8)

ax = axes[1]
lags = np.arange(0, 64)
for g in (0.5, 0.8, 0.95):
    ax.plot(lags, np.real((g * np.exp(1j * omega)) ** lags),
            label=f"gamma={g}")
ax.set_xlabel("lag j-i")
ax.set_ylabel("Re[(gamma*exp(-i*omega))^lag]")
ax.set_title("Rotary decay kernel of the complex linear RNN (omega=0.5)")
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_07_04_rope_v.png", dpi=150)
print("\n图已保存：fig_07_04_rope_v.png")
