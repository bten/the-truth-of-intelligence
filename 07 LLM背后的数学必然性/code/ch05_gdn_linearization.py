# -*- coding: utf-8 -*-
"""
第5.11节验证代码：把 Softmax Attention 线性化为 Gated DeltaNet

验证：
1. Softmax Attention 的精确 RNN 形式 o_t = o_{t-1} + α_{t,t}(v_t - o_{t-1})；
2. 一阶近似 + 舍去 q 得到 VaLA 变体；
3. 按"最小误差原则"取 q* = k_t - kbar_t，得到 Gated DeltaNet；
4. 随序列增长，GDN 对精确 Attention 的逼近优于 VaLA。
"""

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False
rng = np.random.default_rng(11)


def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()


def exact_attention(q, K, V):
    a = softmax(K @ q)
    return V.T @ a


def vala(q, K, V):
    t = len(K)
    kbar = K.mean(axis=0)
    vbar = V.mean(axis=0)
    M = (V.T @ K) / t - np.outer(vbar, kbar)
    return vbar + M @ q


def gdn(q, K, V):
    """按文章式 (10)/(14) 的递归构造 GDN 近似"""
    t_len, d = K.shape
    A = np.zeros((d, d))
    vbar_prev = np.zeros(d)
    outputs = []
    for t in range(1, t_len + 1):
        kbar_t = K[:t].mean(axis=0)
        vbar_t = V[:t].mean(axis=0)
        kk = K[t - 1] - kbar_t
        residual = V[t - 1] - vbar_prev - A @ kk
        A = (1.0 - 1.0 / t) * A + (1.0 / t) * np.outer(residual, kk)
        outputs.append(A @ q + vbar_t)
        vbar_prev = vbar_t
    return np.array(outputs)


def exact_attention_by_step(q, K, V):
    return np.array([exact_attention(q, K[:t], V[:t]) for t in range(1, len(K) + 1)])


# ============================================================
# 1. 精确 RNN 形式验证
# ============================================================
d, n = 8, 20
q = 0.5 * rng.normal(size=d)
K = rng.normal(size=(n, d))
V = rng.normal(size=(n, d))

o_exact = exact_attention_by_step(q, K, V)
o = np.zeros(d)
max_err = 0.0
for t in range(1, n + 1):
    a_tt = softmax(K[:t] @ q)[t - 1]
    o = o + a_tt * (V[t - 1] - o)
    max_err = max(max_err, np.linalg.norm(o - o_exact[t - 1]))
print(f"[1] 精确 RNN 形式与直接 Attention 的最大误差：{max_err:.2e}")

# ============================================================
# 2 & 3. VaLA 与 GDN 的逐位置误差（对多个 q 平均）
# ============================================================
n = 32
K = rng.normal(size=(n, d))
V = rng.normal(size=(n, d))
err_vala = np.zeros(n)
err_gdn = np.zeros(n)
episodes, reps = 10, 20
for _ep in range(episodes):
    K_ep = rng.normal(size=(n, d))
    V_ep = rng.normal(size=(n, d))
    scale = np.mean(np.linalg.norm(V_ep, axis=1))  # 用平均 Value 尺度归一化
    for _ in range(reps):
        q = 2.0 * rng.normal(size=d)  # 与 k 的模长相当，对应文章的假设
        ex = exact_attention_by_step(q, K_ep, V_ep)
        va = np.array([vala(q, K_ep[:t], V_ep[:t]) for t in range(1, n + 1)])
        gd = gdn(q, K_ep, V_ep)
        err_vala += np.linalg.norm(va - ex, axis=1) / scale / (episodes * reps)
        err_gdn += np.linalg.norm(gd - ex, axis=1) / scale / (episodes * reps)

print(f"[2] 末端(t=32)归一化误差：VaLA {err_vala[-1]:.4f}，GDN {err_gdn[-1]:.4f}")
print(f"[3] GDN 相对 VaLA 的误差降幅：{1 - err_gdn[-1] / err_vala[-1]:.1%}")

# 谱范数：A_t 的转移矩阵
trans_norms = []
A = np.zeros((d, d))
vbar_prev = np.zeros(d)
for t in range(1, n + 1):
    kbar_t = K[:t].mean(axis=0)
    vbar_t = V[:t].mean(axis=0)
    kk = K[t - 1] - kbar_t
    residual = V[t - 1] - vbar_prev - A @ kk
    # 只看转移部分 (1-1/t)I - (1/t) kk kk^T
    P = (1.0 - 1.0 / t) * np.eye(d) - (1.0 / t) * np.outer(kk, kk)
    trans_norms.append(np.linalg.norm(P, 2))
    A = P @ A + (1.0 / t) * np.outer(V[t - 1] - vbar_prev, kk)
    vbar_prev = vbar_t

# ============================================================
# 绘图
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

ax = axes[0]
ts = np.arange(1, n + 1)
ax.plot(ts, err_vala, lw=2, label="一阶 VaLA")
ax.plot(ts, err_gdn, lw=2, label="Gated DeltaNet")
ax.set_xlabel("序列长度 t")
ax.set_ylabel("归一化误差")
ax.set_title("(A) GDN 对精确 Softmax Attention 的逼近")
ax.legend()
ax.grid(True, alpha=0.3)

ax = axes[1]
ax.plot(ts, trans_norms, lw=2, color="tab:green", label="‖P_t‖₂, P_t=(1-1/t)I-(1/t)kk^T")
ax.axhline(1.0, color="tab:red", ls="--", label="稳定边界 1")
ax.set_xlabel("序列长度 t")
ax.set_ylabel("谱范数")
ax.set_title("(B) 谱范数随 t 趋于 1（早期可短暂越界）")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("fig_07_05_gdn_linearization.png", dpi=150, bbox_inches="tight")
plt.show()
