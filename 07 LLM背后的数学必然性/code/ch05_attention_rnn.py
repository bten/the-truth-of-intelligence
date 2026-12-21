"""
Attention 是平方复杂度的 RNN：等价性、常数空间与重计算代价
参考：苏剑林《时空之章：将Attention视为平方复杂度的RNN》
      https://spaces.ac.cn/archives/10017

三个数值事实：
  1) Causal Attention 的输出满足逐位置累加递推
         y_i = sum_{j<=i} exp(q_i·k_j) v_j,  z_i = sum_{j<=i} exp(q_i·k_j)
         o_i = y_i / z_i
     只用一个 d+1 维状态扫一遍历史即可精确算出，与 softmax 注意力一致；
  2) 该状态与序列长度无关，而 KV Cache 每层要存 2*L*d 个数，
     差距随 L 线性拉大；
  3) 若连 KV Cache 都不存、每步从头重算，单层可以用 O(1) 空间支付，
     但 L 层堆叠后重算次数为组合数 C(L+N-1, N)，远超平方。

运行：python ch05_attention_rnn.py
"""

import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)


def attention_ref(Q, K, V):
    d = Q.shape[1]
    S = Q @ K.T / math.sqrt(d)
    L = Q.shape[0]
    mask = np.tril(np.ones((L, L), dtype=bool))
    S = np.where(mask, S, -np.inf)
    S = S - S.max(axis=1, keepdims=True)
    P = np.exp(S)
    P = P / P.sum(axis=1, keepdims=True)
    return P @ V


def attention_rnn(Q, K, V):
    """对每个输出位置，用 d+1 维状态扫描历史，带 online-max 防溢出。"""
    d = Q.shape[1]
    L = Q.shape[0]
    out = np.empty_like(V)
    for t in range(L):
        acc_y = np.zeros(d)
        acc_z = 0.0
        m = -np.inf
        for j in range(t + 1):
            s = float(Q[t] @ K[j]) / math.sqrt(d)
            if s > m:
                scale = math.exp(m - s) if np.isfinite(m) else 0.0
                acc_y *= scale
                acc_z *= scale
                m = s
            w = math.exp(s - m)
            acc_y += w * V[j]
            acc_z += w
        out[t] = acc_y / acc_z
    return out


# ---------- 1. 等价性 ----------
print("=== 递推 vs 标准 softmax 注意力的最大绝对误差 ===")
d = 32
errs = []
for L in (16, 64, 256, 1024):
    Q = rng.standard_normal((L, d))
    K = rng.standard_normal((L, d))
    V = rng.standard_normal((L, d))
    err = np.abs(attention_ref(Q, K, V) - attention_rnn(Q, K, V)).max()
    errs.append(err)
    print(f"L = {L:>4}: max|diff| = {err:.3e}")

# ---------- 2. 常数空间 vs KV Cache ----------
print("\n=== 每层存储：递推状态 vs KV Cache（元素数）===")
dd = 128
state_elems = dd + 1
for L in (1024, 4096, 16384, 65536):
    kv_elems = 2 * L * dd
    print(f"L = {L:>5}: state = {state_elems:>4}, cache = {kv_elems:>8}, "
          f"ratio = {kv_elems / state_elems:>8.0f}")

print(f"\nLLaMA2-70B 的固定“内存”：2*80*8192 = {2 * 80 * 8192} 个分量")

# ---------- 3. 重计算代价 ----------
def recompute_log10(t, n):
    """R(n,t) = C(t+n-1, n) 的常用对数。"""
    return (math.lgamma(t + n) - math.lgamma(n + 1) - math.lgamma(t)) / math.log(10)


print("\n=== 不存 KV Cache 的重算次数（L = 4096）===")
L = 4096
for n in (1, 2, 4, 8, 12):
    lg = recompute_log10(L, n)
    print(f"层数 N = {n:>2}: log10(重算次数) = {lg:>6.1f}, "
          f"对比 log10(N*L^2) = {np.log10(n * L**2):.1f}")

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

ax = axes[0]
Ls = [16, 64, 256, 1024]
ax.loglog(Ls, errs, "o-", color="tab:blue", lw=2)
ax.axhline(np.finfo(float).eps, color="tab:red", ls="--", label="float64 eps")
ax.set_xlabel("sequence length L")
ax.set_ylabel("max |attention - recurrence|")
ax.set_title("Recurrence is exact")
ax.legend()
ax.grid(alpha=0.3, which="both")

ax = axes[1]
Lgrid = np.logspace(2, 5.2, 100)
ax.loglog(Lgrid, 2 * Lgrid * 128, color="tab:gray", lw=2, label="KV cache (2Ld)")
ax.axhline(129, color="tab:red", lw=2, label="RNN state (d+1)")
ax.set_xlabel("sequence length L")
ax.set_ylabel("stored elements per layer")
ax.set_title("Constant state vs growing cache")
ax.legend()
ax.grid(alpha=0.3, which="both")

ax = axes[2]
Ns = np.arange(1, 13)
lgs = [recompute_log10(4096, n) for n in Ns]
ax.plot(Ns, lgs, "o-", color="tab:purple", lw=2, label="log10 recompute count")
ax.plot(Ns, np.log10(Ns * 4096.0**2), "s--", color="tab:blue", label="log10(N*L^2)")
ax.set_xlabel("number of layers N")
ax.set_ylabel("log10 operations")
ax.set_title("O(1) memory costs combinatorial time")
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_07_05_attention_rnn.png", dpi=150)
print("\n图已保存：fig_07_05_attention_rnn.png")
