"""
从 MHA、MQA、GQA 到 MLA：KV Cache 与表达能力的极限拉扯
参考：苏剑林《缓存与效果的极限拉扯：从MHA、MQA、GQA到MLA》
      https://spaces.ac.cn/archives/10091

三个数值事实：
  1) 每 token 的 KV Cache：MHA 为 2*h*d_k，MQA 为 2*d_k，
     GQA 为 2*g*d_k，MLA 只存一份 c，为 d_c + d_r；
  2) 缓存预算 C 固定时，GQA 家族满足 2*g*d_k = C，
     “独立的 KV 组数 g”与“每组维度 d_k”必然此消彼长；
  3) 把 h 个头的 K 拼起来，秩不超过 min(L, d_c, h*d_k)：
     共享 K、V 的写法把缓存全部用于 key，而 MHA 有一半缓存是 V。

运行：python ch05_mla_gqa.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

# ---------- 1. LLaMA2-7B 风格的每 token Cache ----------
d_model, h, d_k = 4096, 32, 128
configs = [("MHA", h, d_k), ("GQA-8", 8, d_k), ("GQA-2", 2, d_k), ("MQA", 1, d_k)]
cache = {name: 2 * g * dk for name, g, dk in configs}
cache["MLA"] = 512 + 64          # d_c = 512, d_r = 64
head_dim = {name: dk for name, g, dk in configs}
head_dim["MLA"] = 512 + 64       # 解码端 K 的维度即 c 的维度

print("=== 每 token KV Cache（元素数）与相对 MHA 的压缩比 ===")
for name in ["MHA", "GQA-8", "GQA-2", "MQA", "MLA"]:
    print(f"{name:>6}: cache = {cache[name]:>5},  MHA/{name:>6} = {cache['MHA'] / cache[name]:>6.2f}")

# ---------- 2. 固定预算下的 g 与 d_k 此消彼长 ----------
C = 4096
print("\n=== 固定预算 C = 4096 时 GQA 家族的 g 与 d_k（2*g*d_k = C）===")
for g in (1, 2, 8, 32):
    dk = C // (2 * g)
    print(f"g = {g:>2}: d_k = {dk:>4}, g*d_k = {g * dk}")

# ---------- 3. 多头 key 矩阵的秩 ----------
# 所有头的 K 拼成 L x (h*d_k) 的矩阵：k^(s) = c W_k^(s)
L, hh, dk = 4096, 16, 64
cases = {
    "MHA":  hh * dk,     # d_c = h*(d_k+d_v)，此处取 K 侧等价维度
    "GQA-2": 2 * (dk + dk),
    "MLA":  512 + 64,
}
print("\n=== 拼接后的多头 key 矩阵秩（L = 4096, h = 16, d_k = 64）===")
ranks = {}
local_cache = {"MHA": 2 * hh * dk, "GQA-2": 2 * 2 * dk, "MLA": 512 + 64}
for name, dc in cases.items():
    Cmat = rng.standard_normal((L, dc))
    Wk = rng.standard_normal((dc, hh * dk))
    Kstack = Cmat @ Wk
    ranks[name] = np.linalg.matrix_rank(Kstack)
    print(f"{name:>6}: d_c = {dc:>4}, cache = {local_cache[name]:>4}, "
          f"rank = {ranks[name]:>4}, rank/cache = {ranks[name] / local_cache[name]:.2f}")

# 秩随 L 的变化：L < d_c 时被序列长度截断
dc = 256
r_by_L = []
Ls = np.array([64, 128, 256, 512, 1024, 2048])
for Ltest in Ls:
    Ks = rng.standard_normal((Ltest, dc)) @ rng.standard_normal((dc, hh * dk))
    r_by_L.append(np.linalg.matrix_rank(Ks))
print("\n=== 秩随 L 的变化（d_c = 256）===")
for Ltest, r in zip(Ls, r_by_L):
    print(f"L = {Ltest:>4}: rank = {r:>3}")

# ---------- 4. 长上下文下的显存 ----------
layers, nbytes, seq = 32, 2, 32768
mem = {name: cache[name] * layers * seq * nbytes / 2**30 for name in cache}
print(f"\n=== L = {seq}, {layers} 层, fp16 时的 KV Cache（GiB）===")
for name in ["MHA", "GQA-8", "GQA-2", "MQA", "MLA"]:
    print(f"{name:>6}: {mem[name]:>6.2f} GiB")

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

order = ["MHA", "GQA-8", "GQA-2", "MQA", "MLA"]
colors = ["tab:gray", "tab:orange", "tab:olive", "tab:green", "tab:blue"]
ax = axes[0]
ax.bar(order, [cache[k] for k in order], color=colors)
ax.set_yscale("log")
ax.set_ylabel("KV cache elements per token (log)")
ax.set_title("Same model, different KV cache")
ax.tick_params(axis="x", rotation=20)
ax.grid(alpha=0.3, axis="y")

ax = axes[1]
ctx = np.linspace(1024, 131072, 200)
for name, col in zip(order, colors):
    ax.plot(ctx / 1024, cache[name] * layers * ctx * nbytes / 2**30,
            color=col, lw=2, label=name)
ax.set_xlabel("context length (K tokens)")
ax.set_ylabel("KV cache (GiB, 32 layers, fp16)")
ax.set_title("Cache grows linearly with context")
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_07_05_mla_gqa.png", dpi=150)
print("\n图已保存：fig_07_05_mla_gqa.png")
