"""
MLA 好在哪里（上）：固定 KV Cache 预算下的 head_dims 与表达能力
参考：苏剑林《Transformer升级之路：20、MLA好在哪里?（上）》
      https://spaces.ac.cn/archives/10907

三个数值事实：
  1) 每 token KV Cache：GQA 为 2*G*d，MLA 为 d_c + d_r；
  2) 固定预算 C 时 GQA 的单头维度被 d = C/(2G) 唯一确定，
     而单头 score 矩阵的秩不超过 d —— 维度不够，加组数也补不回秩；
  3) “heads 翻倍”与“head_dims 翻倍”的 Q/O 投影参数量完全相同，
     但论文实验中后者的 Loss 更低。

运行：python ch05_mla_upper.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

# ---------- 1. 每 token KV Cache ----------
configs = [("MHA-128", 16, 128), ("GQA4-128", 4, 128), ("GQA2-192", 2, 192),
           ("GQA2-128", 2, 128), ("GQA1-256", 1, 256)]
cache = {name: 2 * G * d for name, G, d in configs}
cache["MLA"] = 512 + 64          # 训练端 192，解码端 512+64 = 576
cache["MLA-256"] = 512 + 64

print("=== 每 token KV Cache ===")
for k, v in cache.items():
    print(f"{k:>10}: {v:>5}")
print(f"MHA / MLA 的 Cache 比 = {cache['MHA-128'] / cache['MLA']:.2f}")

# ---------- 2. 固定预算下的 head_dims ----------
C = cache["MLA"]
print("\n=== 固定 C = 576 时 GQA 的单头维度 d = C/(2G) ===")
for G in (1, 2, 4):
    print(f"G={G}: d = {C // (2 * G)}")

# ---------- 3. 单头 score 矩阵的秩容量 ----------
# 构造秩 200 的目标注意力模式，奇异值按 0.99^k 衰减
r, T = 200, 512
U = np.linalg.qr(rng.standard_normal((T, r)))[0]
V = np.linalg.qr(rng.standard_normal((T, r)))[0]
sv = 0.99 ** np.arange(r)
S = (U * sv) @ V.T
sv_all = np.linalg.svd(S, compute_uv=False)
energy = np.cumsum(sv_all ** 2) / np.sum(sv_all ** 2)


def rank_err(d):
    return float(np.sqrt(max(0.0, 1.0 - energy[d - 1])))


print("\n=== 秩 200 目标模式的截断误差（单头秩 <= d）===")
for d in (128, 192, 256, 512):
    print(f"d={d:>3}: 相对误差 = {rank_err(d):.4f}")

# ---------- 4. 参数量对齐 ----------
d_model, h, d_head = 2048, 16, 128
qo = lambda hh, dd: 2 * d_model * hh * dd
print("\n=== Q/O 投影参数量 ===")
print(f"base  (h=16, d=128): {qo(h, d_head) / 1e6:.2f}M")
print(f"heads x2 (h=32, d=128): {qo(2 * h, d_head) / 1e6:.2f}M")
print(f"dims  x2 (h=16, d=256): {qo(h, 2 * d_head) / 1e6:.2f}M")

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

ax = axes[0]
order = ["MHA-128", "GQA4-128", "GQA2-192", "GQA2-128", "GQA1-256", "MLA"]
vals = [cache[k] for k in order]
colors = ["tab:gray", "tab:purple", "tab:orange", "tab:olive", "tab:green", "tab:blue"]
ax.bar(order, vals, color=colors)
ax.set_yscale("log")
ax.set_ylabel("KV cache elements per token (log)")
ax.set_title("Same budget, larger head_dims wins")
ax.tick_params(axis="x", rotation=25)
ax.grid(alpha=0.3, axis="y")

ax = axes[1]
ds = np.arange(16, 513)
errs = np.array([rank_err(int(d)) for d in ds])
ax.plot(ds, errs, color="tab:blue", lw=2)
for d, lab in [(128, "GQA2-128"), (192, "GQA2-192"), (256, "GQA1-256"),
               (512, "MLA decode")]:
    ax.scatter([d], [rank_err(d)], color="tab:red", zorder=3)
    ax.annotate(lab, (d, rank_err(d)), textcoords="offset points",
                xytext=(4, 8), fontsize=8)
ax.set_xlabel("head_dims d")
ax.set_ylabel("best rank-d approximation error")
ax.set_title("Rank capacity of a single head is capped by d")
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_07_05_mla_upper.png", dpi=150)
print("\n图已保存：fig_07_05_mla_upper.png")
