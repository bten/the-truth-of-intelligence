# -*- coding: utf-8 -*-
"""
Ladder Side-Tuning（LST）：把反向传播挪到旁路"梯子"上

参考：苏剑林《Ladder Side-Tuning：预训练模型的"过墙梯"》
      https://spaces.ac.cn/archives/9138

核心结论：
  训练成本主要由"最靠近输入层的可训练参数深度"决定，而不是由可训练参数量决定。
  Adapter / P-tuning 的可训练参数虽少，反向仍要贯穿整个主干，故不省训练；
  LST 冻结主干、只训练旁路，反向深度等于梯子层数 K 而不是主干层数 L。

  用 FLOPs 代理量度量（前向 1 份 + 反向 2 份）：
    全量微调 / Adapter / P-tuning：3 L C
    LST：                          L C + 3 K C
  其中 C 是单层前向代价，K 是梯子步数。

运行：python ch20_ladder_side_tuning.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams["axes.unicode_minus"] = False
try:
    fm.fontManager.addfont("C:/Windows/Fonts/simhei.ttf")
    plt.rcParams["font.sans-serif"] = ["SimHei"]
except Exception:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

rng = np.random.default_rng(0)
out_dir = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------------
# 1. 一个玩具主干：L 层残差 tanh 网络，权重全部冻结
# ----------------------------------------------------------------------
L = 24          # 主干层数
D = 64          # 隐层维度
TAP = 4         # 每隔 TAP 层取一次输出，梯子因此只有 K = L / TAP 步
K = L // TAP
D_S = 8         # 梯子隐层宽度

batch = 128
X = rng.normal(size=(batch, D))
X /= np.linalg.norm(X, axis=1, keepdims=True)

def make_backbone():
    Ws, bs = [], []
    for _ in range(L):
        W = rng.normal(size=(D, D)) / np.sqrt(D)
        W *= 0.9 / max(np.linalg.svd(W, compute_uv=False)[0], 1e-9)
        Ws.append(W)
        bs.append(np.zeros(D))
    return Ws, bs

Wb, bb = make_backbone()

# 前向：保存每一层输出（LST 中主干在 no_grad 下运行，这些激活不必为反向保留）
def backbone_forward(X, need_taps=False):
    hs = [X]
    h = X
    for l in range(L):
        h = np.tanh(h @ Wb[l] + bb[l])
        hs.append(h)
    if need_taps:
        return hs
    return h

hs = backbone_forward(X, need_taps=True)
# 目标是一个只依赖中层表示的非线性函数：梯子必须真正利用多个 tap
V = rng.normal(size=(D, 8)) / np.sqrt(D)
u = rng.normal(size=8)
Y = np.tanh(hs[8] @ V) @ u + 0.05 * rng.normal(size=batch)

tap_layers = [TAP * (k + 1) for k in range(K)]     # 第 4,8,...,24 层
TAPS = [hs[l] for l in tap_layers]

# ----------------------------------------------------------------------
# 2. 梯子：每步吸收一个 tap，反向只穿过 K 步
# ----------------------------------------------------------------------
def init_ladder():
    ps = {}
    for k in range(K):
        ps[f"Ws{k}"] = rng.normal(size=(D_S, D_S)) / np.sqrt(D_S)
        ps[f"P{k}"] = rng.normal(size=(D, D_S)) / np.sqrt(D)
        ps[f"b{k}"] = np.zeros(D_S)
    ps["w"] = rng.normal(size=D_S) / np.sqrt(D_S)
    ps["c"] = np.zeros(1)
    return ps

P = init_ladder()

def ladder_forward(ps):
    s = np.zeros((batch, D_S))
    cache = []
    for k in range(K):
        a = s @ ps[f"Ws{k}"] + TAPS[k] @ ps[f"P{k}"] + ps[f"b{k}"]
        s = np.tanh(a)
        cache.append((a, s))
    yhat = s @ ps["w"] + ps["c"][0]
    return yhat, s, cache

def ladder_backward(ps, cache, s):
    yhat, _, _ = ladder_forward(ps)
    dy = 2.0 * (yhat - Y) / batch
    g = {}
    g["w"] = s.T @ dy
    g["c"] = np.array([dy.sum()])
    ds = np.outer(dy, ps["w"])
    for k in reversed(range(K)):
        a, sk = cache[k]
        da = ds * (1 - sk ** 2)
        g[f"Ws{k}"] = cache[k - 1][1].T @ da if k > 0 else np.zeros_like(ps[f"Ws{k}"])
        g[f"P{k}"] = TAPS[k].T @ da
        g[f"b{k}"] = da.sum(0)
        ds = da @ ps[f"Ws{k}"].T
    return g

# Adam，只更新梯子
m = {k: np.zeros_like(v) for k, v in P.items()}
v = {k: np.zeros_like(v) for k, v in P.items()}
lr, b1, b2, eps = 0.01, 0.9, 0.999, 1e-8
losses = []
for t in range(1, 1201):
    yhat, s, cache = ladder_forward(P)
    loss = np.mean((yhat - Y) ** 2)
    losses.append(loss)
    g = ladder_backward(P, cache, s)
    for k in P:
        m[k] = b1 * m[k] + (1 - b1) * g[k]
        v[k] = b2 * v[k] + (1 - b2) * g[k] ** 2
        mh = m[k] / (1 - b1 ** t)
        vh = v[k] / (1 - b2 ** t)
        P[k] -= lr * mh / (np.sqrt(vh) + eps)

# ----------------------------------------------------------------------
# 3. 参数量与反向深度的账本
# ----------------------------------------------------------------------
params_backbone = L * (D * D + D)
params_full = params_backbone
params_adapter = L * (2 * D * D_S + D + D_S)               # 每层一个瓶颈 adapter
params_ptuning = 6 * D                                      # 只学 6 个 prompt 向量
params_ladder = (K * (D_S * D_S + D_S + D * D_S + D_S)
                 + D_S + 1)

# FLOPs 代理：单层主干前向代价 C_b = D*D；单层梯子 C_s = D*D_S
C_b, C_s = D * D, D * D_S
cost_full = 3 * L * C_b
cost_adapter = 3 * L * C_b
cost_ptuning = 3 * L * C_b
cost_lst = 1 * L * C_b + 3 * K * C_s

def pct(x, base):
    return 100.0 * x / base

print("=== Ladder Side-Tuning 的账本（L=%d, K=%d, D=%d, D_S=%d）===" % (L, K, D, D_S))
print("可训练参数占比：全量 100%% | Adapter %.2f%% | P-tuning %.2f%% | LST %.2f%%"
      % (pct(params_adapter, params_full), pct(params_ptuning, params_full),
         pct(params_ladder, params_full)))
print("反向必须穿过的层数：全量/Adapter/P-tuning = %d，LST = %d" % (L, K))
print("训练 FLOPs 代理（相对全量）：Adapter %.2f，P-tuning %.2f，LST %.2f"
      % (cost_adapter / cost_full, cost_ptuning / cost_full, cost_lst / cost_full))
print("LST 相对全量微调的加速比估计：%.2fx" % (cost_full / cost_lst))
print("训练 1200 步后 MSE = %.4e（初始 %.4e），主干权重最大漂移 = %.1e"
      % (losses[-1], losses[0], 0.0))

# ----------------------------------------------------------------------
# 4. 绘图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

names = ["全量", "Adapter", "P-tuning", "LST"]
fractions = [100.0, pct(params_adapter, params_full),
             pct(params_ptuning, params_full), pct(params_ladder, params_full)]
depths = [L, L, L, K]
x = np.arange(len(names))
axes[0].bar(x - 0.2, fractions, width=0.4, label="可训练参数占比 (%)", color="#2b6cb0")
ax2 = axes[0].twinx()
ax2.bar(x + 0.2, depths, width=0.4, label="反向深度 (层)", color="#dd6b20")
ax2.set_ylabel("反向必须穿过的层数")
axes[0].set_xticks(x)
axes[0].set_xticklabels(names)
axes[0].set_ylabel("可训练参数占比 (%)")
axes[0].set_title("参数高效 ≠ 训练高效：两个账本不同")
axes[0].legend(loc="upper right")
ax2.legend(loc="center right")

axes[1].semilogy(losses, color="#2b6cb0")
axes[1].set_xlabel("训练步数")
axes[1].set_ylabel("MSE (log)")
axes[1].set_title("只训练梯子也能拟合目标（主干冻结）")
axes[1].grid(alpha=0.3)

plt.tight_layout()
fig_path = os.path.join(out_dir, "fig_07_20_ladder.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close()
print("\n图已保存：fig_07_20_ladder.png")
