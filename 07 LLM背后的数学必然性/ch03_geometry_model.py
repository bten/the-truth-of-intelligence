# -*- coding: utf-8 -*-
"""
用几何关系反推函数 f：为什么它必然是指数
（苏剑林《更别致的词向量模型(三)：描述相关的模型》 https://spaces.ac.cn/archives/4671）

模型假设
    P(wi,wj) / (P(wi)P(wj)) = f(<vi,vj>)，
并要求"机场-飞机+火车=火车站"这类词类比成立。脚本验证：
函数方程 f(x+y-z)=f(x)f(y)/f(z) 只有指数解；指数形式下类比关系自动成立；
以及缩放自由度与平移自由度的区别。

运行：python ch03_geometry_model.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"
try:
    fm.fontManager.addfont("C:/Windows/Fonts/simhei.ttf")
    plt.rcParams["font.sans-serif"] = ["SimHei"]
except Exception:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

rng = np.random.default_rng(4671)
out_dir = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------------
# 1. 函数方程：f(x+y-z) = f(x)f(y)/f(z)
# ----------------------------------------------------------------------
grid = np.linspace(-0.8, 2, 36)
X, Y, Z = np.meshgrid(grid, grid, grid, indexing="ij")
candidates = {
    r"$e^{x}$": np.exp,
    r"$2^{x}$": lambda t: 2.0 ** t,
    r"$1+x$": lambda t: 1.0 + t,
    r"$\cosh x$": np.cosh,
}
residuals = {}
for name, f in candidates.items():
    lhs = f(X + Y - Z)
    rhs = f(X) * f(Y) / f(Z)
    residuals[name] = float(np.max(np.abs(lhs - rhs)))

print("=== 函数方程的最大残差 ===")
for name, val in residuals.items():
    print("%-10s 残差 = %.3e" % (name, val))

# ----------------------------------------------------------------------
# 2. 类比关系：v(火车站) = v(机场) - v(飞机) + v(火车)
# ----------------------------------------------------------------------
WORDS = ["机场", "飞机", "火车", "火车站", "乘客", "跑道", "车票", "站台", "旅行", "行李"]
V = len(WORDS)
emb = rng.normal(size=(V, 4)) * 0.8
i_air, i_plane, i_train, i_station = 0, 1, 2, 3
emb[i_station] = emb[i_air] - emb[i_plane] + emb[i_train]

combo = emb[i_air] - emb[i_plane] + emb[i_train]


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


sims = np.array([cos(combo, emb[k]) for k in range(V)])
order = np.argsort(-sims)
print("\n=== 类比的最近邻 ===")
for k in order[:3]:
    print("%s：cos = %.6f" % (WORDS[k], sims[k]))
print("与次优词的差距 = %.6f" % (sims[order[0]] - sims[order[1]]))

# 指数模型下，类比等式的两边对所有上下文给出相同乘积
ctx = list(range(4, V))
prod_lhs = np.exp(emb[i_air] @ emb[ctx].T) * np.exp(emb[i_train] @ emb[ctx].T) \
    / np.exp(emb[i_plane] @ emb[ctx].T)
prod_rhs = np.exp(emb[i_station] @ emb[ctx].T)
print("类比等式的指数乘积最大偏差 = %.3e" % np.max(np.abs(prod_lhs - prod_rhs)))
print("PMI 层面的等式偏差 = %.3e"
      % np.max(np.abs((emb[i_air] + emb[i_train] - emb[i_plane] - emb[i_station]) @ emb[ctx].T)))

# ----------------------------------------------------------------------
# 3. 缩放自由度 vs 平移自由度
# ----------------------------------------------------------------------
PMI = emb @ emb.T
scale_err = []
for s in [0.5, 2.0, 3.0]:
    W = emb * s
    PMI_s = (W @ W.T) / (s ** 2)      # 用 f_s(x)=exp(x/s^2) 吸收缩放
    scale_err.append(float(np.max(np.abs(PMI_s - PMI))))
print("\n=== 自由度 ===")
print("缩放后用 $f_s(x)=e^{x/s^2}$ 复原 PMI 的最大偏差 = %.3e" % max(scale_err))

shift_err = []
for c in [0.5, 1.0, 2.0]:
    W = emb + c * np.ones(4)
    shift_err.append(float(np.max(np.abs(W @ W.T - PMI))))
print("平移 c=0.5/1/2 后 PMI 的最大变化 = %.4f / %.4f / %.4f"
      % tuple(shift_err))

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))

ax = axes[0]
names = list(residuals.keys())
vals = [max(residuals[n], 1e-17) for n in names]
colors = ["#4C72B0" if n.startswith("$e") else "#C44E52" for n in names]
ax.bar(range(len(names)), vals, color=colors)
ax.set_yscale("log")
ax.set_ylim(top=5e3)
ax.set_xticks(range(len(names)))
ax.set_xticklabels(names, fontsize=10)
ax.set_ylabel("最大残差（对数轴）")
ax.set_title("函数方程只容许指数解")
for k, v in enumerate(vals):
    ax.text(k, v * 1.4, "%.1e" % v, ha="center", fontsize=8)
ax.grid(alpha=0.3, axis="y")

ax = axes[1]
ax.bar(range(V), sims, color=["#C44E52" if k == i_station else "#4C72B0" for k in range(V)])
ax.set_xticks(range(V))
ax.set_xticklabels(WORDS, rotation=45, fontsize=8)
ax.set_ylabel("余弦相似度（机场-飞机+火车）")
ax.set_title("类比向量的最近邻是“火车站”")
ax.grid(alpha=0.3, axis="y")

ax = axes[2]
ax.bar([0, 1], [max(scale_err), max(shift_err)], color=["#55A868", "#C44E52"])
ax.set_ylim(0, max(shift_err) * 1.15)
ax.text(0, max(scale_err) + 0.8, "8.9e-16", ha="center", fontsize=8)
ax.text(1, max(shift_err) + 0.8, "%.2f" % max(shift_err), ha="center", fontsize=8)
ax.set_xticks([0, 1])
ax.set_xticklabels(["整体缩放", "整体平移"])
ax.set_ylabel("PMI 的最大改变")
ax.set_title("缩放可被 $f$ 吸收，平移不能")
ax.grid(alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_07_03_geometry_model.png"),
            dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_03_geometry_model.png")
