# -*- coding: utf-8 -*-
"""
词向量与 Embedding 究竟是怎么回事？
（苏剑林 https://spaces.ac.cn/archives/4122）

三件事，都用 numpy 直接算出来：
1) Embedding 层就是以 one-hot 为输入的全连接层，前向等价于"按行查表"：
   one-hot 矩阵乘 W 与 W[ids] 逐元相同（偏差只来自浮点求和顺序）。
2) 反向传播时梯度是稀疏的：dL/dW = X^T G 只有句中出现过的那些行非零，
   输入侧的稀疏是结构性的（one-hot 行），输出侧只是统计性的（softmax 概率）。
3) 输入、输出共享同一张表时，打分矩阵 S = E E^T 的秩不超过 d：
   词表是 V 维的，但模型能表达的"词-词匹配"只有 d 个方向。

运行：python ch03_embedding_what.py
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

rng = np.random.default_rng(4122)
out_dir = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------------
# 0. 造一个有小块结构的小词表：8 个主题 × 8 个词 = 64 词
# ----------------------------------------------------------------------
TOPICS = [
    ["本田", "丰田", "奥迪", "宝马", "奔驰", "大众", "日产", "福特"],
    ["发动机", "变速箱", "底盘", "轮胎", "刹车", "油耗", "操控", "空间"],
    ["喜欢", "满意", "推荐", "称赞", "讨厌", "失望", "抱怨", "嫌弃"],
    ["销售", "保养", "价格", "配置", "内饰", "外观", "动力", "服务"],
    ["北京", "上海", "广州", "深圳", "杭州", "成都", "武汉", "南京"],
    ["试驾", "提车", "上牌", "保险", "贷款", "维修", "置换", "降价"],
    ["车主", "司机", "顾客", "用户", "朋友", "家人", "同事", "销售员"],
    ["今天", "昨天", "最近", "去年", "现在", "当时", "后来", "一直"],
]
WORDS = [w for t in TOPICS for w in t]
V = len(WORDS)
IDX = {w: i for i, w in enumerate(WORDS)}

# 共现矩阵：同一主题内的词按窗口共现
C = np.zeros((V, V))
for _ in range(6000):
    t = TOPICS[rng.integers(0, len(TOPICS))]
    s = [t[j] for j in rng.integers(0, len(t), size=rng.integers(5, 10))]
    ids = [IDX[w] for w in s]
    for a in range(len(ids)):
        for b in range(a + 1, min(a + 4, len(ids))):
            C[ids[a], ids[b]] += 1
            C[ids[b], ids[a]] += 1

total = C.sum()
row = C.sum(1, keepdims=True)
col = C.sum(0, keepdims=True)
PMI = np.log((C * total + 1e-12) / (row * col + 1e-12))
PPMI = np.maximum(PMI, 0.0)
print("=== 词表与共现 ===")
print("V = %d，共现总次数 = %d，PPMI 非零占比 = %.4f"
      % (V, int(total), np.mean(PPMI > 0)))

# 词向量表：PPMI 的最佳秩 d 分解（这里只把它当作"已经训练好的 E"）
D = 8
U, S, Vt = np.linalg.svd(PPMI, full_matrices=False)
E = U[:, :D] * np.sqrt(S[:D])          # 输入侧词向量表（V x d）
PMI_hat = E @ (Vt[:D].T * np.sqrt(S[:D])).T
rel_rec = np.linalg.norm(PPMI - PMI_hat) / np.linalg.norm(PPMI)
energy = S[:D].sum() / S.sum()
print("d = %d：PPMI 相对重构误差 = %.6f，保留能量 = %.6f"
      % (D, rel_rec, energy))

# ----------------------------------------------------------------------
# 1. 前向：one-hot 全连接 = 查表
# ----------------------------------------------------------------------
sent = ["本田", "发动机", "操控", "满意", "推荐", "空间"]
ids = np.array([IDX[w] for w in sent])
L = len(ids)
X = np.zeros((L, V))
X[np.arange(L), ids] = 1.0               # 每行一个 one-hot

lookup = E[ids]                          # 查表
matmul = X @ E                           # 矩阵乘法
max_err = np.max(np.abs(matmul - lookup))
print("\n=== 前向：one-hot @ E 与 E[ids] ===")
print("最大偏差 = %.3e；乘法次数 L*V*d = %d，查表只需 L*d = %d，比值 V = %d"
      % (max_err, L * V * D, L * D, V))

bag = X.sum(0)                           # 词袋向量（句子级 one-hot 求和）
print("词袋 @ E 与词向量求和的最大偏差 = %.3e"
      % np.max(np.abs(bag @ E - E[ids].sum(0))))

# "五十步笑百步"：one-hot 之间正交，稠密向量之间不正交
onehot_gram = X @ X.T
emb = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-12)
emb_cos = emb[ids] @ emb[ids].T
iu = np.triu_indices(L, 1)
print("句内词对：one-hot 余弦恒为 %.1f；稠密词向量余弦均值 %.4f（范围 [%.4f, %.4f]）"
      % (np.max(np.abs(onehot_gram[iu])), emb_cos[iu].mean(),
         emb_cos[iu].min(), emb_cos[iu].max()))

# ----------------------------------------------------------------------
# 2. 反向：输入侧梯度是结构性稀疏的
# ----------------------------------------------------------------------
G = rng.normal(0, 1, size=(L, D))        # 上游梯度（每行对应一个 token）
grad_E = X.T @ G                         # dL/dE = X^T G
nz_rows = int(np.sum(np.abs(grad_E).sum(1) > 0))
nz_frac = np.count_nonzero(grad_E) / grad_E.size
print("\n=== 反向：dL/dE = X^T G ===")
print("非零行 = %d / %d（%.4f），非零元 = %d / %d（%.4f）"
      % (nz_rows, V, nz_rows / V, np.count_nonzero(grad_E),
         grad_E.size, nz_frac))

# 输出侧对照：同一个句子做全 softmax，梯度行数 = V，但范数高度集中
logits = E @ (E[ids].mean(0))            # 用共享表打分
p = np.exp(logits - logits.max())
p = p / p.sum()
target = IDX["空间"]
g_out = p.copy()
g_out[target] -= 1.0                     # softmax 交叉熵对 logits 的梯度
g_norm = np.abs(g_out)
share_target = g_norm[target] / g_norm.sum()
top5 = np.sort(g_norm)[-5:].sum() / g_norm.sum()
print("输出侧全 softmax：非零行 = %d（=V），目标行占梯度范数 %.4f，前 5 行占 %.4f"
      % (V, share_target, top5))

# ----------------------------------------------------------------------
# 3. 权重共享下的低秩结构：S = E E^T 的秩 <= d
# ----------------------------------------------------------------------
# 输入侧、输出侧共用同一张 E 时，任意上下文向量 h 的打分是 E h，
# 于是"词-上下文"打分矩阵 E E^T 的秩不超过 d。
Smat = E @ E.T
sv = np.linalg.svd(Smat, compute_uv=False)
rank_num = int(np.sum(sv > 1e-8 * sv[0]))
print("\n=== 权重共享：S = E E^T 的秩 ===")
print("S 形状 = %d x %d，数值秩 = %d，奇异值前 %d 个占能量 %.6f"
      % (V, V, rank_num, D, sv[:D].sum() / sv.sum()))
print("前 12 个奇异值：" + ", ".join("%.3e" % v for v in sv[:12]))

# 参数账：V*d 与 V*V
print("\n=== 参数量：账要算在 V*V 上 ===")
print("词向量表 V*d = %d，V 维到 V 维全连接 V*V = %d，压缩比 V/d = %.1f"
      % (V * D, V * V, V / D))
for Vb, db in [(10000, 100), (30000, 300), (50000, 512)]:
    print("V=%6d, d=%3d：V*d = %9d，V*V = %13d，前者占 %.3f%%"
          % (Vb, db, Vb * db, Vb * Vb, 100.0 * db / Vb))

# ----------------------------------------------------------------------
# 4. 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))

# 图 1：梯度只在句中出现过的行上非零
ax = axes[0]
im = ax.imshow(np.abs(grad_E), aspect="auto", cmap="Blues")
ax.set_title("dL/dE = X$^T$G：非零行 %d/%d" % (nz_rows, V))
ax.set_xlabel("词向量维度 d = %d" % D)
ax.set_ylabel("词 id")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

# 图 2：共享权重下打分矩阵的奇异值谱（只有 d 个非零）
ax = axes[1]
ax.semilogy(np.arange(1, V + 1), np.maximum(sv, 1e-18), "o-",
            ms=4, lw=1.4, color="#4C72B0")
ax.axvline(D + 0.5, color="#C44E52", ls="--", lw=1.4)
ax.set_xlabel("奇异值序号")
ax.set_ylabel("奇异值（对数）")
ax.set_title("共享权重：rank(E$E^T$) = %d $\\leq$ d = %d" % (rank_num, D))
ax.grid(alpha=0.3)

# 图 3：参数账（对数柱）
ax = axes[2]
labels = ["词向量表\nV×d", "句子的 one-hot\nL×V", "V→V 全连接\nV×V"]
values = [V * D, L * V, V * V]
bars = ax.bar(labels, values, color=["#4C72B0", "#DD8452", "#C44E52"])
ax.set_yscale("log")
ax.set_ylim(1e2, 3e4)
ax.set_ylabel("参数 / 存储个数（对数）")
ax.set_title("压缩比 V/d = %.1f" % (V / D))
for b, v in zip(bars, values):
    ax.text(b.get_x() + b.get_width() / 2, v * 1.15, str(v), ha="center", fontsize=9)
ax.grid(alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_07_03_embedding_what.png"),
            dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_03_embedding_what.png")
