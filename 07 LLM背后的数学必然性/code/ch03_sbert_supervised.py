# -*- coding: utf-8 -*-
"""
有监督相似度训练：为什么"训练-预测不一致"的 Sentence-BERT 反而更准？

参考：苏剑林《用开源的人工标注数据来增强RoFormer-Sim》
      https://spaces.ac.cn/archives/8541

标注数据里最常见的噪声是"主题相同就标正例"。若直接拿 cos(u,v) 回归标签，
模型会把"主题"当成"语义"，在严格语义测试集上翻车。
Sentence-BERT 的打分函数是
      s = <u, w1> + <v, w2> + <|u - v|, w3>,
前两项只能识别"主题是否一致"，第三项 |u-v| 满足 |u-v|=0 <=> u=v，
才有能力表达"语义是否一致"。于是模型自动把主题与语义分离，
对标注噪声更鲁棒。

本脚本构造带"主题混淆"的标注数据，比较：
  * 直接用 cos(u,v) 排序；
  * SBERT 打分器；
  * 只取 SBERT 的主题项 / 只取语义项。

运行：python ch03_sbert_supervised.py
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

rng = np.random.default_rng(9)
out_dir = os.path.dirname(os.path.abspath(__file__))

d_topic, d_sem = 4, 4
d = d_topic + d_sem

def make_pairs(n, mode="train"):
    U, V, Y = [], [], []
    for _ in range(n):
        same_topic = rng.random() < 0.5
        same_sem = rng.random() < 0.5
        t1 = 3.0 * rng.normal(size=d_topic)      # 主题向量模长远大于语义向量
        t2 = t1 + 0.6 * rng.normal(size=d_topic) if same_topic else 3.0 * rng.normal(size=d_topic)
        s1 = rng.normal(size=d_sem)
        s2 = s1 + 0.15 * rng.normal(size=d_sem) if same_sem else rng.normal(size=d_sem)
        u = np.concatenate([t1, s1])
        v = np.concatenate([t2, s2])
        if mode == "train":
            # 标注噪声：同主题有 80% 被标正；同语义有 90% 被标正
            y = 1.0 if ((same_topic and rng.random() < 0.8)
                        or (same_sem and rng.random() < 0.9)) else 0.0
        else:
            # 严格测试集：正例=同语义（主题可不同），负例=同主题但语义不同
            y = 1.0 if same_sem else 0.0
            if not same_sem:
                t2 = t1 + 0.6 * rng.normal(size=d_topic)
                v = np.concatenate([t2, s2])
        U.append(u); V.append(v); Y.append(y)
    return np.array(U), np.array(V), np.array(Y).ravel()

Utr, Vtr, Ytr = make_pairs(3000, "train")
Ute, Vte, Yte = make_pairs(1500, "test")

def cos(a, b):
    return np.sum(a * b, 1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)

def auc(score, label):
    order = np.argsort(score)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(score) + 1)
    npos = label.sum(); nneg = len(label) - npos
    return (ranks[label == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)

# ----------------------------------------------------------------------
# 1) 直接用余弦
# ----------------------------------------------------------------------
s_cos_tr, s_cos_te = cos(Utr, Vtr), cos(Ute, Vte)
print("=== 直接余弦排序 ===")
print("训练集（含主题噪声）AUC = %.4f" % auc(s_cos_tr, Ytr))
print("严格语义测试集 AUC = %.4f" % auc(s_cos_te, Yte))

# ----------------------------------------------------------------------
# 2) Sentence-BERT 打分器：s = <u,w1> + <v,w2> + <|u-v|,w3> + b
# ----------------------------------------------------------------------
def feats(U, V):
    return np.concatenate([U, V, np.abs(U - V)], axis=1)

Ftr, Fte = feats(Utr, Vtr), feats(Ute, Vte)
w = np.zeros(3 * d + 1)
lr, steps = 0.05, 3000
for t in range(steps):
    z = Ftr @ w[:-1] + w[-1]
    p = 1 / (1 + np.exp(-z))
    grad = Ftr.T @ (p - Ytr) / len(Ytr)
    grad_b = np.mean(p - Ytr)
    w[:-1] -= lr * grad
    w[-1] -= lr * grad_b

s_sbert_tr = Fte @ w[:-1] + w[-1]
print("\n=== Sentence-BERT 打分器 ===")
print("训练集 AUC = %.4f，严格语义测试集 AUC = %.4f"
      % (auc(Ftr @ w[:-1] + w[-1], Ytr), auc(s_sbert_tr, Yte)))

# 分解：主题项（u,v）与语义项（|u-v|）
s_topic = Fte[:, :2 * d] @ w[:2 * d]
s_sem = Fte[:, 2 * d:3 * d] @ w[2 * d:3 * d]
print("只用主题项 <u,w1>+<v,w2>：AUC = %.4f" % auc(s_topic, Yte))
print("只用语义项 <|u-v|,w3>    ：AUC = %.4f" % auc(s_sem, Yte))
print("权重范数：主题项 %.3f，语义项 %.3f"
      % (np.linalg.norm(w[:2 * d]), np.linalg.norm(w[2 * d:3 * d])))

# ----------------------------------------------------------------------
# 绘图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
names = ["cos(u,v)", "SBERT", "仅主题项", "仅语义项"]
vals = [auc(s_cos_te, Yte), auc(s_sbert_tr, Yte), auc(s_topic, Yte), auc(s_sem, Yte)]
axes[0].bar(names, vals, color=["#8c8c8c", "#2b6cb0", "#dd6b20", "#2f855a"])
for i, v in enumerate(vals):
    axes[0].text(i, v, "%.3f" % v, ha="center", va="bottom")
axes[0].axhline(0.5, color="k", ls="--")
axes[0].set_ylim(0.4, 1.02)
axes[0].set_ylabel("严格语义测试集 AUC")
axes[0].set_title("主题噪声下：语义项才是判别力来源")
axes[0].grid(alpha=0.3, axis="y")

axes[1].hist(s_cos_te[Yte == 1], bins=30, alpha=0.6, label="正例", color="#2f855a")
axes[1].hist(s_cos_te[Yte == 0], bins=30, alpha=0.6, label="负例", color="#c53030")
axes[1].set_xlabel("cos(u,v) 分数")
axes[1].set_ylabel("样本数")
axes[1].set_title("余弦分数几乎分不开严格语义正负例")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
fig_path = os.path.join(out_dir, "fig_07_03_sbert_supervised.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close()
print("\n图已保存：fig_07_03_sbert_supervised.png")
