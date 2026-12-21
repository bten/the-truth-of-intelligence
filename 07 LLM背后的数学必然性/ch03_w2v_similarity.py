# -*- coding: utf-8 -*-
"""
《不可思议的Word2Vec》4.不一样的“相似”
（苏剑林 https://spaces.ac.cn/archives/4368）

余弦相似度衡量的是"可替换性"（相对一致），互信息衡量的是"共现相关性"。
脚本用两份语料场景构造共现表：城市枚举句让广州/东莞/深圳可互换，
景点句让广州与白云山、广州塔紧密共现。然后比较两种"相似"的排序，
并验证 PMI = log p(y|x) - log p(y) 以及 alpha<1 的高频词修正。

运行：python ch03_w2v_similarity.py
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

rng = np.random.default_rng(4368)
out_dir = os.path.dirname(os.path.abspath(__file__))

CITIES = ["广州", "深圳", "东莞", "佛山", "珠海"]
LANDS = ["白云山", "广州塔", "白云机场", "早茶", "陈家祠"]
CTX = ["爬山", "门票", "风景", "游客", "美食", "地铁", "飞机", "乘客", "城市", "广东"]
WORDS = CITIES + LANDS + CTX
V = len(WORDS)
IDX = {w: i for i, w in enumerate(WORDS)}

# 直接给定"上下文条件分布" P(上下文|词)：每行和为 1。
# 城市之间互相填入大权重（可替换），景点把 0.8 的上下文给广州（强相关），
# 其余上下文再分给各自的专属词。计数由 C_ij = N p_i P(j|i) 生成后再对称化。
Q = np.zeros((V, V))


def fill(w, d):
    for k, v in d.items():
        Q[IDX[w], IDX[k]] = v


for c in CITIES:
    d = {x: 0.1 for x in CITIES if x != c}
    if c == "广州":
        d.update({lm: 0.02 for lm in LANDS})
        d.update({"城市": 0.2, "广东": 0.1, "地铁": 0.1, "美食": 0.1})
    elif c == "深圳":
        d.update({"城市": 0.3, "广东": 0.2, "地铁": 0.1})
    elif c == "东莞":
        d.update({"城市": 0.2, "广东": 0.2, "地铁": 0.1, "美食": 0.1})
    elif c == "佛山":
        d.update({"城市": 0.4, "广东": 0.2})
    else:
        d.update({"城市": 0.3, "广东": 0.2, "游客": 0.1})
    fill(c, d)
for lm, c in zip(LANDS, ["爬山", "门票", "飞机", "美食", "门票"]):
    fill(lm, {"广州": 0.8, c: 0.2})
fill("城市", {c: 0.2 for c in CITIES})
fill("爬山", {"白云山": 0.5, "游客": 0.5})
fill("门票", {"白云山": 0.5, "广州塔": 0.5})
fill("风景", {"白云山": 0.5, "广州塔": 0.5})
fill("游客", {"白云山": 0.5, "早茶": 0.5})
fill("美食", {"早茶": 0.5, "广州": 0.5})
fill("地铁", {"广州": 0.3, "深圳": 0.3, "东莞": 0.2, "佛山": 0.2})
fill("飞机", {"白云机场": 0.7, "乘客": 0.3})
fill("乘客", {"白云机场": 0.7, "飞机": 0.3})
fill("广东", {c: 0.2 for c in CITIES})

p_word = np.array([0.10, 0.08, 0.08, 0.06, 0.06] + [0.01] * 5 + [0.057] * 10)
p_word = p_word / p_word.sum()
Q = Q / Q.sum(1, keepdims=True)
N = 2.0e6
counts = N * p_word[:, None] * Q
counts = (counts + counts.T) / 2.0
np.fill_diagonal(counts, 0.0)

total = counts.sum()
row = counts.sum(1)
pmi_raw = np.log((counts * total + 1e-12) / (row[:, None] * row[None, :] + 1e-12))
pmi = np.maximum(pmi_raw, 0.0)


def cos(a, b):
    va, vb = pmi[IDX[a]], pmi[IDX[b]]
    return float(va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-12))


def ranking(score_fn, topn=6):
    s = np.array([score_fn(w) for w in WORDS])
    order = np.argsort(-s)
    return [(WORDS[i], s[i]) for i in order if WORDS[i] != "广州"][:topn]


cos_rank = ranking(lambda w: cos("广州", w))
pmi_rank = ranking(lambda w: pmi[IDX["广州"], IDX[w]])
print("=== 余弦相似（可替换）===")
for w, v in cos_rank:
    print("%s：%.4f" % (w, v))
print("\n=== 互信息（相关）===")
for w, v in pmi_rank:
    print("%s：%.4f" % (w, v))
overlap = len({w for w, _ in cos_rank} & {w for w, _ in pmi_rank})
print("\n两个 top-6 列表的重叠 = %d/6" % overlap)
print("成对对照：广州-东莞 cos=%.4f PMI=%.4f；广州-白云山 cos=%.4f PMI=%.4f；"
      "广州-陈家祠 cos=%.4f PMI=%.4f"
      % (cos("广州", "东莞"), pmi[IDX["广州"], IDX["东莞"]],
         cos("广州", "白云山"), pmi[IDX["广州"], IDX["白云山"]],
         cos("广州", "陈家祠"), pmi[IDX["广州"], IDX["陈家祠"]]))

# ---- 恒等式 PMI = log p(y|x) - log p(y) ----
cond = counts / row[:, None]
p_y = row / total
res = []
for i in range(V):
    for j in range(V):
        if counts[i, j] > 0:
            res.append(abs(pmi_raw[i, j] - (np.log(cond[i, j]) - np.log(p_y[j]))))
print("PMI 与 log p(y|x)-log p(y) 的最大偏差 = %.3e" % max(res))

# ---- alpha < 1 的高频词修正 ----
def rel_score(x, y, alpha=1.0):
    if counts[IDX[x], IDX[y]] == 0:
        return -np.inf
    return np.log(cond[IDX[x], IDX[y]]) - alpha * np.log(p_y[IDX[y]])


print("\n=== 高频词修正 ===")
for alpha in [1.0, 0.9]:
    r = sorted([(w, rel_score("广州", w, alpha)) for w in WORDS if w != "广州"],
               key=lambda kv: -kv[1])[:5]
    print("alpha=%.1f：%s" % (alpha, "、".join("%s(%.2f)" % t for t in r)))

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))

ax = axes[0]
names = [w for w, _ in cos_rank[:6]]
vals = [cos("广州", w) for w in names]
ax.bar(names, vals, color="#4C72B0")
ax.set_ylabel("余弦")
ax.set_title("余弦：排前面的都是可替换城市")
ax.tick_params(axis="x", rotation=40)
ax.grid(alpha=0.3, axis="y")

ax = axes[1]
names = [w for w, _ in pmi_rank[:6]]
vals = [pmi[IDX["广州"], IDX[w]] for w in names]
ax.bar(names, vals, color="#55A868")
ax.set_ylabel("PMI")
ax.set_title("互信息：排前面的是相关景点")
ax.tick_params(axis="x", rotation=40)
ax.grid(alpha=0.3, axis="y")

ax = axes[2]
ax.scatter([cos("广州", w) for w in WORDS],
           [pmi[IDX["广州"], IDX[w]] for w in WORDS], s=30, color="#8172B2")
for w in ["东莞", "深圳", "白云山", "广州塔", "早茶"]:
    ax.annotate(w, (cos("广州", w), pmi[IDX["广州"], IDX[w]]),
                textcoords="offset points", xytext=(4, 3), fontsize=8)
ax.set_xlabel("余弦（可替换性）")
ax.set_ylabel("PMI（相关性）")
ax.set_title("两种“相似”几乎不相关")
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_07_03_w2v_similarity.png"), dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_03_w2v_similarity.png")
