# -*- coding: utf-8 -*-
"""
《不可思议的Word2Vec》2.训练好的模型
（苏剑林 https://spaces.ac.cn/archives/4304）

文中模型的规模：800 万篇文章、650 亿词、352196 个词、256 维、窗口 10、
min_count=64、迭代 10 次。脚本用一份按主题生成的平衡语料重建同构的小模型，
检验"词表截断 + 低秩分解"这条流程能保住多少语义结构，并核算原模型的
参数量、存储量与训练样本量。

运行：python ch03_w2v_trained.py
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

rng = np.random.default_rng(4304)
out_dir = os.path.dirname(os.path.abspath(__file__))

TOPICS = {
    "城市": ["广州", "深圳", "东莞", "佛山", "珠海", "惠州", "中山", "江门"],
    "景点": ["白云山", "广州塔", "珠江", "越秀公园", "陈家祠", "沙面", "长隆", "北京路"],
    "美食": ["早茶", "烧鹅", "肠粉", "叉烧", "虾饺", "云吞", "煲仔饭", "双皮奶"],
    "交通": ["地铁", "公交", "高铁", "机场", "车站", "码头", "出租车", "单车"],
    "体育": ["足球", "篮球", "排球", "乒乓", "羽毛球", "网球", "游泳", "跑步"],
    "科技": ["手机", "电脑", "芯片", "软件", "互联网", "人工智能", "算法", "数据"],
    "财经": ["股票", "基金", "银行", "利率", "通胀", "汇率", "债券", "保险"],
    "天气": ["晴天", "下雨", "台风", "降温", "高温", "多云", "雷暴", "潮湿"],
}
WORDS, TOPIC_OF = [], []
for t, ws in TOPICS.items():
    for w in ws:
        WORDS.append(w)
        TOPIC_OF.append(t)
V = len(WORDS)
IDX = {w: i for i, w in enumerate(WORDS)}
DIM = 16

# 按主题生成句子：同一句里的词来自同一主题，但每个词有自己的搭配偏好
PROFILES = {t: rng.dirichlet(np.full(len(ws), 0.35), size=len(ws))
            for t, ws in TOPICS.items()}
FUNC = ["的", "了", "和", "在", "是"]
counts = np.zeros((V, V))
n_sent = 5000
for _ in range(n_sent):
    t = rng.integers(0, len(TOPICS))
    ws = list(TOPICS.values())[t]
    prof = list(PROFILES.values())[t]
    j0 = rng.integers(0, len(ws))
    sent = [ws[j0]] + [ws[j] for j in rng.choice(len(ws), size=rng.integers(5, 10), p=prof[j0])]
    if rng.random() < 0.3:
        sent.insert(rng.integers(0, len(sent)), FUNC[rng.integers(0, len(FUNC))])
    if rng.random() < 0.10:
        t2 = (t + rng.integers(1, len(TOPICS))) % len(TOPICS)
        ws2 = list(TOPICS.values())[t2]
        sent[rng.integers(0, len(sent))] = ws2[rng.integers(0, len(ws2))]
    ids = [IDX[w] for w in sent if w in IDX]
    for a in range(len(ids)):
        for b in range(a + 1, min(a + 5, len(ids))):
            counts[ids[a], ids[b]] += 1
            counts[ids[b], ids[a]] += 1

total = counts.sum()
pmi = np.log((counts * total + 1e-12) / (counts.sum(1)[:, None] * counts.sum(0)[None, :] + 1e-12))
pmi = np.maximum(pmi, 0.0)
U, S, Vt = np.linalg.svd(pmi)
W = U[:, :DIM] * np.sqrt(S[:DIM])


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def neighbors(w, k=8):
    v = W[IDX[w]]
    sims = W @ v / (np.linalg.norm(W, axis=1) * np.linalg.norm(v) + 1e-12)
    order = np.argsort(-sims)
    return [(WORDS[i], sims[i]) for i in order if i != IDX[w]][:k]


print("=== 小模型 ===")
print("词表 V = %d，维度 d = %d，句子数 = %d" % (V, DIM, n_sent))
for w in ["广州", "早茶", "足球", "芯片"]:
    nb = neighbors(w, 5)
    same = sum(1 for x, _ in nb if TOPIC_OF[IDX[x]] == TOPIC_OF[IDX[w]])
    print("%s 的前 5 近邻：%s（同主题 %d/5，首位 cos=%.4f）"
          % (w, "、".join("%s(%.3f)" % t for t in nb), same, nb[0][1]))

top1 = np.mean([TOPIC_OF[IDX[neighbors(w, 1)[0][0]]] == TOPIC_OF[IDX[w]] for w in WORDS])
top5 = np.mean([np.mean([TOPIC_OF[IDX[x]] == TOPIC_OF[IDX[w]]
                         for x, _ in neighbors(w, 5)]) for w in WORDS])
print("全词表 top-1 同主题率 = %.4f，top-5 同主题率 = %.4f" % (top1, top5))

print("\n=== 原模型账本 ===")
V0, D0, N0 = 352196, 256, 6.5e10
print("参数量 V*d = %d（约 %.2f 万），float32 词向量表 = %.1f MB"
      % (V0 * D0, V0 * D0 / 1e4, V0 * D0 * 4 / 1024 ** 2))
print("窗口 10 的双向上下文对 = %.3e（每词 2c 个）" % (N0 * 2 * 10))

# Zipf 词频下 min_count=64 的截断比例：原始词型 300 万
s = 1.6
V_raw = 3000000
ranks = np.arange(1, V_raw + 1)
zipf = N0 / (ranks ** s)
zipf = zipf / zipf.sum() * N0
kept = int((zipf >= 64).sum())
print("原始词型 %d，Zipf(s=%.1f) 下 count>=64 的词 = %d（%.2f%%），被截断 %.2f%%"
      % (V_raw, s, kept, 100.0 * kept / V_raw, 100.0 * (1 - kept / V_raw)))

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))

ax = axes[0]
labels = ["随机基线", "本脚本 top-1", "本脚本 top-5"]
vals = [1.0 / len(TOPICS), top1, top5]
ax.bar(labels, vals, color=["#BBBBBB", "#4C72B0", "#55A868"])
for i, v in enumerate(vals):
    ax.text(i, v + 0.02, "%.3f" % v, ha="center", fontsize=9)
ax.set_ylim(0, 1.1)
ax.set_ylabel("同主题比例")
ax.set_title("截断词表 + 低秩分解保住的语义结构")
ax.grid(alpha=0.3, axis="y")

ax = axes[1]
nb = neighbors("广州", 8)
ax.barh(range(len(nb)), [v for _, v in nb], color="#4C72B0")
ax.set_yticks(range(len(nb)))
ax.set_yticklabels([w for w, _ in nb])
ax.invert_yaxis()
ax.set_xlabel("cos")
ax.set_title("“广州”的近邻与余弦")
ax.grid(alpha=0.3, axis="x")

ax = axes[2]
ax.loglog(ranks[::1000], zipf[::1000], color="#8172B2", lw=1.5, label="Zipf 词频")
ax.axhline(64, color="#C44E52", ls="--", lw=1.2, label="min_count=64")
ax.axvline(kept, color="#55A868", ls=":", lw=1.2)
ax.set_xlabel("词频排名")
ax.set_ylabel("出现次数")
ax.set_title("min_count 截掉的是一条长尾")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_07_03_w2v_trained.png"), dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_03_w2v_trained.png")
