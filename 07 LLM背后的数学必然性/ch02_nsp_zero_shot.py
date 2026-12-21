# -*- coding: utf-8 -*-
"""
NSP 也能做 Zero-Shot：把“候选标签”写成第二句，让 NSP 判断两句是否连贯。

  预训练任务 NSP 给出 P(IsNext | s1, s2)。NSP-BERT 的做法是：
      第一句 = 输入文本 x，第二句 = 标签的 Prompt（如“这是一条 体育 类新闻”），
      预测为  P(IsNext | x, prompt(ℓ)) 最大的那个 ℓ。
  这样无需任何下游标注，就完成了一次文本分类。

本脚本用可解释的“词共现”特征模拟一个已训练好的 NSP 头：
  - 特征 phi_w = 1[w 同时出现在 s1 与 s2]；
  - 在合成的同主题/异主题句对上训练 logistic 回归（等价于学 NSP 判别面）；
  - 在全新的输入上做 zero-shot 分类，统计准确率与混淆矩阵。

参考：苏剑林《曾被嫌弃的预训练任务NSP，做出了优秀的Zero Shot效果》
      https://spaces.ac.cn/archives/8671

运行：python ch02_nsp_zero_shot.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(5)

# ---------- 语料 ----------
topics = {
    "体育": ["体育", "比赛", "球队", "教练", "进球", "联赛"],
    "科技": ["科技", "芯片", "算法", "手机", "网络", "数据"],
    "美食": ["美食", "餐厅", "火锅", "甜点", "厨师", "味道"],
}
labels = list(topics.keys())
vocab = sorted({w for ws in topics.values() for w in ws})
noise = ["今天", "最近", "我们", "真的", "感觉"]      # 与主题无关的通用词
vocab = sorted(set(vocab) | set(noise))
idx = {w: i for i, w in enumerate(vocab)}


def make_sentence(topic, p_topic_word=0.85):
    """生成一句主题句；主题词以 p_topic_word 的概率出现，并混入通用词。"""
    ws = topics[topic]
    k = rng.integers(3, 5)
    sent = list(rng.choice(ws[1:], size=k, replace=False))
    if rng.random() < p_topic_word:
        sent.append(topic)
    for w in rng.choice(noise, size=rng.integers(1, 3), replace=False):
        sent.append(w)
    return sent


def phi(s1, s2):
    """同现特征：某个词同时出现在两句中。"""
    v = np.zeros(len(vocab))
    set2 = set(s2)
    for w in s1:
        if w in set2:
            v[idx[w]] = 1.0
    return v


def make_pairs(n):
    pairs = []
    for _ in range(n):
        if rng.random() < 0.5:                       # 正例：同主题
            t = rng.choice(labels)
            pairs.append((make_sentence(t), make_sentence(t), 1.0))
        else:                                        # 负例：异主题
            t1, t2 = rng.choice(labels, size=2, replace=False)
            pairs.append((make_sentence(t1), make_sentence(t2), 0.0))
    return pairs


def train_nsp(pairs, iters=900, lr=1.0, l2=1e-3):
    """logistic 回归（NSP 头），特征 = phi(s1,s2) 拼接偏置。"""
    X = np.array([np.append(phi(a, b), 1.0) for a, b, _ in pairs])
    y = np.array([yy for _, _, yy in pairs])
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-X @ w))
        w -= lr * (X.T @ (p - y) / len(y) + l2 * w)
    return w


def nsp_prob(w, s1, s2):
    f = np.append(phi(s1, s2), 1.0)
    return 1.0 / (1.0 + np.exp(-(f @ w)))


def prompt(label):
    """标签 ℓ 的第二句模板（verbalizer）。"""
    return ["这", "是", "一条", label, "类", "新闻"]


def predict(w, x):
    scores = [nsp_prob(w, x, prompt(lb)) for lb in labels]
    return labels[int(np.argmax(scores))], scores


# ---------- 训练与评估 ----------
train_pairs = make_pairs(2000)
w = train_nsp(train_pairs)

test_x, test_y = [], []
for _ in range(400):
    t = rng.choice(labels)
    test_x.append(make_sentence(t))
    test_y.append(t)

preds = [predict(w, x)[0] for x in test_x]
acc = float(np.mean([p == t for p, t in zip(preds, test_y)]))

print("=== NSP 的 Zero-Shot 分类 ===")
print(f"训练句对数 = {len(train_pairs)}，测试样本 = {len(test_x)}，类别数 = {len(labels)}")
print(f"Zero-Shot 准确率 = {acc:.3f}（随机猜 = {1 / len(labels):.3f}）")

examples = [make_sentence(t) for t in labels]
for t, x in zip(labels, examples):
    _, sc = predict(w, x)
    print(f"\n输入（真实={t}）：{' '.join(x)}")
    for lb, s in zip(labels, sc):
        print(f"    P(IsNext | prompt={lb}) = {s:.4f}")

# 学习曲线（每个点重复 5 次，误差棒为标准差）
sizes = [4, 8, 12, 16, 32, 64, 256]
reps = 5
curve, curve_std = [], []
for nsz in sizes:
    accs = []
    for _ in range(reps):
        wn = train_nsp(make_pairs(nsz))
        pr = [predict(wn, x)[0] for x in test_x]
        accs.append(float(np.mean([p == t for p, t in zip(pr, test_y)])))
    curve.append(float(np.mean(accs)))
    curve_std.append(float(np.std(accs)))
print("\n学习曲线（句对数 -> 平均准确率 ± 标准差）：")
print("   " + "，".join(f"{n}->{a:.3f}±{s:.3f}"
                       for n, a, s in zip(sizes, curve, curve_std)))

# 混淆矩阵
conf = np.zeros((len(labels), len(labels)))
for p, t in zip(preds, test_y):
    conf[labels.index(t), labels.index(p)] += 1
conf_norm = conf / conf.sum(axis=1, keepdims=True)

# ---------- 作图 ----------
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

ax = axes[0]
width = 0.26
xs = np.arange(len(examples))
for j, lb in enumerate(labels):
    vals = [predict(w, x)[1][j] for x in examples]
    ax.bar(xs + (j - 1) * width, vals, width, label=f"prompt={lb}")
ax.set_xticks(xs)
ax.set_xticklabels([f"输入 {i + 1}\n({' '.join(x[:2])}…)"
                    for i, x in enumerate(examples)], fontsize=8)
ax.set_ylabel("P(IsNext | x, prompt)")
ax.set_title("(a) 同一输入对不同 Prompt 的 NSP 概率")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, axis="y")

ax = axes[1]
ax.errorbar(sizes, curve, yerr=curve_std, fmt="o-", lw=2, capsize=3,
            label="NSP Zero-Shot（5 次平均）")
ax.axhline(1 / len(labels), color="gray", ls="--", label="随机猜")
ax.set_xscale("log")
ax.set_xlabel("训练句对数")
ax.set_ylabel("测试准确率")
ax.set_title("(b) 少量句对即可支撑 Zero-Shot")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)
ax.set_ylim(0, 1.05)

ax = axes[2]
im = ax.imshow(conf_norm, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(labels)))
ax.set_xticklabels(labels)
ax.set_yticks(range(len(labels)))
ax.set_yticklabels(labels)
ax.set_xlabel("预测标签")
ax.set_ylabel("真实标签")
ax.set_title(f"(c) 混淆矩阵（准确率 {acc:.3f}）")
for i in range(len(labels)):
    for j in range(len(labels)):
        ax.text(j, i, f"{conf_norm[i, j]:.2f}", ha="center", va="center",
                color="white" if conf_norm[i, j] > 0.5 else "black")
plt.colorbar(im, ax=ax, fraction=0.046)

plt.tight_layout()
plt.savefig("fig_07_02_nsp_zero_shot.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_02_nsp_zero_shot.png")
