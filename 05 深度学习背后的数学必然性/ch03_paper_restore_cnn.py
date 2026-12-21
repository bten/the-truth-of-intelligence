# -*- coding: utf-8 -*-
"""
第3章 3.8 碎纸复原：把“拼接”写成 CNN 的二分类 + 全局一致性
合成若干条带碎片，提取接缝处的一维卷积特征，训练 logistic 分类器判断“是否相邻”，
再分别用贪心与 beam search 做全局拼接，报告归位率与打分间隔。
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
np.random.seed(4100)
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ---------------- 1. 合成一页“文档”并切成 20 条竖直碎片 ----------------
H, W = 160, 240
N_STRIP, STRIP_W = 20, 12

doc = np.full((H, W), 0.96)
# 整页共享一条缓慢的竖直抖动（扫描倾斜/纸张起伏），让基线位置随 x 连续变化
wobble = np.cumsum(np.random.normal(0, 0.55, W))
wobble = np.clip(wobble - wobble.mean(), -3, 3)
for line in range(7):
    y0 = 8 + line * 21
    x = 5
    while x < W - 12:
        run = np.random.randint(5, 24)
        yy = int(round(y0 + wobble[x]))
        if np.random.rand() < 0.88:
            doc[yy:yy + 9, x:x + run] = np.random.uniform(0.05, 0.25)
        x += run + np.random.randint(3, 9)
doc = np.clip(doc + np.random.normal(0, 0.012, doc.shape), 0, 1)

# 每片做独立的增益/偏置扰动，模拟扫描差异
strips = []
for i in range(N_STRIP):
    s = doc[:, i * STRIP_W:(i + 1) * STRIP_W].copy()
    s = 0.5 + (s - 0.5) * np.random.uniform(0.70, 1.30) + np.random.uniform(-0.12, 0.12)
    s = np.clip(s + np.random.normal(0, 0.015, s.shape), 0, 1)
    strips.append(s)


def zscore(a):
    return (a - a.mean()) / (a.std() + 1e-8)


# ---------------- 2. 接缝特征：一维卷积只看相邻两列及其梯度 ----------------
def pair_features(a, b):
    a, b = zscore(a), zscore(b)
    f1 = np.mean(np.abs(a[:, -1] - b[:, 0]))
    f2 = np.mean(np.abs((a[:, -1] - a[:, -2]) - (b[:, 0] - b[:, 1])))
    f3 = np.mean(np.abs(a[:, -2:].mean(1) - b[:, :2].mean(1)))
    f5 = np.mean(np.abs(a[:, -4:].mean(1) - b[:, :4].mean(1)))
    f6 = abs(np.mean(a[:, -4:]) - np.mean(b[:, :4]))
    return np.array([f1, f2, f3, f5, f6])


# 正样本：真实相邻；负样本：随机非相邻
pos_idx = [(i, i + 1) for i in range(N_STRIP - 1)]
Xp = np.array([pair_features(strips[i], strips[j]) for i, j in pos_idx])
neg_pairs = []
while len(neg_pairs) < 1500:
    i, j = np.random.randint(0, N_STRIP), np.random.randint(0, N_STRIP)
    if abs(i - j) > 1:
        neg_pairs.append((i, j))
Xn = np.array([pair_features(strips[i], strips[j]) for i, j in neg_pairs])

X = np.vstack([Xp, Xn])
y = np.r_[np.ones(len(Xp)), np.zeros(len(Xn))]
mu, sd = X.mean(0), X.std(0) + 1e-8
Xs = (X - mu) / sd

w = np.zeros(5)
b = 0.0
lr = 0.5
for _ in range(3000):
    p = 1 / (1 + np.exp(-(Xs @ w + b)))
    g = p - y
    w -= lr * (Xs.T @ g / len(y) + 1e-4 * w)
    b -= lr * g.mean()
train_acc = np.mean((p > 0.5) == (y > 0.5))


def pair_score(i, j):
    f = (pair_features(strips[i], strips[j]) - mu) / sd
    return float(1 / (1 + np.exp(-(f @ w + b))))


def edge_score(i, j):
    """纯边缘欧氏距离打分（对照组）：只用接缝两侧各一列，未做归一化。"""
    return -float(np.mean(np.abs(strips[i][:, -1] - strips[j][:, 0])))


# ---------------- 3. 贪心拼接、beam 全局拼接 ----------------
def find_start():
    # 文档左边界：左侧空白（像素亮）且右侧紧接墨迹（像素暗）
    return int(np.argmax([s[:, :2].mean() - 0.6 * s[:, -2:].mean() for s in strips]))


def greedy(score_fn):
    start = find_start()
    seq, used = [start], {start}
    while len(seq) < N_STRIP:
        cand = [(score_fn(seq[-1], j), j) for j in range(N_STRIP) if j not in used]
        cand.sort(reverse=True)
        seq.append(cand[0][1])
        used.add(cand[0][1])
    return seq


def beam_search(k=60):
    start = find_start()
    beams = [([start], 0.0)]
    for _ in range(N_STRIP - 1):
        nxt = []
        for seq, sc in beams:
            used = set(seq)
            for j in range(N_STRIP):
                if j not in used:
                    nxt.append((seq + [j], sc + np.log(pair_score(seq[-1], j) + 1e-12)))
        nxt.sort(key=lambda t: t[1], reverse=True)
        beams = nxt[:k]
    return beams[0][0]


def exact_rate(seq):
    return np.mean([s == i for i, s in enumerate(seq)])


def pair_rate(seq):
    return np.mean([seq[i + 1] == seq[i] + 1 for i in range(len(seq) - 1)])


seq_edge = greedy(edge_score)
seq_learn = greedy(pair_score)
seq_beam = beam_search(60)

margins = []
for i in range(N_STRIP - 1):
    true_s = pair_score(i, i + 1)
    wrong = max(pair_score(i, j) for j in range(N_STRIP) if j not in (i, i + 1))
    margins.append(true_s - wrong)

print("=== 合成碎纸复原：CNN 二分类接缝 + 全局拼接 ===")
print(f"碎片数 {N_STRIP}，每片 {STRIP_W}x{H}；训练样本 {len(y)}（正 {len(Xp)} / 负 {len(Xn)}）")
print(f"接缝分类器训练准确率 = {train_acc:.1%}")
print(f"纯边缘贪心：完全归位率 = {exact_rate(seq_edge):.1%}，相邻对正确率 = {pair_rate(seq_edge):.1%}")
print(f"CNN 打分贪心：完全归位率 = {exact_rate(seq_learn):.1%}，相邻对正确率 = {pair_rate(seq_learn):.1%}")
print(f"beam 全局搜索：完全归位率 = {exact_rate(seq_beam):.1%}，相邻对正确率 = {pair_rate(seq_beam):.1%}")
print(f"真实接缝得分间隔：均值 {np.mean(margins):.3f}，最小 {np.min(margins):.3f}，最大 {np.max(margins):.3f}")
print(f"起点判定正确 = {find_start() == 0}")

# 边缘相似度分布：真实相邻 vs 非相邻
true_scores = np.array([pair_score(i, i + 1) for i in range(N_STRIP - 1)])
false_scores = np.array([pair_score(i, j) for i in range(N_STRIP)
                         for j in range(N_STRIP) if abs(i - j) > 1])
true_edge = np.array([-edge_score(i, i + 1) for i in range(N_STRIP - 1)])
false_edge = np.array([-edge_score(i, j) for i in range(N_STRIP)
                       for j in range(N_STRIP) if abs(i - j) > 1])
print(f"CNN 接缝概率：真实相邻 {true_scores.mean():.3f}±{true_scores.std():.3f}，"
      f"非相邻 {false_scores.mean():.4f}±{false_scores.std():.4f}")
print(f"纯边缘平均绝对差（越小越像）：真实相邻 {true_edge.mean():.3f}，非相邻 {false_edge.mean():.3f}")
print(f"两类分布的间隔（Cohen d）≈ {(true_scores.mean() - false_scores.mean()) / (false_scores.std() + 1e-9):.1f}σ")

# ---------------- 4. 配图 ----------------
fig, axes = plt.subplots(1, 4, figsize=(17.5, 4.4))
axes[0].imshow(doc, cmap='gray', aspect='auto')
for i in range(1, N_STRIP):
    axes[0].axvline(i * STRIP_W, color='tab:red', lw=0.4, alpha=0.6)
axes[0].set_title('原始文档（红线为切缝）', fontsize=11)

shuffled = np.hstack([strips[i] for i in np.random.permutation(N_STRIP)])
axes[1].imshow(shuffled, cmap='gray', aspect='auto')
axes[1].set_title('打乱后的 20 条碎片', fontsize=11)

restored = np.hstack([strips[i] for i in seq_beam])
axes[2].imshow(restored, cmap='gray', aspect='auto')
axes[2].set_title(f'beam 拼接复原（归位率 {exact_rate(seq_beam):.1%}）', fontsize=11)
for ax in axes[:3]:
    ax.set_xticks([]); ax.set_yticks([])

axes[3].hist(false_scores, bins=40, color='tab:gray', alpha=0.7, label='非相邻接缝')
axes[3].hist(true_scores, bins=12, color='tab:red', alpha=0.85, label='真实相邻接缝')
axes[3].set_xlabel('接缝分类器给出的“相邻”概率')
axes[3].set_ylabel('接缝数')
axes[3].set_title('两类接缝的得分分布几乎不重叠', fontsize=11)
axes[3].legend(fontsize=9)
axes[3].grid(alpha=0.25)

fig.tight_layout()
fig.savefig(os.path.join(BASE_DIR, 'fig_05_03_paper_restore.png'), dpi=150)
print("图片已保存：" + os.path.join(BASE_DIR, 'fig_05_03_paper_restore.png'))
