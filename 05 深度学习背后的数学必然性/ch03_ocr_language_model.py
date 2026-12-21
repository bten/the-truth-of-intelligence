# -*- coding: utf-8 -*-
"""
第3章 3.10 OCR 的语言模型与综合评估
字符 bigram 语言模型 + Viterbi 解码，比较无 LM / 有 LM 的句级准确率与编辑距离。
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
np.random.seed(3842)
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ---------------- 1. 混淆字对与合成语料 ----------------
CONFUSION = {
    '电': '申', '视': '规', '图': '围', '像': '象', '模': '摸', '型': '形',
    '语': '悟', '言': '音', '研': '妍', '发': '友', '速': '束', '度': '渡',
    '觉': '角', '识': '式', '别': '列',
}
TRUE_CHARS = list(CONFUSION.keys())
ALL_CHARS = TRUE_CHARS + list(CONFUSION.values())
V = len(ALL_CHARS)

PHRASES = ['电视图像', '图像模型', '语言模型', '研发速度', '电视语言',
           '图像语言', '模型研发', '视觉图像', '语言图像', '模型速度',
           '图像识别', '语言模型', '电视图像', '研发模型', '速度模型']
WORDS = sorted(set(PHRASES))                                   # 词表：全部 4 字词
WORD_PREFIX = {w[:k] for w in WORDS for k in range(1, 5)}       # 所有合法词前缀


def sample_sentence(rng):
    """整词拼接：从词表里连续取 4 个词，共 16 字。"""
    i = rng.randint(0, len(PHRASES) - 4)
    return ''.join(PHRASES[i:i + 4])


corpus = []
for _ in range(4000):
    k = np.random.randint(2, 6)
    s0 = np.random.randint(0, len(PHRASES) - k)
    corpus.append(''.join(PHRASES[s0:s0 + k]))

# bigram 计数 + 加 alpha 平滑
alpha = 0.1
counts = np.full((V, V), alpha)
uni = np.zeros(V, dtype=float)
idx = {c: i for i, c in enumerate(ALL_CHARS)}
for sent in corpus:
    for a, b in zip(sent[:-1], sent[1:]):
        counts[idx[a], idx[b]] += 1
    for c in sent:
        uni[idx[c]] += 1
P_trans = counts / counts.sum(axis=1, keepdims=True)
P_uni = (uni + alpha) / (uni.sum() + alpha * V)


# ---------------- 2. 模拟 CNN 的字符概率输出 ----------------
def emission(true_ch, rng, degrade_prob=0.40):
    conf = CONFUSION[true_ch]
    others = [c for c in ALL_CHARS if c not in (true_ch, conf)]
    if rng.rand() < degrade_prob:
        probs = {true_ch: 0.28, conf: 0.48}
        rest = 0.24
    else:
        probs = {true_ch: 0.72, conf: 0.18}
        rest = 0.10
    for c in rng.choice(others, 3, replace=False):
        probs[c] = rest / 3
    items = sorted(probs.items(), key=lambda t: -t[1])
    return items


def softmax(logits):
    e = np.exp(logits - logits.max())
    return e / e.sum()


def make_emission_matrix(sentence, rng):
    """返回每步的候选 (char, prob) 列表；候选取 top-4。"""
    return [emission(ch, rng)[:4] for ch in sentence]


def viterbi(cands, lam):
    """max sum log W + lam * log P(next|prev)，O(n L^2)。"""
    n = len(cands)
    dp = np.full((n, 4), -1e18)
    bk = np.zeros((n, 4), dtype=int)
    for k, (c, p) in enumerate(cands[0]):
        dp[0, k] = np.log(p) + lam * np.log(P_uni[idx[c]])
    for t in range(1, n):
        for k, (c, p) in enumerate(cands[t]):
            best, arg = -1e18, 0
            for j, (pc, _) in enumerate(cands[t - 1]):
                val = dp[t - 1, j] + lam * np.log(P_trans[idx[pc], idx[c]])
                if val > best:
                    best, arg = val, j
            dp[t, k] = best + np.log(p)
            bk[t, k] = arg
    path = [int(np.argmax(dp[-1]))]
    for t in range(n - 1, 0, -1):
        path.append(int(bk[t, path[-1]]))
    path.reverse()
    return ''.join(cands[t][k][0] for t, k in enumerate(path))


def no_lm(cands):
    return ''.join(max(c, key=lambda t: t[1])[0] for c in cands)


def lexicon_viterbi(cands, lam):
    """词表约束解码：状态 = (当前词前缀, 上一个字)，非法前缀直接剪枝。"""
    states = {('', '<s>'): 0.0}
    back = []
    for t in range(len(cands)):
        new_states, ptr = {}, {}
        for (pref, prev), sc in states.items():
            for c, p in cands[t]:
                nxt = pref + c
                if nxt not in WORD_PREFIX:
                    continue                      # 不在任何词的前缀里 → 剪掉
                if len(nxt) == 4 and nxt not in WORDS:
                    continue                      # 凑满 4 字却不是合法词 → 剪掉
                trans = P_trans[idx[prev], idx[c]] if prev in idx else P_uni[idx[c]]
                add = np.log(p) + lam * np.log(trans)
                key = (nxt if len(nxt) < 4 else '', c)
                if key not in new_states or sc + add > new_states[key]:
                    new_states[key] = sc + add
                    ptr[key] = ((pref, prev), c)
        if not new_states:
            return None
        back.append(ptr)
        states = new_states
    key = max(states, key=states.get)
    seq = []
    for t in range(len(cands) - 1, -1, -1):
        prev_key, c = back[t][key]
        seq.append(c)
        key = prev_key
    return ''.join(reversed(seq))


def lm_logprob(s):
    """平均每字对数概率：句子的语言模型打分。"""
    lp = np.log(P_uni[idx[s[0]]])
    for a, b in zip(s[:-1], s[1:]):
        lp += np.log(P_trans[idx[a], idx[b]])
    return lp / len(s)


def edit_distance(a, b):
    m, n = len(a), len(b)
    d = np.arange(n + 1)
    for i in range(1, m + 1):
        prev, d[0] = d[0], i
        for j in range(1, n + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return int(d[n])


# ---------------- 3. 测试：无 LM / bigram LM / 词表约束 ----------------
N_TEST = 500
test_sents = [sample_sentence(np.random) for _ in range(N_TEST)]
emissions = [make_emission_matrix(s, np.random) for s in test_sents]

base_pred = [no_lm(e) for e in emissions]
base_sent = np.mean([p == s for p, s in zip(base_pred, test_sents)])
base_char = np.mean([sum(a == b for a, b in zip(p, s)) / len(s) for p, s in zip(base_pred, test_sents)])
base_ed = np.mean([edit_distance(p, s) for p, s in zip(base_pred, test_sents)])

lams = [0.0, 0.3, 0.6, 1.0, 1.5, 2.0, 3.0]
sent_acc, char_acc, mean_ed = [], [], []
lex_sent, lex_char, lex_ed = [], [], []
for lam in lams:
    pred = [viterbi(e, lam) for e in emissions]
    sent_acc.append(np.mean([p == s for p, s in zip(pred, test_sents)]))
    char_acc.append(np.mean([sum(a == b for a, b in zip(p, s)) / len(s)
                             for p, s in zip(pred, test_sents)]))
    mean_ed.append(np.mean([edit_distance(p, s) for p, s in zip(pred, test_sents)]))
    lpred = [lexicon_viterbi(e, lam) for e in emissions]
    lex_sent.append(np.mean([p == s for p, s in zip(lpred, test_sents)]))
    lex_char.append(np.mean([sum(a == b for a, b in zip(p, s)) / len(s)
                             for p, s in zip(lpred, test_sents)]))
    lex_ed.append(np.mean([edit_distance(p, s) for p, s in zip(lpred, test_sents)]))

best_i = int(np.argmax(sent_acc))
best_pred = [viterbi(e, lams[best_i]) for e in emissions]
lex_pred = [lexicon_viterbi(e, lams[best_i]) for e in emissions]

print("=== OCR 语言模型：bigram + Viterbi 纠错 ===")
print(f"字符表 {V} 个（{len(TRUE_CHARS)} 个正确字 + {len(TRUE_CHARS)} 个混淆字），词表 {len(WORDS)} 个词，"
      f"语料 {len(corpus)} 句，测试 {N_TEST} 句")
print(f"无 LM：句准确率 = {base_sent:.1%}，字准确率 = {base_char:.1%}，编辑距离 = {base_ed:.3f}，"
      f"平均每字对数概率 = {np.mean([lm_logprob(p) for p in base_pred]):.2f}")
print(f"bigram LM：句准确率 = {sent_acc[best_i]:.1%}，字准确率 = {char_acc[best_i]:.1%}，"
      f"编辑距离 = {mean_ed[best_i]:.3f}，平均每字对数概率 = "
      f"{np.mean([lm_logprob(p) for p in best_pred]):.2f}（lambda={lams[best_i]}）")
print(f"词表约束：句准确率 = {lex_sent[best_i]:.1%}，字准确率 = {lex_char[best_i]:.1%}，"
      f"编辑距离 = {lex_ed[best_i]:.3f}，平均每字对数概率 = "
      f"{np.mean([lm_logprob(p) for p in lex_pred]):.2f}")
print("lambda 扫描：")
for lam, sa, le in zip(lams, sent_acc, lex_sent):
    print(f"  lambda={lam:.1f}: bigram 句准确率={sa:.1%}，词表约束句准确率={le:.1%}")

corrected = sum(1 for b, p, s in zip(base_pred, best_pred, test_sents) if b != s and p == s)
broken = sum(1 for b, p, s in zip(base_pred, best_pred, test_sents) if b == s and p != s)
print(f"LM 修正了 {corrected} 句（无 LM 错、有 LM 对），误伤 {broken} 句")

# 找一个有代表性的例子
shown = None
for b, p, s, e in zip(base_pred, best_pred, test_sents, emissions):
    if b != s and p == s:
        shown = (s, b, p, e)
        break
if shown is None:
    shown = (test_sents[0], base_pred[0], best_pred[0], emissions[0])
print(f"示例：真值 {shown[0]} → 无 LM {shown[1]} → 有 LM {shown[2]}")

# ---------------- 4. 配图 ----------------
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

ax = axes[0]
x = np.arange(len(lams))
ax.plot(x, sent_acc, 'o-', color='tab:blue', label='bigram LM 句准确率')
ax.plot(x, lex_sent, '^-', color='tab:red', label='词表约束 句准确率')
ax.plot(x, char_acc, 's--', color='tab:green', alpha=0.7, label='bigram LM 字准确率')
ax.axhline(base_sent, color='tab:blue', ls=':', alpha=0.5, label='无 LM 句准确率')
ax.axhline(base_char, color='tab:green', ls=':', alpha=0.5, label='无 LM 字准确率')
ax.set_xticks(x); ax.set_xticklabels([f'{l:.1f}' for l in lams])
ax.set_xlabel('语言模型权重 lambda')
ax.set_ylabel('准确率')
ax.set_ylim(0, 1.05)
ax.grid(alpha=0.3)
ax.legend(fontsize=8, loc='lower right')
ax.set_title('Viterbi 权重扫描：LM 把字符概率串成词', fontsize=11)

ax = axes[1]
labels = ['句级准确率', '字符准确率', '平均编辑距离']
base_vals = [base_sent, base_char, base_ed]
lm_vals = [sent_acc[best_i], char_acc[best_i], mean_ed[best_i]]
lex_vals = [lex_sent[best_i], lex_char[best_i], lex_ed[best_i]]
pos = np.arange(3)
ax.bar(pos - 0.26, base_vals, 0.26, label='无 LM', color='tab:gray')
ax.bar(pos, lm_vals, 0.26, label='bigram LM', color='tab:blue')
ax.bar(pos + 0.26, lex_vals, 0.26, label='词表约束', color='tab:red')
for i in range(3):
    ax.text(i - 0.26, base_vals[i] + 0.02, f'{base_vals[i]:.2f}', ha='center', fontsize=8)
    ax.text(i, lm_vals[i] + 0.02, f'{lm_vals[i]:.2f}', ha='center', fontsize=8)
    ax.text(i + 0.26, lex_vals[i] + 0.02, f'{lex_vals[i]:.2f}', ha='center', fontsize=8)
ax.set_xticks(pos); ax.set_xticklabels(labels)
ax.set_ylim(0, 1.15)
ax.grid(alpha=0.3, axis='y')
ax.legend(fontsize=9)
ax.set_title(f'综合指标对比（示例：{shown[0]}→{shown[2]}）', fontsize=11)

fig.tight_layout()
fig.savefig(os.path.join(BASE_DIR, 'fig_05_03_ocr_lm.png'), dpi=150)
print("图片已保存：" + os.path.join(BASE_DIR, 'fig_05_03_ocr_lm.png'))
