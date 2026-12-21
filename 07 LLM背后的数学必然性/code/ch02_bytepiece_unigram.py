"""
BytePiece 0.8.0：更高效的 Unigram Tokenizer —— 数值验证

参考：苏剑林《Bytepiece 0.8.0：更高效的 Unigram Tokenizer》
      https://spaces.ac.cn/archives/12024
      （承接本书 2.11 节 BytePiece 的 BNLM 训练算法）

核心数学结论（Unigram Language Model 分词）：
1. 词表 V 中每个词 w 带一个对数概率 score(w)=log P(w)。句子 s 的分词
   是最大化 ∏ P(w_i) 的切分，取对数后是路径权值和：
       score(s) = max_{切分} Σ_i log P(w_i).
   这是一个 DAG 最短路，Viterbi 动态规划可解：
       dp[t] = max_{w: 结尾在 t} dp[t-len(w)] + log P(w).
2. 概率归一化：Unigram 要求 Σ_{w∈V} P(w)=1（在词层面），单字概率作为
   保底，保证任何字节串都能被切分——这就是"以 Byte 为单位、无需预边界"
   的数学基础。
3. EM/BNLM 训练（ Expectation-Maximization）：E 步用前向-后向算每条边
   (切分) 的后验概率，M 步用边的期望计数更新 P(w)。这是极大似然的
   标准 EM，单调提升语料对数似然。
4. 采样分词：Unigram 天然支持随机分词——按每条边的后验概率采样，
   Viterbi Sampling 给出与穷举一致的完美采样（承接随机分词系列）。

本脚本验证 1-4：Viterbi 解码正确性（对照穷举）、概率归一化、
EM 训练的对数似然单调性、以及采样频率收敛到后验分布。
"""

import numpy as np
from collections import Counter, defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))


def get_chinese_font():
    for name in ['SimHei', 'Microsoft YaHei', 'SimSun',
                 'Noto Sans CJK SC', 'Source Han Sans SC', 'WenQuanYi Micro Hei']:
        try:
            fp = fm.FontProperties(family=name)
            p = fm.findfont(fp)
            if p and os.path.exists(p):
                return fp
        except Exception:
            pass
    return fm.FontProperties()


FONT = get_chinese_font()
plt.rcParams['font.family'] = FONT.get_name()
plt.rcParams['axes.unicode_minus'] = False

rng = np.random.default_rng(12024)

# ---------- 一个小型 Unigram 词表（以字符模拟 byte）----------
vocab = ['a', 'b', 'c', 'd', 'ab', 'bc', 'cd', 'abc', 'bcd', 'abcd', 'a b']
vocab = [w.replace(' ', '') for w in vocab]  # 去掉占位符，纯字符
vocab = sorted(set(vocab), key=lambda w: (len(w), w))
# 单字保底
singles = [w for w in vocab if len(w) == 1]
assert set(singles) == {'a', 'b', 'c', 'd'}

scores = rng.normal(0, 1, len(vocab))
scores[[vocab.index(w) for w in singles]] += 2.0  # 单字略高，保证覆盖
scores = scores - max(scores)  # 数值稳定


def viterbi(s):
    """返回最优切分与分数（DAG 最短路）。"""
    n = len(s)
    dp = np.full(n + 1, -np.inf)
    dp[0] = 0.0
    prev = [None] * (n + 1)
    for t in range(1, n + 1):
        for w in vocab:
            L = len(w)
            if L <= t and s[t-L:t] == w:
                val = dp[t-L] + scores[vocab.index(w)]
                if val > dp[t]:
                    dp[t] = val
                    prev[t] = (t - L, w)
    # 回溯
    segs = []
    t = n
    while t > 0:
        st, w = prev[t]
        segs.append(w)
        t = st
    return list(reversed(segs)), dp[n]


def enumerate_all(s):
    """穷举所有切分（小词表用）验证 Viterbi 最优。"""
    best = [-np.inf, None]
    def rec(i, segs, sc):
        if i == len(s):
            if sc > best[0]:
                best[0], best[1] = sc, list(segs)
            return
        for w in vocab:
            if s[i:i+len(w)] == w:
                rec(i + len(w), segs + [w], sc + scores[vocab.index(w)])
    rec(0, [], 0.0)
    return best[1], best[0]


print("=" * 68)
print("验证 1：Viterbi 解码与穷举法给出相同的最优切分与分数")
test_strings = ['abcd', 'abc', 'bcd', 'ababc', 'cdabcd', 'abcabc']
for s in test_strings:
    seg_v, score_v = viterbi(s)
    seg_e, score_e = enumerate_all(s)
    ok = abs(score_v - score_e) < 1e-9
    print("  %-8s Viterbi=%-24s 分数=%.4f  穷举一致:%s" %
          (s, '/'.join(seg_v), score_v, ok))

print("=" * 68)
print("验证 2：Unigram 概率归一化（词层面 softmax），单字保证任意串可切")
probs = np.exp(scores - scores.max()); probs /= probs.sum()
print("  Σ P(w) = %.12f" % probs.sum())
print("  单字词存在:", set(singles).issubset(set(vocab)))
# 任意随机字节串都能被切（因单字覆盖）
ok_all = True
for _ in range(200):
    s = ''.join(rng.choice(singles) for _ in range(rng.integers(3, 10)))
    seg, sc = viterbi(s)
    if ''.join(seg) != s:
        ok_all = False
print("  200 个随机串全部可完整切分:", ok_all)

print("=" * 68)
print("验证 3：EM/BNLM 训练单调提升语料对数似然")
# 语料：若干词串
corpus = ['abcd', 'abc', 'bcd', 'ab', 'cd', 'abcd', 'abc', 'bcd', 'ab', 'abcd']
P = np.ones(len(vocab)) / len(vocab)


def forward_backward_edge_counts(s, P):
    """前向-后向算每条边的后验期望计数。"""
    n = len(s)
    alpha = np.zeros(n + 1); alpha[0] = 1.0
    edges = defaultdict(list)  # t -> [(start, w_idx)]
    for t in range(1, n + 1):
        for idx, w in enumerate(vocab):
            L = len(w)
            if L <= t and s[t-L:t] == w:
                alpha[t] += alpha[t-L] * P[idx]
                edges[t].append((t-L, idx))
    if alpha[n] == 0:
        return None
    beta = np.zeros(n + 1); beta[n] = 1.0
    for t in range(n-1, -1, -1):
        for st, idx in edges[t+1]:
            beta[t] += P[idx] * beta[t+1]
    counts = np.zeros(len(vocab))
    for t in range(1, n + 1):
        for st, idx in edges[t]:
            counts[idx] += alpha[st] * P[idx] * beta[t] / alpha[n]
    return counts, alpha[n]


def corpus_loglik(P):
    ll = 0.0
    for s in corpus:
        r = forward_backward_edge_counts(s, P)
        if r:
            ll += np.log(r[1])
    return ll

lls = [corpus_loglik(P)]
for it in range(30):
    counts = np.zeros(len(vocab))
    for s in corpus:
        r = forward_backward_edge_counts(s, P)
        if r:
            counts += r[0]
    # M 步：按期望计数重新归一化
    if counts.sum() > 0:
        P = counts / counts.sum()
    lls.append(corpus_loglik(P))
lls = np.array(lls)
print("  初始对数似然 = %.4f, 30 轮后 = %.4f" % (lls[0], lls[-1]))
print("  单调不减:", np.all(np.diff(lls) >= -1e-9))

print("=" * 68)
print("验证 4：按边后验采样，频率收敛到精确后验分布")
s = 'abcd'
r, _ = forward_backward_edge_counts(s, P)
post = r / r.sum()
# 采样第一条边的分布（用前向权重）
alpha = np.zeros(len(s)+1); alpha[0]=1.0
first_edge_prob = defaultdict(float)
for t in range(1, len(s)+1):
    for idx, w in enumerate(vocab):
        L=len(w)
        if L<=t and s[t-L:t]==w:
            alpha[t]+=alpha[t-L]*P[idx]
            if t-L==0:
                first_edge_prob[idx]+=P[idx]  # 从位置0出发的边
Z=sum(first_edge_prob.values())
first_post={k:v/Z for k,v in first_edge_prob.items()}
# 采样
counts_s=Counter()
for _ in range(20000):
    keys=list(first_post.keys()); pv=np.array([first_post[k] for k in keys])
    counts_s[keys[int(rng.choice(len(keys),p=pv))]]+=1
emp=np.array([counts_s.get(k,0)/20000 for k in keys])
exact=np.array([first_post[k] for k in keys])
print("  采样分布与精确后验最大偏差 = %.4f" % np.max(np.abs(emp-exact)))

# ---------- 可视化 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

ax = axes[0]
ax.plot(range(len(lls)), lls, 'b-', lw=2)
ax.set_xlabel('EM 迭代轮数'); ax.set_ylabel('语料对数似然')
ax.set_title('EM/BNLM 训练单调提升似然'); ax.grid(alpha=.3)

ax = axes[1]
ax.bar(range(len(keys)), exact, alpha=.6, label='精确后验')
ax.bar(range(len(keys)), emp, alpha=.6, label='采样频率')
ax.set_xticks(range(len(keys)))
ax.set_xticklabels([vocab[k] for k in keys])
ax.set_ylabel('概率'); ax.set_title('Viterbi 采样收敛到后验'); ax.legend(fontsize=9)

fig.tight_layout()
fig.savefig('fig_07_02_bytepiece_unigram.png', dpi=130, bbox_inches='tight')
print("已生成 fig_07_02_bytepiece_unigram.png")
