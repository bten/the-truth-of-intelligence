# -*- coding: utf-8 -*-
"""句模板：有向无环图上的路径 + 投射性假设下的递归最优分解。

语料由少量"模板 + 占位符"生成。算法只用互信息建边（skip-gram 式跨词关联），
把句内 DAG 的每条路径抽成一个候选模板；解析时按
    score(span) = max_T [ log p(T) + sum_{hole} score(hole) ]
做区间动态规划。本脚本验证：DP 与不加记忆的暴力递归给出同一个最优分数，
并统计压缩比。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(23)

NOUNS = ["apple", "color", "beef", "egg", "pear", "banana"]
T1 = (None, "de", None, "is", "what", "ne")
T2 = (None, "can", None, "ma")
T3 = (None, "and", None)


def fill(tpl):
    out = []
    for t in tpl:
        if t is None:
            out.append(np.random.choice(NOUNS))
        else:
            out.append(t)
    return out


def gen_sentence():
    r = np.random.random()
    if r < 0.60:
        s = fill(T1)
        # 第二个占位符有概率换成一个嵌套的 "X and Y"
        if np.random.random() < 0.35:
            s = s[:2] + fill(T3) + s[3:]
        return s
    if r < 0.85:
        s = fill(T2)
        if np.random.random() < 0.30:
            s = fill(T3) + s[1:]
        return s
    return fill(T3)


N_SENT = 4000
corpus = [gen_sentence() for _ in range(N_SENT)]

# ---------- 1. 用互信息建 DAG 边 ----------
c1 = {}
c2 = {}
P_pairs = 0
for s in corpus:
    for t in s:
        c1[t] = c1.get(t, 0) + 1
    for i in range(len(s)):
        for j in range(i + 1, min(i + 4, len(s))):
            c2[(s[i], s[j])] = c2.get((s[i], s[j]), 0) + 1
            P_pairs += 1
C_tok = sum(c1.values())
row = {}
col = {}
for (a, b), c in c2.items():
    row[a] = row.get(a, 0) + c
    col[b] = col.get(b, 0) + c

MIN_COUNT = 20
MIN_MI = 0.02


def mi(a, b):
    if (a, b) not in c2:
        return -1e9
    pab = c2[(a, b)] / P_pairs
    pa = row[a] / P_pairs
    pb = col[b] / P_pairs
    return np.log(pab / (pa * pb))


edges = {(a, b) for (a, b), c in c2.items() if c >= MIN_COUNT and mi(a, b) > MIN_MI}

# ---------- 2. 枚举 DAG 上的路径，抽成模板 ----------
def paths_of(s):
    n = len(s)
    succ = [[j for j in range(i + 1, n) if (s[i], s[j]) in edges] for i in range(n)]
    out = []

    def dfs(i, acc):
        out.append(list(acc))
        for j in succ[i]:
            acc.append(j)
            dfs(j, acc)
            acc.pop()

    for i in range(n):
        dfs(i, [i])
    return out


def to_template(s, path):
    tpl = []
    if path[0] > 0:
        tpl.append(None)
    for k, idx in enumerate(path):
        if k > 0 and idx - path[k - 1] > 1:
            tpl.append(None)
        tpl.append(s[idx])
    if path[-1] < len(s) - 1:
        tpl.append(None)
    return tuple(tpl)


tpl_count = {}
for s in corpus:
    seen = set()
    for path in paths_of(s):
        tpl = to_template(s, path)
        if tpl not in seen:
            seen.add(tpl)
            tpl_count[tpl] = tpl_count.get(tpl, 0) + 1

templates = {t: c for t, c in tpl_count.items() if c >= 500}
# 只保留最常用的 12 个；同频时优先长模板（信息量更大）
templates = dict(sorted(templates.items(),
                        key=lambda kv: (-kv[1], -len(kv[0]),
                                        tuple("" if t is None else t for t in kv[0])))[:40])
total = sum(templates.values())
prob = {t: c / total for t, c in templates.items()}
top = sorted(templates.items(), key=lambda kv: -kv[1])[:10]

# ---------- 3. 区间 DP 解析 ----------
def match_splits(tpl, length):
    """枚举把长度 length 的区间按 tpl 的洞切开的所有方式。"""
    m = len(tpl)
    h = sum(1 for t in tpl if t is None)
    if h == 0:
        if length == m:
            yield []
        return
    free = length - (m - h)          # 分给 h 个洞的 token 数（每个 >=1）
    if free < h:
        return

    def rec(pos, left, acc):
        if pos == h:
            if left == 0:
                yield list(acc)
            return
        for take in range(1, left - (h - pos - 1) + 1):
            acc.append(take)
            yield from rec(pos + 1, left - take, acc)
            acc.pop()

    yield from rec(0, free, [])


def parse_score(s, i, j, memo, counter, use_memo=True):
    key = (i, j)
    counter[0] += 1
    if use_memo and key in memo:
        counter[1] += 1
        return memo[key]
    best = -1e18
    if i == j:
        best = np.log(c1[s[i]] / C_tok)     # 平凡模板：单个词
    L = j - i + 1
    for tpl, p in prob.items():
        if len(tpl) > L:
            continue
        for holes in match_splits(tpl, L):
            # 检查字面量位置
            pos = i
            hidx = 0
            ok = True
            spans = []
            for t in tpl:
                if t is None:
                    spans.append((pos, pos + holes[hidx] - 1))
                    pos += holes[hidx]
                    hidx += 1
                else:
                    if s[pos] != t:
                        ok = False
                        break
                    pos += 1
            if not ok or pos != j + 1:
                continue
            sc = np.log(p)
            for a, b in spans:
                sc += parse_score(s, a, b, memo, counter, use_memo)
            if sc > best:
                best = sc
    if use_memo:
        memo[key] = best
    return best


ex_sentence = T1
ex_sentence = list(ex_sentence)
ex_sentence[0], ex_sentence[2] = "apple", "color"
ex_sentence = ex_sentence[:2] + list(T3) + ex_sentence[3:]
ex_sentence[2], ex_sentence[4] = "color", "pear"

memo = {}
counter_dp = [0, 0]
score_dp = parse_score(ex_sentence, 0, len(ex_sentence) - 1, memo, counter_dp)
counter_brute = [0, 0]
score_brute = parse_score(ex_sentence, 0, len(ex_sentence) - 1, {}, counter_brute, use_memo=False)

# 不嵌套的句子，验证 DP 同样正确
plain = ["apple", "de", "color", "is", "what", "ne"]
memo2 = {}
s2 = parse_score(plain, 0, len(plain) - 1, memo2, [0, 0])
s2b = parse_score(plain, 0, len(plain) - 1, {}, [0, 0], use_memo=False)

# 模板频率图：把模板打印成可读串
def show(tpl):
    return " ".join("X" if t is None else t for t in tpl)


fig, axes = plt.subplots(1, 3, figsize=(14, 3.9))
axes[0].bar(range(len(top)), [c for _, c in top], color="#4c72b0")
axes[0].set_xticks(range(len(top)))
axes[0].set_xticklabels([show(t) for t, _ in top], rotation=70, fontsize=6)
axes[0].set_ylabel("frequency")
axes[0].set_title("top extracted templates")

words = sorted({t for s in corpus for t in s})
wid = {w: k for k, w in enumerate(words)}
M = np.zeros((len(words), len(words)))
for (a, b), c in c2.items():
    M[wid[a], wid[b]] = mi(a, b)
im = axes[1].imshow(M, cmap="RdBu_r", vmin=-1, vmax=1)
axes[1].set_xticks(range(len(words))); axes[1].set_xticklabels(words, rotation=70, fontsize=7)
axes[1].set_yticks(range(len(words))); axes[1].set_yticklabels(words, fontsize=7)
axes[1].set_title("pairwise MI (skip-gram edges)")
plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

axes[2].bar(["DP computed", "brute computed"],
            [counter_dp[0] - counter_dp[1], counter_brute[0] - counter_brute[1]],
            color=["#55a868", "#c44e52"])
axes[2].set_ylabel("recursive calls")
axes[2].set_title("same score, fewer calls")

plt.tight_layout()
plt.savefig("fig_04_16_template.png", dpi=150, bbox_inches="tight")
plt.close()

print("sentences =", N_SENT, " tokens =", C_tok, " distinct pairs =", len(c2))
print("DAG edges =", len(edges), " path templates =", len(tpl_count),
      " kept templates =", len(templates))
print("top-5 templates:")
for tpl, c in top[:5]:
    print("   ", show(tpl), c)
print("example sentence =", " ".join(ex_sentence))
print("DP score = %.10f, brute score = %.10f, |diff| = %.3e"
      % (score_dp, score_brute, abs(score_dp - score_brute)))
print("calls: DP = %d (computed %d, hits %d), brute = %d (computed %d), ratio = %.3f"
      % (counter_dp[0], counter_dp[0] - counter_dp[1], counter_dp[1],
         counter_brute[0], counter_brute[0] - counter_brute[1],
         (counter_brute[0] - counter_brute[1]) / max(1, counter_dp[0] - counter_dp[1])))
print("plain sentence: DP = %.10f, brute = %.10f, |diff| = %.3e"
      % (s2, s2b, abs(s2 - s2b)))
print("distinct sentences =", len({tuple(s) for s in corpus}), " vs templates =", len(templates))
