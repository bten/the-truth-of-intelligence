# -*- coding: utf-8 -*-
"""
Seq2Seq + 前缀树：把"检索"变成受约束解码

参考：苏剑林《Seq2Seq+前缀树：检索任务新范式（以KgCLUE为例）》
      https://spaces.ac.cn/archives/8802

设前缀树在状态 s 的合法后继集合为 A(s)，模型原始概率为 p。
约束解码把非法 token 的概率清零并重新归一化：
      p'_k = p_k * 1[k in A(s)] / sum_{j in A(s)} p_j .
于是
      * 非法 token 的总概率从 1 - sum_{A} p 降到恰好 0；
      * 剩余概率之和严格等于 1（误差 ~1e-16）；
      * 解码路径必然落在知识库中，溢出率从"接近 1"降为 0。

"前瞻"策略进一步用覆盖度增益 Δ(k)=LCS(P(k),Q)-LCS(P_<t,Q) 调整概率：
      p_k <- p_k^{1/(Δ(k)+1)} / Z ,
因为 p_k<1，开方会放大高收益 token 的概率。

运行：python ch03_prefix_tree.py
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

rng = np.random.default_rng(11)
out_dir = os.path.dirname(os.path.abspath(__file__))

KB = ["明月几时有", "明天会更好", "明天下雨", "明天下午开会",
      "明天下午放假", "明年见", "今夕是何年", "今天去哪里玩",
      "今天下午开会", "今天天气不错"]

# ----------------------------------------------------------------------
# 前缀树
# ----------------------------------------------------------------------
END = "<EOS>"
trie = {}
for s in KB:
    node = trie
    for ch in s:
        node = node.setdefault(ch, {})
    node[END] = {}

def node_count(t):
    return 1 + sum(node_count(v) for v in t.values())

def allowed(node):
    return list(node.keys())

# 一个"未约束"的字符级模型：全局字符频率 + 少量上下文噪声
chars = sorted({ch for s in KB for ch in s})
extra = list("春夏秋冬风雨雪云山水海天日月星光明暗大小高低好坏是非")
vocab = chars + [c for c in extra if c not in chars] + [END]
freq = {c: 1.0 for c in vocab}
for s in KB:
    for c in s:
        freq[c] += 2.0

def model_probs(prefix, temperature=1.0):
    logits = np.array([np.log(freq[c]) + 0.6 * rng.normal() for c in vocab])
    logits = logits / temperature
    logits -= logits.max()
    p = np.exp(logits)
    return p / p.sum()

def step(node, p):
    idx = [i for i, c in enumerate(vocab) if c in node]
    legal = [vocab[i] for i in idx]
    kept = p[idx]
    illegal_mass = 1.0 - kept.sum()
    q = kept / kept.sum() if kept.sum() > 0 else kept
    return legal, q, illegal_mass

def decode(question="", constrained=True, max_len=12, lookahead=False):
    node = trie
    out = ""
    masses = []
    for _ in range(max_len):
        p = model_probs(out)
        if constrained:
            legal, q, ill = step(node, p)
            masses.append(ill)
            if lookahead and len(legal) > 1:
                gains = np.array([
                    lcs_gain(out + c, question) - lcs_gain(out, question) for c in legal
                ])
                q = q ** (1.0 / (gains + 1.0))
                q = q / q.sum()
            c = legal[int(rng.choice(len(legal), p=q))]
        else:
            c = vocab[int(rng.choice(len(vocab), p=p))]
        if c == END:
            break
        out += c
        node = node.get(c, {})
        if not constrained and len(out) > max_len:
            break
    return out, masses

def lcs_gain(prefix, question):
    """最长公共子序列长度（覆盖度）"""
    a, b = prefix, question
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            dp[i][j] = (dp[i - 1][j - 1] + 1 if a[i - 1] == b[j - 1]
                        else max(dp[i - 1][j], dp[i][j - 1]))
    return dp[-1][-1]

# ----------------------------------------------------------------------
# 1) 溢出率
# ----------------------------------------------------------------------
R = 3000
free = [decode("明天", constrained=False)[0] for _ in range(R)]
cons = [decode("明天", constrained=True)[0] for _ in range(R)]
print("=== 解码结果是否落在知识库中（%d 次采样）===" % R)
print("无约束解码：在库率 %.2f%%（溢出率 %.2f%%）"
      % (100 * np.mean([s in KB for s in free]), 100 * (1 - np.mean([s in KB for s in free]))))
print("前缀树约束：在库率 %.2f%%" % (100 * np.mean([s in KB for s in cons])))

# 单步非法概率质量与归一化
p0 = model_probs("")
legal, q, ill = step(trie, p0)
print("\n=== 第一步的约束效果 ===")
print("合法候选 %d 个，非法概率质量 = %.4f（掩码后应为 0）" % (len(legal), ill))
print("掩码后合法概率和 = %.16f，非法概率质量 = 0" % q.sum())

# ----------------------------------------------------------------------
# 2) 前瞻策略
# ----------------------------------------------------------------------
question = "明天下午要不要开会"
p = model_probs("明天下午")
legal, q0, _ = step(trie["明"]["天"]["下"]["午"], p)
gains = np.array([lcs_gain("明天下午" + c, question) - lcs_gain("明天下午", question)
                  for c in legal])
q1 = q0 ** (1.0 / (gains + 1.0))
q1 = q1 / q1.sum()
print("\n=== 前瞻策略（问题：%s）===" % question)
for c, g, a, b in zip(legal, gains, q0, q1):
    print("候选 '%s'：覆盖增益 %d，概率 %.4f -> %.4f" % (c, g, a, b))
print("调整后概率和 = %.16f" % q1.sum())

# ----------------------------------------------------------------------
# 3) 存储
# ----------------------------------------------------------------------
nodes = node_count(trie)
d_vec = 256
dense_bytes = len(KB) * d_vec * 4
trie_bytes = nodes * 8
print("\n=== 存储对比 ===")
print("前缀树节点数 = %d（句子总字符数 %d），约 %.1f KB"
      % (nodes, sum(len(s) for s in KB), trie_bytes / 1024))
print("稠密句向量（%d 句 × %d 维 float32）= %.1f KB，前缀树约为其 %.2f%%"
      % (len(KB), d_vec, dense_bytes / 1024, 100 * trie_bytes / dense_bytes))

# ----------------------------------------------------------------------
# 4. 绘图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
axes[0].bar(["无约束", "前缀树约束"], [100 * (1 - np.mean([s in KB for s in free])),
                                       100 * (1 - np.mean([s in KB for s in cons]))],
            color=["#c53030", "#2f855a"])
axes[0].set_ylabel("溢出率 (%)")
axes[0].set_title("约束解码把非法输出概率清零")
axes[0].grid(alpha=0.3, axis="y")

x = np.arange(len(legal))
axes[1].bar(x - 0.2, q0, width=0.4, label="原始概率", color="#8c8c8c")
axes[1].bar(x + 0.2, q1, width=0.4, label="前瞻调整后", color="#2b6cb0")
axes[1].set_xticks(x)
axes[1].set_xticklabels(legal)
axes[1].set_ylabel("概率")
axes[1].set_title("p <- p^{1/(Δ+1)}：覆盖增益越大，概率被放大越多")
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3, axis="y")

plt.tight_layout()
fig_path = os.path.join(out_dir, "fig_07_03_prefix_tree.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close()
print("\n图已保存：fig_07_03_prefix_tree.png")
