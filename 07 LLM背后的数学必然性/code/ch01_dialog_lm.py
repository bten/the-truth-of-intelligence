# -*- coding: utf-8 -*-
"""DialoGPT：把多轮对话压成一条条件概率链，为什么反而更省。

给定历史 h=(u_1,...,u_t)，回复 r 的生成模型就是
    p_theta(r|h)=prod_j p_theta(r_j | h, r_<j).
把整段对话用 [SEP] 拼成一条序列 s=[u_1,SEP,u_2,SEP,...,u_T]，
因果 LM 的损失
    L = -sum_k log p_theta(s_k | s_<k)
一次前向就覆盖了所有轮次的回复 token；而 Seq2Seq 每轮只能训练一句，
一个 T 轮对话要拆成 T-1 个样本、T-1 次前向。

本脚本用合成语料核对三件事：
  1) 拼接 LM 与逐轮 Seq2Seq 的损失在数学上是同一个和，但前向次数是 1 对 T-1；
  2) 多轮历史长度无上界，绝对位置编码的 512 上限会被多轮对话顶穿；
  3) 说话人角色是一个独立的奇偶位：没有 segment id 时，
     给定轮次奇偶性后“下一句谁来说”仍各半，贝叶斯准确率只能是 0.5。

运行：python ch01_dialog_lm.py
"""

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

rng = np.random.default_rng(7718)

# ---------------- 1) 合成多轮对话语料 ----------------
D = 2000
turns = 1 + rng.poisson(9.0, size=D)          # 平均 10 轮
turns = np.clip(turns, 1, 30)
lengths = 1 + rng.poisson(39.0, size=(D, turns.max()))
lengths = np.clip(lengths, 1, 120)

total_tokens = 0
reply_tokens = 0
passes_seq2seq = 0
concat_len = []
reply_per_dialog = []
for i in range(D):
    T = turns[i]
    L = lengths[i, :T]
    total = L.sum() + (T - 1)          # [SEP] 占一个 token
    concat_len.append(total)
    total_tokens += total
    if T >= 2:
        reply = L[1:].sum()
        passes_seq2seq += T - 1
        reply_tokens += reply
        reply_per_dialog.append(reply)
    else:
        reply_per_dialog.append(0)

concat_len = np.array(concat_len)
reply_per_dialog = np.array(reply_per_dialog)
mean_T = turns.mean()
print("[语料] D=%d，平均轮次=%.3f，总 token=%d，回复 token=%d"
      % (D, mean_T, total_tokens, reply_tokens))
print("[语料] 拼接长度：均值=%.2f，90 分位=%.1f，最大=%d"
      % (concat_len.mean(), np.percentile(concat_len, 90), concat_len.max()))

# ---------------- 2) 前向次数与每次监督的 token 数 ----------------
print("[训练] 拼接 LM：每对话 1 次前向；Seq2Seq：平均 %.3f 次/对话，总 %d 次"
      % (mean_T - 1, passes_seq2seq))
print("[训练] 每次前向监督 token：拼接(全部)=%.2f；拼接(只算回复)=%.2f；"
      "Seq2Seq 每轮=%.2f"
      % (total_tokens / D, reply_tokens / D, reply_tokens / passes_seq2seq))
print("[训练] 单次前向的回复监督量比值 拼接/Seq2Seq=%.3f"
      % ((reply_tokens / D) / (reply_tokens / passes_seq2seq)))
print("[训练] 若只看回复 token，前向次数比 1:%.3f" % (passes_seq2seq / D))

# ---------------- 3) 长度：绝对位置编码的 512 上限 ----------------
frac_over_512 = np.mean(concat_len > 512)
frac_over_1024 = np.mean(concat_len > 1024)
print("[长度] P(拼接长度>512)=%.4f，P(>1024)=%.4f" % (frac_over_512, frac_over_1024))
print("[长度] 轮次<=5 与 >=15 的 P(>512)：%.4f 与 %.4f"
      % (np.mean(concat_len[turns <= 5] > 512),
         np.mean(concat_len[turns >= 15] > 512)))

# ---------------- 4) 角色位：没有 segment id 就只剩 0.5 ----------------
# 起始说话人 s~Bernoulli(0.5)，第 t 轮由 s xor (t mod 2) 决定；
# 不给 s（无 segment id）时，给定轮次奇偶性 p，标签 y 仍各半。
N = 20000
s = rng.integers(0, 2, size=N)
p = rng.integers(0, 2, size=N)          # 轮次奇偶性（位置可提供）
y = s ^ p                                # 下一句的说话人
# 无 s：按 p 分组，取多数类
acc_no_role = 0.0
for v in (0, 1):
    yy = y[p == v]
    acc_no_role += max(np.mean(yy == 0), np.mean(yy == 1)) * len(yy) / N
# 有 s：完全确定
acc_role = np.mean((s ^ p) == y)
print("[角色] 无 segment id 的贝叶斯准确率=%.4f；有角色位=%.4f"
      % (acc_no_role, acc_role))

# ---------------- 5) 文章报告的 2.83 nats/token 换算 ----------------
loss = 2.83
print("[换算] loss=%.2f nats/token -> perplexity=%.3f，bits/token=%.4f"
      % (loss, np.exp(loss), loss / np.log(2.0)))

# ---------------- 作图 ----------------
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))

ax = axes[0]
ax.hist(concat_len, bins=50, color="tab:blue", alpha=0.75)
ax.axvline(512, color="tab:red", ls="--", lw=2, label="absolute PE limit 512")
ax.set_xlabel("concatenated dialogue length")
ax.set_ylabel("count")
ax.set_title("(a) multi-turn history has no fixed length")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

ax = axes[1]
Ts = np.arange(1, 21)
ax.plot(Ts, Ts - 1, "o-", label="Seq2Seq forward passes")
ax.plot(Ts, np.ones_like(Ts), "s-", label="concatenated causal LM")
ax.set_xlabel("dialogue turns $T$"); ax.set_ylabel("passes per dialogue")
ax.set_title("(b) one pass vs $T-1$ passes")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

ax = axes[2]
names = ["no segment id", "with role bit"]
vals = [acc_no_role, acc_role]
bars = ax.bar(names, vals, color=["tab:gray", "tab:green"], width=0.5)
ax.set_ylim(0, 1.08); ax.set_ylabel("Bayes accuracy of next speaker")
ax.set_title("(c) role id is the missing parity bit")
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.02, "%.4f" % v,
            ha="center", fontsize=10)
ax.grid(alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig("fig_07_01_dialog_lm.png", dpi=150, bbox_inches="tight")
plt.close()
print("图片已保存: fig_07_01_dialog_lm.png")
