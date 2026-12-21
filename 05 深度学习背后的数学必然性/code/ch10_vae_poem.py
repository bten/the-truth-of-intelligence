# -*- coding: utf-8 -*-
"""
用 CNN + VAE 作诗：离散定长字符序列上的重构与采样
（苏剑林《基于CNN和VAE的作诗机器人：随机成诗》 https://spaces.ac.cn/archives/5332）

文章的模型：字嵌入 -> 层叠一维 CNN 编码 -> 池化 -> 算均值方差 -> 重参数采样
-> 多个全连接层解码 -> 每个位置 softmax；损失是逐位置交叉熵 + KL。
本脚本保留这套结构的最小版本：用「整句字频 + 全局池化」代替 CNN
（卷积核覆盖整句、再平均池化，等价于一个 bag-of-characters 编码器），
解码器是 4 维隐变量到 L x V 的逐位置 softmax。训练语料由
6 个主题 x 4 种风格的可控生成过程合成，因此可以精确知道：
  - 重构率的天花板（每个位置 0.75）；
  - 采样出来的句子是否合法、有多少种。
运行：python ch10_vae_poem.py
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

rng = np.random.default_rng(5332)
out_dir = os.path.dirname(os.path.abspath(__file__))

# 词表：48 个主题字（6 主题 x 8 字）+ 8 个通用字
SIG = list("风月云山花水天春"
           "江秋雨夜舟灯客心"
           "归梦白青寒远长明"
           "松竹梅雪霜露烟霞"
           "波影声香草树莺啼"
           "酒诗书剑琴棋画茶")
COM = list("来去无有行望知闻")
VOCAB = SIG + COM
V = len(VOCAB)
K_TOPIC, K_STYLE, L = 6, 8, 8
DZ = 4


def generate(n):
    """6 主题 x 8 风格的定长句子：每位 75% 取主题字，25% 取风格通用字。"""
    topic = rng.integers(0, K_TOPIC, size=n)
    style = rng.integers(0, K_STYLE, size=n)
    seq = np.zeros((n, L), dtype=np.int64)
    good = rng.random((n, L)) < 0.75
    for i in range(n):
        k, m = topic[i], style[i]
        for t in range(L):
            if good[i, t]:
                seq[i, t] = 8 * k + (t + m) % 8
            else:
                seq[i, t] = 48 + m
    return seq


def onehot_bag(seq):
    n = len(seq)
    f = np.zeros((n, V))
    for t in range(L):
        f[np.arange(n), seq[:, t]] += 1.0
    return f / L


def is_valid(line):
    chars = set(line.tolist())
    for k in range(K_TOPIC):
        for m in range(K_STYLE):
            allowed = set(8 * k + j for j in range(8)) | {48 + m}
            if chars <= allowed:
                return True
    return False


def softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


SEQ = generate(6000)
SEQ_TR, SEQ_TE = SEQ[:5500], SEQ[5500:]
BAG_TR, BAG_TE = onehot_bag(SEQ_TR), onehot_bag(SEQ_TE)


def decode(Wd, bd, z):
    return (z @ Wd + bd).reshape(len(z), L, V)


def train(steps=4500, batch=256, lr=0.02, beta=0.2):
    g = np.random.default_rng(5332)
    Wm = g.normal(scale=0.3, size=(V, DZ)); bm = np.zeros(DZ)
    Wv = g.normal(scale=0.05, size=(V, DZ)); bv = np.zeros(DZ)
    Wd = g.normal(scale=0.5, size=(DZ, L * V)); bd = np.zeros(L * V)
    params = [Wm, bm, Wv, bv, Wd, bd]
    m1 = [np.zeros_like(p) for p in params]
    m2 = [np.zeros_like(p) for p in params]
    hist = {"step": [], "ce": [], "kl": []}
    t = 0
    for it in range(steps + 1):
        if it % 100 == 0:
            mu = BAG_TR @ Wm + bm
            lv = BAG_TR @ Wv + bv
            probs = softmax(decode(Wd, bd, mu))
            ce = -np.mean(np.log(probs[np.arange(len(SEQ_TR))[:, None],
                                        np.arange(L)[None, :], SEQ_TR]))
            kl = -0.5 * np.mean(np.sum(1 + lv - mu ** 2 - np.exp(lv), axis=1))
            hist["step"].append(it); hist["ce"].append(ce); hist["kl"].append(kl)
        if it == steps:
            break
        idx = g.integers(0, len(SEQ_TR), batch)
        seq = SEQ_TR[idx]
        mu = BAG_TR[idx] @ Wm + bm
        lv = BAG_TR[idx] @ Wv + bv
        s = np.exp(0.5 * lv)
        eps = g.normal(size=(batch, DZ))
        z = mu + s * eps
        probs = softmax(decode(Wd, bd, z))

        onehot = np.zeros((batch, L, V))
        onehot[np.arange(batch)[:, None], np.arange(L)[None, :], seq] = 1.0
        g_logits = (probs - onehot) / (batch * L)
        g_logits_flat = g_logits.reshape(batch, L * V)

        gWd = z.T @ g_logits_flat
        gbd = g_logits_flat.sum(axis=0)
        gz = g_logits_flat @ Wd.T
        gmu = gz + beta * mu / batch
        glv = gz * eps * 0.5 * s + beta * 0.5 * (np.exp(lv) - 1.0) / batch
        grads = [BAG_TR[idx].T @ gmu, gmu.sum(axis=0),
                 BAG_TR[idx].T @ glv, glv.sum(axis=0), gWd, gbd]

        t += 1
        for i, (p, gr) in enumerate(zip(params, grads)):
            m1[i] = 0.9 * m1[i] + 0.1 * gr
            m2[i] = 0.999 * m2[i] + 0.001 * gr ** 2
            p -= lr * (m1[i] / (1 - 0.9 ** t)) / (np.sqrt(m2[i] / (1 - 0.999 ** t)) + 1e-8)
    return params, hist


print("=== 训练字符级 VAE ===")
(Wm, bm, Wv, bv, Wd, bd), hist = train()
mu_te = BAG_TE @ Wm + bm
lv_te = BAG_TE @ Wv + bv
probs_te = softmax(decode(Wd, bd, mu_te))
pred = probs_te.argmax(axis=-1)
acc = np.mean(pred == SEQ_TE)
acc_pos = [np.mean(pred[:, t] == SEQ_TE[:, t]) for t in range(L)]
ce_te = -np.mean(np.log(probs_te[np.arange(len(SEQ_TE))[:, None],
                                 np.arange(L)[None, :], SEQ_TE]))
kl = -0.5 * np.mean(np.sum(1 + lv_te - mu_te ** 2 - np.exp(lv_te), axis=1))
print("重构：逐字准确率 %.4f（上限 0.75），逐位置范围 %.3f–%.3f"
      % (acc, min(acc_pos), max(acc_pos)))
print("测试集逐字交叉熵 %.4f nats，KL = %.4f nats" % (ce_te, kl))

n_s = 300
z_prior = rng.normal(size=(n_s, DZ))
lines_prior = decode(Wd, bd, z_prior).argmax(axis=-1)
uniq_prior = len({tuple(x) for x in lines_prior})
valid_prior = np.mean([is_valid(x) for x in lines_prior])

idx = rng.integers(0, len(SEQ_TE), n_s)
z_agg = mu_te[idx]
lines_agg = decode(Wd, bd, z_agg).argmax(axis=-1)
uniq_agg = len({tuple(x) for x in lines_agg})
valid_agg = np.mean([is_valid(x) for x in lines_agg])

print("先验采样：%d 条中不同句子 %d 条，合法率 %.4f" % (n_s, uniq_prior, valid_prior))
print("聚合后验采样：%d 条中不同句子 %d 条，合法率 %.4f" % (n_s, uniq_agg, valid_agg))
print("训练分布只有 48 条理想句子；先验采样得到 %d 条，说明连续 z 还生成了插值句"
      % uniq_prior)

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))

ax = axes[0]
ax.plot(hist["step"], hist["ce"], lw=2, color="#4C72B0", label="逐字交叉熵")
ax.set_xlabel("迭代步")
ax.set_ylabel("交叉熵（nats）", color="#4C72B0")
ax.tick_params(axis="y", colors="#4C72B0")
ax2 = ax.twinx()
ax2.plot(hist["step"], hist["kl"], lw=2, ls="--", color="#C44E52", label="KL")
ax2.set_ylabel("KL（nats）", color="#C44E52")
ax2.tick_params(axis="y", colors="#C44E52")
ax.set_title("重构下降，KL 稳定在有限值")
ax.grid(alpha=0.3)

ax = axes[1]
ax.bar(np.arange(1, L + 1), acc_pos, color="#55A868", alpha=0.85)
ax.axhline(0.75, color="black", ls="--", lw=1.2, label="生成过程上限 0.75")
ax.set_ylim(0, 1.0)
ax.set_xlabel("位置")
ax.set_ylabel("重构准确率")
ax.set_title("逐位置重构率：%.3f" % acc)
ax.legend(fontsize=8)
ax.grid(alpha=0.3, axis="y")

ax = axes[2]
ax.axis("off")
ax.set_title("从 $N(0,I)$ 采样并贪心解码", fontsize=11)
txt = []
for i in range(4):
    line = "".join(VOCAB[j] for j in lines_prior[i])
    txt.append("%d. %s   %s" % (i + 1, line, "合法" if is_valid(lines_prior[i]) else "不合"))
ax.text(0.02, 0.80, "\n".join(txt), fontsize=15, va="top", family="SimHei")
ax.text(0.02, 0.18, "不同句子 %d/%d\n合法率 %.2f" % (uniq_prior, n_s, valid_prior),
        fontsize=11, va="top")

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_05_10_vae_poem.png"),
            dpi=150, bbox_inches="tight")
print("\n图已保存：fig_05_10_vae_poem.png")
