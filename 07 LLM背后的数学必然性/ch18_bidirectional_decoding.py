# -*- coding: utf-8 -*-
"""
seq2seq 双向解码：前向/后向条件概率的融合为什么不是一个概率模型
（苏剑林《seq2seq之双向解码》 https://spaces.ac.cn/archives/6877）

L2R 建模 p(y_t | y_<t)，R2L 建模 p(y_t | y_>t)。双向解码让每一端在预测 y_t 时
读取另一端的隐状态，于是第 t 步实际条件化成 p(y_t | y_<t, y_>t)。
把各步相乘得到的是伪似然 q(y)=∏_t p(y_t | y_≠t)，其归一化常数一般不为 1。
本脚本用可枚举的 Ising 序列核验：q/Z 与真实 p 的 TV 距离、teacher forcing
带来的"未来信息"熵差，以及双向 beam search 的 k^3 组合账本。

运行：python ch18_bidirectional_decoding.py
"""

import os
import itertools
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

out_dir = os.path.dirname(os.path.abspath(__file__))
M = 8


def ising_joint(m, beta=1.5, h=0.0):
    seqs = np.array(list(itertools.product([0, 1], repeat=m)))
    energy = beta * (seqs[:, :-1] * seqs[:, 1:]).sum(axis=1) + h * seqs.sum(axis=1)
    w = np.exp(energy - energy.max())
    return seqs, w / w.sum()


def cond_tables(p, seqs, t):
    """返回 (前缀表, 上下文表)，每项为 {key: (概率0, 概率1)} 与质量。"""
    pre_num, pre_den = {}, {}
    ctx_num, ctx_den = {}, {}
    for i, s in enumerate(seqs):
        pre = tuple(s[:t])
        ctx = pre + tuple(s[t + 1:])
        v = int(s[t])
        pre_num[(pre, v)] = pre_num.get((pre, v), 0.0) + p[i]
        pre_den[pre] = pre_den.get(pre, 0.0) + p[i]
        ctx_num[(ctx, v)] = ctx_num.get((ctx, v), 0.0) + p[i]
        ctx_den[ctx] = ctx_den.get(ctx, 0.0) + p[i]
    pre_tab = {k: (pre_num.get((k, 0), 0.0) / m, pre_num.get((k, 1), 0.0) / m)
               for k, m in pre_den.items()}
    ctx_tab = {k: (ctx_num.get((k, 0), 0.0) / m, ctx_num.get((k, 1), 0.0) / m)
               for k, m in ctx_den.items()}
    return pre_tab, pre_den, ctx_tab, ctx_den


def entropy(ps):
    ps = np.asarray(ps)
    ps = ps[ps > 0]
    return -np.sum(ps * np.log(ps))


print("=== 真实联合 vs 链式分解 vs 双向伪似然 ===")
seqs, p = ising_joint(M, beta=1.5)
pre_tabs, pre_mass, ctx_tabs, ctx_mass = zip(*[cond_tables(p, seqs, t) for t in range(M)])
chain = np.array([np.prod([pre_tabs[t][tuple(s[:t])][int(s[t])] for t in range(M)])
                  for s in seqs])
q = np.array([np.prod([ctx_tabs[t][tuple(s[:t]) + tuple(s[t + 1:])][int(s[t])]
                       for t in range(M)]) for s in seqs])
Zq = q.sum()
tv_chain = 0.5 * np.abs(chain - p).sum()
tv_pl = 0.5 * np.abs(q / Zq - p).sum()
print("链式分解 TV = %.3e（应为 0）" % tv_chain)
print("伪似然归一化常数 Z_q = %.6f" % Zq)
print("伪似然 q/Z_q 与 p 的 TV = %.6f" % tv_pl)
print("q/Z_q 总和 = %.6f" % (q / Zq).sum())

print("\n=== 2x2 手算例：p(00)=p(11)=0.4, p(01)=p(10)=0.1 ===")
p2 = {(0, 0): 0.4, (0, 1): 0.1, (1, 0): 0.1, (1, 1): 0.4}
q2 = {}
for y in p2:
    val = 1.0
    for t in [0, 1]:
        other = 1 - t
        num = p2[y]
        den = sum(p2[(v, y[other])] if t == 0 else p2[(y[other], v)] for v in [0, 1])
        val *= num / den
    q2[y] = val
Z2 = sum(q2.values())
print("各序列伪似然：%s" % {k: round(v, 4) for k, v in q2.items()})
print("Z_q = %.6f，归一化后 = %s" % (Z2, {k: round(v / Z2, 4) for k, v in q2.items()}))

print("\n=== teacher forcing 的“未来信息”：熵差 ===")


def entropy_gap(beta):
    seqs_b, p_b = ising_joint(M, beta=beta)
    H_chain, H_loo = [], []
    for t in range(M):
        pre_tab, pre_m, ctx_tab, ctx_m = cond_tables(p_b, seqs_b, t)
        hc = sum(mass * entropy(pre_tab[k]) for k, mass in pre_m.items())
        hl = sum(mass * entropy(ctx_tab[k]) for k, mass in ctx_m.items())
        H_chain.append(hc)
        H_loo.append(hl)
    return np.mean(H_chain), np.mean(H_loo)


gap_results = {}
for beta in [0.0, 0.8, 1.5, 2.5]:
    hc, hl = entropy_gap(beta)
    gap_results[beta] = (hc, hl)
    gap = hc - hl
    print("beta=%.1f：H(y_t|y_<t)=%.4f，H(y_t|y_<t,y_>t)=%.4f，熵差=%.4f nats（%.1f%%）"
          % (beta, hc, hl, gap, 100.0 * gap / hc if hc > 0 else 0.0))

print("\n=== 泄漏上界：直接读到 y_t 的通道 vs 合法的未来上下文 ===")
Hm = entropy([p[seqs[:, 0] == 0].sum(), p[seqs[:, 0] == 1].sum()])
hc, hl = gap_results[1.5]
print("beta=1.5：边缘熵 H(y_t)=%.4f，合法未来信息=%.4f（%.1f%%），直接标签通道上界=%.4f（%.1f%%）"
      % (Hm, hc - hl, 100.0 * (hc - hl) / Hm, Hm, 100.0))

print("\n=== 双向 beam search 的组合账本 ===")
for k in [1, 5, 10]:
    print("k=%2d：单向每步 k^2=%4d 个组合，双向每步 k^3=%5d 个，倍数 %.1f"
          % (k, k ** 2, k ** 3, k ** 3 / k ** 2))
for L in [5, 10, 20]:
    print("长度 L=%2d：单向总组合 %d，双向 %d（k=5）" % (L, 5 ** 2 * L, 5 ** 3 * L))

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))

ax = axes[0]
ax.bar(np.arange(len(p)), p, width=0.35, label="真实 p", color="#4C72B0")
ax.bar(np.arange(len(p)) + 0.35, q / Zq, width=0.35, label="伪似然 q/Z", color="#C44E52")
ax.set_xticks(np.arange(len(p)))
ax.set_xticklabels(["".join(map(str, s)) for s in seqs], rotation=90, fontsize=5)
ax.set_ylabel("概率")
ax.set_title("伪似然不是真实联合")
ax.legend()
ax.grid(alpha=0.3, axis="y")

ax = axes[1]
betas = [0.0, 0.8, 1.5, 2.5]
gaps = [gap_results[b][0] - gap_results[b][1] for b in betas]
ax.plot(betas, gaps, "o-", color="#55A868")
ax.set_xlabel(r"耦合强度 $\beta$")
ax.set_ylabel("熵差 (nats)")
ax.set_title("未来信息随序列相关性增长")
ax.grid(alpha=0.3)

ax = axes[2]
ks = np.array([1, 2, 5, 10, 20])
ax.plot(ks, ks ** 2, "o-", label="单向 $k^2$", color="#4C72B0")
ax.plot(ks, ks ** 3, "s-", label="双向 $k^3$", color="#C44E52")
ax.set_yscale("log")
ax.set_xlabel("beam 宽度 k")
ax.set_ylabel("每步组合数")
ax.set_title("双向 beam search 多一个 $k$ 因子")
ax.legend()
ax.grid(alpha=0.3, which="both")

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_07_18_bidirectional_decoding.png"), dpi=150)
print("\n图已保存：fig_07_18_bidirectional_decoding.png")
