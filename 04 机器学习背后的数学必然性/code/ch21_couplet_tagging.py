# -*- coding: utf-8 -*-
"""对联机器人 = 逐字序列标注：对齐先验、链式 CRF 与平仄硬约束的搜索账本。

对应小节：21.15 前沿进展：对联机器人——把生成问题折叠成逐字标注
运行：python ch21_couplet_tagging.py
"""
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

rng = np.random.default_rng(20190114)

# ---------------- 1. 小规模精确枚举：Viterbi 是否等于真 MAP ----------------
n, V = 4, 6
emit = rng.normal(size=(n, V))            # 发射分数 f(y_k; x)
trans = rng.normal(scale=0.5, size=(V, V))  # 转移分数 g(y_{k-1}, y_k)
tone = np.arange(V) % 2                     # 字的平仄：按编号奇偶分两类


def seq_score(y):
    s = emit[0, y[0]]
    for k in range(1, n):
        s += trans[y[k - 1], y[k]] + emit[k, y[k]]
    return s


def enumerate_best(mask=None):
    """mask[k, v] = -inf 表示第 k 位禁用标签 v；返回 (最优路径, 分数)。"""
    e = emit.copy() if mask is None else emit + mask
    best, best_s = None, -np.inf
    for y in np.ndindex(*([V] * n)):
        s = e[0, y[0]]
        for k in range(1, n):
            s += trans[y[k - 1], y[k]] + e[k, y[k]]
        if s > best_s:
            best, best_s = y, s
    return best, best_s


def viterbi(mask=None):
    e = emit.copy() if mask is None else emit + mask
    dp = e[0].copy()
    bp = np.zeros((n, V), dtype=int)
    for k in range(1, n):
        cand = dp[:, None] + trans
        bp[k] = np.argmax(cand, axis=0)
        dp = cand.max(axis=0) + e[k]
    path = [int(np.argmax(dp))]
    for k in range(n - 1, 0, -1):
        path.append(int(bp[k, path[-1]]))
    return tuple(reversed(path))


map_path, map_score = enumerate_best()
vit_path = viterbi()
ind_path = tuple(int(np.argmax(emit[k])) for k in range(n))

# 平仄约束：上联第 k 位的平仄为 upper_tone[k]，下联须"相对"，即取 1 - upper_tone[k]
upper_tone = rng.integers(0, 2, size=n)
mask = np.full((n, V), -np.inf)
for k in range(n):
    mask[k, tone == 1 - upper_tone[k]] = 0.0
cbest_path, cbest_score = enumerate_best(mask)
cvit_path = viterbi(mask)
# 合法序列数 = 每位 V/2 个候选的乘积
legal_count = (V // 2) ** n
total_count = V ** n

# ---------------- 2. 规模账本：V^n 与 nV^2 ----------------
V_big, n_big = 3000, 7
joint_count = float(V_big) ** n_big
vit_ops = n_big * V_big ** 2
cvit_ops = n_big * (V_big // 2) ** 2

# ---------------- 3. 独立 argmax 能满足平仄的概率 = 2^{-n} ----------------
mc_trials = 20000
ns = np.arange(2, 9)
mc_prob = []
for nn in ns:
    ok = 0
    for _ in range(mc_trials):
        e = rng.normal(size=(nn, V))
        y = np.argmax(e, axis=1)
        up = rng.integers(0, 2, size=nn)
        if np.all(tone[y] == (1 - up)):
            ok += 1
    mc_prob.append(ok / mc_trials)

# ---------------- 4. 门卷积：门控是两个概率的凸组合 ----------------
a = rng.normal(size=4000)
w1 = 1.0 / (1.0 + np.exp(-a))
w2 = 1.0 / (1.0 + np.exp(a))
gate_sum_err = float(np.max(np.abs(w1 + w2 - 1.0)))

print("=== 精确枚举（n=4, V=6）===")
print("MAP 路径", map_path, "分数 %.10f" % map_score)
print("Viterbi 路径", vit_path, "与枚举一致:", vit_path == map_path)
print("独立 argmax 路径", ind_path, "分数 %.10f" % seq_score(ind_path),
      "与 MAP 差 %.10f" % (map_score - seq_score(ind_path)))
print("未约束最优路径的平仄合法位 %d/%d" % (
    int(np.sum(tone[list(map_path)] == (1 - upper_tone))), n))
print("=== 平仄约束 ===")
print("合法序列 %d / %d = %.10f" % (legal_count, total_count, legal_count / total_count))
print("约束 MAP", cbest_path, "分数 %.10f" % cbest_score)
print("约束 Viterbi", cvit_path, "一致:", cvit_path == cbest_path)
print("约束后最优分数相对无约束损失 %.10f" % (map_score - cbest_score))
print("=== 搜索账本（V=%d, n=%d）===" % (V_big, n_big))
print("联合枚举 %.6e，Viterbi %.6e，约束 Viterbi %.6e" % (joint_count, vit_ops, cvit_ops))
print("压缩比 %.6e / %.6f" % (joint_count / vit_ops, vit_ops / cvit_ops))
print("=== 独立 argmax 的平仄合规率（%d 次蒙特卡洛）===" % mc_trials)
for nn, p in zip(ns, mc_prob):
    print("n=%d 实测 %.6f 理论 %.6f" % (nn, p, 2.0 ** (-nn)))
print("=== 门控恒等式 ===")
print("最大偏差 %.3e" % gate_sum_err)

# ---------------- 5. 作图 ----------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

ax = axes[0]
labels = ["$V^n$\n(联合枚举)", "$nV^2$\n(Viterbi)", "$n(V/2)^2$\n(平仄约束)"]
vals = [joint_count, vit_ops, cvit_ops]
bars = ax.bar(labels, vals, color=["#c44e52", "#4c72b0", "#55a868"])
ax.set_yscale("log")
ax.set_ylabel("基本运算次数（log）")
ax.set_title("搜索空间：联合枚举 vs 链式递推")
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v * 1.6, "%.2e" % v,
            ha="center", fontsize=9)

ax = axes[1]
scores = [map_score, seq_score(ind_path), cbest_score]
names = ["无约束 MAP", "独立 argmax", "平仄约束 MAP"]
bars = ax.bar(names, scores, color=["#4c72b0", "#c44e52", "#55a868"])
ax.set_ylabel("序列联合分数")
ax.set_title("逐位 argmax 不是序列最优，约束会改变最优解")
for b, v in zip(bars, scores):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.15, "%.3f" % v,
            ha="center", fontsize=9)
lo = min(scores) - 1.0
ax.set_ylim(lo, max(scores) + 0.8)

ax = axes[2]
ax.semilogy(ns, mc_prob, "o-", label="实测合规率")
ax.semilogy(ns, 2.0 ** (-ns), "s--", label="理论 $2^{-n}$")
ax.set_xlabel("下联字数 $n$")
ax.set_ylabel("整句平仄合规率")
ax.set_title("逐位独立 argmax 满足平仄的概率")
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_04_21_couplet_tagging.png", dpi=150)
print("图已保存：fig_04_21_couplet_tagging.png")
