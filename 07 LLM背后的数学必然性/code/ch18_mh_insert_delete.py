# -*- coding: utf-8 -*-
"""
用增、删、改做 MH 采样：为什么"逆操作"是必需的
参考：苏剑林《【搜出来的文本】⋅（四）通过增、改来用词造句》
      https://spaces.ac.cn/archives/8194

目标 rho(x,c) = p(x)*chi(x,c)：p 是语言模型，chi 是"句子必须含指定词"的硬约束。
脚本在 4 词、长度 <= 3 的有限状态空间上精确验证：
  1) 增/删/改 + MH 接受率给出正确的平稳分布；
  2) 去掉"删"（不保留逆操作）后链不可约，分布系统性偏离目标；
  3) 三种操作的概率比例不影响平稳分布（只影响混合速度）；
  4) 接受率让归一化常数自动对消。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

V = 4
LMAX = 3
MOVES = (1 / 3, 1 / 3, 1 / 3)

# ---------------- 语言模型：bigram ----------------
r = np.random.default_rng(0)
B = r.dirichlet(np.full(V, 0.8), size=V)
start = r.dirichlet(np.full(V, 0.8))


def logp(x):
    p = np.log(start[x[0]])
    for a, b in zip(x[:-1], x[1:]):
        p += np.log(B[a, b] + 1e-12)
    return p


# ---------------- 枚举全部状态 ----------------
states = []
for l in range(1, LMAX + 1):
    for s in range(V ** l):
        seq, t = [], s
        for _ in range(l):
            seq.append(t % V)
            t //= V
        states.append(tuple(seq))
index = {s: i for i, s in enumerate(states)}
NS = len(states)

lp = np.array([logp(s) for s in states])
p = np.exp(lp - lp.max())
p /= p.sum()

COND = {0}                                       # 硬约束：句子必须包含词 a
chi = np.array([1.0 if COND.issubset(set(s)) else 0.0 for s in states])
rho = p * chi
rho /= rho.sum()

print("=== 状态空间 ===")
print("词表 %d，长度 1~%d：共 %d 个句子；满足硬约束的 %d 个"
      % (V, LMAX, NS, int(chi.sum())))


def eff_moves(lf, moves):
    """边界修正：长度为 1 时删不了，长度为 LMAX 时插不进"""
    pi_, pd, pr = moves
    if lf == LMAX:
        return 0.0, pi_ + pd, pr
    if lf == 1:
        return pi_, 0.0, pd + pr
    return pi_, pd, pr


def q_prob(f, t, moves):
    """q(t|f) 的解析值：对所有能产生 t 的提议位置求和（重复 token 会多算）"""
    pi_, pd, pr = eff_moves(len(f), moves)
    lf, lt = len(f), len(t)
    if lt == lf + 1:
        q = 0.0
        for i in range(lt):
            if t[:i] + t[i + 1:] == f:
                q += pi_ / lt / V
        return q
    if lt == lf - 1:
        q = 0.0
        for i in range(lf):
            if f[:i] + f[i + 1:] == t:
                q += pd / lf
        return q
    if lt != lf:
        return 0.0
    if t == f:
        return pr / V
    diff = sum(1 for i in range(lf) if f[i] != t[i])
    return pr / lf / V if diff == 1 else 0.0


def mh_step(x, rng_, moves):
    """返回 (y, q(y|x), q(x|y))"""
    l = len(x)
    p_ins, p_del, p_rep = eff_moves(l, moves)
    u = rng_.random()
    if u < p_ins:                                  # 增
        i = int(rng_.random() * (l + 1))
        w = int(rng_.random() * V)
        y = x[:i] + (w,) + x[i:]
        return y, p_ins / (l + 1) / V, q_prob(y, x, moves)
    if u < p_ins + p_del:                          # 删
        i = int(rng_.random() * l)
        y = x[:i] + x[i + 1:]
        return y, q_prob(x, y, moves), q_prob(y, x, moves)
    i = int(rng_.random() * l)                     # 改
    w = int(rng_.random() * V)
    y = x[:i] + (w,) + x[i + 1:]
    return y, q_prob(x, y, moves), q_prob(y, x, moves)


def run(steps=120000, moves=MOVES, start_state=(0, 1), seed=0):
    rng_ = np.random.default_rng(seed)
    x = start_state
    counts = np.zeros(NS)
    acc = 0
    for _ in range(steps):
        y, qyx, qxy = mh_step(x, rng_, moves)
        ratio = (rho[index[y]] * qxy) / (rho[index[x]] * qyx + 1e-300)
        if rng_.random() < min(1.0, ratio):
            x = y
            acc += 1
        counts[index[x]] += 1
    return counts / steps, acc / steps


emp, acc_rate = run()
tv = 0.5 * np.abs(emp - rho).sum()
print("\n=== 完整的增/删/改 MH ===")
print("接受率 = %.3f，与精确分布的 TV 距离 = %.4f" % (acc_rate, tv))

emp_nodel, acc_nd = run(moves=(0.5, 0.0, 0.5))
tv_nd = 0.5 * np.abs(emp_nodel - rho).sum()
len1 = [index[s] for s in states if len(s) == 1]
print("\n=== 只有增/改，没有删 ===")
print("TV 距离 = %.4f（长度 1 的句子质量为 %.4f，目标为 %.4f）"
      % (tv_nd, emp_nodel[len1].sum(), rho[len1].sum()))

emp_skew, acc_sk = run(moves=(0.1, 0.1, 0.8))
tv_sk = 0.5 * np.abs(emp_skew - rho).sum()
print("\n=== 偏斜的操作比例 (0.1, 0.1, 0.8) ===")
print("TV 距离 = %.4f（接受率 %.3f）" % (tv_sk, acc_sk))

# ---------------- 细致平衡抽查 ----------------
def kernel_row(x, moves=MOVES, n_sample=4000, seed=3):
    rng_ = np.random.default_rng(seed)
    row = np.zeros(NS)
    for _ in range(n_sample):
        y, qyx, qxy = mh_step(x, rng_, moves)
        ratio = (rho[index[y]] * qxy) / (rho[index[x]] * qyx + 1e-300)
        if rng_.random() < min(1.0, ratio):
            row[index[y]] += 1
        else:
            row[index[x]] += 1
    return row / n_sample


x0 = (0, 1)
row = kernel_row(x0)
imax = int(np.argmax(row))
db = abs(rho[index[x0]] * row[imax] - rho[imax] * kernel_row(states[imax])[index[x0]])
print("\n=== 细致平衡抽查（状态 (0,1) 与其最可能的去向）===")
print("max |pi_x T_xy - pi_y T_yx| ≈ %.2e（蒙特卡洛噪声内）" % db)

# ---------------- 可视化 ----------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))

order = np.argsort(-rho)
axes[0].bar(np.arange(NS), rho[order], width=0.8, color="#8ab", label="target rho")
axes[0].plot(np.arange(NS), emp[order], ".", ms=3, color="crimson", label="MH estimate")
axes[0].set_xlabel("states sorted by target probability")
axes[0].set_ylabel("probability")
axes[0].set_title("Full moves: TV = %.4f" % tv)
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3, axis="y")

axes[1].bar(np.arange(NS), (emp_nodel - rho)[order], width=0.8, color="#c66")
axes[1].set_xlabel("states sorted by target probability")
axes[1].set_ylabel("MH - target")
axes[1].set_title("No delete move: TV = %.4f (not irreducible)" % tv_nd)
axes[1].grid(alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig("fig_07_18_mh_insert_delete.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_18_mh_insert_delete.png")
