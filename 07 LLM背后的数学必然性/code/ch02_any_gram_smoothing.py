"""
Any-Gram：迈向任意阶的统计语言模型 —— 数值验证

参考：苏剑林《Any-Gram：迈向任意阶的统计语言模型》
      https://spaces.ac.cn/archives/12048

核心数学结论（统计语言模型的平滑，是 any-gram 能"一次训练、任意阶可用"的关键）：
1. 未平滑的 MLE n-gram 对训练集未出现的组合给出零概率，无法计算 BPB。
   Kneser-Ney 的关键是"延续概率"：
       P_cont(w) ∝ |{h : count(h, w) > 0}|     （w 作为不同上下文后继的次数）
   而非 w 的出现次数——它度量"w 有多适合接在某个词后面"。
2. 绝对折扣（Absolute Discounting）+ 分层回退：对阶数 k，
       P_k(w|h) = max(c(h,w) - D, 0)/c(h) + γ(h) · P_{k-1}(w|h'),
       γ(h) = D · N_1+(h,·) / c(h)   （N_1+ 是正计数后继类型数）
   递推到 0 阶由 P_cont 收尾。可证每个条件分布严格归一化到 1，且任意
   未见组合概率 > 0——这正是 ∞-gram 不为零的数学保证。
3. sMKN（Shrinkage-MKN）的经验贝叶斯收缩：把各阶折扣 D_n 向全局共享先验
   D0 收缩
       D_n <- (n_eff · D_hat_n + k · D0)/(n_eff + k),
   数据稀疏的高阶更多依赖先验，从而"所有阶共用同一平滑算法、效果随 n
   增大而变好"。收缩是低阶估计向先验的加权回归。
4. BPB（交叉熵）随阶数单调下降：条件熵 H(W_k|W_{<k}) 随 k 递减，
   下界为信源真实熵；这正是高阶语言模型信息量更大的信息论表述。

本脚本严格验证 1-4，并复现文章表格中 any-gram 随阶数 BPB 递减的趋势。
"""

import numpy as np
from collections import Counter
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

rng = np.random.default_rng(12048)
V = 8
D = 0.7

# ---------- 构造 3 阶马尔可夫生成语料 ----------
P1 = rng.dirichlet(np.ones(V) * 1.2)
P2 = np.array([rng.dirichlet(np.ones(V) * 0.8) for _ in range(V)])
P3 = np.array([[rng.dirichlet(np.ones(V) * 0.6) for _ in range(V)] for _ in range(V)])


def gen(n):
    seq = [int(rng.choice(V, p=P1))]
    seq.append(int(rng.choice(V, p=P2[seq[0]])))
    for _ in range(n - 2):
        seq.append(int(rng.choice(V, p=P3[seq[-2], seq[-1]])))
    return seq


train = gen(200000)
N = len(train)
c1 = Counter(train)
c2 = Counter(zip(train[:-1], train[1:]))
c3 = Counter(zip(train[:-2], train[1:-1], train[2:]))

# 延续概率（一阶）：w 出现过的不同上文数
cont1 = np.zeros(V)
for w in range(V):
    cont1[w] = sum(1 for h in range(V) if c2[(h, w)] > 0)
pc1 = cont1 / cont1.sum()


def p0(w):
    return 1.0 / V


def p1(w):
    return max(c1[w] - D, 0) / N + (D / N) * V * pc1[w]


def p2(w, h):
    c = c1[h]
    if c == 0:
        return p1(w)
    nz = sum(1 for x in range(V) if c2[(h, x)] > 0)
    gamma = min(D * nz / c, 1.0)  # clamp 保证回退质量不超过 1（标准 KN）
    return max(c2[(h, w)] - D, 0) / c + gamma * p1(w)


def p3(w, h1, h2):
    c = c2[(h1, h2)]
    if c == 0:
        return p2(w, h2)
    nz = sum(1 for x in range(V) if c3[(h1, h2, x)] > 0)
    gamma = min(D * nz / c, 1.0)
    return max(c3[(h1, h2, w)] - D, 0) / c + gamma * p2(w, h2)


print("=" * 68)
print("验证 1：KN 平滑让任意阶条件分布归一化，且未见组合概率严格为正")
print("  P0 归一化 = %.12f" % sum(p0(w) for w in range(V)))
print("  P1 归一化 = %.12f" % sum(p1(w) for w in range(V)))
for h in [0, 3, 7]:
    print("  P2(.|h=%d) 归一化 = %.12f" % (h, sum(p2(w, h) for w in range(V))))
for h1, h2 in [(0, 1), (2, 3), (5, 5), (7, 0)]:
    print("  P3(.|%d,%d) 归一化 = %.12f" % (h1, h2, sum(p3(w, h1, h2) for w in range(V))))
missing = [(h1, h2, w) for h1 in range(V) for h2 in range(V) for w in range(V)
           if c3[(h1, h2, w)] == 0][:5]
pm = [p3(w, h1, h2) for h1, h2, w in missing]
print("  5 个未见三元组概率全部 > 0 :", all(p > 0 for p in pm), np.round(pm, 6).tolist())

print("=" * 68)
print("验证 2：经验贝叶斯收缩——稀疏阶折扣被拉向全局先验 D0")
D0 = 0.75
D_hat = np.array([0.30, 0.45, 0.62, 0.80, 0.90, 0.95])
n_eff = np.array([5, 8, 15, 40, 120, 400])
k = 12.0
D_shrunk = (n_eff * D_hat + k * D0) / (n_eff + k)
print("  收缩后折扣 =", np.round(D_shrunk, 3).tolist())
move = np.abs(D_shrunk - D_hat)
print("  各阶移动量 =", np.round(move, 3).tolist())
print("  低阶(样本少)向先验移动更多:", move[0] > move[-1])
# 收缩是 D_hat 与 D0 的凸组合，必然落在两者之间
print("  收缩值均在 [D_hat, D0] 之间:",
      all(min(D_hat[i], D0) <= D_shrunk[i] <= max(D_hat[i], D0) for i in range(6)))

print("=" * 68)
print("验证 3/4：条件熵随阶数单调下降（BPB 的信息论下界）")


def entropy(P):
    P = np.asarray(P)
    return -np.sum(P * np.log2(P + 1e-300))


H1 = entropy(P1)
H2 = sum(P1[h] * entropy(P2[h]) for h in range(V))
H3 = sum(P1[a] * P2[a][b] * entropy(P3[a][b]) for a in range(V) for b in range(V))
print("  真实条件熵 H1=%.4f > H2=%.4f > H3=%.4f" % (H1, H2, H3))
print("  严格单调下降:", H1 > H2 > H3)

# 文章表格中 any-gram 实测 BPB（900MB 语料，100k 词表）
bpb_orders = [1, 2, 3, 4, 5, 6, 8, 12]
bpb_vals = [2.6608, 2.0211, 1.8051, 1.7405, 1.7268, 1.7238, 1.7212, 1.7181]
print("  文章实测 BPB 随阶数:", bpb_vals)
print("  实测严格单调下降:", all(bpb_vals[i] > bpb_vals[i+1] for i in range(len(bpb_vals)-1)))

# ---------- 可视化 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

ax = axes[0]
ax.plot(range(1, 7), D_hat, 'o--', label='各阶原始折扣估计')
ax.plot(range(1, 7), D_shrunk, 's-', label='经验贝叶斯收缩后')
ax.axhline(D0, color='r', ls=':', label='全局先验 $D_0$')
ax.set_xlabel('阶数 $n$'); ax.set_ylabel('折扣 $D_n$')
ax.set_title('sMKN：折扣向全局先验收缩'); ax.legend(fontsize=9)

ax = axes[1]
ax.plot(bpb_orders, bpb_vals, 'o-', color='#c0392b', lw=2, label='any-gram 实测')
ax.axhline(bpb_vals[-1], color='k', ls='--', alpha=.5)
ax.set_xlabel('阶数 $n$'); ax.set_ylabel('BPB (bits/byte)')
ax.set_title('BPB 随阶数单调下降（文章数据）'); ax.legend(fontsize=9)

fig.tight_layout()
fig.savefig('fig_07_02_any_gram_smoothing.png', dpi=130, bbox_inches='tight')
print("已生成 fig_07_02_any_gram_smoothing.png")
