# -*- coding: utf-8 -*-
"""
第2章 前沿进展配套代码：生成函数与整数分拆、集合划分与贝尔数
复现 archives/2942 与 2985：
1) 整数分拆母函数 Σp(n)x^n = ∏_{k≥1} 1/(1−x^k)；欧拉 pentagonal 递推算 p(n)。
2) 集合划分数（贝尔数）B(n)=Σ_{k} S(n,k)，第二类 Stirling 数 S(n,k)=S(n−1,k−1)+kS(n−1,k)，
   满足 Bell 三角。
数值验证：母函数展开系数 = 分拆数；Bell 三角递推与暴力枚举一致（小 n）。
"""
import os
import math
import itertools
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

N = 60
# --- 1) 分拆数：母函数展开（DP） ---
p = [0]*(N+1); p[0] = 1
for k in range(1, N+1):
    for n in range(k, N+1):
        p[n] += p[n-k]
print("=" * 62)
print("整数分拆数 p(n)（母函数 ∏1/(1−x^k) 的系数）:")
print("  ", "p(%d)=%d" % (10, p[10]), "p(20)=%d" % p[20], "p(30)=%d" % p[30], "p(50)=%d" % p[50])

# 欧拉五边形数递推验证
p_eul = [0]*(N+1); p_eul[0] = 1
for n in range(1, N+1):
    s = 0; k = 1
    while True:
        g1 = k*(3*k-1)//2
        if g1 > n: break
        s += (-1)**(k-1)*p_eul[n-g1]
        g2 = k*(3*k+1)//2
        if g2 <= n:
            s += (-1)**(k-1)*p_eul[n-g2]
        k += 1
    p_eul[n] = s
print("  欧拉五边形递推与 DP 一致：", p_eul == p)

# --- 2) 贝尔数：第二类 Stirling 数与 Bell 三角 ---
M = 13
S = [[0]*(M+1) for _ in range(M+1)]
S[0][0] = 1
for n in range(1, M+1):
    for k in range(1, n+1):
        S[n][k] = S[n-1][k-1] + k*S[n-1][k]
B = [sum(S[n][k] for k in range(n+1)) for n in range(M+1)]
print("=" * 62)
print("贝尔数 B(n)=ΣS(n,k):", B[1:9])

# 暴力枚举 n=4 的集合划分数（用集合划分的生成）
def bell_brute(n):
    elems = list(range(n))
    def partitions(seq):
        if not seq:
            yield []
            return
        first, rest = seq[0], seq[1:]
        for parts in partitions(rest):
            yield [[first]] + parts
            for i in range(len(parts)):
                yield parts[:i] + [[first]+parts[i]] + parts[i+1:]
    # 去重
    seen = set()
    for pt in partitions(elems):
        key = tuple(sorted(tuple(sorted(b)) for b in pt))
        seen.add(key)
    return len(seen)
print("  暴力枚举 B(4)=%d, B(5)=%d（与递推 %d/%d 对照）"
      % (bell_brute(4), bell_brute(5), B[4], B[5]))

# --- 可视化 ---
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
ns = list(range(1, N+1))
axes[0].semilogy(ns, p[1:], 'o-', color='tab:blue', ms=3)
axes[0].set_xlabel('n'); axes[0].set_ylabel('p(n) (log)'); axes[0].set_title('整数分拆数 p(n) 指数增长')

axes[1].semilogy(range(1, M+1), B[1:], 'o-', color='tab:green')
axes[1].set_xlabel('n'); axes[1].set_ylabel('B(n) (log)'); axes[1].set_title('贝尔数 B(n)：集合划分数')

plt.tight_layout()
out = os.path.join(BASE_DIR, 'fig_01_02_partition_bell.png')
plt.savefig(out, dpi=130); plt.close()
print("图已保存:", out)
