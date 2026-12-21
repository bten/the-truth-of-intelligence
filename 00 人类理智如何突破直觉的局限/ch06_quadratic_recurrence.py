# -*- coding: utf-8 -*-
"""
第6章 前沿进展配套代码：二次非线性递推 a_{n+1}=a_n²+c 的取整通项
复现 archives/3064 的核心结论：对 a_{n+1}=a_n²+c（a0,c>0），存在常数 k 使
  x_n = ln a_n,  x_{n+1}=2x_n + ln(1+c/a_n²)
迭代并裂项求和得 x_n = 2^n·K − (尾项), 其中 K = x_0 + Σ 2^{-(i+1)} ln(1+c/a_i²)，
故 a_n = [k^{2^n}]（k=e^K，最近整数），与斐波那契 [αβ^n] 同类。
数值验证：计算 k，核对 a_n 等于 k^{2^n} 的最近整数。
"""
import os
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

a0, c = 1.0, 1.0
# 生成序列（用对数避免溢出）
N = 12
xs = [math.log(a0)]            # x_n = ln a_n
for n in range(N):
    a_n = math.exp(min(xs[-1], 700))   # 截断防溢出
    xs.append(2*xs[-1] + math.log1p(c/(a_n*a_n)) if a_n > 1e150 else 2*xs[-1])

# 计算常数 K = x_0 + Σ_{i≥0} 2^{-(i+1)} ln(1+c/a_i²)
# 用实际 a_i（数值可表示的范围内）
a_seq = [a0]
for _ in range(8):
    a_seq.append(a_seq[-1]**2 + c)
K = math.log(a0)
for i, ai in enumerate(a_seq):
    K += math.log1p(c/(ai*ai)) / (2**(i+1))
k = math.exp(K)
print("=" * 62)
print("a_{n+1}=a_n²+c (a0=%g, c=%g)：前 8 项" % (a0, c))
print("  ", [int(a) if a < 1e18 else '≈%.3g'%a for a in a_seq[:8]])
print("  常数 k = e^K = %.12f" % k)

# 验证 a_n ≈ k^{2^n}
print("=" * 62)
for n in range(1, 7):
    a_n = a_seq[n]
    pred_log = (2**n) * math.log(k)
    rel = abs(pred_log - math.log(a_n)) / math.log(a_n)
    print("  n=%d: ln a_n=%.6f, 2^n·ln k=%.6f, 相对差=%.2e" % (n, math.log(a_n), pred_log, rel))

# --- 可视化 ---
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
ns = list(range(len(a_seq)))
axes[0].semilogy(ns, a_seq, 'o-', color='tab:blue')
axes[0].set_xlabel('n'); axes[0].set_ylabel('a_n (log)'); axes[0].set_title('a_{n+1}=a_n²+1：指数的指数增长')

# x_n/2^n → ln k
ratios = [(2**n)*math.log(k) / math.log(a_n) for n in range(1, 7)]
axes[1].plot(range(1, 7), ratios, 'o-', color='tab:green')
axes[1].axhline(1, color='r', ls='--', lw=0.8, label='理论值 1')
axes[1].set_xlabel('n'); axes[1].set_ylabel('2^n·ln k / ln a_n'); axes[1].legend(fontsize=8)
axes[1].set_title('取整通项 a_n=[k^{2^n}] 的验证')

plt.tight_layout()
out = os.path.join(BASE_DIR, 'fig_00_06_quadratic_recurrence.png')
plt.savefig(out, dpi=130); plt.close()
print("图已保存:", out)
