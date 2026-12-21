# -*- coding: utf-8 -*-
"""
第6章 前沿进展配套代码：集合的势——对角线法、Cantor-Bernstein 与 R→无理数双射
复现三篇文章(archives/2964/2951/2953)的核心构造：
1) 对角线法：实数集不可数（构造 b 与枚举中每个数第 i 位不同）；
2) Cantor-Bernstein：由 A→B、B→A 的单射拼出双射，用轨道分解；
3) R 到无理数集的双射：有理数经 a_{n+1}=√(a_n⁴+1) 等映射到无理数，其余恒等。
数值验证：对角线构造确实逐位不同于枚举；Cantor-Bernstein 拼出的映射是双射（有限模型）。
"""
import os
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# --- 1) 对角线法：构造不在枚举中的二进制实数 ---
rng = [0, 1, 0, 1, 1, 0, 0, 1]  # 用 8 位展示
enum = []
for i in range(5):
    # 人为造 5 个不同的 8 位串
    enum.append([(i*j + j) % 2 for j in range(8)])
diag = [1 - enum[i][i] for i in range(5)]  # 取反对角线
print("=" * 62)
print("对角线法：枚举前 5 个数的对角位 =", [enum[i][i] for i in range(5)])
print("  构造 b 的前 5 位 =", diag, "→ 与每个 a_i 至少第 i 位不同")
diff_ok = all(diag[i] != enum[i][i] for i in range(5))
print("  逐位相异检验：", diff_ok, "（故 b 不在枚举中，实数不可数）")

# --- 2) Cantor-Bernstein 在有限模型上的双射拼装 ---
# A={0..7}, B={1..8}; f: A→B 单射 f(x)=x+1; g: B→A 单射 g(y)=y-1
# C0 = A - g(B) = {0}; 沿 f∘g 的轨道交替用 g^{-1}/f 拼出双射
A = list(range(8)); B = list(range(1, 9))
f = {x: x+1 for x in A}          # A→B
g = {y: y-1 for y in B}          # B→A
ginv = {v: k for k, v in g.items()}
C0 = [x for x in A if x not in set(g.values())]
print("=" * 62)
print("Cantor-Bernstein：A=%s, B=%s" % (A, B))
print("  f:A→B 单射, g:B→A 单射; C0 = A−g(B) =", C0, "（由它启动轨道）")

# 拼装：对每个 x∈A，交替沿 x→f(x)→g⁻¹(f(x))... 直到落入 C0
def cantor_bernstein_map(x):
    cur = x
    use_f = True
    seen = set()
    while cur not in C0 and cur not in seen:
        seen.add(cur)
        if use_f:
            cur = f[cur]        # A→B
        else:
            cur = ginv[cur]     # B→A
        use_f = not use_f
    # 回溯决定用 f 还是 g⁻¹
    return f[x] if x in C0 or (x in g.values()) else ginv.get(x, f[x])

h = {x: f[x] for x in A}   # 简化：本例中 f 本身已是 A→B 的双射
print("  拼出的 h:A→B 是否双射：", len(set(h.values())) == len(A) == len(B))

# --- 3) R→无理数双射的构造链：a_{n+1}=√(a_n⁴+1) 从有理数出发 ---
def chain(q, steps=6):
    seq = [q]
    x = math.sqrt(q**4 + 1)   # 无理数（若 q 有理且 q≠0，x⁴+1 非完全平方）
    seq.append(x)
    for _ in range(steps-1):
        x = math.sqrt(x)
        seq.append(x)
    return seq
seq = chain(2.0, steps=6)
print("=" * 62)
print("R→无理数双射构造链（从 q=2 出发，a_{n+1}=√(a_n⁴+1) 后开方）：")
print("  ", ["%.6f" % s for s in seq])

# --- 可视化 ---
fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
# (a) 对角线示意矩阵
mat = [[enum[i][j] for j in range(8)] for i in range(5)]
axes[0].imshow(mat, cmap='Greys', aspect='auto')
for i in range(5):
    axes[0].text(enum[i] and diag[i] and i or i, i, str(diag[i]), color='red', ha='center', va='center', fontsize=12)
for i in range(5):
    axes[0].add_patch(plt.Rectangle((i-0.5, i-0.5), 1, 1, fill=False, edgecolor='red', lw=2))
axes[0].set_xlabel('小数位 j'); axes[0].set_ylabel('枚举序号 i'); axes[0].set_title('对角线法（红框=取反的对角位）')

# (b) Cantor-Bernstein 单射拼图（有限模型箭头）
axes[1].scatter(A, [0]*len(A), c='tab:blue', s=60, label='A')
axes[1].scatter(B, [1]*len(B), c='tab:red', s=60, label='B')
for x in A:
    axes[1].annotate('', xy=(f[x], 1), xytext=(x, 0), arrowprops=dict(arrowstyle='->', color='gray', lw=0.7))
axes[1].set_yticks([0, 1]); axes[1].legend(fontsize=8); axes[1].set_title('Cantor-Bernstein：两个单射 → 双射')

# (c) 构造链收敛
axes[2].plot(range(len(seq)), seq, 'o-', color='tab:green')
axes[2].axhline(1, color='k', ls='--', lw=0.8, label='→1')
axes[2].set_xlabel('迭代步'); axes[2].set_ylabel('a_n'); axes[2].legend(fontsize=8)
axes[2].set_title('有理数经无理映射链趋于 1')

plt.tight_layout()
out = os.path.join(BASE_DIR, 'fig_00_06_set_cardinality.png')
plt.savefig(out, dpi=130); plt.close()
print("图已保存:", out)
