"""
排序不等式及其推广：从数列到矩阵、从两个到多个 —— 数值验证

参考：苏剑林《排序不等式及其推广》
      https://spaces.ac.cn/archives/11910

核心结论：
1. 排序不等式：对递减序列 a,b，
       Σ a_i b_{n+1-i} ≤ Σ a_i b_{τ(i)} ≤ Σ a_i b_i,
   即“倒序积 ≤ 乱序积 ≤ 同序积”，局部调整证明基于
       (a_i b_i + a_j b_j) - (a_i b_j + a_j b_i) = (a_i-a_j)(b_i-b_j) ≥ 0.

2. 冯·诺伊曼迹不等式：对称矩阵 A,B
       Σ λ_i(A) λ_{n+1-i}(B) ≤ tr(AB) ≤ Σ λ_i(A) λ_i(B);
   一般矩阵 |tr(A^T B)| ≤ Σ σ_i(A) σ_i(B)。
   证明可用正交优化：min_O tr(AO^TBO) ≤ tr(AB) ≤ max_O tr(AO^TBO)，
   极值点处 [A, O^TBO]=0，故 O 必须同时对角化 B。

3. 多序列（非负）最大值仍在同序取到：
       Σ a_i b_{τ(i)} c_{π(i)} ≤ Σ a_i b_i c_i,
   证明用分部求和 + 二元排序不等式；最小值侧无解析解，本质是 NP-Hard
   的三维轴向指派问题，只能由 AM-GM 给出“自动均衡”的定性方向。

4. 多矩阵：|tr(ABC)| ≤ Σ σ_i(A) σ_i(B) σ_i(C)，关键引理
       Σ_{i≤k} σ_i(BC) ≤ Σ_{i≤k} σ_i(B) σ_i(C)。
   但半正定三矩阵的 tr(ABC) 可为负，故不存在非负的“倒序”下界。

本脚本验证：全排列穷举的排序不等式、迹不等式上下界与正交刻画、
三序列穷举的最大值/最小值行为、多矩阵不等式的数值成立性。
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os
from itertools import permutations


def get_chinese_font():
    for name in ['SimHei', 'Microsoft YaHei', 'SimSun',
                 'Noto Sans CJK SC', 'Source Han Sans SC', 'WenQuanYi Micro Hei']:
        try:
            fp = fm.FontProperties(family=name)
            actual = fm.findfont(fp)
            if actual and os.path.exists(actual):
                print(f"成功加载中文字体: {name}")
                return fp
        except Exception:
            continue
    if os.name == 'nt':
        for path in ['C:/Windows/Fonts/simhei.ttf',
                     'C:/Windows/Fonts/msyh.ttc',
                     'C:/Windows/Fonts/simsun.ttc']:
            if os.path.exists(path):
                return fm.FontProperties(fname=path)
    print("警告：未找到中文字体")
    return fm.FontProperties(family='DejaVu Sans')


chinese_font = get_chinese_font()
plt.rcParams['font.sans-serif'] = [chinese_font.get_name(), 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'

RNG = np.random.default_rng(23)


# ============================================================
# 1. 排序不等式：全排列穷举
# ============================================================
def verify_rearrangement(n=7, trials=20):
    perms = np.array(list(permutations(range(n))))
    max_err = 0.0
    example = None
    for _ in range(trials):
        a = np.sort(RNG.standard_normal(n))[::-1]
        b = np.sort(RNG.standard_normal(n))[::-1]
        vals = b[perms] @ a
        lo, hi = vals.min(), vals.max()
        lo_theory = a @ b[::-1]
        hi_theory = a @ b
        max_err = max(max_err, abs(lo - lo_theory), abs(hi - hi_theory))
        if example is None:
            example = (a, b, vals)
    print(f"[1] 排序不等式：{n}!={len(perms)} 个排列 × {trials} 组随机序列，"
          f"极值与理论最大偏差 {max_err:.2e}")
    return example


# ============================================================
# 2. 冯·诺伊曼迹不等式与正交刻画
# ============================================================
def verify_trace_inequality(n=6, trials=1000):
    worst_gap = np.inf
    best_gap = np.inf
    orth_err = 0.0
    for _ in range(trials):
        X = RNG.standard_normal((n, n))
        A = (X + X.T) / 2
        Y = RNG.standard_normal((n, n))
        B = (Y + Y.T) / 2
        la = np.sort(np.linalg.eigvalsh(A))[::-1]
        lb = np.sort(np.linalg.eigvalsh(B))[::-1]
        val = np.trace(A @ B)
        lo = la @ lb[::-1]
        hi = la @ lb
        worst_gap = min(worst_gap, val - lo)
        best_gap = min(best_gap, hi - val)
    print(f"[2] 对称迹不等式：1000 组中 tr(AB)-下界 最小 {worst_gap:.2e}，"
          f"上界-tr(AB) 最小 {best_gap:.2e}")

    # 正交刻画：O = U_A U_B^T 应取到上界，O = U_A P U_B^T 取到下界
    X = RNG.standard_normal((n, n)); A = (X + X.T) / 2
    Y = RNG.standard_normal((n, n)); B = (Y + Y.T) / 2
    wa, Ua = np.linalg.eigh(A)          # 升序
    wb, Ub = np.linalg.eigh(B)
    P = np.eye(n)[::-1]
    O_max = Ub @ Ua.T                   # Ub^T O Ua = I
    O_min = Ub @ P @ Ua.T               # Ub^T O Ua = J（倒序置换）
    hi = wa @ wb                        # 同序（升序对升序）
    lo = wa @ wb[::-1]
    orth_err = max(abs(np.trace(A @ O_max.T @ B @ O_max) - hi),
                   abs(np.trace(A @ O_min.T @ B @ O_min) - lo))
    print(f"    正交刻画：构造 O 的最大/最小偏差 {orth_err:.2e}")

    # 一般矩阵
    worst_rect = np.inf
    for _ in range(trials):
        A = RNG.standard_normal((n, n + 2))
        B = RNG.standard_normal((n, n + 2))
        lhs = abs(np.trace(A.T @ B))
        rhs = np.linalg.svd(A, compute_uv=False) @ np.linalg.svd(B, compute_uv=False)
        worst_rect = min(worst_rect, rhs - lhs)
    print(f"    一般矩阵 |tr(A^T B)|≤Σσσ：最小余量 {worst_rect:.2e}")
    return worst_gap


# ============================================================
# 3. 三序列：最大值与最小值
# ============================================================
def verify_multi_sequence(n=5):
    perms = np.array(list(permutations(range(n))))
    a = np.sort(RNG.uniform(0.1, 3.0, n))[::-1]
    b = np.sort(RNG.uniform(0.1, 3.0, n))[::-1]
    c = np.sort(RNG.uniform(0.1, 3.0, n))[::-1]

    vals = np.einsum('i,ki,li->kl', a, b[perms], c[perms]).ravel()
    hi = float(np.sum(a * b * c))
    rev = float(np.sum(a * b[::-1] * c[::-1]))
    amgm = n * (np.prod(a) * np.prod(b) * np.prod(c)) ** (1.0 / n)
    lo = vals.min()
    print(f"\n[3] 三序列（n={n}，{len(perms)}²={len(vals)} 种配对）：")
    print(f"    最大值 {vals.max():.6f} vs 同序 {hi:.6f}（偏差 {abs(vals.max()-hi):.2e}）")
    print(f"    倒序配对值 {rev:.6f}，实际最小值 {lo:.6f}（倒序并非最小）")
    print(f"    AM-GM 下界 {amgm:.6f} ≤ 最小值 {lo:.6f}")
    return vals, hi, lo, amgm, rev


# ============================================================
# 4. 多矩阵
# ============================================================
def verify_multi_matrix(n=6, trials=1000):
    worst = -np.inf
    partial_worst = -np.inf
    for _ in range(trials):
        A = RNG.standard_normal((n, n))
        B = RNG.standard_normal((n, n))
        C = RNG.standard_normal((n, n))
        lhs = abs(np.trace(A @ B @ C))
        sA = np.linalg.svd(A, compute_uv=False)
        sB = np.linalg.svd(B, compute_uv=False)
        sC = np.linalg.svd(C, compute_uv=False)
        rhs = float(np.sum(sA * sB * sC))
        worst = max(worst, lhs - rhs)

        sBC = np.linalg.svd(B @ C, compute_uv=False)
        for k in range(1, n + 1):
            partial_worst = max(partial_worst,
                                sBC[:k].sum() - (sB[:k] * sC[:k]).sum())
    print(f"\n[4] 三矩阵迹不等式：最大越界 {worst:.2e}")
    print(f"    引理 Σ_{{i≤k}}σ_i(BC) ≤ Σ_{{i≤k}}σ_i(B)σ_i(C)：最大越界 {partial_worst:.2e}")

    # 半正定三矩阵：tr(ABC) 可为负（取秩一 PSD 构造）
    neg = 0
    min_val = np.inf
    for _ in range(2000):
        u = RNG.standard_normal(n)
        v = RNG.standard_normal(n)
        w = RNG.standard_normal(n)
        A = np.outer(u, u)
        B = np.outer(v, v)
        C = np.outer(w, w)
        val = np.trace(A @ B @ C)
        if val < 0:
            neg += 1
        min_val = min(min_val, val)
    print(f"    半正定三矩阵（秩一构造）：2000 组中 {neg} 组 tr(ABC)<0，"
          f"最小值 {min_val:.3f}（故不存在非负下界）")
    return worst


def make_figure(example, mvals, hi, lo, amgm, rev, worst_rect):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # (A) 全排列乘积分布
    ax = axes[0, 0]
    vals = np.sort(example[2])
    ax.plot(np.arange(len(vals)), vals, '.', ms=2, color='#2b6cb0')
    ax.axhline(example[0] @ example[1][::-1], color='r', ls='--', lw=1.5,
               label='倒序（最小）')
    ax.axhline(example[0] @ example[1], color='g', ls='--', lw=1.5,
               label='同序（最大）')
    ax.set_xlabel('排列编号（按乘积排序）')
    ax.set_ylabel('$\\sum_i a_i b_{\\tau(i)}$')
    ax.set_title('(A) 排序不等式：7! 种配对全部落在两端之间', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # (B) 迹不等式的归一化位置
    ax = axes[0, 1]
    n = 6
    pos = []
    for _ in range(2000):
        X = RNG.standard_normal((n, n)); A = (X + X.T) / 2
        Y = RNG.standard_normal((n, n)); B = (Y + Y.T) / 2
        la = np.sort(np.linalg.eigvalsh(A))[::-1]
        lb = np.sort(np.linalg.eigvalsh(B))[::-1]
        low, high = la @ lb[::-1], la @ lb
        pos.append((np.trace(A @ B) - low) / (high - low))
    ax.hist(pos, bins=50, color='#2b6cb0', alpha=0.8)
    ax.set_xlabel('$(\\mathrm{tr}(AB)-\\mathrm{下界})/(\\mathrm{上界}-\\mathrm{下界})$')
    ax.set_ylabel('频数')
    ax.set_title('(B) 冯·诺伊曼迹不等式：2000 组均在 $[0,1]$ 内', fontsize=11)
    ax.grid(alpha=0.3)

    # (C) 三序列配对分布
    ax = axes[1, 0]
    ax.hist(mvals, bins=80, color='#805ad5', alpha=0.8)
    ax.axvline(hi, color='g', ls='--', lw=1.5, label=f'同序最大值 {hi:.2f}')
    ax.axvline(lo, color='r', ls='--', lw=1.5, label=f'最小值 {lo:.2f}')
    ax.axvline(amgm, color='k', ls=':', lw=1.5, label=f'AM-GM 下界 {amgm:.2f}')
    ax.set_xlabel('$\\sum_i a_i b_{\\tau(i)} c_{\\pi(i)}$')
    ax.set_ylabel('频数')
    ax.set_title('(C) 三序列：最大值仍在同序，最小值非倒序', fontsize=11)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # (D) 三矩阵比值
    ax = axes[1, 1]
    ratios = []
    for _ in range(2000):
        A = RNG.standard_normal((n, n))
        B = RNG.standard_normal((n, n))
        C = RNG.standard_normal((n, n))
        sA = np.linalg.svd(A, compute_uv=False)
        sB = np.linalg.svd(B, compute_uv=False)
        sC = np.linalg.svd(C, compute_uv=False)
        rhs = float(np.sum(sA * sB * sC))
        ratios.append(abs(np.trace(A @ B @ C)) / rhs)
    ax.hist(ratios, bins=50, color='#ed8936', alpha=0.85)
    ax.axvline(1.0, color='r', ls='--', lw=1.5, label='上界 1')
    ax.set_xlabel('$|\\mathrm{tr}(ABC)|\\,/\\,\\sum_i\\sigma_i(A)\\sigma_i(B)\\sigma_i(C)$')
    ax.set_ylabel('频数')
    ax.set_title('(D) 三矩阵迹不等式：比值始终 ≤1', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig_00_04_rearrangement_inequality.png', dpi=150,
                bbox_inches='tight')
    print("\n图已保存：fig_00_04_rearrangement_inequality.png")


if __name__ == '__main__':
    example = verify_rearrangement()
    worst_gap = verify_trace_inequality()
    mvals, hi, lo, amgm, rev = verify_multi_sequence()
    worst = verify_multi_matrix()
    make_figure(example, mvals, hi, lo, amgm, rev, worst_gap)
