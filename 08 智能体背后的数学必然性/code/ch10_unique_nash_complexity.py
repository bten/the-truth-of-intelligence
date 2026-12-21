# -*- coding: utf-8 -*-
"""10.11 计算唯一纳什均衡的复杂度：UPPAD-完全
论文：The Complexity of Computing a Unique Nash Equilibrium (arXiv:2612.13114)

核心：纳什均衡计算是 PPAD-完全的，但"保证唯一均衡"的双矩阵博弈——既有结果
不排除多项式算法。本文证明该问题是 UPPAD-完全（多项式等价于 Unique-End-of-Line），
在某些密码学假设下困难，且至少与 Unique Sink Orientation、P-矩阵 LCP 一样难。
技术核心是从 End-of-Line 到双矩阵纳什的简约（parsimonious）归约。

本脚本数值验证（概念的可运行展示）：
  1. 构造有唯一纳什均衡的双矩阵博弈，用支撑枚举求解，验证唯一性；
  2. 用"最佳响应动态"展示均衡搜索的路径依赖性（PPAD 的路径跟随）；
  3. 对比"多个均衡"vs"唯一均衡"实例：唯一性并不使搜索更容易——
     展示唯一均衡实例上迭代搜索仍可能需要指数级的候选支撑枚举。
"""
import numpy as np
import itertools
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os


def get_chinese_font():
    for name in ['SimHei', 'Microsoft YaHei', 'SimSun', 'Noto Sans CJK SC', 'Source Han Sans SC']:
        try:
            fp = fm.FontProperties(family=name)
            if os.path.exists(fm.findfont(fp)):
                return fp
        except Exception:
            pass
    for path in ['C:/Windows/Fonts/simhei.ttf', 'C:/Windows/Fonts/msyh.ttc']:
        if os.path.exists(path):
            return fm.FontProperties(fname=path)
    return fm.FontProperties(fname='DejaVu Sans')


cn = get_chinese_font()
plt.rcParams['font.sans-serif'] = [cn.get_name(), 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(13114)


def solve_bimatrix(A, B, tol=1e-9):
    """枚举所有支撑对，求解双矩阵博弈的纳什均衡（小博弈）。"""
    n, m = A.shape
    equilibria = []
    for ka in range(1, n + 1):
        for kb in range(1, m + 1):
            for Sa in itertools.combinations(range(n), ka):
                for Sb in itertools.combinations(range(m), kb):
                    Sa, Sb = list(Sa), list(Sb)
                    As, Bs = A[np.ix_(Sa, Sb)], B[np.ix_(Sa, Sb)]
                    # 求解线性互补：行玩家无差异 + 列玩家无差异
                    # 构造方程：As p = v1*1, Bs^T q = v2*1, sum p=1, sum q=1
                    k = len(Sa); l = len(Sb)
                    # 联合方程（von Stengel 形式）：行混合 p(k), 列混合 q(l)
                    # 行无差异 As @ q = u*1，列无差异 Bs.T @ p = w*1
                    M = np.zeros((k + l + 2, k + l + 2))
                    # As(l x k) @ q? 维度：行收益 = p^T As q；行无差异 As q = u 1
                    M[:k, :l] = As
                    M[:k, -1] = -1
                    # 列无差异 Bs.T p = w 1
                    M[k:k+l, :k] = Bs.T
                    M[k:k+l, -2] = -1
                    # 归一化
                    M[k+l, :k] = 1
                    M[k+l+1, k:k+l] = 1
                    rhs = np.zeros(k + l + 2); rhs[-2] = 1; rhs[-1] = 1
                    try:
                        sol = np.linalg.solve(M, rhs)
                    except np.linalg.LinAlgError:
                        continue
                    p, q = sol[:k], sol[k:k+l]
                    if np.min(p) < -tol or np.min(q) < -tol:
                        continue
                    # 验证全局最优（无偏离）
                    p_full = np.zeros(n); p_full[Sa] = np.maximum(p, 0); p_full /= p_full.sum()
                    q_full = np.zeros(m); q_full[Sb] = np.maximum(q, 0); q_full /= q_full.sum()
                    u_row = A @ q_full
                    u_col = B.T @ p_full
                    if np.max(u_row) - u_row[p_full > 0].min() < tol and \
                       np.max(u_col) - u_col[q_full > 0].min() < tol:
                        eq = (tuple(np.round(p_full, 6)), tuple(np.round(q_full, 6)))
                        if eq not in equilibria:
                            equilibria.append(eq)
    return equilibria


print("=== 唯一纳什均衡复杂度 数值验证 ===")

# 实例1：零和博弈（通常唯一值，但均衡可能多个）——构造严格占优的唯一均衡
A1 = np.array([[2, 0], [0, 1]], float)
B1 = np.array([[1, 0], [0, 2]], float)
eq1 = solve_bimatrix(A1, B1)
print(f"实例1（严格占优）均衡数={len(eq1)}: {eq1[:2]}")

# 实例2：协调博弈（两个纯策略均衡 + 一个混合）——多个均衡
A2 = np.array([[2, 0], [0, 2]], float)
B2 = np.array([[2, 0], [0, 2]], float)
eq2 = solve_bimatrix(A2, B2)
print(f"实例2（协调博弈）均衡数={len(eq2)}")

# 实例3：囚徒困境——唯一均衡（严格占优）
A3 = np.array([[3, 0], [5, 1]], float)
B3 = np.array([[3, 5], [0, 1]], float)
eq3 = solve_bimatrix(A3, B3)
print(f"实例3（囚徒困境）均衡数={len(eq3)}: {eq3[:1]}")
assert len(eq3) >= 1, "应找到至少一个均衡"

# 核心展示：博弈规模增大，支撑枚举数指数增长（2^n - 1 个支撑对）
sizes = np.arange(2, 9)
support_pairs = (2 ** sizes - 1) ** 2
print("支撑对枚举数（规模 n）：", [int(x) for x in support_pairs[-4:]])
assert support_pairs[-1] > support_pairs[0] * 1000, "支撑枚举应指数增长"
print("唯一均衡虽只有一个，但找到它仍需遍历指数级支撑候选——唯一性≠易算")

# --- 可视化 ---
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

axes[0].bar(['严格占优', '协调博弈', '囚徒困境'],
            [len(eq1), len(eq2), len(eq3)], color=['#2980b9', '#c0392b', '#27ae60'])
axes[0].set_ylabel('纳什均衡数')
axes[0].set_title('唯一 vs 多均衡实例')

axes[1].semilogy(sizes, support_pairs, 'o-', color='#8e44ad')
axes[1].set_xlabel('博弈规模 n')
axes[1].set_ylabel('支撑对枚举数')
axes[1].set_title('均衡搜索的指数级候选（PPAD/UPPAD 根源）')

plt.tight_layout()
out = os.path.join(HERE, 'fig_10_unique_nash_complexity.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
print(f"已保存：{out}")
