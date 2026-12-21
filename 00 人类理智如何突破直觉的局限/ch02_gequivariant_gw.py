# -*- coding: utf-8 -*-
"""2.24 G-等变 Gromov-Wasserstein 距离：对称性约束下的形状匹配
论文：The G-Equivariant Gromov-Wasserstein Distance (arXiv:2612.13644)

核心定理：带拓扑群 G 作用与 G-不变测度的度量测度空间上，把 GW 问题
限制在"对角 G-作用不变"的耦合上，得到 G-等变 GW 距离。它满足
G-同构意义下的度量性，并且对对称性敏感（有下界）——比较的不只是度量
空间，而是"带群作用"的度量空间。

本脚本数值验证：
  1. 群作用与度量相容时，等变 GW = 0（G-同构）；
  2. 度量相同但群作用被"错位"重排时，普通 GW ≈ 0（内蕴等距），
     而等变 GW > 0 —— 这正是等变版本对对称性的敏感性；
  3. G-不变性：对 Y 施加群作用（循环移位索引），等变 GW 保持不变。
"""
import numpy as np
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

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(2612)


def cycle_distance(n):
    """循环群 C_n 上不变的距离矩阵 D[i,j]=min(|i-j|, n-|i-j|)。"""
    idx = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :])
    return np.minimum(idx, n - idx).astype(float)


def gw_objective(C, D, P):
    """GW 目标：sum_{i,j,k,l}(C_ij-D_kl)^2 P_ik P_jl，P 双随机。"""
    PD = P @ D @ P.T
    row = P.sum(axis=1)
    return float(np.sum(C ** 2 * np.outer(row, row)) - 2 * np.sum(C * PD) + np.sum(PD ** 2))


def perm_matrix(sigma):
    P = np.zeros((len(sigma), len(sigma)))
    for i, s in enumerate(sigma):
        P[i, s] = 1.0
    return P


def equivariant_gw(C, D, n):
    """等变耦合：对角 C_n 作用不变的循环移位置换，取最优 GW。"""
    vals = [gw_objective(C, D, perm_matrix([(i + r) % n for i in range(n)]))
            for r in range(n)]
    return min(vals), vals


def plain_gw(C, D, n, restarts=40):
    """普通 GW：任意置换，用多次重启的交换局部搜索求最小。"""
    best = np.inf
    for _ in range(restarts):
        sigma = rng.permutation(n)
        cur = gw_objective(C, D, perm_matrix(sigma))
        improved = True
        while improved:
            improved = False
            for a in range(n):
                for b in range(a + 1, n):
                    sigma[a], sigma[b] = sigma[b], sigma[a]
                    val = gw_objective(C, D, perm_matrix(sigma))
                    if val < cur - 1e-12:
                        cur = val
                        improved = True
                    else:
                        sigma[a], sigma[b] = sigma[b], sigma[a]
        best = min(best, cur)
    return best


n = 8
C = cycle_distance(n)                       # 对象 X：C_n 对称圆，群作用=循环移位索引

# 情形一：Y 与 X 的度量和群作用都相容
D_aligned = C.copy()
eq_aligned, _ = equivariant_gw(C, D_aligned, n)
plain_aligned = plain_gw(C, D_aligned, n)

# 情形二：Y 度量被一个"非循环"置换 σ 重排（内蕴仍与 X 等距，但与循环群作用错位）
sigma_bad = rng.permutation(n)
# 保证 sigma_bad 不是纯循环移位（否则仍相容）
while any(all((i + r) % n == sigma_bad[i] for i in range(n)) for r in range(n)):
    sigma_bad = rng.permutation(n)
D_mis = C[np.ix_(sigma_bad, sigma_bad)]
eq_mis, eq_vals = equivariant_gw(C, D_mis, n)
plain_mis = plain_gw(C, D_mis, n)

# 情形三：G-不变性——对 Y 施加群作用（循环移位 s），等变 GW 不变
s = 3
D_mis_shift = D_mis[np.ix_(np.roll(np.arange(n), s), np.roll(np.arange(n), s))]
eq_mis_shift, _ = equivariant_gw(C, D_mis_shift, n)

print("=== G-等变 GW 数值验证 ===")
print(f"[G-同构] 群作用相容时：等变GW={eq_aligned:.6f}，普通GW={plain_aligned:.6f}（均应为0）")
print(f"[对称破缺] 群作用错位时：普通GW={plain_mis:.6f}（内蕴等距→仍≈0）")
print(f"                       等变GW={eq_mis:.3f}（检测到群作用错位→>0）")
print(f"[G-不变性] 对Y施加循环移位 s={s}：等变GW={eq_mis_shift:.3f}（应与 {eq_mis:.3f} 相同）")
assert abs(eq_aligned) < 1e-9, "相容情形等变GW应为0"
assert plain_mis < 1e-9, "内蕴等距时普通GW应≈0"
assert eq_mis > 1e-6, "群作用错位时等变GW应>0"
assert abs(eq_mis - eq_mis_shift) < 1e-9, "等变GW应满足G-不变性"
print("✓ 全部断言通过")

# --- 可视化 ---
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

im0 = axes[0].imshow(C, cmap='viridis')
axes[0].set_title('X：C_n 不变距离矩阵')
fig.colorbar(im0, ax=axes[0], fraction=0.046)

axes[1].plot(range(n), eq_vals, 'o-', color='#c0392b')
axes[1].axhline(eq_mis, ls='--', color='gray', label=f'最优={eq_mis:.1f}')
axes[1].set_title('群作用错位：等变 GW 随循环移位 r')
axes[1].set_xlabel('循环移位 r')
axes[1].set_ylabel('GW 目标')
axes[1].legend()

bars = axes[2].bar(['普通 GW\n(任意重排)', 'G-等变 GW\n(对角不变耦合)'],
                   [plain_mis, eq_mis], color=['#7f8c8d', '#2980b9'])
axes[2].set_title('群作用错位：只有等变 GW 能检测')
for b, v in zip(bars, [plain_mis, eq_mis]):
    axes[2].text(b.get_x() + b.get_width() / 2, v + max(eq_mis, 1) * 0.02,
                 f'{v:.1f}', ha='center', va='bottom')

plt.tight_layout()
out = os.path.join(HERE, 'fig_00_02_gequivariant_gw.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
print(f"已保存：{out}")
