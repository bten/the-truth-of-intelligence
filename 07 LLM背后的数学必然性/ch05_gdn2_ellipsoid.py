"""
GDN2 稳定性（二）：椭球可行域与垂直投影 —— 数值验证

参考：苏剑林《如何让GDN2更稳定一些？（二）》
      https://spaces.ac.cn/archives/12029
      （承接 11945《如何让GDN2更稳定一些？（一）》，即本书 5.9 节）

核心结论：
1. 设 A = I - j k^T，||j||≤1，||k||=1，D = diag(λ_i)，λ_i∈(0,1)。则
       ||D A||_2 ≤ 1  ⟺  (j-k)^T H^{-1} (j-k) ≤ 1,
   其中 H = D^{-2} + k k^T - I 正定。故 j 的可行域是以 k 为中心、
   H^{-1} 为度量矩阵的椭球；这是"判断谱范数是否≤1"的等价判据，
   避开了"硬算谱范数"的困难。

2. H^{-1} 由 Sherman-Morrison 给出：
       H^{-1} = Φ - Φ k k^T Φ / (1 + k^T Φ k),
       Φ = diag(φ),  φ_i = (λ_i^{-2} - 1)^{-1}.
   记 w = Φ k = φ⊙k, p = k^T w, q = u^T w, c = j^T k,
       u = j - c k,  v = (1-c) k, 则
       α = u^T(φ⊙u) - q^2/(1+p)
       β = (1-c) q/(1+p)
       γ = (1-c)^2 p/(1+p) - 1
   内外判据：α - 2β + γ > 0 表示 j 在椭球外。

3. 垂直投影：在 j 与 c k 连线上取 l = t j + (1-t) c k，解一元二次方程
       α t^2 - 2β t + γ = 0  ⟹  t* = min(1, (β + sqrt(β^2 - αγ))/α).
   代入 GDN2 参数化 j = k⊙b 得 l = (t b + (1-t) c 1)⊙k，
   系数仍在 [0,1]^d，故对 j 的修改可无损转移到 b 上。

4. 一致性检验：当 D = λ_max I（上篇情形）时，p=(λ_max^{-2}-1)^{-1}, q=0，
       t* = min(1, sqrt((τ^2 - c^2)/(||j||^2 - c^2))),
       τ = (c-1)λ_max + λ_max^{-1},
   与 11945（本书 5.9 节）的结果完全一致。

本脚本验证：等价判据、可行域为椭球、投影后 ||DA||_2≤1、b∈[0,1]^d、
以及与上篇公式的一致性。
"""

import numpy as np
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
            actual = fm.findfont(fp)
            if actual and os.path.exists(actual):
                return fp
        except Exception:
            continue
    return fm.FontProperties()


FONT = get_chinese_font()
plt.rcParams['font.family'] = FONT.get_name()
plt.rcParams['axes.unicode_minus'] = False


def spectral_norm(M):
    return np.linalg.svd(M, compute_uv=False)[0]


def make_data(rng, d, lam):
    """随机采样满足 ||j||<=1, ||k||=1, lam∈(0,1) 的数据。"""
    k = rng.standard_normal(d)
    k /= np.linalg.norm(k)
    j = rng.standard_normal(d)
    j *= (rng.uniform(0.2, 1.0) / np.linalg.norm(j))
    lam = np.asarray(lam, dtype=float) * np.ones(d) if np.isscalar(lam) else np.asarray(lam, dtype=float)
    return j, k, lam


def hinv_apply(phi, k, X):
    """H^{-1} X，H = D^{-2} + k k^T - I = Φ^{-1} + k k^T。
    用 Sherman-Morrison：H^{-1} X = ΦX - Φk (k^T ΦX)/(1 + k^T Φk)。"""
    FX = phi[:, None] * X if X.ndim == 2 else phi * X
    w = phi * k
    if X.ndim == 2:
        return FX - np.outer(w, (w @ X)) / (1 + k @ w)
    return FX - w * (w @ X) / (1 + k @ w)


def region_value(j, k, phi):
    """(j-k)^T H^{-1} (j-k)。"""
    diff = j - k
    return diff @ hinv_apply(phi, k, diff)


def project_vertical(j, k, phi):
    """垂直投影，返回 (l, t*, (α,β,γ), 内外判据值)。"""
    c = j @ k
    u = j - c * k
    v = (1 - c) * k
    w = phi * k
    p = k @ w
    q = u @ w
    alpha = u @ (phi * u) - q * q / (1 + p)
    beta = (1 - c) * q / (1 + p)
    gamma = (1 - c) ** 2 * p / (1 + p) - 1
    disc = max(beta ** 2 - alpha * gamma, 0.0)
    t_star = min(1.0, (beta + np.sqrt(disc)) / alpha) if alpha > 1e-14 else 0.0
    l = t_star * j + (1 - t_star) * c * k
    return l, t_star, (alpha, beta, gamma), alpha - 2 * beta + gamma


# ============================================================
# 1) 等价判据：||DA||_2 <= 1  ⟺  (j-k)^T H^{-1}(j-k) <= 1
# ============================================================
rng = np.random.default_rng(12029)
viol = 0
max_gap = 0.0
N = 400
for _ in range(N):
    d = int(rng.integers(2, 9))
    lam = rng.uniform(0.2, 0.95, d)
    j, k, lam = make_data(rng, d, lam)
    phi = 1.0 / (lam ** -2 - 1.0)
    A = np.eye(d) - np.outer(j, k)
    DA = lam[:, None] * A
    lhs = spectral_norm(DA)          # ||DA||_2
    rhs = region_value(j, k, phi)    # (j-k)^T H^{-1}(j-k)
    if (lhs <= 1.0 + 1e-9) != (rhs <= 1.0 + 1e-9):
        viol += 1
    max_gap = max(max_gap, abs(lhs - 1.0), abs(rhs - 1.0))
print(f"[1] 等价判据 {N} 次随机抽样，不一致次数 = {viol}")
assert viol == 0, "谱范数判据与椭球判据不一致"

# 单独展示一组：(j-k)^T H^{-1}(j-k) 与 ||DA||_2 同侧
d = 5
lam = np.array([0.9, 0.7, 0.5, 0.8, 0.6])
j, k, lam = make_data(rng, d, lam)
phi = 1.0 / (lam ** -2 - 1.0)
A = np.eye(d) - np.outer(j, k)
print(f"[1] 样例：||DA||_2 = {spectral_norm(lam[:, None]*A):.6f}, "
      f"(j-k)^T H^{-1}(j-k) = {region_value(j, k, phi):.6f}")

# ============================================================
# 2) 投影后满足 ||D(I - l k^T)||_2 <= 1，且 b = l⊙k / k 仍在 [0,1]^d
# ============================================================
N2 = 300
max_norm_after = 0.0
b_viol = 0
t_outside = 0
for _ in range(N2):
    d = int(rng.integers(2, 9))
    lam = rng.uniform(0.3, 0.98, d)
    k = rng.standard_normal(d); k /= np.linalg.norm(k)
    b = rng.uniform(0.0, 1.0, d)          # GDN2 参数化 j = k⊙b
    j = k * b
    phi = 1.0 / (lam ** -2 - 1.0)
    l, t, (alpha, beta, gamma), inside = project_vertical(j, k, phi)
    Al = np.eye(d) - np.outer(l, k)
    nrm = spectral_norm(lam[:, None] * Al)
    max_norm_after = max(max_norm_after, nrm)
    if inside > 0:
        t_outside += 1
    # b_new = l/k（逐元素，k 可能有接近 0 的分量，用稳定方式重建）
    b_new = t * b + (1 - t) * (j @ k)      # = t b + (1-t) c，因为 j·k = b·(k⊙k)
    if np.any(b_new < -1e-9) or np.any(b_new > 1 + 1e-9):
        b_viol += 1
print(f"[2] {N2} 次投影：外部点 {t_outside} 个，投影后 max||DA||_2 = {max_norm_after:.6f}")
print(f"[2] b_new∈[0,1]^d 越界次数 = {b_viol}")
assert max_norm_after <= 1.0 + 1e-8, "投影后仍不满足谱范数约束"
assert b_viol == 0, "b 越界"

# ============================================================
# 3) 一致性检验：D=λ_max I 时退化为上篇公式
# ============================================================
lam_max = 0.98
d = 6
k = rng.standard_normal(d); k /= np.linalg.norm(k)
# 显式构造 ||j||=1、与 k 夹角较大的外部点，确保 j 在椭球外
perp = rng.standard_normal(d); perp -= (perp @ k) * k; perp /= np.linalg.norm(perp)
c = 0.3
j = c * k + np.sqrt(1 - c ** 2) * perp
phi = np.ones(d) / (lam_max ** -2 - 1.0)
l_gen, t_gen, _, _ = project_vertical(j, k, phi)
# 上篇公式
tau = (c - 1) * lam_max + lam_max ** -1
t_old = min(1.0, np.sqrt(max((tau ** 2 - c ** 2) / (j @ j - c ** 2), 0.0)))
# 恒等式 tau^2 - c^2 = (λ^{-2}-1)(1 - λ^2 (1-c)^2)
lhs_id = tau ** 2 - c ** 2
rhs_id = (lam_max ** -2 - 1) * (1 - lam_max ** 2 * (1 - c) ** 2)
print(f"[3] 一般公式 t* = {t_gen:.10f}，上篇公式 t* = {t_old:.10f}，"
      f"差 = {abs(t_gen - t_old):.2e}")
print(f"[3] 恒等式 tau²-c² 校验：{lhs_id:.12f} vs {rhs_id:.12f}，"
      f"差 = {abs(lhs_id-rhs_id):.2e}")
assert abs(t_gen - t_old) < 1e-8, "与上篇公式不一致"
assert abs(lhs_id - rhs_id) < 1e-10

# 对角元分散时的优势：新的通用公式在 D 分散时保留更多 j 分量
# （对比把 D 简化为 λ_max I 的上篇方案）
d = 8
lam_spread = np.linspace(0.3, 0.95, d)
lam_eff = lam_spread.copy()
lam_eff[-1] = 0.995                       # λ_max 接近 1，使上篇方案约束更紧
k = np.zeros(d); k[0] = k[-1] = 1 / np.sqrt(2)
# j 尽量沿弱衰减通道（大 λ）分布，制造上篇方案"用力过猛"的情形
j = np.zeros(d); j[0] = 0.5; j[-1] = np.sqrt(1 - 0.25)
phi_gen = 1.0 / (lam_eff ** -2 - 1.0)
l_gen, t_gen, _, _ = project_vertical(j, k, phi_gen)
phi_old = np.ones(d) / (lam_eff.max() ** -2 - 1.0)
l_old, t_old, _, _ = project_vertical(j, k, phi_old)
print(f"[3] D 分散时：通用方案 t*={t_gen:.6f}，上篇(λ_max I) t*={t_old:.6f}，"
      f"保留分量比 = ||l_gen||/||l_old|| = {np.linalg.norm(l_gen)/np.linalg.norm(l_old):.4f}")

# ============================================================
# 4) 二维可视化：椭球可行域 + 三种投影
# ============================================================
d = 2
lam = np.array([0.75, 0.95])
k = np.array([1.0, 0.0]); c0 = 0.4
# 取 j = c k + s·(垂直于 k 的单位向量)，||j||≤1
perp = np.array([0.0, 1.0])
j = c0 * k + 0.75 * perp
phi = 1.0 / (lam ** -2 - 1.0)
Hinv = np.linalg.inv(np.diag(1 / lam ** 2) + np.outer(k, k) - np.eye(d))

# 椭球边界：(x-k)^T Hinv (x-k) = 1，用特征分解参数化
# (x-k) = V @ diag(1/sqrt(w_eig)) @ [cosθ, sinθ]^T
w_eig, V = np.linalg.eigh(Hinv)
theta = np.linspace(0, 2 * np.pi, 400)
u = np.vstack([np.cos(theta) / np.sqrt(w_eig[0]),
               np.sin(theta) / np.sqrt(w_eig[1])])   # shape (2, 400)
edge = k + (V @ u).T                                  # shape (400, 2)

# 中心投影：在 j 与 k 的连线上找边界点（沿方向 j-k 缩放）
dir_center = j - k
scale = 1.0 / np.sqrt(dir_center @ Hinv @ dir_center)
l_center = k + scale * dir_center

# 垂直投影
l_vert, t_vert, (alpha, beta, gamma), inside = project_vertical(j, k, phi)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

ax = axes[0]
ax.plot(edge[:, 0], edge[:, 1], 'b-', lw=2, label='椭球可行域边界')
ax.plot([k[0]], [k[1]], 'go', ms=9, label='中心 k')
ax.plot([j[0]], [j[1]], 'r*', ms=14, label='原始 j（在球外）')
ax.plot([l_center[0]], [l_center[1]], 'ms', ms=9, label='中心投影')
ax.plot([l_vert[0]], [l_vert[1]], 'D', ms=9, color='darkorange', label='垂直投影')
ax.plot([c0 * k[0], c0 * k[0]], [-1, 1], 'k--', lw=1, alpha=.5, label='c k 方向')
ax.set_xlabel('分量 1'); ax.set_ylabel('分量 2')
ax.set_title('二维截面：椭球可行域与三种投影')
ax.set_aspect('equal'); ax.legend(fontsize=8, loc='upper right'); ax.grid(alpha=.3)

# 面板2：D 从各向同性到分散，通用方案保留的 j 分量
ax = axes[1]
d = 10
k = rng.standard_normal(d); k /= np.linalg.norm(k)
b = np.linspace(0.3, 1.0, d)
j = k * b
spreads = np.linspace(0.0, 0.65, 30)   # lam = λ_max - spread * ramp
lam_max = 0.98
ramp = np.linspace(0, 1, d)
ratios = []
for s in spreads:
    lam = np.clip(lam_max - s * ramp, 0.15, 0.99)
    ph_g = 1.0 / (lam ** -2 - 1.0)
    ph_o = np.ones(d) / (lam.max() ** -2 - 1.0)
    lg, tg, _, _ = project_vertical(j, k, ph_g)
    lo, to, _, _ = project_vertical(j, k, ph_o)
    ratios.append(np.linalg.norm(lg) / np.linalg.norm(lo))
ax.plot(spreads, ratios, 'o-', color='darkorange', lw=2)
ax.set_xlabel('对角元分散程度（λ 的极差）')
ax.set_ylabel('||l_gen|| / ||l_λmaxI||')
ax.set_title('D 越分散，通用方案保留越多的 j 分量')
ax.grid(alpha=.3)

fig.tight_layout()
fig.savefig('fig_07_05_gdn2_ellipsoid.png', dpi=130, bbox_inches='tight')
print('[4] 已生成 fig_07_05_gdn2_ellipsoid.png')
print('验证全部通过。')
