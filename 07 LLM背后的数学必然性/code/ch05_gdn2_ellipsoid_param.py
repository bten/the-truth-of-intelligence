"""
GDN2 稳定性（三）：直接把 j 参数化进椭球 —— 数值验证

参考：苏剑林《如何让GDN2更稳定一些？（三）》
      https://spaces.ac.cn/archives/12045
      （承接 12029《（二）》即本书 5.41 节的椭球可行域与垂直投影）

核心结论：
1. 上篇证明：设 A = I - j k^T，||k||=1，D = diag(λ_i)，λ_i∈(0,1)，则
       ||D A||_2 ≤ 1  ⟺  (j-k)^T H^{-1} (j-k) ≤ 1,
   其中 H = D^{-2} - I + k k^T 正定。j 的可行域是以 k 为中心、H^{-1} 为度量的椭球。
2. 本文不再"事后投影"，而是直接构造落在椭球内的显式参数化。关键分解：
       H = G G^T,  G = [k, (D^{-2}-I)^{1/2}] ∈ R^{d×(d+1)}  (升一维).
   令标量 e_0 与向量 e_1 满足 e_0^2 + ||e_1||^2 ≤ 1，则
       j = (1+e_0) k + (D^{-2}-I)^{1/2} e_1        (式 sol-2)
   天然满足椭球约束，故 ||D A||_2 ≤ 1。
3. 消去 λ_i→0 的奇点：令 e_1 = D e_2，并取 z_0∈R, z_1∈R^d 任意，归一化得
       j = k + [ z_0 k + (I - D^2)^{1/2} z_1 ] / sqrt(1 + z_0^2 + ||D z_1||^2)   (式 sol-3)
   此式对 λ_i∈[0,1] 全部无奇点；D=I 时 j 与 k 共线，退化为 KDA。
4. 满射性：sol-1（方阵分解）与 sol-2（升维分解）等价，两者都能覆盖整个椭球。

本脚本严格验证 1-4：随机样本下三种参数化均给出 ||D A||_2 ≤ 1；sol-2 与 sol-1
等价；sol-3 无奇点且在 D=I 时退化为 KDA；并展示可行椭球的二维截面。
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
            pass
    return fm.FontProperties()


FONT = get_chinese_font()
plt.rcParams['font.family'] = FONT.get_name()
plt.rcParams['axes.unicode_minus'] = False

rng = np.random.default_rng(12045)


def spectral_norm(M):
    return np.linalg.norm(M, 2)


def make_case(d, lam=None):
    k = rng.standard_normal(d)
    k /= np.linalg.norm(k)
    if lam is None:
        lam = rng.uniform(0.05, 0.98, d)
    D = np.diag(lam)
    return k, D, lam


def param_sol2(k, D, lam):
    """式 sol-2：j = (1+e0) k + (D^{-2}-I)^{1/2} e1, e0^2+||e1||^2<=1."""
    d = len(k)
    z = rng.standard_normal(d + 1)
    z /= np.sqrt(1.0 + z @ z)          # (e0, e1) 落在单位球内
    e0, e1 = z[0], z[1:]
    S = np.sqrt(lam ** -2 - 1.0)       # (D^{-2}-I)^{1/2} 对角元
    j = (1.0 + e0) * k + S * e1
    return j


def param_sol1(k, D, lam):
    """式 sol-1：方阵分解的解析式，用于验证与 sol-2 等价。"""
    d = len(k)
    S = np.sqrt(lam ** -2 - 1.0)
    kt = k / S                          # tilde k = (D^{-2}-I)^{-1/2} k
    nk2 = kt @ kt
    denom = 1.0 + np.sqrt(1.0 + nk2)
    e = rng.standard_normal(d)
    e /= np.sqrt(1.0 + e @ e)
    # j = k + S*e + k*(kt·e)/(1+sqrt(1+||kt||^2))
    j = k + S * e + k * (kt @ e) / denom
    return j


def param_sol3(k, D, lam):
    """式 sol-3：无奇点参数化，λ∈[0,1] 均可。"""
    d = len(k)
    z0 = rng.standard_normal()
    z1 = rng.standard_normal(d)
    T = np.sqrt(np.clip(1.0 - lam ** 2, 0, 1))   # (I-D^2)^{1/2}
    num = z0 * k + T * z1
    den = np.sqrt(1.0 + z0 ** 2 + np.sum((lam * z1) ** 2))
    j = k + num / den
    return j


print("=" * 68)
print("验证 1/2：sol-1 与 sol-2 参数化均满足 ||D(I - j k^T)||_2 <= 1")
worst = {'sol1': 0.0, 'sol2': 0.0}
viol = 0
for _ in range(400):
    k, D, lam = make_case(7)
    for name, fn in [('sol1', param_sol1), ('sol2', param_sol2)]:
        j = fn(k, D, lam)
        A = np.eye(7) - np.outer(j, k)
        s = spectral_norm(D @ A)
        worst[name] = max(worst[name], s)
        if s > 1.0 + 1e-8:
            viol += 1
print("  sol-1 最大谱范数 = %.10f,  sol-2 最大谱范数 = %.10f" % (worst['sol1'], worst['sol2']))
print("  越界次数 =", viol)

print("=" * 68)
print("验证 3：sol-3 无奇点（含 λ 接近 0 与 1），且 ||D(I - j k^T)||_2 <= 1")
worst3 = 0.0
for _ in range(400):
    # 混合：部分 λ 极小、部分 λ 接近 1，覆盖两个端点
    lam = rng.uniform(0, 1, 7)
    lam[rng.integers(0, 7)] = 1e-6
    lam[rng.integers(0, 7)] = 1.0 - 1e-6
    k = rng.standard_normal(7); k /= np.linalg.norm(k)
    D = np.diag(lam)
    j = param_sol3(k, D, lam)
    A = np.eye(7) - np.outer(j, k)
    worst3 = max(worst3, spectral_norm(D @ A))
print("  sol-3 最大谱范数（含奇点邻域） = %.10f" % worst3)

print("=" * 68)
print("验证 4：D = I 时 sol-3 退化为 KDA（j 与 k 共线，j = c k, c∈[0,2]）")
k, _, _ = make_case(6)
lam = np.ones(6)
D = np.eye(6)
cos = []
for _ in range(200):
    j = param_sol3(k, D, lam)
    cos.append(abs(j @ k) / (np.linalg.norm(j) * np.linalg.norm(k)))
print("  |cos(j,k)| 最小值 = %.12f (1.0 表示严格共线)" % min(cos))

print("=" * 68)
print("验证：sol-2 与 sol-1 的等价映射（由 sol-1 的 e 反算 (e0,e1) 后两式重合）")
d = 5
k, D, lam = make_case(d)
S = np.sqrt(lam ** -2 - 1.0)
kt = k / S
nk2 = kt @ kt
s_chk = np.sqrt(1.0 + nk2)          # 用独立变量名，避免与循环变量冲突
denom = 1.0 + s_chk
e = rng.standard_normal(d); e /= np.sqrt(1.0 + e @ e)
# 文章给出的对应关系：e0 = kt·e / sqrt(1+||kt||^2),
#   e1 = (I + kt kt^T)^{-1/2} e  （特征分解精确求逆平方根）
# (I+vv^T)^{-1/2} = I - vv^T/(s(1+s)),  s=sqrt(1+||v||^2)
M = np.eye(d) + np.outer(kt, kt)
w_c, V_c = np.linalg.eigh(M)
Minvh = (V_c * (1.0 / np.sqrt(w_c))) @ V_c.T
e1 = Minvh @ e
e0 = (kt @ e) / s_chk
# 文章结论：由 sol-1 的单位球内向量 e 反算 (e0,e1)，两式给出同一点
j1 = k + S * e + k * (kt @ e) / denom           # sol-1（解析式）
j2 = (1.0 + e0) * k + S * e1                    # sol-2（升维式）
print("  (e0,e1) 落在单位球内: e0^2 + ||e1||^2 = %.12f (<=1 即可)" % (e0 ** 2 + e1 @ e1))
print("  ||j_sol1 - j_sol2|| = %.3e" % np.linalg.norm(j1 - j2))

# ---- 可视化：ellipsoid 在 (j1,j2) 平面的截面与主方向 ----
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

d = 2
k, D, lam = make_case(d)
H = np.diag(lam ** -2 - 1.0) + np.outer(k, k)
w, V = np.linalg.eigh(H)
theta = np.linspace(0, 2 * np.pi, 400)
# 约束 (j-k)^T H^{-1}(j-k) <= 1 ⟹ 边界 j = k + H^{1/2} u, ||u||=1
edge = k + (V @ np.vstack([np.cos(theta) * np.sqrt(w[0]),
                           np.sin(theta) * np.sqrt(w[1])])).T
ax = axes[0]
ax.plot(edge[:, 0], edge[:, 1], 'k-', lw=1.8, label='可行域边界')
ax.plot(k[0], k[1], 'r*', ms=14, label='中心 k')
pts1 = np.array([param_sol1(k, D, lam) for _ in range(500)])
pts3 = np.array([param_sol3(k, D, lam) for _ in range(500)])
ax.scatter(pts1[:, 0], pts1[:, 1], s=6, alpha=.5, label='sol-1 采样')
ax.scatter(pts3[:, 0], pts3[:, 1], s=6, alpha=.5, label='sol-3 采样')
ax.set_aspect('equal'); ax.legend(fontsize=8)
ax.set_title('直接参数化的点全部落在椭球内'); ax.set_xlabel('$j_1$'); ax.set_ylabel('$j_2$')

ax = axes[1]
d = 12
ks = np.linspace(0, 1, 60)
sn = []
for _ in range(30):
    row = []
    for lam0 in ks:
        lam = np.full(d, lam0)
        kk = rng.standard_normal(d); kk /= np.linalg.norm(kk)
        j = param_sol3(kk, np.diag(lam), lam)
        A = np.eye(d) - np.outer(j, kk)
        row.append(spectral_norm(np.diag(lam) @ A))
    sn.append(row)
sn = np.array(sn)
ax.plot(ks, sn.mean(0), 'b-', lw=2)
ax.fill_between(ks, sn.min(0), sn.max(0), alpha=.2)
ax.axhline(1.0, color='r', ls='--', label='谱范数上界 1')
ax.set_xlabel('$\\lambda$（全体对角元相同）'); ax.set_ylabel('$||DA||_2$')
ax.set_title('sol-3 全程满足谱范数 ≤ 1'); ax.legend(fontsize=8)

fig.tight_layout()
fig.savefig('fig_07_05_gdn2_ellipsoid_param.png', dpi=130, bbox_inches='tight')
print("已生成 fig_07_05_gdn2_ellipsoid_param.png")
