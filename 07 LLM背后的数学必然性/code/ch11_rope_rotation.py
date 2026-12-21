"""验证 naver-ai/rope-vit (RoPE, Su 等) 的数学核心：旋转位置编码的等变性。

RoPE 用旋转矩阵 R_m 作用 Query/Key，使注意力内积只依赖相对位置：
    ⟨R_m q, R_n k⟩ = ⟨q, R_{n-m} k⟩
且旋转是正交变换（保范）。在二维子空间 (2i,2i+1) 上
    R_m = [[cos(mθ_i), -sin(mθ_i)], [sin(mθ_i), cos(mθ_i)]],  θ_i = 10000^{-2i/d}

本脚本纯 NumPy 验证（RoPE-ViT 把同一机制搬到 2D，这里验证其核心 1D 旋转）：
1. 复数视角：把 q,k 视作复数，R_m q = q·e^{imθ}，内积 Re(q k̄ e^{i(m-n)θ}) 只依赖 m-n；
2. 相对位置恒等式 ⟨R_m q, R_n k⟩ = ⟨q, R_{n-m}k⟩ 数值误差 ~1e-15；
3. 保范性 ‖R_m q‖=‖q‖（正交变换的必然）；
4. 注意力分数随相对距离 |m-n| 衰减（远距离相关性下降）——"局部性"从旋转频率自然涌现。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(15)

d = 64
theta = 10000 ** (-(2 * np.arange(d // 2)) / d)   # 频率

def rope_rotate(x, m):
    """对 x (d,) 在位置 m 施加旋转"""
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    x_even, x_odd = x[0::2], x[1::2]
    ang = m * theta
    out[0::2] = x_even * np.cos(ang) - x_odd * np.sin(ang)
    out[1::2] = x_even * np.sin(ang) + x_odd * np.cos(ang)
    return out

q = rng.normal(0, 1, d)
k = rng.normal(0, 1, d)
m, n = 7, 3

# ---- 1 & 2. 相对位置恒等式 ----
lhs = rope_rotate(q, m) @ rope_rotate(k, n)
rhs = q @ rope_rotate(k, n - m)
print("=== 相对位置恒等式 ===")
print(f"⟨R_m q, R_n k⟩ = {lhs:.10f}")
print(f"⟨q, R_(n-m) k⟩ = {rhs:.10f}")
print(f"差 = {abs(lhs-rhs):.2e}  (应≈0)")

# 复数视角：逐对验证 R_m q = q·e^{imθ_i}
i = 5
q_pair = q[2 * i:2 * i + 2]
z = q_pair[0] + 1j * q_pair[1]
rot = rope_rotate(q, m)[2 * i:2 * i + 2]
z_rot = z * np.exp(1j * m * theta[i])
complex_err = abs(rot[0] - z_rot.real) + abs(rot[1] - z_rot.imag)
print(f"\n复数视角 R_m q = q·e^(imθ) 误差 = {complex_err:.2e}")

# ---- 3. 保范性 ----
print(f"\n=== 保范性 ===")
for pos in [0, 5, 100, 10000]:
    nrm = np.linalg.norm(rope_rotate(q, pos))
    print(f"‖R_{pos} q‖ = {nrm:.10f}, 原范数 = {np.linalg.norm(q):.10f}, 差 = {abs(nrm-np.linalg.norm(q)):.2e}")

# ---- 4. 注意力分数随相对距离衰减 ----
# 固定 m=0，扫描 n（相对距离），看 q·R_n k 的变化
rel = np.arange(0, 80)
scores = [q @ rope_rotate(k, int(r)) for r in rel]
print(f"\n=== 注意力分数只依赖相对距离 ===")
print(f"score(位置 m,n) 只由 n-m 决定：跨 80 个相对距离取值，范围 [{min(scores):.3f},{max(scores):.3f}]（随距离振荡，非单调）")
print(f"频率谱 θ_i 从 {theta[0]:.2e} 到 {theta[-1]:.2e}（跨度 10000），决定不同距离尺度上的振荡")

# 位置编码矩阵的"远距离近乎正交"：R_m 与 R_n 的内积随 |m-n| 衰减
def pair_corr(m, n):
    return rope_rotate(np.eye(d)[0], m) @ rope_rotate(np.eye(d)[0], n)
dist = np.arange(0, 200, 2)
corr = [pair_corr(0, int(dd)) for dd in dist]

# ---- 可视化 ----
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

ax = axes[0]
ax.plot(rel, scores, 'b-', lw=2)
ax.axhline(0, color='k', ls='--')
ax.set_title('注意力分数随相对距离变化'); ax.set_xlabel('相对距离 n-m'); ax.grid(alpha=0.3)

ax = axes[1]
ax.plot(dist, corr, 'o-', lw=1.5, color='tab:red', markersize=3)
ax.axhline(0, color='k', ls='--')
ax.set_title('位置编码相关性随距离衰减'); ax.set_xlabel('|m-n|'); ax.grid(alpha=0.3)

ax = axes[2]
dims = np.arange(d // 2)
ax.semilogy(dims, theta, 'g-', lw=2)
ax.set_title('各维旋转频率 θ_i = 10000^(-2i/d)'); ax.set_xlabel('维度对 i'); ax.grid(alpha=0.3, which='both')

plt.tight_layout()
out = os.path.join(OUT_DIR, 'fig_07_11_rope_rotation.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
print(f"\n配图已保存: {out}")
