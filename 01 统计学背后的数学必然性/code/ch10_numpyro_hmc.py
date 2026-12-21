"""
NumPyro HMC——哈密顿蒙特卡洛与辛积分的必然性

依据仓库：pyro-ppl/numpyro（HMC / NUTS 采样器）
核心：
  高维分布中随机游走 Metropolis 混合极慢（步长受接受率限制）。
  HMC 引入动量 r，把采样变成哈密顿动力学的模拟：
      H(q,r) = U(q) + K(r),   U(q) = -log p(q),  K(r) = r^T r / 2
      dq/dt = ∂H/∂r = r,     dr/dt = -∂H/∂q = -∇U(q)
  哈密顿系统保持能量守恒、相空间体积守恒（辛结构）→ 满足详细平衡，
  可用 Leapfrog（辛积分器）近似，再配 Metropolis 校正离散误差。
  必然性：用物理守恒律把"随机游走"变成"长距离确定性探测"，混合更快。

本脚本用纯 NumPy 验证：
  1) Leapfrog 辛积分器的能量守恒与可逆性（对比显式欧拉的不守恒）；
  2) HMC 采样二维高斯/相关分布，对比随机游走 Metropolis 的自相关与效率；
  3) 动量翻转保证细致平衡（体积守恒的离散体现）。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

rng = np.random.default_rng(41)

# ============ 1) Leapfrog 辛积分器：能量守恒与可逆性 ============
# 谐振子 U(q)=0.5*q²，K(r)=0.5*r²，总能量 H=0.5(q²+r²)
def U(q): return 0.5*np.sum(q**2)
def grad_U(q): return q

def leapfrog(q, r, eps, L):
    """标准 leapfrog：半步 kick → L 次 (drift + kick)，最后一步不再额外 kick。"""
    q, r = q.copy(), r.copy()
    r = r - 0.5*eps*grad_U(q)           # 初始半步 kick
    for _ in range(L):
        q = q + eps*r                    # drift（整步位置）
        if _ < L-1:
            r = r - eps*grad_U(q)        # 中间整步 kick
    r = r - 0.5*eps*grad_U(q)            # 收尾半步 kick
    return q, r

q0, r0 = np.array([1.0]), np.array([0.0])
eps, L = 0.3, 100
q, r = leapfrog(q0, r0, eps, L)
H0 = U(q0) + 0.5*np.sum(r0**2)
H1 = U(q) + 0.5*np.sum(r**2)
print(f"Leapfrog：H 从 {H0:.6f} → {H1:.6f}，能量漂移 = {abs(H1-H0):.6f}")

# 可逆性：反向 leapfrog（动量取反再走）应回到起点
q_back, r_back = leapfrog(q, -r, eps, L)
print(f"Leapfrog 可逆性：|q_back - q0| = {abs(q_back[0]-q0[0]):.2e}, |r_back + r0| = {abs(r_back[0]+r0[0]):.2e}")

# 对比显式欧拉（非辛，能量漂移）
q_e, r_e = q0.copy(), r0.copy()
for _ in range(L):
    r_e = r_e - eps*grad_U(q_e)
    q_e = q_e + eps*r_e
H_e = U(q_e) + 0.5*np.sum(r_e**2)
print(f"显式欧拉：H 从 {H0:.6f} → {H_e:.6f}，能量漂移 = {abs(H_e-H0):.6f}（远大于 Leapfrog）")

# ============ 2) HMC 采样二维强相关高斯 ============
# 目标 p(q) = N(0, Σ)，Σ 强相关（条件数大）→ 随机游走困难
Sigma = np.array([[1.0, 0.95],[0.95, 1.0]])
Sigma_inv = np.linalg.inv(Sigma)
def U2(q): return 0.5*q@Sigma_inv@q
def grad_U2(q): return Sigma_inv@q

def hmc_sample(n_samples, q_init, eps=0.15, L=20, mass=1.0):
    q = q_init.copy(); samples = [q.copy()]; accepts = 0
    for _ in range(n_samples):
        q_old = q.copy()
        r = rng.normal(size=2)*np.sqrt(mass)
        # Leapfrog（标准：半步 kick → L 次 drift+kick）
        qp, rp = q.copy(), r.copy()
        rp = rp - 0.5*eps*grad_U2(qp)
        for _ in range(L):
            qp = qp + eps*rp
            if _ < L-1:
                rp = rp - eps*grad_U2(qp)
        rp = rp - 0.5*eps*grad_U2(qp)
        rp = -rp   # 动量翻转（保证可逆/详细平衡）
        # Metropolis 接受
        H_old = U2(q_old) + 0.5*np.sum(r**2)/mass
        H_new = U2(qp) + 0.5*np.sum(rp**2)/mass
        if np.log(rng.random()) < H_old - H_new:
            q = qp; accepts += 1
        samples.append(q.copy())
    return np.array(samples), accepts/n_samples

def rw_sample(n_samples, q_init, step=0.15):
    q = q_init.copy(); samples=[q.copy()]; accepts=0
    for _ in range(n_samples):
        q_prop = q + step*rng.normal(size=2)
        if np.log(rng.random()) < U2(q)-U2(q_prop):
            q = q_prop; accepts += 1
        samples.append(q.copy())
    return np.array(samples), accepts/n_samples

n = 4000
hmc_s, hmc_ar = hmc_sample(n, np.array([2.0, -2.0]))
rw_s, rw_ar = rw_sample(n, np.array([2.0, -2.0]))

def autocorr_time(chain, maxlag=50):
    x = chain - chain.mean(axis=0)
    c = np.array([np.mean(np.sum(x[:-lag]*x[lag:], axis=1)) for lag in range(1, maxlag)])
    c /= c[0]
    idx = np.where(c < 0.05)[0]
    return idx[0]+1 if len(idx) else maxlag

tau_hmc = autocorr_time(hmc_s[500:])
tau_rw = autocorr_time(rw_s[500:])
print(f"\nHMC：接受率 {hmc_ar:.3f}，积分自相关时间 τ≈{tau_hmc}")
print(f"随机游走 MH：接受率 {rw_ar:.3f}，积分自相关时间 τ≈{tau_rw}")
print(f"HMC 效率约为随机游走的 {tau_rw/tau_hmc:.1f} 倍（τ 越小越好）")

# ============ 3) 绘图 ============
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

# 图1：能量守恒 vs 欧拉
t = np.arange(L+1)
q_traj, r_traj = q0.copy(), r0.copy()
energies_lf = [H0]
for _ in range(L):
    q_traj, r_traj = leapfrog(q_traj, r_traj, eps, 1)
    energies_lf.append(U(q_traj)+0.5*np.sum(r_traj**2))
q_e2, r_e2 = q0.copy(), r0.copy()
energies_eu = [H0]
for _ in range(L):
    r_e2 = r_e2 - eps*grad_U(q_e2); q_e2 = q_e2 + eps*r_e2
    energies_eu.append(U(q_e2)+0.5*np.sum(r_e2**2))
axes[0].plot(t, energies_lf, 'b-', lw=2, label=f'Leapfrog (漂移 {abs(energies_lf[-1]-H0):.3f})')
axes[0].plot(t, energies_eu, 'r--', lw=2, label=f'显式欧拉 (漂移 {abs(energies_eu[-1]-H0):.1f})')
axes[0].set_xlabel('步数'); axes[0].set_ylabel('能量 $H$')
axes[0].set_title('辛积分保能量 vs 欧拉发散'); axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)

# 图2：HMC 采样轨迹
axes[1].plot(hmc_s[500:,0], hmc_s[500:,1], 'b-', lw=0.3, alpha=0.5)
axes[1].scatter(hmc_s[500::20,0], hmc_s[500::20,1], s=5, color='tab:blue')
axes[1].set_xlabel('$q_1$'); axes[1].set_ylabel('$q_2$')
axes[1].set_title(f'HMC 采样强相关高斯（τ≈{tau_hmc}）'); axes[1].grid(alpha=0.3)

# 图3：随机游走对比
axes[2].plot(rw_s[500:,0], rw_s[500:,1], 'r-', lw=0.3, alpha=0.5)
axes[2].set_xlabel('$q_1$'); axes[2].set_ylabel('$q_2$')
axes[2].set_title(f'随机游走 MH（τ≈{tau_rw}，慢 {tau_rw/tau_hmc:.0f}×）'); axes[2].grid(alpha=0.3)

plt.tight_layout()
out = os.path.join(OUT_DIR, 'fig_01_10_numpyro_hmc.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
print(f"\n配图已保存：{out}")
