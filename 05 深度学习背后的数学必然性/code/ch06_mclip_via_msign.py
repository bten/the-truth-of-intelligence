"""
通过 msign 计算奇异值裁剪 mclip：嵌套、去嵌套与误差抵消
参考：苏剑林《通过msign来计算奇异值裁剪mclip（下）》
      https://spaces.ac.cn/archives/11059

目标：mclip_{[α,β]}(M) 把 M 的奇异值裁剪到 [α,β]。
理论通解（α,β 一般）：
  2 mclip = (α+β) msign(M)
            + (αI - M msign(M)^T) msign(α msign(M) - M)
            - (βI - M msign(M)^T) msign(β msign(M) - M)
取 α=0,β=1 得到两段 msign 的初始形式：
  mclip = [M + msign(M) + (I - M msign(M)^T) msign(M - msign(M))]/2
去嵌套后：
  mclip = [M + msign(M) + (msign(M)-M) msign(M^T M - I)]/2
取 α=-1,β=1（奇函数）并去嵌套：
  mclip = [(msign(M)+M) msign(M^T M + I) + (msign(M)-M) msign(M^T M - I)]/2
第三式多算一次 msign，但能让大奇异值处的误差相互抵消。

运行：python ch06_mclip_via_msign.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

COEFS = [(8.287212018145622, -23.59588651909882, 17.300387312530923),
         (4.107059111542197, -2.9478499167379084, 0.54484310829266),
         (3.9486908534822938, -2.908902115962947, 0.5518191394370131),
         (3.3184196573706055, -2.488488024314878, 0.5100489401237208),
         (2.3006520199548186, -1.6689039845747518, 0.4188073119525678),
         (1.8913014077874002, -1.2679958271945908, 0.37680408948524996),
         (1.875, -1.25, 0.375)]


def msign_ns(X, steps=4):
    Y = X.copy()
    Y = Y / np.sqrt(np.sum(Y * Y) + 1e-20)
    I = np.eye(Y.shape[0])
    for a, b, c in (COEFS[:steps] + COEFS[-1:] * max(steps - 7, 0)):
        a, b, c = a / 1.01, b / 1.01 ** 3, c / 1.01 ** 5
        U = Y @ Y.T
        Y = a * Y + (b * U + c * U @ U) @ Y
    return Y


def msign_exact(X):
    U, s, Vh = np.linalg.svd(X, full_matrices=False)
    return U @ np.diag(np.sign(s)) @ Vh


def mclip_exact(M):
    U, s, Vh = np.linalg.svd(M, full_matrices=False)
    return U @ np.diag(np.clip(s, 0, 1)) @ Vh


def mclip_v1(M, msign):
    ms1 = msign(M)
    ms2 = msign(M - ms1)
    return (M + ms1 + ms2 - M @ ms1.T @ ms2) / 2


def mclip_v2(M, msign):
    ms1 = msign(M)
    ms2 = msign(M.T @ M - np.eye(M.shape[0]))
    return (M + ms1 + (ms1 - M) @ ms2) / 2


def mclip_v3(M, msign):
    ms1 = msign(M)
    ms2 = msign(M.T @ M + np.eye(M.shape[0]))
    ms3 = msign(M.T @ M - np.eye(M.shape[0]))
    return ((ms1 + M) @ ms2 + (ms1 - M) @ ms3) / 2


def make_matrix(smax, n=192):
    U, _ = np.linalg.qr(np.random.default_rng(42).standard_normal((n, n)))
    V, _ = np.linalg.qr(np.random.default_rng(7).standard_normal((n, n)))
    s = np.linspace(smax, 1e-3, n)
    return U @ np.diag(s) @ V.T


M = make_matrix(1000.0)
exact = mclip_exact(M)

print('=== 精确 msign 下三式都应等于 mclip ===')
for name, f in [('v1', mclip_v1), ('v2', mclip_v2), ('v3', mclip_v3)]:
    err = np.linalg.norm(f(M, msign_exact) - exact) / np.linalg.norm(exact)
    print(f'{name}: 相对误差 {err:.2e}')

print('\n=== 少量 Newton–Schulz 步数下的误差（s_max=1000） ===')
steps_list = [2, 3, 4, 5, 6]
errs = {k: [] for k in ['v1', 'v2', 'v3']}
for st in steps_list:
    ms = lambda X, st=st: msign_ns(X, steps=st)
    for name, f in [('v1', mclip_v1), ('v2', mclip_v2), ('v3', mclip_v3)]:
        e = np.linalg.norm(f(M, ms) - exact) / np.linalg.norm(exact)
        errs[name].append(e)
    print(f'steps={st}: v1={errs["v1"][-1]:.3e}, v2={errs["v2"][-1]:.3e}, v3={errs["v3"][-1]:.3e}')

# 不同最大奇异值
smax_list = [10, 100, 1000, 10000]
errs_smax = {k: [] for k in ['v1', 'v2', 'v3']}
for smax in smax_list:
    Ms = make_matrix(float(smax))
    ex = mclip_exact(Ms)
    ms = lambda X: msign_ns(X, steps=4)
    for name, f in [('v1', mclip_v1), ('v2', mclip_v2), ('v3', mclip_v3)]:
        errs_smax[name].append(np.linalg.norm(f(Ms, ms) - ex) / np.linalg.norm(ex))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

ax = axes[0]
for name in ['v1', 'v2', 'v3']:
    ax.semilogy(steps_list, errs[name], 'o-', label=name)
ax.set_xlabel('msign 迭代步数')
ax.set_ylabel('相对误差')
ax.set_title('少量迭代下的 mclip 误差')
ax.legend()
ax.grid(alpha=0.3, which='both')

ax = axes[1]
x = np.arange(len(smax_list))
for i, name in enumerate(['v1', 'v2', 'v3']):
    ax.bar(x + (i - 1) * 0.25, errs_smax[name], width=0.25, label=name)
ax.set_xticks(x)
ax.set_xticklabels([str(v) for v in smax_list])
ax.set_yscale('log')
ax.set_xlabel('最大奇异值')
ax.set_ylabel('相对误差')
ax.set_title('大奇异值下的误差抵消效果（4 步）')
ax.legend()
ax.grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('fig_05_06_mclip_via_msign.png', dpi=150)
print('\n图已保存：fig_05_06_mclip_via_msign.png')
