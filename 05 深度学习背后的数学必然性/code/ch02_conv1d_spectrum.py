# -*- coding: utf-8 -*-
"""
第 4 章 4.7 前沿进展：一维卷积与残差——感受野如何覆盖整条光谱

Conv1D 的局部感受野按层递推：
    RF_l = RF_{l-1} + (K_l - 1) * d_l * prod_{i<l} s_i
残差分支是恒等映射，只把输入原样加到输出上，不扩大支撑集，
因此感受野仍按上式加法增长，但反向雅可比多了一条 "1" 的直通路径。

本脚本：
1) 用 K=3、dilation=1/2/4/8 的卷积栈解析计算并对矩阵实证感受野，
   再给出指数膨胀下 RF = 2^(L+1) - 1 的闭式，外推到覆盖 2600 点光谱；
2) 生成三类合成光谱（双吸收线间距 60/120/180），用 Conv1D 匹配滤波 +
   自相关池化得到三个特征，最近质心分类，验证平移等变；
3) 对比无残差 / 有残差 8 层链的雅可比范数。

输出：fig_05_02_conv1d_spectrum.png
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(2026)


# ----------------------------------------------------------------------
# 1. 感受野：解析递推 + 矩阵实证（无池化，纯膨胀卷积栈）
# ----------------------------------------------------------------------
def rf_analytic(dilations, k=3):
    rf = 1
    for d in dilations:
        rf += (k - 1) * d
    return rf


def conv_matrix(n, k, d):
    """全为 1 的 K 长卷积核（same 零填充）对应的 n x n 线性算子。"""
    C = np.zeros((n, n))
    half = (k - 1) // 2
    for i in range(n):
        for m in range(k):
            j = i + (m - half) * d
            if 0 <= j < n:
                C[i, j] = 1.0
    return C


def rf_empirical(dilations, n=256, k=3):
    """把线性算子连乘，取中间输出行，量出它实际覆盖的输入跨度。"""
    M = np.eye(n)
    for d in dilations:
        M = conv_matrix(n, k, d) @ M
    row = M[n // 2]
    idx = np.nonzero(row)[0]
    return int(idx.max() - idx.min() + 1)


DS4 = (1, 2, 4, 8)
rf4 = rf_analytic(DS4)
emp4 = rf_empirical(DS4)
rf10 = rf_analytic(tuple(2 ** b for b in range(10)))
rf11 = rf_analytic(tuple(2 ** b for b in range(11)))

print("=== Conv1D 感受野递推（K=3，指数膨胀 1/2/4/8...）===")
print(f"4 层解析感受野 RF = {rf4}，矩阵实证跨度 = {emp4}")
print(f"10 层 / 11 层感受野 = {rf10} / {rf11}  (闭式 2^(L+1)-1)")
print(f"11 层对 2600 点光谱的覆盖率 = {rf11 / 2600.0:.2f} 倍")


# ----------------------------------------------------------------------
# 2. 合成光谱 + Conv1D 匹配滤波 + 自相关池化 + 最近质心分类
# ----------------------------------------------------------------------
L = 800
LAGS = (60, 120, 180)


def make_spectrum(sep):
    """连续谱上叠两条高斯吸收线，间距 sep，整体位置随机（平移等变验证用）。"""
    t = np.arange(L)
    x = 1.0 + 0.015 * np.random.randn(L)
    c = np.random.randint(220, L - 220)
    for off in (-sep / 2.0, sep / 2.0):
        x -= 0.65 * np.exp(-0.5 * ((t - (c + off)) / 8.0) ** 2)
    return x


# Mexican-hat 匹配滤波器，专门响应吸收线的局部凹陷
kt = np.arange(-10, 11)
kernel = (1.0 - (kt / 4.0) ** 2) * np.exp(-kt ** 2 / (2 * 4.0 ** 2))
kernel -= kernel.mean()


def conv1d_same(x, k):
    half = len(k) // 2
    xp = np.pad(x, (half, half))
    out = np.zeros_like(x)
    for m in range(len(k)):
        out += k[m] * xp[m:m + len(x)]
    return out


def features(x):
    r = conv1d_same(x - x.mean(), kernel)
    e = np.maximum(r, 0.0)                       # ReLU：只保留吸收线响应
    e = e / (np.linalg.norm(e) + 1e-12)
    return np.array([np.dot(e[:-lag], e[lag:]) for lag in LAGS])


Xtr, ytr, Xte, yte = [], [], [], []
for cls, sep in enumerate(LAGS):
    for k in range(40):
        f = features(make_spectrum(sep))
        (Xtr if k < 20 else Xte).append(f)
        (ytr if k < 20 else yte).append(cls)
Xtr, ytr = np.array(Xtr), np.array(ytr)
Xte, yte = np.array(Xte), np.array(yte)

centroids = np.array([Xtr[ytr == c].mean(axis=0) for c in range(3)])
pred = np.argmin(((Xte[:, None, :] - centroids[None, :, :]) ** 2).sum(-1), axis=1)
acc = float((pred == yte).mean())

# 平移等变：整条光谱平移 50 点，匹配滤波响应的峰值同步平移 50 点
demo = make_spectrum(60)
r0 = conv1d_same(demo - demo.mean(), kernel)
r1 = conv1d_same(np.roll(demo, 50) - demo.mean(), kernel)
shift_est = int(np.argmax(r1) - np.argmax(r0))

print("=== 合成光谱分类与平移等变 ===")
print(f"最近质心分类测试准确率 = {acc * 100:.1f}%  (训练 60 / 测试 60)")
print(f"光谱平移 50 点后响应峰位移 = {shift_est} 点（严格等变）")


# ----------------------------------------------------------------------
# 3. 残差直通：8 层链的雅可比范数
# ----------------------------------------------------------------------
d_model = 16
WN = []
for _ in range(8):
    W = np.random.randn(d_model, d_model)
    W *= 0.9 / np.linalg.norm(W, 2)          # 每层谱范数固定为 0.9
    WN.append(W)

J_plain = np.eye(d_model)
J_res = np.eye(d_model)
for W in WN:
    J_plain = W @ J_plain
    J_res = (np.eye(d_model) + W) @ J_res
print("=== 8 层链的雅可比范数（每层谱范数 0.9）===")
print(f"无残差：||J|| = {np.linalg.norm(J_plain, 2):.4f}")
print(f"有残差：||J|| = {np.linalg.norm(J_res, 2):.4f}")


# ----------------------------------------------------------------------
# 绘图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.6))

ax = axes[0]
bl = np.arange(1, 12)
rf_dil = [rf_analytic(tuple(2 ** b for b in range(m))) for m in bl]
rf_plain = [1 + 3 * m * (3 - 1) for m in bl]      # 3 个 K=3，无膨胀
ax.semilogy(bl, rf_dil, 'o-', color='crimson', lw=2.2, label='K=3, dilation 1,2,4,...')
ax.semilogy(bl, rf_plain, 's--', color='royalblue', lw=1.8, label='K=3, no dilation')
ax.axhline(2600, color='gray', ls=':', lw=1.5)
ax.text(1.1, 2900, 'LAMOST spectrum length 2600', fontsize=9, color='gray')
ax.set_xlabel('Number of Conv1D layers L')
ax.set_ylabel('Receptive field (log scale)')
ax.set_title(r'RF $=2^{L+1}-1$ under exponential dilation')
ax.grid(True, which='both', ls=':', alpha=0.5)
ax.legend(fontsize=8.5)

ax = axes[1]
for cls, sep in enumerate(LAGS):
    x = make_spectrum(sep)
    ax.plot(x + cls * 1.8, lw=1.0, color=['#1f77b4', '#2ca02c', '#d62728'][cls],
            label=f'class {cls}: separation {sep}')
ax.set_xlabel('Wavelength index')
ax.set_ylabel('Flux (offset)')
ax.set_title('Synthetic spectra with two absorption lines')
ax.legend(fontsize=8)
ax.grid(True, ls=':', alpha=0.4)

ax = axes[2]
ax.scatter(Xte[yte == 0, 0], Xte[yte == 0, 1], s=22, alpha=0.7, label='class 0 (60)')
ax.scatter(Xte[yte == 1, 0], Xte[yte == 1, 1], s=22, alpha=0.7, label='class 1 (120)')
ax.scatter(Xte[yte == 2, 0], Xte[yte == 2, 1], s=22, alpha=0.7, label='class 2 (180)')
ax.scatter(centroids[:, 0], centroids[:, 1], marker='X', s=140, c='black',
           label='centroids')
ax.set_xlabel(r'Autocorrelation at lag 60')
ax.set_ylabel(r'Autocorrelation at lag 120')
ax.set_title(f'Conv1D features, test accuracy {acc * 100:.1f}%')
ax.legend(fontsize=8)
ax.grid(True, ls=':', alpha=0.4)

fig.tight_layout()
fig.savefig('fig_05_02_conv1d_spectrum.png', dpi=150, bbox_inches='tight')
print("saved: fig_05_02_conv1d_spectrum.png")
