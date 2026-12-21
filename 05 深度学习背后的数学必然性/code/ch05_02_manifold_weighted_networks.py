# -*- coding: utf-8 -*-
"""2.17 流形加权神经网络：李群轨道上的权重 + 残差通道
论文：Manifold-Weighted Neural Networks (arXiv:2612.07950)

核心定理：权重取值于经典李群作用轨道流形 M（如 SO(2)、O(d)）的网络，
带残差连接时在 L^p(K) 中普适；不带残差时一般不普适。
本质：正交权重是等距映射（保持范数），ReLU 只会削减能量，
因此无残差的流形网络输出范数被输入范数封顶；残差提供恒等通道，
使网络可以表示"放大/恒等"分量，从而恢复普适性。

本脚本数值验证：
  1. 正交（SO(2)）权重作用保持向量范数——等距性；
  2. 在紧集上拟合非线性目标 g(x)=x_1+0.3*x_2^2，比较
     流形加权 MLP（无残差）与流形加权 ResNet（有残差）的拟合误差；
  3. ReLU 的能量单调削减效应。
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
    return fm.FontProperties(family='DejaVu Sans')


cn = get_chinese_font()
plt.rcParams['font.sans-serif'] = [cn.get_name(), 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(7950)

# ---------- 1. SO(2) 权重等距性 ----------
angles = np.linspace(0, 2 * np.pi, 400)
x0 = np.array([1.0, 0.0])
norms = []
for th in angles:
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    norms.append(np.linalg.norm(R @ x0))
norms = np.array(norms)
print("SO(2) 作用范数: min=%.10f max=%.10f (应恒为 1)" % (norms.min(), norms.max()))

# ReLU 后能量单调削减
th = 2.0
R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
v = R @ np.array([1.0, 0.2])
p = np.maximum(v, 0)
print("ReLU 能量: ||Rx||^2=%.5f -> ||ReLU(Rx)||^2=%.5f (单调不增)" % (np.linalg.norm(v) ** 2, np.linalg.norm(p) ** 2))

# ---------- 2. 拟合实验 ----------
# 目标含放大分量 1.8*x_1：等距权重 + ReLU 的输出范数被 ||x|| 封顶，
# 无残差时无法表示"放大"，这正是残差连接不可或缺的机理。
n = 400
X = rng.uniform(-1, 1, size=(n, 2))
y = 1.8 * X[:, 0] + 0.3 * X[:, 1] ** 2


def forward(X, th1, th2, residual):
    R = np.array([[np.cos(th1), -np.sin(th1)], [np.sin(th1), np.cos(th1)]])
    h = np.maximum(X @ R.T, 0.0)          # 流形加权第一层 + ReLU
    w2 = np.array([np.cos(th2), np.sin(th2)])  # 输出层单位向量（Stiefel V_1(R^2)）
    out = h @ w2
    return out + X[:, 0] if residual else out


def train(residual, steps=2500, lr=0.02):
    th1, th2 = rng.uniform(0, 2 * np.pi, size=2)
    loss_curve = []

    def loss(a, b):
        return np.mean((forward(X, a, b, residual) - y) ** 2)

    for t in range(steps):
        eps = 1e-5
        g1 = (loss(th1 + eps, th2) - loss(th1 - eps, th2)) / (2 * eps)
        g2 = (loss(th1, th2 + eps) - loss(th1, th2 - eps)) / (2 * eps)
        th1 -= lr * g1
        th2 -= lr * g2
        if t % 25 == 0:
            loss_curve.append(loss(th1, th2))
    return np.array(loss_curve), loss(th1, th2)


loss_nores, mse_nores = train(False)
loss_res, mse_res = train(True)
print("拟合 MSE: 流形MLP(无残差)=%.6f, 流形ResNet(有残差)=%.6f" % (mse_nores, mse_res))
print("残差带来的误差下降倍数: %.2fx" % (mse_nores / max(mse_res, 1e-12)))

# ---------- 绘图 ----------
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))

ax[0].plot(angles, norms, 'b-', lw=2, label=r'$\|R_\theta x_0\|$')
ax[0].axhline(1, color='r', ls='--', lw=1.5, label='单位圆')
ax[0].set_xlabel(r'李群参数 $\theta$')
ax[0].set_ylabel('范数')
ax[0].set_title('(a) SO(2) 权重是等距映射')
ax[0].legend(fontsize=9)
ax[0].grid(alpha=0.3)

ax[1].semilogy(np.arange(len(loss_res)) * 25, np.maximum(loss_res, 1e-8), 'r-', lw=2, label='流形 ResNet（有残差）')
ax[1].semilogy(np.arange(len(loss_nores)) * 25, np.maximum(loss_nores, 1e-8), 'b-', lw=2, label='流形 MLP（无残差）')
ax[1].set_xlabel('训练步数')
ax[1].set_ylabel('MSE（对数轴）')
ax[1].set_title('(b) 残差连接恢复普适性')
ax[1].legend(fontsize=9)
ax[1].grid(alpha=0.3, which='both')

# 残差的作用示意：恒等通道提供"放大"能力
xs = np.linspace(-1, 1, 200)
ys = 1.8 * xs + 0.3 * 0.25
ax[2].plot(xs, ys, 'k-', lw=2, label=r'目标 $g(x)=1.8x_1+0.3x_2^2$')
ax[2].scatter(X[:, 0], y, s=8, alpha=0.25, c='gray', label='样本')
ax[2].set_xlabel(r'$x_1$')
ax[2].set_ylabel(r'$g(x)$')
ax[2].set_title(r'(c) 残差通道 $x_1$ 提供恒等/放大分量')
ax[2].legend(fontsize=9)
ax[2].grid(alpha=0.3)

plt.tight_layout()
out = os.path.join(HERE, 'fig_05_02_manifold_weighted.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
plt.close()
print("图已保存:", out)
