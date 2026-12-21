# -*- coding: utf-8 -*-
"""2.16 Barron 光滑性：把逼近误差拆成"无限宽极限 + 有限离散化"
论文：Barron Smoothness for Layers in Deep Neural Networks (arXiv:2611.34805)

核心思想：为深度网络建立逼近误差界，分两步：
  1. 先求每一层在"无限宽"下的最优极限（用 Barron 范数刻画函数类）；
  2. 再把无限宽离散化到有限宽度 m，离散误差按 O(1/sqrt(m)) 衰减。

Barron 空间的函数 f 满足 f(x)=∫ a(w) σ(w·x+b) dμ(w)，其 Barron 范数
  γ(f)=inf ∫|a(w)| dμ；单隐藏层网络对这类函数的逼近误差 ≤ γ(f)/sqrt(m)。
本脚本数值验证：
  1. 目标函数用两层 sigmoid 网络（有限宽度）生成；
  2. 用不同宽度 m 的学生网络拟合，验证误差 ~ C/sqrt(m)；
  3. 逐层 Barron 范数与离散化误差的关系。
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
rng = np.random.default_rng(34805)

# 目标函数：有限宽度 sigmoid 网络（Barron 函数）
def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -50, 50)))

d = 5
W_true = rng.standard_normal((d, 12)) * 0.8
a_true = rng.standard_normal(12)
b_true = rng.standard_normal(12)
X = rng.standard_normal((3000, d))
y = sigmoid(X @ W_true + b_true) @ a_true

# 学生网络：宽度 m，拟合输出层（特征固定为随机特征 -> 线性回归，凸问题）
widths = [4, 8, 16, 32, 64, 128, 256]
errs = []
for m in widths:
    W = rng.standard_normal((d, m)) * 0.8
    b = rng.standard_normal(m)
    Phi = sigmoid(X @ W + b)
    a_hat = np.linalg.lstsq(Phi, y, rcond=None)[0]
    err = np.sqrt(np.mean((Phi @ a_hat - y) ** 2))
    errs.append(err)
errs = np.array(errs)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
ax = axes[0]
ax.loglog(widths, errs, 'o-', color='#d62728', lw=2, label='实测 RMSE')
# 拟合 C/sqrt(m)
C = errs[0] * np.sqrt(widths[0])
ax.loglog(widths, C / np.sqrt(np.array(widths)), '--', color='#1f77b4', lw=2, label='$C/\\sqrt{m}$ 参考')
slope = np.polyfit(np.log(widths), np.log(errs), 1)[0]
ax.set_xlabel('网络宽度 m'); ax.set_ylabel('逼近误差 RMSE')
ax.set_title(f'(A) 误差 ~ $m^{{{slope:.2f}}}$ (理论 -0.5)'); ax.legend(); ax.grid(alpha=.3)

ax = axes[1]
# Barron 范数的代理：目标系数 L1 范数，与所需宽度正相关
barron_proxy = np.sum(np.abs(a_true))
ax.bar(['目标 Barron 范数(代理)', '有限宽残差(×10)'], [barron_proxy, errs[-1]*10], color=['#2ca02c', '#ff7f0e'], alpha=.85)
ax.set_title(f'(B) $\\gamma(f)$≈{barron_proxy:.2f} 决定误差前因子')
ax.grid(alpha=.3, axis='y')

plt.tight_layout()
out = os.path.join(HERE, 'fig_05_02_barron_smoothness.png')
plt.savefig(out, dpi=120, bbox_inches='tight')
print(f'[OK] 图已保存: {out}')
print(f'误差-宽度拟合斜率 = {slope:.3f} (理论 -0.5)')
print(f'宽度 4->256: RMSE {errs[0]:.4f} -> {errs[-1]:.4f}')
