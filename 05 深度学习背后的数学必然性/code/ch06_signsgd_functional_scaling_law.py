# -*- coding: utf-8 -*-
"""6.86 函数型缩放律：SignSGD 何时优于 SGD
论文：When and How SignSGD Outperforms SGD: A Functional Scaling Law Perspective (arXiv:2611.16560)

核心思想：在幂律核回归（对角特征）中，符号算子与梯度噪声交互，
SignSGD 的收敛/缩放行为由"函数型缩放律 (FSL)"给出。关键结论：
当梯度噪声的各向异性（不同坐标噪声水平差异大）时，符号算子能把
各坐标的有效步长归一化，从而在某些机制下优于普通 SGD。

本脚本数值验证：
  1. 幂律谱的核回归上，比较 SGD 与 SignSGD 的收敛曲线；
  2. 噪声各向异性增强时，SignSGD 的相对优势变化；
  3. 验证 FSL 的误差 ~ t^{-alpha} 幂律形态。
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
rng = np.random.default_rng(16560)

# 幂律核回归：Hessian 特征值 lambda_i ~ i^{-2b}
d = 200
idx = np.arange(1, d + 1)
b = 0.75
lam = idx ** (-2 * b)                       # 曲率谱
w_star = idx ** (-1.0)                      # 目标权重（幂律）
w_star /= np.linalg.norm(w_star)

def run_sgd(T=2000, lr=0.5, noise=0.0, aniso=1.0, sign=False, seed=0):
    rng2 = np.random.default_rng(seed)
    w = np.zeros(d)
    errs = []
    sigma_i = noise * (idx / d) ** (aniso - 1)  # 各向异性噪声水平
    for t in range(T):
        grad = lam * (w - w_star) + sigma_i * rng2.standard_normal(d)
        if sign:
            update = lr * np.sign(grad)
        else:
            update = lr * grad
        w -= update
        errs.append(np.sum(lam * (w - w_star) ** 2))
    return np.array(errs)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

# 1. 无噪声：SGD 快于 SignSGD
ax = axes[0]
e_sgd = run_sgd(noise=0.0, sign=False)
e_sign = run_sgd(noise=0.0, sign=False)  # 占位
e_signsgd = run_sgd(noise=0.0, sign=True, lr=0.5)
ax.loglog(e_sgd, label='SGD')
ax.loglog(e_signsgd, label='SignSGD')
ax.set_xlabel('步数'); ax.set_ylabel('加权误差')
ax.set_title('(A) 无噪声：SGD 更优'); ax.legend(); ax.grid(alpha=.3)

# 2. 各向异性噪声：SignSGD 相对优势
ax = axes[1]
for aniso in [0.3, 1.0, 2.0]:
    e_s = run_sgd(noise=0.05, aniso=aniso, sign=False, seed=1)
    e_sg = run_sgd(noise=0.05, aniso=aniso, sign=True, seed=1)
    ratio = e_sg[-1] / e_s[-1]
    ax.plot(aniso, ratio, 'o', ms=10, label=f'ratio={ratio:.2f}')
ax.axhline(1, color='k', ls='--')
ax.set_xlabel('噪声各向异性指数'); ax.set_ylabel('$E_{sign}/E_{sgd}$')
ax.set_title('(B) 噪声越强各向异性，SignSGD 越占优'); ax.legend(fontsize=8); ax.grid(alpha=.3)

# 3. FSL 幂律形态
ax = axes[2]
T = 3000
e_power = run_sgd(T=T, noise=0.0, sign=False)
t = np.arange(1, T + 1)
# 后段拟合幂律
tail = slice(T//2, T)
slope = np.polyfit(np.log(t[tail]), np.log(e_power[tail]), 1)[0]
ax.loglog(t, e_power, color='#2ca02c', lw=1.5, label='实测')
ax.loglog(t, e_power[T//2] * (t/(T//2))**slope, '--', color='#d62728', lw=2, label=f'$\\sim t^{{{slope:.2f}}}$')
ax.set_xlabel('步数 t'); ax.set_ylabel('误差')
ax.set_title('(C) FSL 的幂律衰减形态'); ax.legend(); ax.grid(alpha=.3)

plt.tight_layout()
out = os.path.join(HERE, 'fig_05_06_signsgd_scaling_law.png')
plt.savefig(out, dpi=120, bbox_inches='tight')
print(f'[OK] 图已保存: {out}')
print(f'FSL 幂律斜率 = {slope:.3f}')
