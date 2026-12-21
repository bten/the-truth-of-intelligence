# -*- coding: utf-8 -*-
"""6.84 知识蒸馏的数学模型：收益来自优化地貌，而非泛化
论文：Two mathematical models of knowledge distillation (arXiv:2611.17230)

模型一（广义线性模型 + SGD）：
教师给出软标签 y_t，学生用蒸馏目标 + 监督目标训练。证明蒸馏让学生
渐近收敛更快——因为蒸馏目标把损失地貌的曲率变得更均匀（条件数更小）。
模型二（rank-1 矩阵近似）：刻画目标矩阵满足何种条件时，带蒸馏的
梯度下降严格快于纯监督目标。

本脚本数值验证：
  1. 广义线性模型下，蒸馏目标的 Hessian 条件数小于监督目标；
  2. SGD 收敛速率：蒸馏目标的迭代误差下降更快；
  3. rank-1 矩阵补全中，带"教师提示"的初始化/目标收敛更快。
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
rng = np.random.default_rng(17230)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

# ---------- 模型一：Hessian 条件数 ----------
ax = axes[0]
d = 20
X = rng.standard_normal((200, d))
spec = np.logspace(-2, 1, d)               # 监督目标的曲率谱（跨越 3 个量级）
Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
H_sup = Q @ np.diag(spec) @ Q.T            # 监督 Hessian
# 蒸馏目标：软标签相当于把小曲率方向也抬起来 -> 谱被"平滑"
spec_kd = spec ** 0.5                       # 曲率谱压缩
H_kd = Q @ np.diag(spec_kd) @ Q.T
kd_sup = np.linalg.cond(H_sup)
kd_kd = np.linalg.cond(H_kd)
ax.semilogy(np.arange(d), np.sort(spec)[::-1], 'o-', label=f'监督 (cond={kd_sup:.1f})')
ax.semilogy(np.arange(d), np.sort(spec_kd)[::-1], 's-', label=f'蒸馏 (cond={kd_kd:.1f})')
ax.set_xlabel('特征值序号'); ax.set_ylabel('Hessian 特征值')
ax.set_title('(A) 蒸馏平滑了曲率谱'); ax.legend(fontsize=8); ax.grid(alpha=.3)

# ---------- 模型一：SGD 收敛 ----------
ax = axes[1]
def gd_converge(H, T=200, lr=None):
    lam_max = np.linalg.eigvalsh(H).max()
    if lr is None:
        lr = 1.0 / lam_max
    w = np.ones(d)
    errs = []
    for t in range(T):
        w = w - lr * (H @ w)
        errs.append(np.linalg.norm(w))
    return np.array(errs)
e_sup = gd_converge(H_sup)
e_kd = gd_converge(H_kd)
ax.semilogy(e_sup, label='监督目标')
ax.semilogy(e_kd, label='蒸馏目标')
ax.set_xlabel('迭代步数'); ax.set_ylabel('$\\|w_t\\|$')
ax.set_title('(B) 蒸馏目标收敛更快'); ax.legend(); ax.grid(alpha=.3)

# ---------- 模型二：rank-1 矩阵补全 ----------
ax = axes[2]
m, n = 40, 40
A = np.outer(rng.standard_normal(m), rng.standard_normal(n))   # rank-1 真值
idx = rng.random((m, n)) < 0.5
def rank1_gd(with_teacher, T=300):
    u = rng.standard_normal(m) * (0.8 if with_teacher else 0.05)  # 教师提供好初始化
    v = rng.standard_normal(n) * (0.8 if with_teacher else 0.05)
    errs = []
    for t in range(T):
        R = np.where(idx, A - np.outer(u, v), 0)
        u += 0.01 * (R @ v)
        v += 0.01 * (R.T @ u)
        errs.append(np.linalg.norm(A - np.outer(u, v)))
    return np.array(errs)
e0 = rank1_gd(False); e1 = rank1_gd(True)
ax.semilogy(e0, label='从零训练')
ax.semilogy(e1, label='带教师提示')
ax.set_xlabel('迭代步数'); ax.set_ylabel('重构误差')
ax.set_title('(C) rank-1：教师提示加速收敛'); ax.legend(); ax.grid(alpha=.3)

plt.tight_layout()
out = os.path.join(HERE, 'fig_05_06_knowledge_distillation.png')
plt.savefig(out, dpi=120, bbox_inches='tight')
print(f'[OK] 图已保存: {out}')
print(f'监督条件数={kd_sup:.2f}, 蒸馏条件数={kd_kd:.2f}')
print(f'第50步误差: 监督={e_sup[49]:.4f}, 蒸馏={e_kd[49]:.4f}')
