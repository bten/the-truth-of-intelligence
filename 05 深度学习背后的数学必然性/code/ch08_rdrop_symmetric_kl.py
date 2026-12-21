# -*- coding: utf-8 -*-
"""
ch08_rdrop_symmetric_kl.py

R-Drop：两次 Dropout 之间的对称 KL 正则（https://spaces.ac.cn/archives/8496）

每个样本过两次带 Dropout 的前向，得到两个分布 P^(1), P^(2)：

    L_i = -log P^(1)(y_i|x_i) - log P^(2)(y_i|x_i)
          + α/2 · [ KL(P^(1) || P^(2)) + KL(P^(2) || P^(1)) ]

对称 KL（Jeffreys 散度）恒非负，只在两个分布完全相同时为 0。
二分类、类间 logit 差为 Δ、温度为 T 时它化简为：

    SKL = tanh(Δ / 2T) · (Δ / T)

T 越小，SKL 对微小扰动越敏感（梯度 ~ 1/T）；T 越大，正则越"软"。
本脚本验证该解析式，并展示前向/反向 KL 的不对称性，
以及交叉熵对非目标类分布"视而不见"、而对称 KL 不视而不见。
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'


def softmax(z, T=1.0):
    z = z / T
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def kl(p, q):
    return float(np.sum(p * (np.log(p + 1e-30) - np.log(q + 1e-30))))


def skl(p, q):
    return 0.5 * (kl(p, q) + kl(q, p))


# ---------------------------------------------------------------
# 实验一：二分类解析式 SKL = tanh(Δ/2T)·(Δ/T) 的数值验证
# ---------------------------------------------------------------
Ts = np.logspace(np.log10(0.05), np.log10(5.0), 60)
deltas = [0.5, 2.0, 4.0]
curves = {}
for D in deltas:
    vals = []
    for T in Ts:
        p = softmax(np.array([D / 2, -D / 2]), T)
        q = softmax(np.array([-D / 2, D / 2]), T)
        vals.append(skl(p, q))
    curves[D] = np.array(vals)

# 解析式核对
T_test, D_test = 1.0, 2.0
p = softmax(np.array([D_test / 2, -D_test / 2]), T_test)
q = softmax(np.array([-D_test / 2, D_test / 2]), T_test)
num = skl(p, q)
ana = np.tanh(D_test / (2 * T_test)) * (D_test / T_test)

# ---------------------------------------------------------------
# 实验二：多分类下前向 / 反向 / 对称 KL 随温度的变化
# ---------------------------------------------------------------
z1 = np.array([2.0, 0.5, -0.5, -1.0, -1.5])
z2 = z1 + np.array([0.35, -0.45, 0.20, 0.10, -0.20])  # 另一个 Dropout 视图

kl_fwd, kl_bwd, kl_sym = [], [], []
for T in Ts:
    a, b = softmax(z1, T), softmax(z2, T)
    kl_fwd.append(kl(a, b))
    kl_bwd.append(kl(b, a))
    kl_sym.append(skl(a, b))
kl_fwd, kl_bwd, kl_sym = map(np.array, (kl_fwd, kl_bwd, kl_sym))

# ---------------------------------------------------------------
# 实验三：交叉熵看不见非目标类的分布，对称 KL 看得见
# ---------------------------------------------------------------
target = 0
pred_a = np.array([0.5, 0.2, 0.3])
pred_b = np.array([0.5, 0.3, 0.2])
ce_a = -np.log(pred_a[target])
ce_b = -np.log(pred_b[target])
skl_ab = skl(pred_a, pred_b)

# ---------------------------------------------------------------
# 绘图
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))

ax = axes[0]
colors = ['#1f77b4', '#d62728', '#2ca02c']
for (D, vals), c in zip(curves.items(), colors):
    ax.semilogx(Ts, vals, lw=2.3, color=c, label='数值解 $\\Delta=%g$' % D)
    ax.semilogx(Ts, np.tanh(D / (2 * Ts)) * (D / Ts), 'k--', lw=1.2, alpha=0.7)
ax.set_xlabel('温度 $T$（对数轴）', fontsize=11)
ax.set_ylabel('对称 KL  $\\mathrm{SKL}(P^{(1)},P^{(2)})$', fontsize=11)
ax.set_title('虚线为解析式 $\\tanh(\\Delta/2T)\\cdot\\Delta/T$，与数值完全重合', fontsize=12)
ax.grid(True, which='both', alpha=0.25)
ax.legend(fontsize=10, loc='upper right')

ax = axes[1]
ax.semilogx(Ts, kl_fwd, lw=2.3, color='steelblue', label='$KL(P^{(1)}\\,||\\,P^{(2)})$')
ax.semilogx(Ts, kl_bwd, lw=2.3, color='darkorange', label='$KL(P^{(2)}\\,||\\,P^{(1)})$')
ax.semilogx(Ts, kl_sym, 'k--', lw=2.0, label='对称 KL（R-Drop 所用）')
pk = int(np.argmax(kl_sym))
ax.axvline(Ts[pk], color='gray', ls=':', lw=1.5)
ax.annotate('T 过小：两个视图都退化为\n同一个 one-hot，KL 反而趋近 0',
            xy=(Ts[0] * 1.2, kl_sym.max() * 0.55), fontsize=9.5, color='dimgray')
ax.annotate('峰值 $T\\approx%.2f$' % Ts[pk], xy=(Ts[pk], kl_sym[pk]),
            xytext=(Ts[pk] * 1.6, kl_sym[pk] * 0.75),
            arrowprops=dict(arrowstyle='->', color='k'), fontsize=10)
ax.set_xlabel('温度 $T$（对数轴）', fontsize=11)
ax.set_ylabel('KL 散度', fontsize=11)
ax.set_title('前向与反向 KL 并不相等；对称 KL 在中间温度最强', fontsize=12)
ax.grid(True, which='both', alpha=0.25)
ax.legend(fontsize=10, loc='upper right')

plt.tight_layout()
plt.savefig('fig_05_08_04.png', dpi=150)

print('解析式与数值 SKL 差异 (Δ=2,T=1): %.2e' % abs(num - ana))
print('T=1 时 SKL(P1,P2)              : %.4f' % skl(softmax(z1, 1.0), softmax(z2, 1.0)))
print('T=1 时 前向/反向 KL            : %.4f / %.4f' % (kl(softmax(z1, 1.0), softmax(z2, 1.0)),
                                                    kl(softmax(z2, 1.0), softmax(z1, 1.0))))
print('同一目标类概率的两个预测: CE=%.4f, %.4f;  SKL=%.4f' % (ce_a, ce_b, skl_ab))
print('对称 KL 峰值出现在 T=%.2f, 峰值 %.4f' % (Ts[pk], kl_sym[pk]))
