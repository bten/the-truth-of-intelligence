# -*- coding: utf-8 -*-
"""
CAN：借助先验分布提升分类性能的简单后处理技巧
  1. 用 top-k 归一化熵衡量每个预测的不确定性，阈值 tau 划分高/低置信度；
  2. 对每个低置信度样本 p，把它与全部高置信度预测拼成矩阵 Y，交替执行
       Y <- Y / mean(Y, axis=0) * prior      （行间：让列均值等于先验）
       Y <- Y / sum(Y, axis=1)               （行内：让每行重新归一化）
     取最后一行作为修正结果；
  3. 这等价于用 "log p - log(预测边缘) + log(先验)" 做一次 logit 调整，
     即按类别先验重标定决策阈值：先验小的类别获得更高的相对分数。

参考：苏剑林《CAN：借助先验分布提升分类性能的简单后处理技巧》
      https://spaces.ac.cn/archives/8728

运行：python ch06_can_prior.py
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

rng = np.random.default_rng(8728)


def softmax_rows(Z):
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


def uncertainty(P, k=3):
    """top-k 概率重新归一化后的熵，再除以 log k，压缩到 [0,1]。"""
    top = np.sort(P, axis=1)[:, -k:]
    top = top / top.sum(axis=1, keepdims=True)
    return -(top * np.log(top)).sum(axis=1) / np.log(k)


def can_correct(p, ref, prior, alpha=1.0, iters=1):
    """对单个低置信度样本 p，用高置信度参考集 ref 与先验 prior 做修正。"""
    Y = np.vstack([ref, p[None, :]])
    for _ in range(iters):
        Y = Y ** alpha
        Y = Y / Y.mean(axis=0, keepdims=True)
        Y = Y * prior[None, :]
        Y = Y / Y.sum(axis=1, keepdims=True)
    return Y[-1]


# ---------------- 模拟一个受类别先验影响、过度预测高频类的分类器 ----------------
m = 10
N = 4000
prior = np.array([0.25, 0.18, 0.14, 0.11, 0.09, 0.07, 0.06, 0.05, 0.03, 0.02])
y = rng.choice(m, size=N, p=prior)
beta = 1.2
bias = beta * np.log(prior)
bias -= bias.mean()
logits = 2.2 * np.eye(m)[y] + rng.normal(scale=1.1, size=(N, m)) + bias
P = softmax_rows(logits)

acc_all = float(np.mean(P.argmax(1) == y))
k, tau = 3, 0.9
u = uncertainty(P, k)
conf = u < tau
P_conf, P_unconf = P[conf], P[~conf]
y_conf, y_unconf = y[conf], y[~conf]

print("类别数 m = %d，样本数 N = %d，先验最大/最小 = %.3f / %.3f"
      % (m, N, prior.max(), prior.min()))
print("\n高置信度样本 %d 个（准确率 %.3f），低置信度样本 %d 个（准确率 %.3f）"
      % (conf.sum(), np.mean(P_conf.argmax(1) == y_conf),
         (~conf).sum(), np.mean(P_unconf.argmax(1) == y_unconf)))
print("原始整体准确率 = %.4f" % acc_all)

# ---------------- CAN 修正 ----------------
corrected = np.array([can_correct(p, P_conf, prior) for p in P_unconf])
acc_unconf_can = float(np.mean(corrected.argmax(1) == y_unconf))
acc_can = float((np.sum(P_conf.argmax(1) == y_conf) + np.sum(corrected.argmax(1) == y_unconf)) / N)
print("CAN 修正后：低置信度准确率 %.4f（提升 %+.4f），整体准确率 %.4f（提升 %+.4f）"
      % (acc_unconf_can, acc_unconf_can - np.mean(P_unconf.argmax(1) == y_unconf),
         acc_can, acc_can - acc_all))

P_after = P.copy()
P_after[~conf] = corrected
l1_before = np.abs(P.mean(0) - prior).sum()
l1_after = np.abs(P_after.mean(0) - prior).sum()
print("\n预测边缘分布与先验的 L1 距离：修正前 %.4f，修正后 %.4f" % (l1_before, l1_after))

# ---------------- 与 logit 调整 p * prior / marginal 对比 ----------------
marg = P_conf.mean(0)
oneshot = P_unconf * prior[None, :] / marg[None, :]
oneshot /= oneshot.sum(axis=1, keepdims=True)
print("CAN 与一次 logit 调整（p*prior/边缘）在低置信集上的平均 L1 差 = %.4f"
      % np.mean(np.abs(oneshot - corrected).sum(1)))

# 扫描先验指数 alpha：p * prior^{-alpha} 再归一化（等价于 log p - alpha*log prior）
alphas = np.linspace(-0.5, 2.0, 101)
accs = []
for a in alphas:
    Q = P * prior[None, :] ** (-a)
    Q /= Q.sum(axis=1, keepdims=True)
    accs.append(np.mean(Q.argmax(1) == y))
accs = np.array(accs)
best_a = alphas[np.argmax(accs)]
print("logit 调整 p / prior^alpha 的最优 alpha = %.2f，整体准确率 %.4f"
      % (best_a, accs.max()))

# 先验带来的阈值偏移：p/prior 等价于给 logits 减去 log prior
r = 4.0
print("先验比 4:1 时，类 0 的 logit 被减去 log(%.0f) = %.3f，"
      "判定阈值整体偏移 %.3f" % (r, np.log(r), np.log(r)))

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

xpos = np.arange(m)
w = 0.27
axes[0].bar(xpos - w, prior, w, label=r'真实先验 $\tilde p$')
axes[0].bar(xpos, P.mean(0), w, label='模型平均预测')
axes[0].bar(xpos + w, P_after.mean(0), w, label='CAN 修正后')
axes[0].set_xticks(xpos)
axes[0].set_xticklabels([str(i) for i in range(m)])
axes[0].set_xlabel('类别')
axes[0].set_ylabel('概率')
axes[0].set_title('CAN 把预测边缘拉回先验分布')
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3, axis='y')

axes[1].plot(alphas, accs, lw=2, label=r'$p/\tilde p^{\alpha}$ 的总体准确率')
axes[1].axhline(acc_all, color='gray', ls='--', lw=1, label='原始准确率 %.4f' % acc_all)
axes[1].axhline(acc_can, color='C3', ls=':', lw=1.5, label='CAN 准确率 %.4f' % acc_can)
axes[1].axvline(best_a, color='k', ls=':', lw=0.8)
axes[1].set_xlabel(r'先验指数 $\alpha$')
axes[1].set_ylabel('准确率')
axes[1].set_title(r'按先验重标定 logits：$\log p - \alpha\log\tilde p$')
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('fig_01_06_can.png', dpi=150, bbox_inches='tight')
print("\n图片已保存：fig_01_06_can.png")
