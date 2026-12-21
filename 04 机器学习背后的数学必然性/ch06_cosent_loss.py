# -*- coding: utf-8 -*-
"""
CoSENT（三）：作为交互式相似度的损失函数
  - CoSENT 只依赖标签的相对顺序：
    L = log(1 + sum_{sim(i,j)>sim(k,l)} exp(lambda*(f(k,l)-f(i,j))))；
  - 对任意标量打分 f 都可用，因此同样能训练交互式相似度模型；
  - 验证优化后 Spearman 相关与成对排序准确率的变化。

参考：苏剑林《CoSENT（三）：作为交互式相似度的损失函数》
      https://spaces.ac.cn/archives/9341

运行：python ch06_cosent_loss.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(11)
N, D = 60, 6
y = rng.integers(1, 6, N).astype(float)      # 1~5 的相似度标签
X = rng.normal(size=(N, D))
X[:, 0] += 0.45 * (y - 3.0)
X[:, 1] += 0.20 * (y - 3.0)                    # 特征与标签弱相关


def spearman(a, b):
    """用秩的皮尔逊相关实现 Spearman 系数。"""
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


# 只保留标签严格有序的样本对，CoSENT 只需要这个序信息
I, J = [], []
for i in range(N):
    for j in range(i + 1, N):
        if y[i] > y[j]:
            I.append(i)
            J.append(j)
        elif y[j] > y[i]:
            I.append(j)
            J.append(i)
I, J = np.array(I), np.array(J)
lam = 20.0
print("样本数 N=%d，参与损失的有序对 = %d" % (N, len(I)))


def cosent(w):
    """返回损失值、对分数的梯度。"""
    s = X @ w
    t = lam * (s[J] - s[I])                    # 违反方向的指数项
    m = t.max()
    wts = np.exp(t - m)
    Z = np.exp(-m) + wts.sum()
    loss = m + np.log(Z)
    coef = wts / Z
    gs = np.zeros(N)
    np.add.at(gs, I, -lam * coef)
    np.add.at(gs, J, lam * coef)
    return loss, X.T @ gs


def pairwise_acc(w):
    s = X @ w
    return float(np.mean(s[I] > s[J]))


w = rng.normal(scale=0.3, size=D)
print("初始：loss=%.6f  Spearman=%.6f  成对准确率=%.4f"
      % (cosent(w)[0], spearman(X @ w, y), pairwise_acc(w)))
w_init = w.copy()
history = []


def train(w0, steps=2000, record=True):
    """带回溯线搜索的梯度下降，保证损失单调下降。"""
    ww = w0.copy()
    lr = 0.1
    for step in range(steps):
        loss, g = cosent(ww)
        while True:
            cand = ww - lr * g
            if cosent(cand)[0] < loss or lr < 1e-10:
                break
            lr *= 0.5
        ww = cand
        if record:
            history.append(loss)
        lr *= 1.2
    return ww


w = train(w_init)
print("训练后：loss=%.6f  Spearman=%.6f  成对准确率=%.4f"
      % (cosent(w)[0], spearman(X @ w, y), pairwise_acc(w)))

# 交叉熵基线：把标签二值化为"高/低"，用 logistic 回归训练
b = (y >= 4).astype(float)
w2 = np.zeros(D)
for step in range(3000):
    z = X @ w2
    p = 1.0 / (1.0 + np.exp(-z))
    g = X.T @ (p - b) / N + 1e-3 * w2
    w2 -= 0.5 * g
print("交叉熵基线：Spearman=%.6f（只用到二值标签）" % spearman(X @ w2, y))

# 排序前后标签均值
s_final = X @ w
order = np.argsort(s_final)
print("\n按打分排序后，最低 10 个样本的标签均值 = %.3f，最高 10 个 = %.3f"
      % (y[order[:10]].mean(), y[order[-10:]].mean()))

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
axes[0].plot(history, 'b-')
axes[0].set_yscale('log')
axes[0].set_xlabel('迭代步')
axes[0].set_ylabel('CoSENT 损失')
axes[0].set_title('损失曲线')
axes[0].grid(alpha=0.3)

axes[1].scatter(X @ w_init, y, c='gray', label='初始化')
axes[1].scatter(s_final, y, c='tab:blue', label='训练后')
axes[1].set_xlabel('打分 f(i,j)')
axes[1].set_ylabel('相似度标签')
axes[1].set_title('打分与标签的顺序关系')
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('fig_04_06_cosent.png', dpi=150, bbox_inches='tight')
print("\n图片已保存：fig_04_06_cosent.png")
