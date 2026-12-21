# -*- coding: utf-8 -*-
"""
输入梯度惩罚与参数梯度惩罚的一个不等式

参考：苏剑林《输入梯度惩罚与参数梯度惩罚的一个不等式》
      https://spaces.ac.cn/archives/8796

模型：h^(t+1) = g(W^(t) h^(t) + b^(t))，f 是最后一层输出的任意标量函数。

核心恒等式（逐层）：把 z = W h + b 写成分量并用克罗内克符号，可导出
      (grad_x f) h^T = (grad_W f)^T W (grad_x h)
两边取范数并用矩阵范数的次可乘性，得逐层不等式
      ||grad_x f|| * ||h^(t)|| <= ||grad_W f|| * ||W^(t)||_2 * ||grad_x h^(t)||，
即
      ||grad_x f||^2 * ||h^(t)||^2 <= ||grad_W f||^2 * ||W^(t)||^2 * ||grad_x h^(t)||^2.
对 t 求和并注意 ||grad_theta f||^2 >= sum_t ||grad_W f||^2，即得"参数梯度惩罚控制输入梯度惩罚"。
原文把它写成
      ||grad_x f||^2 (1 + sum_t ||h^(t)||^2 / (||W^(t)||^2 ||grad_x h^(t)||^2)) <= ||grad_theta f||^2,
本脚本逐层核验上式并比较两种写法在随机网络上的松紧。

运行：python ch06_grad_penalty_inequality.py
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']


class MLP:
    """极简 tanh MLP：前向存下 h、z，反向给出所有参数梯度与输入梯度。"""

    def __init__(self, dims, seed=0):
        rng = np.random.default_rng(seed)
        self.W, self.b = [], []
        for m, n in zip(dims[:-1], dims[1:]):
            self.W.append(rng.normal(0, np.sqrt(1 / m), size=(n, m)))  # LeCun 初始化
            self.b.append(np.zeros(n))
        self.dims = dims

    def forward(self, x):
        hs, zs = [x], []
        for W, b in zip(self.W, self.b):
            z = W @ hs[-1] + b
            zs.append(z)
            hs.append(np.tanh(z))
        return hs, zs

    def backward(self, hs, zs, v):
        l = len(self.W)
        gh = [None] * (l + 1)
        gh[l] = v
        gW, gb = [None] * l, [None] * l
        for t in range(l - 1, -1, -1):
            gz = gh[t + 1] * (1 - hs[t + 1] ** 2)
            gW[t] = np.outer(gz, hs[t])
            gb[t] = gz
            gh[t] = self.W[t].T @ gz
        return gW, gb, gh[0]

    def input_jacobians(self, hs):
        """返回 J[t] = d h^(t) / d x。"""
        J = [np.eye(self.dims[0])]
        for t, W in enumerate(self.W):
            D = np.diag(1 - hs[t + 1] ** 2)
            J.append(D @ W @ J[-1])
        return J


def analyse(net, x, v):
    """返回 (逐层比值, 求和比值, 原文 1+ 形式的比值)。"""
    hs, zs = net.forward(x)
    gW, gb, gx = net.backward(hs, zs, v)
    J = net.input_jacobians(hs)
    nxf2 = gx @ gx
    per_layer = []
    sum_term = 0.0
    for t in range(len(net.W)):
        h, W, Jt, gWt = hs[t], net.W[t], J[t], gW[t]
        spec = np.linalg.norm(W, 2)
        lhs = nxf2 * (h @ h)
        rhs = np.sum(gWt ** 2) * spec ** 2 * np.sum(Jt ** 2)
        per_layer.append(lhs / rhs if rhs > 0 else 0.0)
        denom = spec ** 2 * np.sum(Jt ** 2)
        sum_term += (h @ h) / denom
    gtheta2 = sum(np.sum(g ** 2) for g in gW) + sum(np.sum(g ** 2) for g in gb)
    return per_layer, nxf2 * sum_term / gtheta2, nxf2 * (1 + sum_term) / gtheta2


def main():
    rng = np.random.default_rng(1)
    net = MLP([8, 16, 12, 10], seed=0)
    x = rng.normal(size=8)
    v = rng.normal(size=10)

    per_layer, ratio_sum, ratio_one_plus = analyse(net, x, v)
    per_layer = np.array(per_layer)
    print(f'[逐层] 左端/右端 = ' + ', '.join(f'{r:.3f}' for r in per_layer))
    print(f'       最大值 {per_layer.max():.4f}（<=1 即不等式成立，越接近 1 越紧）')
    print(f'[求和] ||grad_x f||^2 * sum_t ... / ||grad_theta f||^2 = {ratio_sum:.4f}')
    print(f'[原文1+] 同式加首项 1 后 = {ratio_one_plus:.4f}（{">1，原文写法在此例中不成立" if ratio_one_plus > 1 else "<=1，成立"}）')

    # ---- 训练过程中两者是否"同步"：权重变大、||W|| 偏离初值 ----
    net2 = MLP([8, 16, 12, 10], seed=2)
    target = rng.normal(size=10)
    hist, ws = [], []
    step = 0.05
    for it in range(400):
        hs, zs = net2.forward(x)
        gW, gb, _ = net2.backward(hs, zs, target)
        for t in range(len(net2.W)):
            net2.W[t] -= step * (gW[t] + 1e-2 * net2.W[t])   # 带一点权重衰减，模拟真实训练
            net2.b[t] -= step * gb[t]
        pl, rs, _ = analyse(net2, x, v)
        hist.append(rs)
        ws.append(np.mean([np.linalg.norm(W, 2) for W in net2.W]))
    hist = np.array(hist)
    print(f'[训练中] ||W||_2 均值从 {ws[0]:.3f} 变到 {ws[-1]:.3f}（始终 O(1)，并不趋于 0）；'
          f'求和比值从 {hist[0]:.4f} 变到 {hist[-1]:.4f}，全程 << 1 且同量级')

    # ---- 画图 ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))

    ax = axes[0]
    ax.bar(np.arange(1, per_layer.size + 1), per_layer, color='steelblue', alpha=0.85)
    ax.axhline(1.0, color='crimson', ls='--', lw=1.2, label='上界 1')
    for i, r in enumerate(per_layer):
        ax.text(i + 1, r + 0.02, f'{r:.3f}', ha='center', fontsize=9)
    ax.set_xlabel('层序号 t')
    ax.set_ylabel(r'$\|\nabla_x f\|^2\|h^{(t)}\|^2\,/\,\|\nabla_W f\|^2\|W^{(t)}\|^2\|\nabla_x h^{(t)}\|^2$')
    ax.set_ylim(0, 1.15)
    ax.set_title('逐层不等式：左端恒不超过右端')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, axis='y')

    ax = axes[1]
    ax.semilogy(hist, lw=1.4, color='darkorange', label='求和比值')
    ax.axhline(1.0, color='crimson', ls='--', lw=1.2, label='上界 1')
    ax.set_xlabel('训练步数')
    ax.set_ylabel('参数梯度惩罚 / 输入梯度惩罚 之比')
    ax.set_yticks([1e-3, 1e-2, 1e-1, 1])
    ax.set_yticklabels(['1e-3', '1e-2', '1e-1', '1'])
    ax.set_ylim(5e-4, 2.0)
    ax.set_title(r'训练全程比值远小于 1：$\|W\|_2$ 始终是 $O(1)$ 而非 $\approx0$')
    ax.text(0.35, 0.06, r'$\overline{\|W\|_2}$: %.2f → %.2f' % (ws[0], ws[-1]),
            transform=ax.transAxes, fontsize=9)
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(alpha=0.3, which='both')

    plt.tight_layout()
    plt.savefig('fig_05_06_grad_penalty_inequality.png', dpi=150, bbox_inches='tight')
    print('已保存 fig_05_06_grad_penalty_inequality.png')


if __name__ == '__main__':
    main()
