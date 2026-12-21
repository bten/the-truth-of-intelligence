# -*- coding: utf-8 -*-
"""
模型优化漫谈：BERT 的初始标准差为什么是 0.02？

参考：苏剑林《模型优化漫谈：BERT的初始标准差为什么是0.02？》
      https://spaces.ac.cn/archives/8747

要点：
  1) Post Norm 在初始化阶段等于除以 sqrt(1+sigma^2)（x 与 F(x) 独立、方差分别为 1 与 sigma^2），
     残差"直路"的权重因此是 1/sqrt(1+sigma^2)。sigma 越小，模型越接近恒等函数，
     梯度越不容易在深层被指数削弱。
  2) BERT 的 0.02 是截断正态标准差，实际约 0.02/1.1368472 = 0.0176；
     对比 Xavier 的 1/sqrt(768) = 0.0361，恰好是一半左右，于是 sigma^2 从 1 降到约 0.24。
  3) Adam 的更新量 ≈ eta*E[g]/sqrt(E[g^2]) 是同量纲之比，量级恒为 O(eta)，
     所以"梯度消失"不再等于"参数不更新"——这正是深层 Post Norm 还能训的原因。

运行：python ch06_bert_init_002.py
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

D_MODEL = 768
STD_BERT = 0.02 / 1.1368472        # 截断正态 -> 实际标准差
STD_XAVIER = 1.0 / np.sqrt(D_MODEL)


def f_second_moment(std, d=D_MODEL):
    """F(x)=Wx，W ~ N(0,std^2)，x 各分量方差 1，则 E||F(x)||^2/d = d*std^2。"""
    return d * std ** 2


def identity_weight(std, d=D_MODEL):
    """Post Norm 下每个残差块对恒等通路的权重 1/sqrt(1+sigma^2)。"""
    return 1.0 / np.sqrt(1.0 + f_second_moment(std, d))


def sgd_update(eta, g):
    return eta * g


def adam_update(eta, g, beta1=0.9, beta2=0.999, eps=1e-8):
    """单步 Adam（带偏差校正），用常数梯度检验更新量与梯度大小的关系。"""
    m = (1 - beta1) * g
    v = (1 - beta2) * g ** 2
    m_hat = m / (1 - beta1)
    v_hat = v / (1 - beta2)
    return eta * m_hat / (np.sqrt(v_hat) + eps)


def main():
    print(f'[初始标准差] BERT 名义 0.02，截断正态实际 {STD_BERT:.5f}；'
          f'Xavier 1/sqrt(768) = {STD_XAVIER:.5f}，比值 {STD_BERT/STD_XAVIER:.3f}')

    sig2_b, sig2_x = f_second_moment(STD_BERT), f_second_moment(STD_XAVIER)
    w_b, w_x = identity_weight(STD_BERT), identity_weight(STD_XAVIER)
    print(f'[残差量级] sigma^2：BERT {sig2_b:.3f}，Xavier {sig2_x:.3f}；'
          f'每块恒等权重 1/sqrt(1+sigma^2)：{w_b:.4f} vs {w_x:.4f}')
    l = 12
    print(f'           12 层后输入层信号保留 {w_b**l:.4f}（BERT）vs {w_x**l:.4f}（Xavier），'
          f'相差 {w_b**l / w_x**l:.1f} 倍')

    # Adam 的更新量与梯度大小无关
    eta, g_small = 1e-3, 1e-3
    ratio = abs(adam_update(eta, g_small)) / abs(sgd_update(eta, g_small))
    print(f'\n[Adam] g={g_small:.0e}：Adam 单步 |dtheta| = {abs(adam_update(eta, g_small)):.3e}，'
          f'SGD 单步 = {abs(sgd_update(eta, g_small)):.3e}（只有 Adam 的 1/{ratio:.0f}）')
    g_big = 1.0
    print(f'       g={g_big:.0e}：Adam 单步 |dtheta| = {abs(adam_update(eta, g_big)):.3e}，'
          f'与 g={g_small:.0e} 时几乎相同（这就是"不怕梯度消失"的含义）')

    # ---- 画图 ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))

    ax = axes[0]
    ls = np.arange(1, 25)
    ax.semilogy(ls, w_b ** ls, 'o-', ms=3, color='steelblue',
                label=r'BERT $\sigma=0.0176$（实际值）')
    ax.semilogy(ls, w_x ** ls, 's-', ms=3, color='crimson',
                label=r'Xavier $\sigma=0.0361$')
    ax.semilogy(ls, 2.0 ** (-ls / 2), 'k--', lw=1, label=r'理想 Post Norm $2^{-l/2}$')
    ax.set_xlabel('层数 l')
    ax.set_ylabel('恒等通路累计权重')
    ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1])
    ax.set_yticklabels(['1e-4', '1e-3', '1e-2', '1e-1', '1'])
    ax.set_title('初始化偏小 => 残差直路更接近 1 => 更接近恒等函数')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which='both')

    ax = axes[1]
    scales = np.logspace(-6, 2, 9)
    ad = [abs(adam_update(eta, g)) for g in scales]
    sg = [abs(sgd_update(eta, g)) for g in scales]
    ax.loglog(scales, ad, 'o-', color='darkorange', label='Adam 单步更新量')
    ax.loglog(scales, sg, 's-', color='steelblue', label='SGD 单步更新量')
    ax.loglog(scales, scales * eta, 'k--', lw=1, label=r'$|\eta g|$ 参考斜率')
    ax.set_xlabel('梯度绝对值 |g|')
    ax.set_ylabel('参数单步变化量 |dtheta|')
    ax.set_xticks([1e-6, 1e-4, 1e-2, 1e0, 1e2])
    ax.set_xticklabels(['1e-6', '1e-4', '1e-2', '1e0', '1e2'])
    ax.set_yticks([1e-9, 1e-7, 1e-5, 1e-3])
    ax.set_yticklabels(['1e-9', '1e-7', '1e-5', '1e-3'])
    ax.set_title(r'Adam 的更新量恒为 $O(\eta)$，与梯度大小无关')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which='both')

    plt.tight_layout()
    plt.savefig('fig_05_06_bert_init_002.png', dpi=150, bbox_inches='tight')
    print('已保存 fig_05_06_bert_init_002.png')


if __name__ == '__main__':
    main()
