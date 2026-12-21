"""
维度公式 n > 8.33 log N 的可用性分析
参考：苏剑林《关于维度公式“n > 8.33 log N”的可用性分析》
      https://spaces.ac.cn/archives/8711

要点：
1. 由最小熵原理得到的词向量维度公式（log 为自然对数）：
       n > 8.33 log N.
2. 它与 JL 引理的 O(log N) 同量级；JL 的充分条件是
       n > 24 log N / eps^2,
   系数远大于 8.33，说明 JL 的界非常保守。
3. 把 N 换成序列长度 L，同一公式可解释注意力 head_size：
       d > 8.33 log L，L=512 时约为 52，接近常用的 64。
4. 图网络节点嵌入维度也可用同一熵公式估计。

本脚本输出词向量、注意力、图嵌入三种场景的预测值，并与实践中
常用的维度（100 / 300 / 768 / 64）对照。
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def dim_formula(N):
    """n > 8.33 ln N（向上取整前的实数估计）。"""
    return 8.33 * np.log(N)


def jl_bound(N, eps):
    """JL 引理的充分维度 n > 24 ln N / eps^2。"""
    return 24.0 * np.log(N) / eps ** 2


def main():
    print(f'[1] 词向量：8.33 ln(1e5)={dim_formula(1e5):.1f}，'
          f'8.33 ln(5e6)={dim_formula(5e6):.1f}')
    print(f'[2] 注意力：8.33 ln(512)={dim_formula(512):.1f}，'
          f'8.33 ln(1024)={dim_formula(1024):.1f}（常用 head_size=64）')
    print(f'[3] JL 充分界：N=1e5 时 24 lnN/eps^2 在 eps=0.5 下为 '
          f'{jl_bound(1e5, 0.5):.0f} 维，eps=1.0 下为 {jl_bound(1e5, 1.0):.0f} 维')

    # 图 A：公式曲线与经验锚点
    Ns = np.logspace(2, 8, 400)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    ax.semilogx(Ns, dim_formula(Ns), color='#2b6cb0', lw=2,
                label='$n=8.33\\ln N$')
    ax.semilogx(Ns, jl_bound(Ns, 1.0), color='#e53e3e', lw=1.4, ls='--',
                label='JL: $24\\ln N/\\varepsilon^2,\\ \\varepsilon=1$')
    ax.semilogx(Ns, jl_bound(Ns, 0.5), color='#ed8936', lw=1.2, ls=':',
                label='JL: $\\varepsilon=0.5$')
    anchors = [(1e5, 100, 'word2vec 100'), (1e5, 300, 'fastText 300'),
               (3e4, 768, 'BERT 768'), (512, 64, 'head 64')]
    for x, y, txt in anchors:
        ax.plot(x, y, 'o', color='k', ms=5)
        ax.annotate(txt, (x, y), textcoords='offset points',
                    xytext=(6, 6), fontsize=8)
    ax.set(xscale='log', yscale='log', xlabel='$N$ (vocab / sequence length)',
           ylabel='dimension $n$',
           title='(A) $n=8.33\\ln N$ vs. JL sufficient bound')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which='both')

    # 图 B：预测值与实践经验对照
    labels = ['word vec\n$N=10^5$', 'attention\n$L=512$', 'graph\n$N=10^4$']
    pred = [dim_formula(1e5), dim_formula(512), dim_formula(1e4)]
    used = [100, 64, 128]
    xpos = np.arange(len(labels))
    ax2.bar(xpos - 0.2, pred, 0.4, color='#2b6cb0', label='$8.33\\ln N$ prediction')
    ax2.bar(xpos + 0.2, used, 0.4, color='#48bb78', label='common practice')
    for i, (p, u) in enumerate(zip(pred, used)):
        ax2.text(i - 0.2, p + 3, f'{p:.0f}', ha='center', fontsize=8)
        ax2.text(i + 0.2, u + 3, f'{u}', ha='center', fontsize=8)
    ax2.set_xticks(xpos)
    ax2.set_xticklabels(labels)
    ax2.set(ylabel='dimension', title='(B) Prediction vs. practice')
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig('fig_00_10_dimension_formula.png', dpi=150, bbox_inches='tight')
    print('[4] 图已保存：fig_00_10_dimension_formula.png')


if __name__ == '__main__':
    main()
