"""
梯度累积的等价边界：小批量梯度的无偏估计，以及 Adam / BN 为什么破坏等价
参考：苏剑林《用时间换取效果：Keras梯度累积优化器》 https://spaces.ac.cn/archives/6794

设整批 B=km 个样本的梯度为 G=(1/B)Σg_i。把样本切成 k 个微批、各自求均值
再等权平均，得到
    Ĝ = (1/k)Σ_j (1/m)Σ_{i∈batch_j} g_i = G,
所以梯度本身是严格相等的，方差也严格按 1/B 下降。等价性只在“更新算子是
线性的”时传递到参数：SGD 可以，Adam 的 1/√v 与偏差校正不行；BN 的批统计
量更使每个微批的梯度依赖自己的批，平均不再等于整批梯度。
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

B1, B2, EPS, ETA = 0.9, 0.999, 1e-8, 0.01


def adam_update(theta, m, v, g, t):
    m = B1 * m + (1 - B1) * g
    v = B2 * v + (1 - B2) * g * g
    mh, vh = m / (1 - B1 ** t), v / (1 - B2 ** t)
    return theta - ETA * mh / (np.sqrt(vh) + EPS), m, v


def accumulated_vs_large(k, m0=0.5, v0=0.25, g=1.0, theta0=1.0, t0=10):
    """k-1 个零梯度步 + 第 k 步用累积梯度，对比一次整批步。"""
    m, v = m0, v0
    for _ in range(k - 1):
        m, v = B1 * m, B2 * v
    th_acc, _, _ = adam_update(theta0, m, v, g, t0 + k)
    th_big, _, _ = adam_update(theta0, m0, v0, g, t0 + 1)
    return th_acc, th_big


def bn_grad(x, y, gamma=1.0, beta=0.0):
    mu, var = x.mean(), x.var()
    xh = (x - mu) / np.sqrt(var + 1e-5)
    out = gamma * xh + beta
    return np.sum((out - y) * xh)


def main():
    rng = np.random.default_rng(2025)

    # [1] 梯度相等：整批 vs 微批等权平均；不整除时的偏差
    B, d, m = 32, 5, 8
    grads = rng.standard_normal((B, d))
    full = grads.mean(0)
    acc = np.mean([grads[j:j + m].mean(0) for j in range(0, B, m)], axis=0)
    print(f'[1] B=32,m=8：整批与累积梯度的 max|Δ|={np.max(np.abs(acc - full)):.2e}')

    B2n, sizes = 30, [8, 8, 8, 6]
    g2 = rng.standard_normal((B2n, d))
    full2 = g2.mean(0)
    means = [g2[sum(sizes[:i]):sum(sizes[:i + 1])].mean(0)
             for i in range(len(sizes))]
    eq = np.mean(means, axis=0)
    sw = sum(s * mm for s, mm in zip(sizes, means)) / B2n
    print(f'[2] 不整除 B=30：微批等权相对误差 '
          f'{np.max(np.abs(eq - full2)) / np.max(np.abs(full2)):.6f}，'
          f'按样本数加权 {np.max(np.abs(sw - full2)) / np.max(np.abs(full2)):.2e}')

    # [3] SGD 是线性的：参数差为 0；Adam 不是
    theta0, lr = 1.0, 0.1
    print(f'[3] SGD：|θ_full-θ_acc|={abs((theta0 - lr * full) - (theta0 - lr * acc)).max():.2e}')

    ks = [2, 4, 8, 16]
    da = []
    for k in ks:
        a, b = accumulated_vs_large(k)
        da.append(abs(a - b))
    print('[4] Adam 的 |Δθ|：' + '/'.join(f'k={k}:{v:.6f}'
                                          for k, v in zip(ks, da)))

    # [5] BN：微批统计量使梯度不可加
    Bn = 32
    x = rng.standard_normal(Bn)
    y = rng.standard_normal(Bn)
    gfull = bn_grad(x, y)
    bs, rel = [2, 4, 8, 16], []
    for mb in bs:
        gs = [bn_grad(x[j:j + mb], y[j:j + mb])
              for j in range(0, Bn, mb)]
        rel.append(abs(np.mean(gs) - gfull) / abs(gfull))
    print('[5] BN 微批梯度相对误差：' + '/'.join(f'm={b}:{r:.6f}'
                                               for b, r in zip(bs, rel)))

    # [6] 方差按 1/k 下降
    M, dd, sig = 50000, 5, 1.0
    vs = []
    for k in [1, 4, 16]:
        vals = np.array([rng.standard_normal((k, dd)).mean(0) * sig
                         for _ in range(M)])
        vs.append(vals.var(0).mean())
    print('[6] 梯度方差：k=1/4/16 实测 ' + '/'.join(f'{v:.6f}' for v in vs)
          + '（理论 1/0.25/0.0625）')

    # 图
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    ax = axes[0, 0]
    ax.plot(ks, da, 'o-', color='#2b6cb0')
    ax.set_xlabel('accumulation steps $k$')
    ax.set_ylabel('$|\\theta_{acc}-\\theta_{large}|$')
    ax.set_title('(A) Adam: zero-gradient steps decay the moments', fontsize=10)
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    ax.plot(bs, rel, 's-', color='#e53e3e')
    ax.set_xlabel('micro-batch size $m$')
    ax.set_ylabel('relative gradient error')
    ax.set_title('(B) BN statistics are not additive', fontsize=10)
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    kk = np.array([1, 4, 16])
    ax.bar(np.arange(3), vs, color='#38a169', width=0.5)
    ax.plot(np.arange(3), 1.0 / kk, 'k--', marker='o', lw=1,
            label='$1/k$')
    ax.set_xticks(np.arange(3)); ax.set_xticklabels(['1', '4', '16'])
    ax.set_xlabel('accumulation steps $k$'); ax.set_ylabel('gradient variance')
    ax.set_title('(C) Accumulation reduces variance exactly as $1/k$', fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[1, 1]
    labels = ['equal\nweights', 'sample\nweights']
    vals = [np.max(np.abs(eq - full2)) / np.max(np.abs(full2)),
            np.max(np.abs(sw - full2)) / np.max(np.abs(full2))]
    ax.bar(labels, vals, color=['#e53e3e', '#2b6cb0'], width=0.5)
    ax.set_ylabel('relative error')
    ax.set_title('(D) Uneven last batch: weight by sample count', fontsize=10)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig_05_06_gradient_accumulation.png', dpi=150, bbox_inches='tight')
    print('图已保存：fig_05_06_gradient_accumulation.png')


if __name__ == '__main__':
    main()
