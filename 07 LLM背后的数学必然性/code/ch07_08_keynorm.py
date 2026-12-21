# -*- coding: utf-8 -*-
"""
Transformer 升级之路 15：Key 归一化助力长度外推
  - 注意力打分 s = ||q|| ||k|| cos(q,k)：模长是“绝对信号”，夹角才是“相对信号”；
  - KeyNorm 把 ||k|| 固定为 1，强迫模型只能用 cos(q,k)；
  - RoPE 下 ||R_n k|| 与位置无关，只有 cos 能承载相对位置；
  - 低频维度在训练长度内转不满一圈，外推时相位落在训练弧之外。

参考：苏剑林《Transformer升级之路：15、Key归一化助力长度外推》
      https://spaces.ac.cn/archives/9859

运行：python ch07_08_keynorm.py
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

rng = np.random.default_rng(0)


def rope(x, pos, base=10000.0):
    """对偶数维向量做 RoPE 旋转（二维一组）。"""
    d = len(x)
    out = x.copy()
    for i in range(0, d, 2):
        theta = base ** (-i / d)
        c, s = np.cos(theta * pos), np.sin(theta * pos)
        out[i] = c * x[i] - s * x[i + 1]
        out[i + 1] = s * x[i] + c * x[i + 1]
    return out


def main():
    # ---------- 1. ||k|| 的集中程度：标准差/均值 ≈ 1/sqrt(2d) ----------
    ds = np.array([8, 16, 32, 64, 128, 256, 512])
    rel_std = []
    for d in ds:
        K = rng.normal(size=(4000, d))
        norms = np.linalg.norm(K, axis=1)
        rel_std.append(norms.std() / norms.mean())
    rel_std = np.array(rel_std)
    theory = 1 / np.sqrt(2 * ds)

    # ---------- 2. RoPE 各频率在训练/外推长度下的相位覆盖 ----------
    d_model = 64
    L_train, L_test = 512, 4096
    n_freq = d_model // 2
    idx = np.arange(n_freq)
    thetas = 10000.0 ** (-2 * idx / d_model)
    phase_train = thetas * (L_train - 1)
    phase_test = thetas * (L_test - 1)
    coverage_train = np.minimum(phase_train, 2 * np.pi) / (2 * np.pi)
    n_uncircled = int(np.sum(phase_train < 2 * np.pi))
    ood_ratio = np.where(phase_train < 2 * np.pi,
                         1 - phase_train / phase_test, 0.0)

    print(f'||k|| 相对标准差：d=128 实测 {rel_std[4]:.4f}，理论 {theory[4]:.4f}')
    print(f'训练长度 {L_train}：{n_uncircled}/{n_freq} 个频率维度转不满一圈')
    print(f'这些维度在外推 {L_test} 时，平均 {ood_ratio[phase_train < 2 * np.pi].mean():.1%} '
          f'的位置相位落在训练弧之外')

    # ---------- 3. RoPE 下 ||k|| 与位置无关，cos 随位置变化 ----------
    d = 64
    x = rng.normal(size=d)
    x /= np.linalg.norm(x)
    q = rng.normal(size=d)
    q /= np.linalg.norm(q)
    positions = np.arange(0, L_test, 16)
    norms = np.array([np.linalg.norm(rope(x, p)) for p in positions])
    coss = np.array([rope(q, 0) @ rope(x, p) for p in positions])
    norm_rel_var = norms.std() / norms.mean()
    cos_std = coss.std()

    print(f'RoPE 后 ||k|| 的跨位置相对波动：{norm_rel_var:.2e}')
    print(f'RoPE 后 cos(q,k) 的跨位置标准差：{cos_std:.4f}')

    # ---------- 绘图 ----------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    ax = axes[0]
    ax.loglog(ds, rel_std, 'o-', label='实测')
    ax.loglog(ds, theory, 'r--', label=r'$1/\sqrt{2d}$')
    ax.set_xlabel('维度 d')
    ax.set_ylabel(r'$\mathrm{std}(\|k\|)/\mathrm{mean}(\|k\|)$')
    ax.set_title(r'高维下 $\|k\|$ 高度集中：模长是廉价的全局旋钮')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which='both')

    ax = axes[1]
    ax.bar(idx, coverage_train, color=['tab:red' if c < 1 else 'tab:blue'
                                       for c in coverage_train])
    ax.axhline(1.0, color='k', ls=':', lw=1)
    ax.set_xlabel('频率维度索引 i（θ 由大到小）')
    ax.set_ylabel('训练相位覆盖（圈数，截断于 1）')
    ax.set_title(f'训练长度 {L_train}：{n_uncircled}/{n_freq} 维未转满一圈（红）')
    ax.grid(alpha=0.3, axis='y')

    ax = axes[2]
    ax.plot(positions, norms, label=r'$\|R_n k\|$（KeyNorm 前）')
    ax.set_xlabel('位置 n')
    ax.set_ylabel(r'$\|R_n k\|$')
    ax.set_ylim(0, 2.0)
    ax2 = ax.twinx()
    ax2.plot(positions, coss, 'r--', lw=1, label=r'$\cos(q,R_n k)$')
    ax2.set_ylabel(r'$\cos(q,R_n k)$', color='r')
    ax.set_title('RoPE 只转方向不改模长：相对位置只能由 cos 承载')
    lines1, lab1 = ax.get_legend_handles_labels()
    lines2, lab2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, lab1 + lab2, fontsize=8, loc='center right')
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig_07_08_keynorm.png', dpi=150)
    print('已保存 fig_07_08_keynorm.png')


if __name__ == '__main__':
    main()
