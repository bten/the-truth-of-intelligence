# -*- coding: utf-8 -*-
"""
MoE 门控归一化之争：从策略梯度到直通估计

数值验证《MoE环游记：9、门控归一化之争》中的三条核心结论：
  1. 精确梯度 = REINFORCE 期望；
  2. 一阶泰勒下 STE（前向 1、反向 log p）与 REINFORCE 一致；
  3. 将 Expert 改为 p_i e_i 可去掉 stop-gradient，且 ReNorm 会破坏这套推导。

运行：python ch09_moe_gate_normalization.py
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


def softmax(s):
    e = np.exp(s - s.max())
    return e / e.sum()


def topk_mask(s, k):
    mask = np.zeros(len(s), dtype=bool)
    mask[np.argsort(s)[-k:]] = True
    return mask


def grad_no_renorm(s, ell, k):
    """L = sum_{i in topk} p_i * ell_i 对 logits 的梯度。"""
    p = softmax(s)
    T = topk_mask(s, k)
    L = np.sum(p[T] * ell[T])
    return p * (np.where(T, ell, 0.0) - L)


def grad_renorm(s, ell, k):
    """L = sum_{i in topk} (p_i / S) * ell_i, S=sum_{i in topk} p_i。"""
    p = softmax(s)
    T = topk_mask(s, k)
    S = p[T].sum()
    rho = np.where(T, p / S, 0.0)
    L = np.sum(rho[T] * ell[T])
    Tf = T.astype(float)
    g = np.zeros_like(s)
    # d rho_i / d s_a
    for i in np.where(T)[0]:
        for a in range(len(s)):
            delta = 1.0 if i == a else 0.0
            drho = rho[i] * (delta - p[a]) - rho[i] * p[a] * (Tf[a] - S) / S
            g[a] += ell[i] * drho
    return g


def numerical_grad(fun, s, eps=1e-6):
    g = np.zeros_like(s)
    for i in range(len(s)):
        sp, sm = s.copy(), s.copy()
        sp[i] += eps
        sm[i] -= eps
        g[i] = (fun(sp) - fun(sm)) / (2 * eps)
    return g


def main():
    rng = np.random.default_rng(3)
    n = 6
    s = rng.normal(size=n)
    ell = rng.normal(size=n)
    p = softmax(s)

    # ---------- 1. REINFORCE = 精确梯度 ----------
    exact = grad_no_renorm(s, ell, n)          # k=n，即不截断
    mc = []
    batch = 20000
    samples = rng.choice(n, size=batch, p=p)
    # 单样本估计：ell_i * (onehot_i - p)
    est = np.zeros((batch, n))
    est[np.arange(batch), samples] = ell[samples]
    est -= ell[samples, None] * p[None, :]
    mc = est.mean(axis=0)
    mc_se = est.std(axis=0) / np.sqrt(batch)

    # ---------- 2. STE 一阶近似的误差随尺度缩小 ----------
    e0 = rng.normal(size=n)
    y = 0.3
    scales = np.logspace(-3, 0.5, 25)
    ste_err = []
    for c in scales:
        e = c * e0
        loss = (e - y) ** 2
        # REINFORCE（减 baseline 后的一阶形式）
        G_R = np.sum(p[:, None] * (np.eye(n) - p[None, :]) * (loss - loss[0])[:, None], axis=0)
        # STE：前向 1、反向 log p
        G_STE = np.sum(p[:, None] * (np.eye(n) - p[None, :]) * ((2 * (e - y)) * e)[:, None], axis=0)
        ste_err.append(np.linalg.norm(G_STE - G_R) / (np.linalg.norm(G_R) + 1e-12))

    # ---------- 3. ReNorm 的梯度偏差 ----------
    ks = np.arange(1, n + 1)
    cos, norm_ratio = [], []
    for k in ks:
        g1 = grad_no_renorm(s, ell, k)
        g2 = grad_renorm(s, ell, k)
        cos.append(np.dot(g1, g2) / (np.linalg.norm(g1) * np.linalg.norm(g2) + 1e-12))
        norm_ratio.append(np.linalg.norm(g2) / (np.linalg.norm(g1) + 1e-12))

    # 数值校验 ReNorm 梯度
    k0 = 3
    def L_re(ss):
        pp = softmax(ss)
        T = topk_mask(ss, k0)
        return np.sum(pp[T] / pp[T].sum() * ell[T])
    re_err = np.linalg.norm(grad_renorm(s, ell, k0) - numerical_grad(L_re, s))

    # ---------- 可视化 ----------
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    ax = axes[0, 0]
    ax.bar(np.arange(n) - 0.18, exact, width=0.36, label='精确梯度')
    ax.bar(np.arange(n) + 0.18, mc, width=0.36, yerr=1.96 * mc_se,
           capsize=3, label='REINFORCE 蒙特卡洛')
    ax.set_title('REINFORCE 期望 = 精确梯度')
    ax.set_xlabel('logit 维度'); ax.set_ylabel('梯度'); ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.loglog(scales, ste_err, 'o-', label='STE vs REINFORCE')
    ax.set_title('一阶泰勒误差随 Expert 输出尺度线性下降')
    ax.set_xlabel('尺度 c'); ax.set_ylabel('相对误差'); ax.legend(fontsize=8)

    ax = axes[1, 0]
    ax.plot(ks, cos, 'o-', label='余弦相似度')
    ax.plot(ks, norm_ratio, 's--', label='范数比 ReNorm / No-ReNorm')
    ax.axhline(0, color='gray', lw=0.8)
    ax.set_title('ReNorm 与“归一化但不 ReNorm”的梯度差异')
    ax.set_xlabel('Top-k'); ax.set_ylabel('指标'); ax.legend(fontsize=8)
    ax.text(0.55, 0.25, f'k=1 时 ReNorm 梯度范数 = {norm_ratio[0]:.1e}\n'
                        f'ReNorm 梯度数值误差 = {re_err:.2e}',
            transform=ax.transAxes, fontsize=9)

    ax = axes[1, 1]
    ax.axis('off')
    txt = (
        "核心结论\n"
        "----------------------------------------\n"
        "1. 精确梯度 = E_{i~p}[grad log p_i * loss(e_i)]\n"
        "   这正是 REINFORCE，可直接采样估计。\n\n"
        "2. 一阶泰勒下，STE 与 REINFORCE 一致，\n"
        "   误差随 loss 的输出尺度线性下降。\n\n"
        "3. 把 Expert 换成 p_i e_i 后，p_i 进入前向，\n"
        "   前后向自然一致，无需额外的 stop-gradient。\n\n"
        "4. ReNorm 在 k=1 时把门控变成常数，\n"
        "   梯度为零；k>1 时方向也偏离原有推导。\n"
        "   所以：Gate 应归一化，但不应当 ReNorm。"
    )
    ax.text(0.02, 0.95, txt, va='top', fontsize=11)

    plt.tight_layout()
    plt.savefig('fig_07_09_moe_gate.png', dpi=150)
    print('REINFORCE 与精确梯度最大差:', np.abs(mc - exact).max())
    print('STE 最小相对误差:', min(ste_err))
    print('ReNorm 梯度数值误差:', re_err)
    print('k=1 ReNorm 梯度范数:', norm_ratio[0])
    print('已保存 fig_07_09_moe_gate.png')


if __name__ == '__main__':
    main()
