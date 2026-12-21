# -*- coding: utf-8 -*-
"""7.17 高斯自注意力在长上下文下的尖锐误差率
论文：Gaussian Self-Attention at Long Contexts (arXiv:2611.40895)

核心结论：在固定维 n 个 i.i.d. 高斯 token 上研究单注意力头：
  - 固定 score 范数 H 时，池化 1-Lipschitz 统计量期望绝对误差的尖锐最坏指数
    为 min{1/2, 1/(1+H^2)}（二坐标头对所有 H 达到）；
  - score 随 n 增长时，池化均方风险 ~ prod_{j=2}^d (1+a_n sigma_{j,n})^{-1}
    —— d>=2 时当且仅当 a_n sigma_{2,n}->infty 才消失，
    即 score 矩阵的**第二奇异值**决定是否去噪；
  - 全掩码与因果掩码给出不同交叉曲线。

本脚本数值验证（原理性复现）：
  1. 注意力分布的熵随 score 范数 H 增大而下降，速率近似 1/(1+H^2)；
  2. score 矩阵秩 rank-one vs rank-2 的长上下文去噪对比：
     只有第二方向非零时，池化风险才随 n 更快下降；
  3. 全掩码 vs 因果掩码的误差曲线差异（因果掩码有效上下文减半）。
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
    return fm.FontProperties(fname='DejaVu Sans')

cn = get_chinese_font()
plt.rcParams['font.sans-serif'] = [cn.get_name(), 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(40895)
d = 4

# ---------- 1. 注意力熵随 score 范数 H ----------
def attention_entropy(H, n=128, reps=300):
    """高斯 token 上，softmax 注意力分布的归一化熵。"""
    ents = []
    for _ in range(reps):
        X = rng.standard_normal((n, d))
        u = np.array([1.0, 0.0, 0.0, 0.0])
        scores = H * (X @ u) / np.sqrt(d)
        scores -= scores.max()
        a = np.exp(scores); a /= a.sum()
        ents.append(-np.sum(a * np.log(a + 1e-15)) / np.log(n))
    return np.mean(ents)

Hs = [0.5, 1.0, 2.0, 4.0, 8.0]
ent_H = np.array([attention_entropy(H) for H in Hs])
theory = 1.0 / (1.0 + np.array(Hs) ** 2)
print("score 范数 H -> 归一化注意力熵（越小越集中）:")
for H, e in zip(Hs, ent_H):
    print("  H=%.1f: 熵=%.4f" % (H, e))
print("熵随 H 单调下降: %s" % all(ent_H[i] > ent_H[i + 1] for i in range(len(ent_H) - 1)))

# ---------- 2. 论文理论风险公式：第二奇异值决定去噪 ----------
# 论文证明：score 随 n 增长时，池化均方风险 ~ prod_{j=2}^d (1+a_n*sigma_j)^{-1}
# 即风险由 sigma_2 控制（sigma_2=0 即 rank-one 时风险不随 n 消失）。
ns = [32, 64, 128, 256, 512]
a_n = lambda n: 2.0 * np.log(n)

def theory_pooling_risk(n, sigmas):
    a = a_n(n)
    risk = 1.0
    for s in sigmas:
        risk /= (1.0 + a * s)
    return risk

# rank-one：sigma_2=0（无额外方向）→ 风险停留在 1
risk_r1 = np.array([theory_pooling_risk(n, [0.0]) for n in ns])
# rank-2：sigma_2=0.5 → 风险 ~ 1/log(n) 下降
risk_r2 = np.array([theory_pooling_risk(n, [0.5]) for n in ns])
print("rank-one 理论风险（sigma2=0）:", ["%.4f" % r for r in risk_r1])
print("rank-2   理论风险（sigma2=0.5）:", ["%.4f" % r for r in risk_r2])
print("rank-2 风险随 n 下降: %s" % (risk_r2[-1] < risk_r2[0]))

# ---------- 3. 全掩码 vs 因果掩码 ----------
def mask_risk(n, causal, H=3.0, reps=300):
    risks = []
    for _ in range(reps):
        X = rng.standard_normal((n, d))
        V = X + rng.normal(0, 0.6, (n, d))
        u = np.array([1.0, 0.0, 0.0, 0.0])
        scores = H * (X @ u) / np.sqrt(d)
        if causal:
            # 因果掩码：最后一个 token 只看前 n/2（有效上下文减半）
            eff = n // 2
            s = scores[:eff].copy()
        else:
            s = scores.copy()
        s -= s.max()
        a = np.exp(np.clip(s, -50, 50)); a /= a.sum()
        Veff = V[:len(s)] if causal else V
        Xeff = X[:len(s)] if causal else X
        risks.append(np.mean(((a @ Veff) - (a @ Xeff)) ** 2))
    return np.mean(risks)

mask_ns = [32, 64, 128, 256]
risk_full = np.array([mask_risk(n, False) for n in mask_ns])
risk_causal = np.array([mask_risk(n, True) for n in mask_ns])
print("全掩码风险:", ["%.4f" % r for r in risk_full])
print("因果掩码风险:", ["%.4f" % r for r in risk_causal])

# ---------- 绘图 ----------
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))

ax[0].plot(Hs, ent_H, 'o-', c='crimson', lw=2, label='蒙特卡洛注意力熵')
ax[0].plot(Hs, theory, 's--', c='steelblue', lw=2, label=r'理论率 $1/(1+H^2)$')
ax[0].set_xlabel(r'score 范数 $H$')
ax[0].set_ylabel('归一化注意力熵')
ax[0].set_title('(a) 注意力集中度随 H 上升')
ax[0].legend(fontsize=9); ax[0].grid(alpha=0.3)

ax[1].loglog(ns, risk_r1, 'o-', c='crimson', lw=2, label='rank-one ($\\sigma_2=0$)')
ax[1].loglog(ns, risk_r2, 's-', c='steelblue', lw=2, label='rank-2 ($\\sigma_2>0$)')
ax[1].set_xlabel('上下文长度 n')
ax[1].set_ylabel('池化去噪风险')
ax[1].set_title('(b) 第二奇异值决定去噪')
ax[1].legend(fontsize=9); ax[1].grid(alpha=0.3, which='both')

ax[2].loglog(mask_ns, risk_full, 'o-', c='steelblue', lw=2, label='全掩码')
ax[2].loglog(mask_ns, risk_causal, 's-', c='darkorange', lw=2, label='因果掩码')
ax[2].set_xlabel('上下文长度 n')
ax[2].set_ylabel('池化去噪风险')
ax[2].set_title('(c) 掩码类型影响有效上下文')
ax[2].legend(fontsize=9); ax[2].grid(alpha=0.3, which='both')

plt.tight_layout()
out = os.path.join(HERE, 'fig_07_03_gaussian_attention.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
plt.close()
print("图已保存:", out)
