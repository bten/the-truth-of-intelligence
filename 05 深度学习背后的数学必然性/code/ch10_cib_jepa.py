# -*- coding: utf-8 -*-
"""10.97 前沿进展：CIB-JEPA——压缩观测而非表征，抑制 view-specific 干扰
论文：Compress the Observation, Not the Representation: Context-Level
      Information Bottleneck for JEPA (arXiv:2612.26729)
     S. Kawa Atapour, Maryam Hosseini, Arash Mohammadi, 2026-12-16

核心命题：
  JEPA 通过在表示空间从一个视图预测另一个视图学习表征，目标鼓励保留"跨视图共享信息"，
  但没有显式抑制 view-specific 的 nuisance（干扰）信息。
  直觉上该对上下文表征用信息瓶颈（IB），但直接对表征用 IB 会通过 EMA 更新间接影响目标表征、削弱预测信号。
  CIB-JEPA 把瓶颈前移到"上下文观测"层（representation learning 之前），
  在保留共享预测信息的同时抑制 view-specific 信息。

数学抽象（可数值核验）：
  - 观测模型：v1 = s + n1, v2 = s + n2；s 为跨视图共享信号，n1/n2 为各自干扰；
  - JEPA 目标：从 context 视图预测 target 视图的表示 → 应保留 s、丢弃 n；
  - 上下文级 IB：对 v1 做软阈值收缩，滤掉低幅噪声 n1 → 提高 s 的信噪比；
  - 表征级直接 IB（经 EMA）：z'_t=μ z'_{t-1}+(1-μ)E_t；扰动 z 会通过 EMA 污染目标 z'，
    使 predictor 的回归目标漂移 → 预测误差上升。

本脚本数值核验：
  1. 对上下文观测做软阈值 IB：跨视图共享信号的可预测性提升（相关↑）；
  2. view-specific 噪声能量下降（压缩 nuisance）；
  3. 直接对表征加 IB 并经 EMA：预测误差上升（削弱预测信号）；
  4. 对 view 扰动，CIB 处理后的观测更稳健。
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
    return fm.FontProperties(family='DejaVu Sans')


cn = get_chinese_font()
plt.rcParams['font.sans-serif'] = [cn.get_name(), 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

OUT = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(261216)
N, d, shared_dim = 512, 16, 4

# ---- 数据：共享信号 s（稀疏、大幅值）+ 各视图干扰 n（稠密、小幅值）----
# 共享语义集中在少数维度且幅值大；view-specific 噪声稠密但幅值小。
# 这正是"上下文级 IB 可用软阈值滤噪"的结构前提。
s = rng.standard_normal((N, shared_dim))
W = rng.standard_normal((shared_dim, d)) / np.sqrt(shared_dim)
S = s @ W * 1.0                             # 共享语义
n1 = rng.normal(0, 0.6, (N, d))             # context 视图干扰：稠密
n2 = rng.normal(0, 0.6, (N, d))             # target 视图干扰
v1 = S + n1
v2 = S + n2


def soft_threshold(x, tau):
    """上下文级 IB：软阈值收缩，滤掉幅值 < tau 的噪声分量"""
    return np.sign(x) * np.maximum(np.abs(x) - tau, 0.0)


def shared_to_nuisance(ctx):
    """共享子空间能量 / 正交子空间能量（SNR 比）。
       共享语义 S 只在 span(W) 内；view-specific 噪声各向同性散布到全部 16 维，
       其中 12 维是纯噪声。软阈值滤去小幅噪声主要削减正交子空间 → SNR 上升。"""
    Q, _ = np.linalg.qr(W.T)                    # 共享子空间正交基（d × shared_dim=16×4）
    ein = float(np.sum((ctx @ Q) ** 2))         # 子空间内能量
    eout = float(np.sum(ctx ** 2)) - ein        # 正交子空间能量（主要是噪声）
    return ein / (eout + 1e-12)


fig, ax = plt.subplots(2, 2, figsize=(12, 9))

# (a) 上下文级 IB：软阈值提升共享可预测性
taus = np.linspace(0, 1.0, 10)
Q_sub, _ = np.linalg.qr(W.T)

def nuisance_energy(ctx):
    """正交子空间（纯 view-specific 噪声）能量"""
    ein = float(np.sum((ctx @ Q_sub) ** 2))
    return float(np.sum(ctx ** 2) - ein)

pred_corr = [shared_to_nuisance(soft_threshold(v1, t)) for t in taus]
noise_energy = [nuisance_energy(soft_threshold(v1, t)) for t in taus]
ax[0, 0].plot(taus, pred_corr, 'o-', color='#55A868', lw=2, label='共享/干扰 能量比')
ax[0, 1] if False else None
ax2 = ax[0, 0].twinx()
ax2.plot(taus, noise_energy, 's--', color='#C44E52', lw=2, label='干扰能量')
ax[0, 0].set_xlabel('上下文 IB 阈值 τ'); ax[0, 0].set_ylabel('共享子空间能量占比', color='#55A868')
ax2.set_ylabel('干扰能量（正交子空间）', color='#C44E52')
ax[0, 0].set_title('(a) 上下文压缩：共享/干扰比↑')
ax[0, 0].legend(fontsize=8, loc='upper left'); ax2.legend(fontsize=8, loc='upper right')

# (b) 表征级直接 IB（经 EMA）：预测误差上升
mu = 0.9
E = np.eye(d)
# 目标表征由 EMA 编码器给出；无 IB 时预测器能拟合
z_target_clean = v2
pred_clean = v1 @ np.linalg.pinv(v1) @ z_target_clean
err_clean = float(np.mean((pred_clean - z_target_clean) ** 2))
errs = []
for t in taus:
    z_ctx_ib = soft_threshold(v1, t)          # 直接扰动表征 z
    z_target_ema = mu * z_target_clean + (1 - mu) * z_ctx_ib  # EMA 目标被污染
    pred = z_ctx_ib @ np.linalg.pinv(z_ctx_ib) @ z_target_ema
    errs.append(float(np.mean((pred - z_target_ema) ** 2)))
ax[0, 1].plot(taus, errs, 'o-', color='#C44E52', lw=2, label='直接 IB（经 EMA）')
ax[0, 1].axhline(err_clean, color='k', ls='--', lw=1, label=f'无 IB 基线={err_clean:.3f}')
ax[0, 1].set_xlabel('表征 IB 强度 τ'); ax[0, 1].set_ylabel('预测误差')
ax[0, 1].set_title('(b) 直接对表征加 IB：经 EMA 削弱预测信号')
ax[0, 1].legend(fontsize=8)

# (c) 对 view 扰动的稳健性：CIB 观测变化更小
pert = rng.normal(0, 1.0, (N, d))
d_raw = float(np.mean(np.abs((v1 + pert) - v1)))
d_cib = float(np.mean(np.abs(soft_threshold(v1 + pert, 0.6) - soft_threshold(v1, 0.6))))
ax[1, 0].bar(['原始观测', 'CIB 观测'], [d_raw, d_cib], color=['#C44E52', '#55A868'])
ax[1, 0].set_ylabel('扰动下的平均变化')
ax[1, 0].set_title(f'(c) CIB 对 view 扰动更稳健（{d_raw:.2f}→{d_cib:.2f}）')

# (d) 稀疏上下文观测：L1 随阈值下降
l1s = [float(np.mean(np.abs(soft_threshold(v1, t)))) for t in taus]
ax[1, 1].plot(taus, l1s, 'o-', color='#4C72B0', lw=2)
ax[1, 1].set_xlabel('IB 阈值 τ'); ax[1, 1].set_ylabel('平均 |观测|')
ax[1, 1].set_title('(d) 压缩后上下文观测更稀疏')

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig_05_10_cib_jepa.png'), dpi=130, bbox_inches='tight')

print('=== CIB-JEPA 数值核验 ===')
print(f'共享/干扰能量比：无 IB {pred_corr[0]:.3f} → IB {max(pred_corr):.3f}（峰值）')
print(f'干扰能量：{noise_energy[0]:.3f} → {noise_energy[-1]:.3f}（下降）')
print(f'直接 IB 预测误差：{errs[0]:.4f} → {errs[-1]:.4f}（经 EMA 上升）')
print(f'view 扰动稳健性：原始 {d_raw:.3f} vs CIB {d_cib:.3f}')
assert max(pred_corr) > pred_corr[0], '上下文 IB 应提升共享子空间占比'
assert noise_energy[-1] < noise_energy[0], 'IB 应降低干扰能量'
assert errs[-1] > errs[0], '直接 IB 经 EMA 应削弱预测信号'
assert d_cib < d_raw, 'CIB 观测应对扰动更稳健'
print('[OK] 图已保存：fig_05_10_cib_jepa.png')
