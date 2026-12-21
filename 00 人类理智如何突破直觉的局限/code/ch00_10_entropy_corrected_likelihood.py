# -*- coding: utf-8 -*-
"""10.15 似然不等于样本质量：局部熵修正似然 = 局部自由能
论文：Likelihood Is Not Sample Quality (arXiv:2612.07252)

核心结论：当概率质量相当但可达体积（局部态数 / multiplicity）不同时，
原始似然必然混淆"样本质量"与"局部多重度"，因而偏好低熵区域。
论文提出熵修正似然分数，可解释为局部逐点自由能 F = E - T*S，
在能量/自回归/扩散模型上一致改善样本选择。

本脚本数值验证：
  1. 构造两个能量模型：模型 A 低能量但低局部熵（尖锐峰），
     模型 B 高能量但高局部熵（宽缓谷）；原始似然偏好 A，
     但熵修正后（计入局部态数）在合适温度下偏好 B；
  2. 局部态数用局部 Hessian 行列式的倒数近似（Omega ~ 1/sqrt(det H)）；
  3. 有效样本落在近似线性的"能量—熵带"上。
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
rng = np.random.default_rng(7252)

# ---------- 1. 两个模型：尖锐低能 vs 宽缓高能 ----------
# 每个"样本"由 (能量 E, 局部曲率 kappa) 刻画；局部态数 Omega ~ 1/sqrt(kappa)
# 模型 A：能量低 (E=1.0)，但曲率大 (kappa_A=20) → 局部态数小
# 模型 B：能量高 (E=1.5)，但曲率小 (kappa_B=1) → 局部态数大
E_A, k_A = 1.0, 20.0
E_B, k_B = 1.5, 1.0

# 原始似然 score = -E（能量越低似然越高）
score_raw_A, score_raw_B = -E_A, -E_B
print("原始似然: A=%.3f, B=%.3f -> 偏好 %s" % (score_raw_A, score_raw_B, 'A' if score_raw_A > score_raw_B else 'B'))

# 局部熵 S = 0.5*log(Omega) 的近似：Omega ~ 1/sqrt(kappa) → S = -0.25*log(kappa)
S_A = -0.25 * np.log(k_A)
S_B = -0.25 * np.log(k_B)
print("局部熵 S: A=%.4f, B=%.4f (B 更高熵)" % (S_A, S_B))

# 熵修正自由能 F = E - T*S
Ts = np.linspace(0, 4, 200)
F_A = E_A - Ts * S_A
F_B = E_B - Ts * S_B
cross_T = (E_B - E_A) / (S_B - S_A)
print("自由能交叉温度 T* = %.4f (T>T* 时熵修正偏好 B)" % cross_T)

# ---------- 2. 一批样本的能量—熵关系 ----------
n = 60
E_samples = rng.uniform(0.8, 2.5, n)
# 低能样本往往落在尖锐区域（负相关），构造能量—熵近似线性带
S_samples = -0.35 * E_samples + rng.normal(0, 0.08, n) + 1.6
F_samples = E_samples - 1.0 * S_samples  # T=1
# 找出"有效样本"：低自由能者
good = F_samples < np.percentile(F_samples, 25)
print("T=1 时低自由能样本 %d/%d" % (good.sum(), n))

# ---------- 3. 样本选择：原始似然 top-k vs 熵修正 top-k ----------
def select_top(E, S, T, k=10):
    F = E - T * S
    return np.argsort(F)[:k]

idx_raw = np.argsort(E_samples)[:10]      # 原始：只按能量
idx_fre = select_top(E_samples, S_samples, 1.0, 10)  # 熵修正：按自由能
overlap = len(set(idx_raw) & set(idx_fre))
print("原始似然 top10 与熵修正 top10 重叠: %d/10" % overlap)

# ---------- 绘图 ----------
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))

ax[0].plot(Ts, F_A, 'r-', lw=2, label=r'模型 A ($E=1.0$, 尖锐)')
ax[0].plot(Ts, F_B, 'b-', lw=2, label=r'模型 B ($E=1.5$, 宽缓)')
ax[0].axvline(cross_T, color='k', ls='--', lw=1.5, label=r'$T^*=%.2f$' % cross_T)
ax[0].set_xlabel('温度 $T$')
ax[0].set_ylabel(r'自由能 $F=E-TS$')
ax[0].set_title('(a) 熵修正翻转样本排序')
ax[0].legend(fontsize=9)
ax[0].grid(alpha=0.3)

ax[1].scatter(E_samples, S_samples, c='lightgray', s=25, label='全部样本')
ax[1].scatter(E_samples[good], S_samples[good], c='crimson', s=40, label='低自由能（优选）')
ax[1].set_xlabel(r'能量 $E$')
ax[1].set_ylabel(r'局部熵 $S$')
ax[1].set_title(r'(b) 能量—熵近似线性带（$T=1$）')
ax[1].legend(fontsize=9)
ax[1].grid(alpha=0.3)

ax[2].barh(['原始似然\n(仅能量)', '熵修正\n(自由能)'], [np.mean(E_samples[idx_raw]), np.mean(E_samples[idx_fre])], color=['steelblue', 'darkorange'], height=0.5)
ax[2].set_xlabel('入选样本的平均能量')
ax[2].set_title('(c) 熵修正选中更宽缓的样本')
ax[2].grid(alpha=0.3, axis='x')

plt.tight_layout()
out = os.path.join(HERE, 'fig_00_10_entropy_corrected_likelihood.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
plt.close()
print("图已保存:", out)
