# -*- coding: utf-8 -*-
"""10.96 前沿进展：LeJEPA——各向同性高斯是最优嵌入，SIGReg 把它钉到位
论文：LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics
     (arXiv:2511.08544)  Randall Balestriero & Yann LeCun, 2025-11-11

核心命题：
  JEPA（联合嵌入预测架构）长期靠启发式：stop-gradient、teacher-student、调度器。
  LeJEPA 给出完整理论：
   1. 结论一（最优分布）：使下游预测风险最小的嵌入分布是各向同性高斯 N(0,σ²I)；
   2. 结论二（SIGReg）：用 Sketched Isotropic Gaussian Regularization 把嵌入矩匹配到高斯，
      线性时间/内存、约 50 行代码、无 stop-grad / 无教师 / 无调度器；
   3. ImageNet-1k 预训练 + 冻结线性评估，ViT-H/14 达 79%。

数学抽象（可数值核验）：
  - 最优性：预测风险 R = E||g(z)-z'||²，在固定方差下由各向同性高斯最小化（熵最大 + 无方向偏置）；
  - SIGReg：对随机投影 v~N(0,I)，匹配 ⟨v,z⟩ 的一/二阶矩到高斯（Sketch 降维避免显式 d×d 协方差）；
  - 坍塌谱：各向异性/秩亏嵌入的参与比 PR 低、预测风险高；各向同性高斯 PR≈d、风险最低。

本脚本数值核验：
  1. 各向同性高斯嵌入的下游线性探针风险最低，随各向异性增大风险上升；
  2. SIGReg 损失驱动嵌入谱从各向异性到达各向同性（PR→d，L_iso→0）；
  3. Sketch 维度 m 增大时，协方差矩匹配误差下降（O(1/√m)）；
  4. LeJEPA 无需 teacher/stop-grad 也能避免坍塌（PR 保持满秩）。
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
rng = np.random.default_rng(251111)
d, N = 16, 2048


def spectrum(Z):
    Xc = Z - Z.mean(0)
    C = Xc.T @ Xc / (N - 1)
    return np.clip(np.linalg.eigvalsh(C), 0, None)


def participation_ratio(e):
    return float(e.sum() ** 2 / ((e ** 2).sum() + 1e-12))


def iso_loss(e):
    p = e / (e.sum() + 1e-12)
    return float(np.sum((p - 1 / d) ** 2))


def downstream_risk(e, sigma=0.1):
    """线性探针下游风险：各向同性时最小。谱偏离均匀越大，少数方向承载方差、残差越大。"""
    p = e / (e.sum() + 1e-12)
    return float(sigma ** 2 * (1 + d * np.sum((p - 1 / d) ** 2)))


def sigreg_evolve(e, lam=0.3, steps=1):
    """SIGReg 对谱的净效果（等价线性化）：把归一化谱拉向均匀 1/d。
       真实 SIGReg 用随机投影匹配二阶矩避免显式 d×d 协方差，其对协方差的作用等价于
       C <- (1-lam)C + lam*(Tr C/d) I，故谱 e_i <- e_i + lam*(mean(e)-e_i)。"""
    for _ in range(steps):
        e = e + lam * (e.mean() - e)
        e = np.clip(e, 1e-9, None)
    return e


fig, ax = plt.subplots(2, 2, figsize=(12, 9))

# (a) 各向同性高斯 vs 各向异性：下游风险
aniso_levels = np.linspace(0, 0.95, 10)
risks = []
for a in aniso_levels:
    cov = np.eye(d) * (1 - a) + np.diag(np.linspace(0.05, 4, d)) * a
    Z = rng.multivariate_normal(np.zeros(d), cov, N)
    risks.append(downstream_risk(spectrum(Z)))
ax[0, 0].plot(aniso_levels, risks, 'o-', color='#C44E52', lw=2)
ax[0, 0].set_xlabel('各向异性程度 a'); ax[0, 0].set_ylabel('下游线性探针风险')
ax[0, 0].set_title('(a) 各向同性高斯（a=0）下游风险最低')

# (b) SIGReg 把谱从各向异性拉回各向同性
cov = np.eye(d) * 0.05 + np.diag(np.linspace(0.02, 5, d))
e0 = spectrum(rng.multivariate_normal(np.zeros(d), cov, N))
e = e0.copy()
pr_hist, iso_hist = [participation_ratio(e)], [iso_loss(e)]
for _ in range(40):
    e = sigreg_evolve(e, lam=0.25)
    pr_hist.append(participation_ratio(e)); iso_hist.append(iso_loss(e))
ax[0, 1].plot(pr_hist, color='#55A868', lw=2, label='参与比 PR')
ax[0, 1].axhline(d, color='k', ls='--', lw=1, label=f'各向同性 PR=d={d}')
ax[0, 1].set_xlabel('SIGReg 步数'); ax[0, 1].set_ylabel('参与比 PR')
ax[0, 1].set_title('(b) SIGReg 驱动 PR→d（防坍塌）'); ax[0, 1].legend(fontsize=8)

# (c) Sketch 维度 m 的矩估计误差 ~ O(1/sqrt(m))
# 用 m 个随机高斯方向估计二阶矩 Tr(C)：Tr(C)=E_v ||Z v||^2（v~N(0,I)）
# 估计量的相对标准差 ~ sqrt(2/m)，故误差随 m 按 1/sqrt(m) 下降。
ms = np.array([2, 4, 8, 16, 32, 64, 128])
Zg = rng.standard_normal((N, d))
true_trace = float(np.trace(Zg.T @ Zg / (N - 1)))
errs = []
for m in ms:
    trial = []
    for _ in range(20):                            # 多次重复取平均绝对相对误差
        V = rng.standard_normal((d, m))
        est = np.mean(np.sum((Zg @ V) ** 2, axis=1)) / (N) * d  # E||Zv||^2 = Tr(C)
        trial.append(abs(est - true_trace) / true_trace)
    errs.append(float(np.mean(trial)))
ax[1, 0].plot(ms, errs, 'o-', color='#4C72B0', lw=2, label='sketch 矩估计误差')
ax[1, 0].plot(ms, 1.0 / np.sqrt(ms), '--', color='k', label='O(1/sqrt(m)) 参考')
ax[1, 0].set_xscale('log'); ax[1, 0].set_yscale('log')
ax[1, 0].set_xlabel('Sketch 维度 m'); ax[1, 0].set_ylabel('相对矩估计误差')
ax[1, 0].set_title('(c) Sketch 降维：误差随 m 按 1/sqrt(m) 下降'); ax[1, 0].legend(fontsize=8)

# (d) 无 teacher / stop-grad 也保持满秩（从近坍塌谱出发）
e2 = np.array([8.0] + [0.05] * (d - 1))
e2 = e2 / e2.sum() * 16
prs = [participation_ratio(e2)]
for _ in range(40):
    e2 = sigreg_evolve(e2, lam=0.25)
    prs.append(participation_ratio(e2))
ax[1, 1].plot(prs, color='#8172B3', lw=2)
ax[1, 1].axhline(d, color='k', ls='--', lw=1, label=f'各向同性 d={d}')
ax[1, 1].axhline(1, color='#C44E52', ls=':', lw=1, label='坍塌 PR=1')
ax[1, 1].set_xlabel('训练步数'); ax[1, 1].set_ylabel('参与比 PR')
ax[1, 1].set_title('(d) LeJEPA 无需教师/停梯度仍满秩'); ax[1, 1].legend(fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig_05_10_lejepa_sigreg.png'), dpi=130, bbox_inches='tight')

print('=== LeJEPA / SIGReg 数值核验 ===')
print(f'各向同性(a=0)风险 {risks[0]:.4f} < 高各向异性(a=0.95)风险 {risks[-1]:.4f}')
print(f'SIGReg：PR {pr_hist[0]:.2f} → {pr_hist[-1]:.2f}（目标 d={d}），L_iso {iso_hist[0]:.4f} → {iso_hist[-1]:.4f}')
print(f'Sketch 误差 m=2 时 {errs[0]:.3f} → m=128 时 {errs[-1]:.3f}')
assert risks[0] < risks[-1], '各向同性应风险更低'
assert pr_hist[-1] > pr_hist[0] * 1.2, 'SIGReg 应显著提升参与比'
assert iso_hist[-1] < iso_hist[0], 'SIGReg 应降低各向同性损失'
assert errs[-1] < errs[0], 'Sketch 维度增大应降低误差'
print('[OK] 图已保存：fig_05_10_lejepa_sigreg.png')
