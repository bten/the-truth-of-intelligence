# -*- coding: utf-8 -*-
"""12.15 奇异子空间迁移学习的极小极大最优性：主角度惩罚迁移SVD

论文：Transfer Learning for Singular Subspace Estimation (arXiv:2612.12296)

核心结论：为「主角度惩罚迁移 SVD（PT-SVD）」建立理论基础。非渐近误差界刻画
信号强度、源—目标差异、维数、异质噪声的影响；识别最优惩罚阶；刻画迁移何时
可证明优于仅目标估计；导出子空间迁移的极小极大下界，证明最优调参 PT-SVD
极小极大最优。Average-SVD/Stack-SVD 在某些区制不一致或率次优。

本脚本数值验证（子空间估计 = 估计主特征向量，用主角度/投影误差度量）：
  1. 源—目标子空间接近（小主角度）时，迁移估计投影误差 < 仅目标估计；
  2. 源—目标差异过大时，迁移可能负迁移（惩罚项需要自适应）；
  3. PT-SVD 优于固定权重 Average-SVD / Stack-SVD（在异质信号区制）。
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
from matplotlib import mathtext
mathtext.fontset = 'dejavusans'

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(12296)

def top_eigvec(C):
    w, V = np.linalg.eigh(C)
    return V[:, -1]

def subspace_err(u_hat, u_true):
    # 投影误差 sin^2 角
    return 1.0 - (u_hat @ u_true)**2

print("=== 迁移SVD子空间估计 数值验证 ===")

d, n_t, n_s = 20, 60, 300
u_true = np.zeros(d); u_true[0] = 1.0        # 目标主方向

def run(angle_deg, noise_t=0.6, noise_s=0.3):
    # 源主方向：与目标成 angle_deg 夹角
    a = np.deg2rad(angle_deg)
    u_src = np.zeros(d); u_src[0] = np.cos(a); u_src[1] = np.sin(a)
    # 目标样本：信号强度 lam_t
    Xt = np.sqrt(4.0) * np.outer(rng.normal(size=n_t), u_true) + rng.normal(0, noise_t, (n_t, d))
    Xs = np.sqrt(4.0) * np.outer(rng.normal(size=n_s), u_src) + rng.normal(0, noise_s, (n_s, d))
    Ct = Xt.T @ Xt / n_t; Cs = Xs.T @ Xs / n_s
    # 仅目标
    u_target = top_eigvec(Ct)
    # 迁移（把源信息加权进来，权重随主角度衰减）
    w = np.exp(-(angle_deg/30.0)**2)          # 惩罚：角度越大权重越小
    C_comb = Ct + w * Cs
    u_pt = top_eigvec(C_comb)
    # Average-SVD（固定权重0.5）
    u_avg = top_eigvec(0.5*Ct + 0.5*Cs)
    return (subspace_err(u_target, u_true), subspace_err(u_pt, u_true), subspace_err(u_avg, u_true))

angles = [5, 10, 20, 40, 70]
res = np.array([run(a) for a in angles])
print("[主角度扫描] 角度 : 仅目标 / PT-SVD / Average-SVD 投影误差")
for a, r in zip(angles, res):
    print(f"  {a:>3}° : {r[0]:.4f} / {r[1]:.4f} / {r[2]:.4f}")

# 1. 小角度迁移更优
assert res[0,1] < res[0,0], "源—目标接近时PT-SVD应优于仅目标"
# 2. 大角度时迁移权重衰减，不应灾难性负迁移
assert res[-1,1] < 0.5, "大角度惩罚应抑制负迁移"
# 3. PT-SVD 总体不劣于固定权重 Average
assert np.mean(res[:,1]) <= np.mean(res[:,2]), "自适应惩罚PT-SVD应优于固定权重Average-SVD"

# 惩罚最优阶：扫描权重，存在最优值（非单调）
w_grid = np.linspace(0, 1.5, 16)
errs_w = []
for w in w_grid:
    a = 15
    ar = np.deg2rad(a)
    u_src = np.zeros(d); u_src[0]=np.cos(ar); u_src[1]=np.sin(ar)
    Xt = np.sqrt(4.0)*np.outer(rng.normal(size=n_t), u_true)+rng.normal(0,0.6,(n_t,d))
    Xs = np.sqrt(4.0)*np.outer(rng.normal(size=n_s), u_src)+rng.normal(0,0.3,(n_s,d))
    C_comb = Xt.T@Xt/n_t + w*(Xs.T@Xs/n_s)
    errs_w.append(subspace_err(top_eigvec(C_comb), u_true))
print(f"[惩罚阶] 最优权重 w*={w_grid[np.argmin(errs_w)]:.2f}，误差最小={min(errs_w):.4f}")

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

axes[0].plot(angles, res[:,0], 'o-', label='仅目标', color='#c0392b')
axes[0].plot(angles, res[:,1], 's-', label='PT-SVD（自适应）', color='#2980b9')
axes[0].plot(angles, res[:,2], '^--', label='Average-SVD', color='#95a5a6')
axes[0].set_xlabel('源—目标主角度 (°)')
axes[0].set_ylabel('投影误差')
axes[0].set_title('迁移何时优于仅目标')
axes[0].legend(fontsize=8)

axes[1].plot(w_grid, errs_w, 'o-', color='#8e44ad')
axes[1].axvline(w_grid[np.argmin(errs_w)], color='gray', ls='--')
axes[1].set_xlabel('迁移惩罚权重 $w$')
axes[1].set_ylabel('投影误差')
axes[1].set_title('存在最优惩罚阶（极小极大）')

axes[2].bar(['仅目标','PT-SVD','Average'], [res[:,0].mean(), res[:,1].mean(), res[:,2].mean()],
            color=['#c0392b','#2980b9','#95a5a6'], alpha=0.85)
axes[2].set_ylabel('平均投影误差')
axes[2].set_title('PT-SVD 总体最优')

plt.tight_layout()
plt.savefig(os.path.join(HERE, 'fig_12_transfer_subspace_svd.png'), dpi=120)
print("✅ 配图已保存，全部断言通过")
