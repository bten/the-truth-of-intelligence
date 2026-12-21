# -*- coding: utf-8 -*-
"""2.19 ReLU 网络的全空间逼近与回归率
论文：Whole-space Approximation and Regression with ReLU Networks (arXiv:2612.13351)

核心：在 R^d 上对 W^{s,p}（0<s<=1）用 ReLU 构造的 location-scale tent 核，
两层网络 L2 误差随隐单元数 N 为 N^{-s/(2s+d)}；紧支撑可加速到 N^{-s/d}；
自适应回归估计量达近极小极大阶 n^{-2s/(2s+d)}。

本脚本数值验证：
  1. 用 tent 函数（ReLU 帽函数）网格逼近一维 Holder-s 函数，
     实测 L2 误差随 N 的衰减指数，与理论 s/(2s+1) 比较；
  2. 光滑度 s 越高，逼近率越快（平滑度红利）；
  3. 紧支撑（目标集中在小区间）比全空间分布获得更快率 N^{-s/d}。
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
plt.rcParams['mathtext.fontset'] = 'dejavusans'

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(13351)


def tent_basis(x, centers, scale):
    """ReLU tent 核：max(0, 1 - |x-c|/scale)，等价于两层 ReLU 网络。"""
    return np.maximum(0.0, 1.0 - np.abs(x[:, None] - centers[None, :]) / scale)


def holder_function(x, s):
    """标准 Holder-s 目标：|x-0.5|^s（0<s<=1），s=1 即 Lipschitz 的 |x-0.5|。"""
    return np.abs(x - 0.5) ** s


# 全空间逼近率：误差 ~ N^{-s/(2s+d)}，d=1 -> N^{-s/(2s+1)}
Ns = np.array([8, 16, 32, 64, 128, 256])
x_eval = np.linspace(0, 1, 2000)
print("=== ReLU 全空间逼近率 数值验证 ===")

results = {}
for s in [0.3, 0.6, 1.0]:
    f = holder_function(x_eval, s)
    errs = []
    for N in Ns:
        centers = (np.arange(N) + 0.5) / N
        scale = 1.0 / N
        B = tent_basis(x_eval, centers, scale)
        # 最小二乘拟合系数
        coef, *_ = np.linalg.lstsq(B, f, rcond=None)
        approx = B @ coef
        err = np.sqrt(np.mean((approx - f) ** 2))
        errs.append(err)
    errs = np.array(errs)
    # 拟合指数
    exponent = np.polyfit(np.log(Ns), np.log(errs), 1)[0]
    theory = -s / (2 * s + 1)
    results[s] = (errs, exponent, theory)
    print(f"s={s}: 实测指数={exponent:.3f}，理论 -s/(2s+1)={theory:.3f}，末误差={errs[-1]:.5f}")

# 紧支撑加速：目标集中在 [0.4,0.6]，同样 N 下误差更小（率接近 N^{-s/d}）
f_full = holder_function(x_eval, 1.0)
f_compact = holder_function(x_eval, 1.0) * (np.abs(x_eval - 0.5) < 0.1)
errs_full, errs_compact = [], []
for N in Ns:
    centers = (np.arange(N) + 0.5) / N
    B = tent_basis(x_eval, centers, 1.0 / N)
    c1, *_ = np.linalg.lstsq(B, f_full, rcond=None)
    c2, *_ = np.linalg.lstsq(B, f_compact, rcond=None)
    errs_full.append(np.sqrt(np.mean((B @ c1 - f_full) ** 2)))
    errs_compact.append(np.sqrt(np.mean((B @ c2 - f_compact) ** 2)))
print(f"紧支撑末误差={errs_compact[-1]:.5f} < 全空间末误差={errs_full[-1]:.5f}")
assert errs_compact[-1] < errs_full[-1], "紧支撑目标应逼近更快"

# 平滑度红利：s 越大，同一 N 下逼近误差越小
final_errs = [results[s][0][-1] for s in [0.3, 0.6, 1.0]]
assert final_errs[0] > final_errs[1] > final_errs[2], "光滑度越高同一 N 下误差越小"

# --- 可视化 ---
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

for s in [0.3, 0.6, 1.0]:
    errs, exp, theory = results[s]
    axes[0].loglog(Ns, errs, 'o-', label=f's={s}, 指数={exp:.2f}（理论{theory:.2f}）')
axes[0].set_xlabel('隐单元数 N')
axes[0].set_ylabel('L2 逼近误差')
axes[0].set_title('全空间逼近率 $N^{-s/(2s+d)}$')
axes[0].legend()

axes[1].loglog(Ns, errs_full, 's-', color='#c0392b', label='全空间目标')
axes[1].loglog(Ns, errs_compact, 'o-', color='#2980b9', label='紧支撑目标')
axes[1].set_xlabel('隐单元数 N')
axes[1].set_ylabel('L2 误差')
axes[1].set_title('紧支撑加速到 $N^{-s/d}$')
axes[1].legend()

plt.tight_layout()
out = os.path.join(HERE, 'fig_02_relu_whole_space_approximation.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
print(f"已保存：{out}")
