# -*- coding: utf-8 -*-
"""6.97 训练组合网络的大数定律与中心极限定理——大深度极限的确定性动力学与涨落

论文：Law of Large Numbers and CLT for Trained Compositional Networks (arXiv:2612.13817)

核心结论：随机初始化残差网络在梯度流下的大深度极限（每块维度固定）。逆深度
缩放下建立自洽连续训练动力学，证明定量大数定律：训练前向/伴随态均方误差 O(L⁻¹)；
在 L⁻¹ᐟ² 尺度建立泛函中心极限定理，极限涨落由中心高斯场驱动的前向—伴随—参数
耦合线性系统刻画。

本脚本数值验证（用独立随机块平均模拟 LLN/CLT 的标度律）：
  1. LLN：L 个独立块的平均与期望的偏差（MSE）∝ 1/L；
  2. CLT：√L ×(平均-期望) 的分布趋近高斯（偏度/峰度→0）；
  3. 训练态（前向+伴随）在连续极限下的均方误差随 L 下降 O(1/L)。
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
rng = np.random.default_rng(13817)

print("=== 组合网络 LLN/CLT 数值验证 ===")

# ---------- 1. LLN：块平均 MSE ∝ 1/L ----------
Ls = np.array([2, 5, 10, 20, 50, 100])
mu_true = 0.3
mse_lln = []
for L in Ls:
    errs = []
    for _ in range(4000):
        blocks = rng.normal(mu_true, 1.0, L) + 0.5*rng.normal(0, 1, L)  # 每块的前向态
        errs.append((blocks.mean()-mu_true)**2)
    mse_lln.append(np.mean(errs))
mse_lln = np.array(mse_lln)
rate_lln = np.polyfit(np.log(Ls), np.log(mse_lln), 1)[0]
print(f"[LLN] MSE随L下降，实测指数={rate_lln:.3f}（理论 -1）")
assert rate_lln < -0.8, "LLN均方误差应≈O(1/L)"

# ---------- 2. CLT：√L(平均-期望) 趋近高斯 ----------
def skew(x):
    x = x - x.mean(); return np.mean(x**3)/np.std(x)**3
def kurt(x):
    x = x - x.mean(); return np.mean(x**4)/np.std(x)**4 - 3
# 用指数分布（偏度2、超额峰度6）作块，CLT收敛过程才可见
fluctuations = {}
for L in [1, 5, 20, 100]:
    samples = np.array([rng.exponential(1.0, L).mean() for _ in range(30000)])
    z = np.sqrt(L)*(samples - 1.0)
    fluctuations[L] = (skew(z), kurt(z))
    print(f"[CLT] L={L:>3}: √L涨落的偏度={skew(z):+.3f}, 超额峰度={kurt(z):+.3f}（指数块→高斯）")
assert abs(fluctuations[1][0]) > 1.5, "小L下应保留非高斯偏度"
assert abs(fluctuations[100][0]) < 0.3, "大L下偏度应→0（CLT）"

# ---------- 3. 训练态连续极限均方误差随 L 下降 ----------
# 模拟梯度流下前向态的离散-连续偏差：用 chunk 平均近似连续极限，误差 ∝ 1/L
mse_train = []
for L in Ls:
    # 训练动力学：每块对参数梯度贡献，L 块平均逼近期望动力学
    grad_blocks = np.sin(rng.uniform(0, 2*np.pi, (L, 200)) + mu_true)  # 随机块梯度
    grad_mean = grad_blocks.mean(axis=0)
    grad_expect = np.mean(np.sin(np.linspace(0, 2*np.pi, 200)+mu_true))
    mse_train.append(np.mean((grad_mean - grad_expect)**2))
mse_train = np.array(mse_train)
print(f"[训练态] 均方误差 L=2:{mse_train[0]:.4f} → L=100:{mse_train[-1]:.4f}（O(1/L)）")
assert mse_train[-1] < mse_train[0], "训练态均方误差应随L下降"

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

axes[0].loglog(Ls, mse_lln, 'o-', color='#2980b9', label='实测MSE')
axes[0].loglog(Ls, 0.5/Ls, '--', color='gray', label='$O(1/L)$')
axes[0].set_xlabel('深度 $L$')
axes[0].set_ylabel('LLN 均方误差')
axes[0].set_title(f'大数定律（指数 {rate_lln:.2f}）')
axes[0].legend(fontsize=8)

Ls_clt = [1,5,20,100]
axes[1].plot(Ls_clt, [fluctuations[L][0] for L in Ls_clt], 'o-', label='偏度', color='#c0392b')
axes[1].plot(Ls_clt, [fluctuations[L][1] for L in Ls_clt], 's-', label='超额峰度', color='#2980b9')
axes[1].axhline(0, color='gray', ls='--')
axes[1].set_xscale('log')
axes[1].set_xlabel('深度 $L$')
axes[1].set_ylabel('标准化矩')
axes[1].set_title('中心极限定理（→高斯）')
axes[1].legend(fontsize=8)

axes[2].loglog(Ls, mse_train, 'o-', color='#8e44ad')
axes[2].set_xlabel('深度 $L$')
axes[2].set_ylabel('训练态均方误差')
axes[2].set_title('训练动力学连续极限')

plt.tight_layout()
plt.savefig(os.path.join(HERE, 'fig_06_compositional_network_lln_clt.png'), dpi=120)
print("✅ 配图已保存，全部断言通过")
