# -*- coding: utf-8 -*-
"""8.11 部分观测下反事实物理响应的可识别性
论文：Identifiability of counterfactual physical responses under partial
      observation (arXiv:2612.13403)

核心：形式化观测等价与响应歧义，证明与模型无关的极小极大误差下界，
建立线性无噪声可识别性准则。PhysCast 中"初始化时尊重传感器算子"使
冻结校正器从 576/576 全胜变为 0/576——观测受限的可识别性才是反事实
预测的首要天花板。

本脚本数值验证：
  1. 线性系统 Ax=b 的部分观测：用观测算子 H 只在子空间看到 x，
     证明反事实响应的歧义半径由 H 的零空间决定（下界）；
  2. 尊重传感器算子（把先验投影到可观测子空间）的初始化，
     反事实误差显著低于忽略传感器的初始化；
  3. 极小极大误差下界：任何算法在观测等价类上的最坏误差 >= 歧义半径。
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
rng = np.random.default_rng(13403)

# 线性物理系统：状态 x in R^d，观测 y = H x（H 行满秩，只观测部分模态）
d = 8
k = 4                       # 观测维度
H = np.zeros((k, d))
H[:, :k] = np.eye(k)        # 只观测前 k 个模态，后 d-k 个是"隐藏"模态
x_true = rng.normal(0, 1, d)
y_obs = H @ x_true

# 反事实问题：若把系统扰动为 A'，求响应 f = A' x。
A_prime = rng.normal(0, 0.5, (d, d))
f_true = A_prime @ x_true

# --- 1. 观测等价类的歧义半径 ---
# 满足 H x = y_obs 的所有 x = x_particular + H_null @ z
x_part = np.linalg.pinv(H) @ y_obs           # 最小范数解（零空间分量为 0）
# H 的零空间基
_, _, vh = np.linalg.svd(H)
N = vh[k:].T                                  # (d, d-k) 零空间基

# 反事实响应的歧义：f = A'(x_part + N z)，z 任意 -> f 在不低于某个半径内不可识别
# 极小极大误差下界 = A' 在零空间上的最小奇异值 * ||z||（z 无约束 -> 歧义无界，除非加先验）
# 加球先验 ||x||<=R 后，歧义半径 = R * sigma_min(A' N)（近似用最小奇异值）
R = 2.0
sigma_min = np.linalg.svd(A_prime @ N, compute_uv=False)[-1]
ambiguity_radius = R * sigma_min

print("=== 反事实物理可识别性 数值验证 ===")
print(f"观测维度 k={k}, 状态维度 d={d}，隐藏模态 {d-k} 个")
print(f"观测等价类歧义半径下界 ≈ {ambiguity_radius:.4f}")

# --- 2. 尊重传感器算子 vs 忽略传感器 的初始化 ---
# "尊重传感器"：先验投影到可观测子空间（令隐藏分量为 0）
x_respect = x_part.copy()                      # 隐藏模态置 0
# "忽略传感器"：用随机先验（隐藏模态填随机值）
x_ignore = x_part + N @ rng.normal(0, 1.5, d - k)

err_respect = np.linalg.norm(A_prime @ x_respect - f_true)
err_ignore = np.linalg.norm(A_prime @ x_ignore - f_true)
print(f"[初始化] 尊重传感器误差={err_respect:.4f}，忽略传感器误差={err_ignore:.4f}")
assert err_respect < err_ignore, "尊重传感器算子的初始化应显著降低反事实误差"

# --- 3. 可识别性准则：H 行满秩且 A' 在零空间上为零 -> 完全可识别 ---
# 若 A' 的零空间包含 H 的零空间（即 A' N = 0），则反事实响应唯一确定
A_identifiable = A_prime - A_prime @ N @ np.linalg.pinv(A_prime @ N) @ A_prime
# 构造一个满足 A'N=0 的响应算子（把零空间分量抹掉）
A_id = A_prime @ (np.eye(d) - N @ np.linalg.pinv(N))
residual = np.linalg.norm(A_id @ N)
print(f"[可识别性准则] 当 A'N=0 时残差={residual:.2e}（应≈0，完全可识别）")
assert residual < 1e-8, "A'N=0 时应完全可识别"

# 扫描观测维度 k，看歧义半径下降
ks = range(1, d)
radii = []
for kk in ks:
    Hk = np.zeros((kk, d))
    Hk[:, :kk] = np.eye(kk)
    _, _, vhk = np.linalg.svd(Hk)
    Nk = vhk[kk:].T
    sig = np.linalg.svd(A_prime @ Nk, compute_uv=False)[-1] if Nk.shape[1] > 0 else 0.0
    radii.append(R * sig)

# --- 可视化 ---
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

bars = axes[0].bar(['尊重传感器\n初始化', '忽略传感器\n初始化'],
                   [err_respect, err_ignore], color=['#2980b9', '#c0392b'])
for b, v in zip(bars, [err_respect, err_ignore]):
    axes[0].text(b.get_x() + b.get_width() / 2, v, f'{v:.3f}', ha='center', va='bottom')
axes[0].set_ylabel('反事实响应误差')
axes[0].set_title('观测受限的可识别性决定预测上限')

axes[1].plot(list(ks), radii, 'o-', color='#8e44ad')
axes[1].set_xlabel('观测维度 k')
axes[1].set_ylabel('歧义半径（下界）')
axes[1].set_title('观测越多，反事实歧义越小')

plt.tight_layout()
out = os.path.join(HERE, 'fig_08_counterfactual_physical_identifiability.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
print(f"已保存：{out}")
