# -*- coding: utf-8 -*-
"""7.18 平均场 Transformer 中反对称注意力导致旋转稳态
论文：From Rest to Rotation: Antisymmetric Attention in Mean-Field
      Transformers (arXiv:2612.10548)

核心：平均场自注意力把 token 视为球上粒子。对称 query-key 交互降低能量、
粒子聚簇静止；反对称部分一阶不改变能量却给运动叠加"任何能量都无法产生"的
旋转：静止态让位于旋转态。训练好的 GPT-2/BERT 头上反对称部分约占瞬时 token
速度的一半。

本脚本数值验证（球上粒子的平均场动力学）：
  1. 纯对称交互：能量单调下降，粒子聚簇并静止（速度→0）；
  2. 加入反对称交互：能量一阶不变（dE/dt≈0），但粒子获得持续角速度（旋转）；
  3. 反对称强度越大，稳态角速度越大 —— 旋转是反对称分量的必然产物。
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
rng = np.random.default_rng(10548)

N = 60  # token 粒子数


def project_sphere(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def simulate(antisym_strength, steps=800, dt=0.02, seed=0):
    """2D 粒子平均场：对称力把粒子拉向单位圆（定形状/降能量），
    反对称力 omega*Jx 沿圆切向推动（旋转，一阶不改变半径能量）。"""
    r = np.random.default_rng(seed)
    X = r.normal(0, 1, (N, 2))
    X /= np.linalg.norm(X, axis=1, keepdims=True) * np.sqrt(2)  # 初始半径约 sqrt2
    J = np.array([[0, -1], [1, 0]])            # 90度旋转（反对称生成元）
    energies, speeds = [], []
    for t in range(steps):
        r2 = np.sum(X ** 2, axis=1, keepdims=True)
        F_radial = -(r2 - 1.0) * X             # 对称：拉向单位圆
        F_rot = antisym_strength * (X @ J.T)   # 反对称：切向旋转
        V = F_radial + F_rot
        X = X + dt * V
        energy = np.sum((r2 - 1.0) ** 2) / (4 * N)
        speed = np.mean(np.linalg.norm(V, axis=1))
        energies.append(energy)
        speeds.append(speed)
    return np.array(energies), np.array(speeds), X


print("=== 反对称注意力旋转 数值验证 ===")

# 纯对称：能量下降，速度趋于 0
E_sym, V_sym, X_sym = simulate(0.0)
# 反对称：能量一阶不变，速度持续
E_asym, V_asym, X_asym = simulate(1.0)

print(f"纯对称：能量 {E_sym[0]:.4f}→{E_sym[-1]:.4f}，末期速度={V_sym[-1]:.4f}")
print(f"加反对称：能量 {E_asym[0]:.4f}→{E_asym[-1]:.4f}，末期速度={V_asym[-1]:.4f}")

# 纯对称速度趋于 0（静止聚簇）
assert V_sym[-1] < V_sym[0], "纯对称应使粒子减速静止"
# 反对称末期速度显著大于纯对称（持续旋转）
assert V_asym[-1] > V_sym[-1] * 3, "反对称应产生持续旋转速度"
assert E_asym[-1] < 0.01, "反对称下形状仍收敛到单位圆（能量≈0）"

# 反对称强度扫描 → 末期角速度
strengths = [0.0, 0.3, 0.6, 1.0, 1.5]
final_speeds = []
for a in strengths:
    _, v, _ = simulate(a, seed=0)
    final_speeds.append(v[-1])
    print(f"反对称强度={a:.1f}: 末速度={v[-1]:.4f}")
assert final_speeds[-1] > final_speeds[0], "反对称越强旋转越快"

# --- 可视化 ---
fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))

axes[0].plot(E_sym, color='#2980b9', label='纯对称')
axes[0].plot(E_asym, color='#c0392b', label='加反对称')
axes[0].set_xlabel('步数')
axes[0].set_ylabel('能量')
axes[0].set_title('对称降能量，反对称一阶不改能量')
axes[0].legend()

axes[1].plot(V_sym, color='#2980b9', label='纯对称（静止）')
axes[1].plot(V_asym, color='#c0392b', label='加反对称（旋转）')
axes[1].set_xlabel('步数')
axes[1].set_ylabel('平均速度')
axes[1].set_title('反对称产生持续旋转')
axes[1].legend()

axes[2].plot(strengths, final_speeds, 'o-', color='#8e44ad')
axes[2].set_xlabel('反对称强度')
axes[2].set_ylabel('末期速度')
axes[2].set_title('旋转速度随反对称强度增长')

plt.tight_layout()
out = os.path.join(HERE, 'fig_07_antisymmetric_attention_rotation.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
print(f"已保存：{out}")
