"""平衡态公理辨析：平衡取 L=T-U 的极值而非总能量；旋转参考系中的离心势。
对应文章：archives/1902
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os; os.chdir(os.path.dirname(os.path.abspath(__file__)))  # 图片保存到脚本所在分册目录

# 旋转圆盘（角速度 ω）上，离圆心 r 处静止的小球：
# 惯性系看：动能 T = 0.5 m (ωr)^2，势能 U_grav = 0（水平面）
# 随盘系看：动能为 0，离心势 U_cent = -0.5 m ω^2 r^2
# 错误的“总能量 T+U”= +0.5 m ω^2 r^2（极小在 r=0，虽对但物理不对）
# 正确的 L=T-U = -0.5 m ω^2 r^2（在随盘系是 -U_cent = +...，需要约束半径）
m, omega = 1.0, 2.0
r = np.linspace(0, 2, 300)
T_inertial = 0.5*m*(omega*r)**2
U_cent = -0.5*m*omega**2*r**2
L_inertial = -T_inertial  # U=0 时 L = T-U = -0.5 m ω^2 r^2

print('随盘系离心势 U_cent(r) = -0.5 m ω^2 r^2，负号反映排斥')
print('惯性系拉格朗日量 L(r) = T-U =', -0.5*m*omega**2*2**2, '在 r=2（T=%.2f）' % T_inertial[-1])
# 平衡条件 dL/dx=0：在有约束（如弹簧）时给出正确平衡半径
# 弹簧+旋转：L = 0.5 m ω^2 r^2 - 0.5 k (r-l0)^2，平衡 dL/dr=0 -> r = k l0/(k - m ω^2)
k, l0 = 10.0, 0.5
r_eq = k*l0/(k - m*omega**2)
print('旋转弹簧平衡半径（正确，用 L=T-U）=', r_eq)
r_wrong = k*l0/(k + m*omega**2)  # 若错误使用 T+U（相当于把离心势符号弄反）
print('若误用总能量 T+U 得平衡半径 =', r_wrong, '（不同，说明符号关键）')

fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.plot(r, T_inertial, label='惯性系动能 T=½mω²r²')
ax.plot(r, U_cent, '--', label='随盘系离心势 U_cent')
ax.plot(r, T_inertial + U_cent, ':', label='L=T-U（= -U_cent 取负）', alpha=.7)
ax.axvline(r_eq, color='r', ls='--', label='旋转弹簧平衡半径')
ax.set_xlabel('r'); ax.legend(fontsize=8); ax.grid(alpha=.3)
ax.set_title('平衡态取 L=T-U 而非总能量（archives/1902）')
fig.tight_layout(); fig.savefig('fig_03_02_equilibrium_potential.png', dpi=120)
print('图片已保存 fig_03_02_equilibrium_potential.png')
