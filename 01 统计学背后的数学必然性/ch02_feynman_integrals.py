"""费曼积分法（5）（6）（7）：积分号内微分、欧拉技巧与极限交换。
对应文章：archives/1942, 1944, 1946
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os; os.chdir(os.path.dirname(os.path.abspath(__file__)))  # 图片保存到脚本所在分册目录
from scipy.integrate import quad

# 1) ∫_0^1 ln(1+x)/(1+x^2) dx = pi/8 ln2（两道练习题之一）
val1, err1 = quad(lambda x: np.log(1+x)/(1+x**2), 0, 1)
theory1 = np.pi/8*np.log(2)
print('∫ln(1+x)/(1+x^2) dx =', val1, ' 理论 pi/8 ln2 =', theory1, ' 差 =', abs(val1-theory1))

# 2) ∫_0^pi x sin x/(1+cos^2 x) dx = pi^2/4
val2, err2 = quad(lambda x: x*np.sin(x)/(1+np.cos(x)**2), 0, np.pi)
theory2 = np.pi**2/4
print('∫x sinx/(1+cos^2x) dx =', val2, ' 理论 pi^2/4 =', theory2, ' 差 =', abs(val2-theory2))

# 3) ∫_0^inf sin x / x dx = pi/2
val3, err3 = quad(lambda x: np.sin(x)/x, 0, 200, limit=2000)
print('∫_0^inf sinx/x dx ≈', val3, ' 理论 pi/2 =', np.pi/2, ' 差 =', abs(val3-np.pi/2))

# 4) ∫_{-inf}^inf cos(ax)/(1+x^2) dx = pi e^{-|a|}（F''=F 微分方程）
for a in [0.0, 0.5, 1.0, 2.0]:
    va, _ = quad(lambda x: np.cos(a*x)/(1+x*x), -300, 300, limit=2000)
    print('a=%.1f  数值积分 = %.6f  pi*e^{-a} = %.6f' % (a, va, np.pi*np.exp(-abs(a))))

# 5) 高速振荡积分 → 0（Riemann-Lebesgue）
for w in [10, 100, 1000]:
    vi, _ = quad(lambda x: np.cos(w*x)*np.exp(-x*x), -10, 10, limit=5000)
    print('omega=%d  ∫f cos(ωx) = %.3e' % (w, vi))

# 6) 极限交换警告：F'(a) 在 a=0 不连续
print('极限不可交换示例：x sin(ax)/(1+x^2) 在 a→0 时积分不趋于 0（非一致收敛）')

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
ax = axes[0]
a_grid = np.linspace(0, 3, 60)
num = [quad(lambda x: np.cos(a*x)/(1+x*x), -200, 200, limit=1000)[0] for a in a_grid]
ax.plot(a_grid, num, 'o', ms=3, label='数值')
ax.plot(a_grid, np.pi*np.exp(-a_grid), 'r-', label='pi e^{-a}')
ax.legend(); ax.grid(alpha=.3); ax.set_title('F(a)=πe^{-a}（archives/1946）')
ax = axes[1]
w_grid = np.linspace(1, 500, 100)
vi = [quad(lambda x: np.cos(w*x)*np.exp(-x*x), -8, 8, limit=2000)[0] for w in w_grid]
ax.plot(w_grid, vi); ax.set_xlabel('ω'); ax.set_ylabel('积分值')
ax.grid(alpha=.3); ax.set_title('高速振荡 → 0（archives/1942）')
fig.tight_layout(); fig.savefig('fig_01_02_feynman_integrals.png', dpi=120)
print('图片已保存 fig_01_02_feynman_integrals.png')
