"""算子法解线性常微分方程、对易子 [D,x]=1 与 Riccati 分解。
对应文章：archives/1791, 1794
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os; os.chdir(os.path.dirname(os.path.abspath(__file__)))  # 图片保存到脚本所在分册目录
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

# 1) 一阶线性 ODE y'+g y = f，用积分因子公式 (3)
g = lambda x: 2*x
f = lambda x: x
# 解析解 y = e^{-x^2} ∫ f e^{x^2} dx（取定积分从 0 到 x，y(0)=0）
xs = np.linspace(0, 2, 300)
I = np.array([quad_f := __import__('scipy.integrate', fromlist=['quad']).quad(
    lambda t: t*np.exp(t*t), 0, xi)[0] for xi in xs])
y_analytic = np.exp(-xs**2)*I
def rhs(x, y): return [f(x) - g(x)*y[0]]
sol = solve_ivp(rhs, [0, 2], [0], t_eval=xs, rtol=1e-10, atol=1e-12)
print('算子法一阶解 vs 数值解最大差 =', np.max(np.abs(y_analytic - sol.y[0])))

# 2) 对易子 [D,x] = 1：作用在测试函数上
h = 1e-5
xx = np.linspace(0.5, 3, 50)
test = np.sin(xx)
# [D,x]y = D(xy) - x(Dy) = y
Dxy = ((xx+h)*np.sin(xx+h) - (xx-h)*np.sin(xx-h))/(2*h)
xDy = xx*(np.sin(xx+h)-np.sin(xx-h))/(2*h)
comm = Dxy - xDy
print('[D,x]y 最大残差（应等于 y）=', np.max(np.abs(comm - test)))
# 由此 (D-x)(D+x) = D^2 - x^2 + 1

# 3) 常系数 ODE：(D-r1)(D-r2) y = f，用特征根分解
r1, r2 = -1.0, -2.0
t = np.linspace(0, 5, 300)
f2 = np.ones_like(t)
# 解析特解：y_p = 1/(r1*r2) = 0.5 + A e^{r1 t} + B e^{r2 t}（齐次部分）
# 取初值 y(0)=0,y'(0)=0 解出 A,B
# 0.5 + A + B = 0 ; r1 A + r2 B = 0
M = np.array([[1, 1], [r1, r2]]); A, B = np.linalg.solve(M, [-0.5, 0.0])
y_exact = 0.5 + A*np.exp(r1*t) + B*np.exp(r2*t)
sol2 = solve_ivp(lambda tt, y: [y[1], (r1+r2)*y[1] - r1*r2*y[0] + 1],
                 [0, 5], [0, 0], t_eval=t, rtol=1e-10, atol=1e-12)
print('算子分解二阶解 vs 数值解最大差 =', np.max(np.abs(y_exact - sol2.y[0])))

# 4) Riccati 分解：a' - a^2 = g 与二阶 ODE u'' + g u = 0 等价（a = -u'/u）
# 取 g(x) = -2（常系数特例），u=cosh(sqrt(2)x) 满足 u'' - 2u=0，
# a(x) = -u'/u = -sqrt(2) tanh(sqrt(2) x) 满足 a' - a^2 = -2
gx = -2.0
a = lambda x: -np.sqrt(2)*np.tanh(np.sqrt(2)*x)
da = lambda x: -2/np.cosh(np.sqrt(2)*x)**2
xv = np.linspace(0, 2, 50)
print('Riccati 方程 a\'-a^2=g 最大残差 =',
      np.max(np.abs(da(xv) - a(xv)**2 - gx)))

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
ax = axes[0]
ax.plot(xs, y_analytic, label='算子法解析解'); ax.plot(xs, sol.y[0], '--', label='数值')
ax.legend(); ax.grid(alpha=.3); ax.set_title('一阶算子法（1791）')
ax = axes[1]
ax.plot(t, y_exact, label='分解特解'); ax.plot(t, sol2.y[0], '--', label='数值')
ax.legend(); ax.grid(alpha=.3); ax.set_title('特征根分解二阶 ODE（1791/1794）')
fig.tight_layout(); fig.savefig('fig_03_02_operator_ode.png', dpi=120)
print('图片已保存 fig_03_02_operator_ode.png')
