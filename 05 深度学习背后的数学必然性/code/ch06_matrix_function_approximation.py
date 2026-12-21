import numpy as np
from scipy.optimize import lsq_linear, linprog
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
font_path = 'C:/Windows/Fonts/simhei.ttf'
if fm.fontManager.findfont('SimHei') is None:
    try:
        fm.fontManager.addfont(font_path)
        plt.rcParams['font.sans-serif'] = ['SimHei']
    except:
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
else:
    plt.rcParams['font.sans-serif'] = ['SimHei']

def solve_l2(A, f, B=10):
    lb = [-B] * A.shape[1]
    ub = [B] * A.shape[1]
    result = lsq_linear(A, f, bounds=(lb, ub))
    return result.x

def solve_linf(A, f, B=10):
    N = A.shape[0]
    n_vars = A.shape[1]
    
    c = np.zeros(n_vars + 1)
    c[-1] = 1.0
    
    A_ub = np.zeros((2 * N, n_vars + 1))
    A_ub[:N, :n_vars] = A
    A_ub[:N, -1] = -1.0
    A_ub[N:, :n_vars] = -A
    A_ub[N:, -1] = -1.0
    
    b_ub = np.zeros(2 * N)
    b_ub[:N] = f
    b_ub[N:] = -f
    
    bounds = [(-B, B)] * n_vars + [(0, None)]
    
    result = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
    return result.x[:n_vars]

def greedy_matrix_function_approx(f_target, power=1/3, N=5000, B=10, T=10, loss_type='Linf'):
    m = np.linspace(0, 1.01, N)
    x = m.copy()
    f = f_target(m)
    
    coefs = []
    errors_l2 = []
    errors_linf = []
    
    for t in range(T):
        A = np.array([x, m, x**3, m**3, x**2 * m, x * m**2]).T
        
        if loss_type == 'L2':
            c = solve_l2(A, f, B)
        else:
            c = solve_linf(A, f, B)
        
        c_rounded = np.round(c, 3)
        coefs.append(c_rounded)
        x = A @ c_rounded
        
        mse = np.square(x - f).mean()
        max_err = np.abs(x - f).max()
        errors_l2.append(mse)
        errors_linf.append(max_err)
        
        print(f'iter {t+1}, {loss_type} - max error: {max_err:.2e}, mse: {mse:.2e}')
    
    return np.array(coefs), m, x, f, errors_l2, errors_linf

def muon_p_iteration(f_target, power=1/3, N=5000, T=10, c=2/3):
    m = np.linspace(0, 1.01, N)
    x = m.copy()
    f = f_target(m)
    
    errors_l2 = []
    errors_linf = []
    
    for t in range(T):
        x = x + c * (m - x**(1/power))
        
        mse = np.square(x - f).mean()
        max_err = np.abs(x - f).max()
        errors_l2.append(mse)
        errors_linf.append(max_err)
    
    return m, x, f, errors_l2, errors_linf

f_target = lambda m: m**(1/3)

print("\n=== L2 贪心解 ===")
coefs_l2, m_l2, x_l2, f_l2, errors_l2_l2, errors_linf_l2 = greedy_matrix_function_approx(f_target, loss_type='L2')

print("\n=== L∞ 贪心解 ===")
coefs_linf, m_linf, x_linf, f_linf, errors_l2_linf, errors_linf_linf = greedy_matrix_function_approx(f_target, loss_type='Linf')

print("\n=== Muon^p 固定步长 ===")
m_muon, x_muon_10, f_muon, errors_l2_muon_10, errors_linf_muon_10 = muon_p_iteration(f_target, T=10)
m_muon, x_muon_20, f_muon, errors_l2_muon_20, errors_linf_muon_20 = muon_p_iteration(f_target, T=20)
print(f'Muon^p 10步 - max error: {errors_linf_muon_10[-1]:.2e}, mse: {errors_l2_muon_10[-1]:.2e}')
print(f'Muon^p 20步 - max error: {errors_linf_muon_20[-1]:.2e}, mse: {errors_l2_muon_20[-1]:.2e}')

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

ax1 = axes[0]
ax1.plot(m_l2, f_l2, 'k-', lw=3, label='真实立方根 $f(m) = m^{1/3}$')
ax1.plot(m_l2, x_l2, 'b--', lw=2, label=f'L2 贪心解 (10步, max_err={errors_linf_l2[-1]:.2e})')
ax1.plot(m_linf, x_linf, 'g-.', lw=2, label=f'L∞ 贪心解 (10步, max_err={errors_linf_linf[-1]:.2e})')
ax1.plot(m_muon, x_muon_10, 'r:', lw=2, label=f'Muon^p (10步, max_err={errors_linf_muon_10[-1]:.2e})')
ax1.plot(m_muon, x_muon_20, 'm-.', lw=2, label=f'Muon^p (20步, max_err={errors_linf_muon_20[-1]:.2e})')

ax1.set_title('矩阵立方根近似方法对比：暴力美学贪心解 vs Muon^p', fontsize=13)
ax1.set_xlabel('奇异值 $m$', fontsize=11)
ax1.set_ylabel('近似值 $x$', fontsize=11)
ax1.legend(loc='upper left')
ax1.grid(True, alpha=0.3)
ax1.set_xlim(-0.02, 1.02)
ax1.set_ylim(-0.02, 1.1)

ax2 = axes[1]
ax2.semilogy(range(1, 11), errors_linf_l2, 'b-o', label='L2 贪心解 max error')
ax2.semilogy(range(1, 11), errors_linf_linf, 'g-s', label='L∞ 贪心解 max error')
ax2.semilogy(range(1, 11), errors_linf_muon_10, 'r-^', label='Muon^p max error (10步)')
ax2.semilogy(range(1, 21), errors_linf_muon_20, 'm-*', label='Muon^p max error (20步)')

ax2.set_title('收敛速度对比：贪心策略快速逼近', fontsize=13)
ax2.set_xlabel('迭代步数', fontsize=11)
ax2.set_ylabel('最大误差', fontsize=11)
ax2.legend(loc='upper right')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig_05_06_01.png', dpi=150)
plt.show()

print("\n=== L∞ 贪心解迭代系数 ===")
print(f"{'t':>3} {'c1':>8} {'c2':>8} {'c3':>8} {'c4':>8} {'c5':>8} {'c6':>8}")
print("-" * 60)
for t, coef in enumerate(coefs_linf, 1):
    print(f"{t:>3} {coef[0]:>8.3f} {coef[1]:>8.3f} {coef[2]:>8.3f} {coef[3]:>8.3f} {coef[4]:>8.3f} {coef[5]:>8.3f}")