import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm


from _cnfont import setup_cn_font
setup_cn_font()
plt.rcParams['axes.unicode_minus'] = False

def get_gradients(t1, t2):
    grad1 = - t2 - 0.1 * t1
    grad2 =   t1 - 0.1 * t2
    return grad1, grad2

np.random.seed(42)
init_t1, init_t2 = 1.8, 1.2

path_naive = [(init_t1, init_t2)]
cur_t1, cur_t2 = init_t1, init_t2
lr = 0.08
for _ in range(350):
    g1, g2 = get_gradients(cur_t1, cur_t2)
    cur_t1 += lr * g1
    cur_t2 += lr * g2
    path_naive.append((cur_t1, cur_t2))
path_naive = np.array(path_naive)

path_synergy = [(init_t1, init_t2)]
cur_t1, cur_t2 = init_t1, init_t2
for _ in range(350):
    g1, g2 = get_gradients(cur_t1, cur_t2)
    synergy_g1 = g1 - 0.5 * g2
    synergy_g2 = g2 + 0.5 * g1
    cur_t1 += lr * synergy_g1
    cur_t2 += lr * synergy_g2
    path_synergy.append((cur_t1, cur_t2))
path_synergy = np.array(path_synergy)

fig, ax = plt.subplots(figsize=(9.5, 6))

t1_grid = np.linspace(-2.5, 2.5, 30)
t2_grid = np.linspace(-2.5, 2.5, 30)
TT1, TT2 = np.meshgrid(t1_grid, t2_grid)
G1_grid, G2_grid = get_gradients(TT1, TT2)

ax.streamplot(TT1, TT2, G1_grid, G2_grid, color='lightgray', density=1.2, arrowsize=1.2)

ax.plot(path_naive[:,0], path_naive[:,1], 'r-', lw=2.0, label='独立自我更新轨迹：旋转+阻尼→内收螺旋（非极限环）')
ax.plot(path_synergy[:,0], path_synergy[:,1], 'b-s', lw=2.8, markersize=3, label='社会协同信道调解轨迹 (极速消能沉入最优均衡深渊!)')

ax.plot(init_t1, init_t2, 'ko', markersize=9, label='初始起步策略状态 (1.8, 1.2)')
ax.plot(0.0, 0.0, 'g*', markersize=18, label='真正完美全局纳什/相关均衡点 (0.0, 0.0)')

ax.set_title('多智能体博弈：独立更新内收螺旋 vs 协同信道快速收敛', fontsize=13)
ax.set_xlabel(r'智能体 1 决策策略权重参数 $\theta_1$', fontsize=11)
ax.set_ylabel(r'智能体 2 决策策略权重参数 $\theta_2$', fontsize=11)
ax.set_xlim(-2.5, 2.5); ax.set_ylim(-2.5, 2.5)
ax.legend(loc='upper right'); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('fig_08_10_01.png', dpi=150)
plt.show()

print(f"图表已保存至 fig_08_10_01.png")