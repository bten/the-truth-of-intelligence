# -*- coding: utf-8 -*-
"""10.8 Stream of Belief：把多智能体推理视为隐式信念动力学的集体均衡
论文：Stream of Belief: Eliciting Collective Intelligence through Latent Belief Dynamics (arXiv:2611.21250)

核心思想：
多智能体推理被看作寻找"隐式信念动力学"的集体均衡：每个 agent 维护
连续的隐信念 b_i(t)，通过通信与反思迭代精化，直到"进一步通信不再
产生有意义的信息传播"（即达成一致/均衡）。

数学上可抽象为信念的一致动力学（consensus dynamics）：
    db_i/dt = sum_j w_ij (b_j - b_i)  = -(L b)_i
其中 L 是通信图的拉普拉斯矩阵。收敛速度由 L 的代数连通度（第二小
特征值 lambda_2）决定：||b(t)-b_bar|| ~ exp(-lambda_2 t)。
这正是本书 08 册讨论的"多智能体拉普拉斯谱/协同收敛"的连续版本。

本脚本验证：
  1. 不同通信拓扑（链/环/完全图）下信念收敛，速率由 lambda_2 决定；
  2. lambda_2 越大收敛越快；
  3. 通信被切断（lambda_2=0）时无法达成共识。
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
    return fm.FontProperties(family='DejaVu Sans')


cn = get_chinese_font()
plt.rcParams['font.sans-serif'] = [cn.get_name(), 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(21250)

def laplacian(adj):
    L = np.diag(adj.sum(axis=1)) - adj
    return L

def make_graph(n, kind):
    A = np.zeros((n, n))
    if kind == 'path':
        for i in range(n-1):
            A[i, i+1] = A[i+1, i] = 1
    elif kind == 'ring':
        for i in range(n):
            A[i, (i+1)%n] = A[(i+1)%n, i] = 1
    elif kind == 'complete':
        A = np.ones((n, n)); np.fill_diagonal(A, 0)
    elif kind == 'disconnected':
        for i in range(0, n, 2):
            A[i, i+1] = A[i+1, i] = 1
    return A

def simulate(A, T=200, dt=0.05):
    n = A.shape[0]
    L = laplacian(A)
    b = rng.standard_normal(n)
    b_hat = b.mean()
    err = [np.linalg.norm(b - b_hat)]
    for t in range(T):
        b = b - dt * (L @ b)
        err.append(np.linalg.norm(b - b_hat))
    return np.array(err), L

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

ax = axes[0]
graphs = ['path', 'ring', 'complete', 'disconnected']
labels = {'path':'链', 'ring':'环', 'complete':'完全图', 'disconnected':'断开'}
for g in graphs:
    A = make_graph(8, g)
    err, L = simulate(A)
    lam2 = np.sort(np.linalg.eigvalsh(L))[1]
    ax.semilogy(err, lw=2, label=f'{labels[g]} ($\\lambda_2$={lam2:.2f})')
ax.set_xlabel('扩散步数'); ax.set_ylabel('信念与均值距离')
ax.set_title('(A) 通信拓扑决定收敛'); ax.legend(fontsize=8); ax.grid(alpha=.3)

ax = axes[1]
n = 30
lam2s, final_err = [], []
for add_edges in [1, 2, 3, 5, 8, 15]:
    A = np.zeros((n, n))
    for i in range(n):
        for k in range(1, add_edges+1):
            A[i, (i+k)%n] = A[(i+k)%n, i] = 1
    err, L = simulate(A, T=300)
    lam2 = np.sort(np.linalg.eigvalsh(L))[1]
    lam2s.append(lam2); final_err.append(err[-1])
ax.plot(lam2s, final_err, 'o-', color='#d62728', lw=2)
ax.set_xlabel('代数连通度 $\\lambda_2$'); ax.set_ylabel('300 步后残差')
ax.set_title('(B) $\\lambda_2$ 越大收敛越快'); ax.grid(alpha=.3)

ax = axes[2]
A = make_graph(8, 'disconnected')
err, L = simulate(A, T=300)
ax.plot(err, lw=2, color='#9467bd')
ax.set_xlabel('扩散步数'); ax.set_ylabel('信念残差')
ax.set_title('(C) 通信断开（$\\lambda_2=0$）无法达成共识'); ax.grid(alpha=.3)

plt.tight_layout()
out = os.path.join(HERE, 'fig_08_10_stream_of_belief.png')
plt.savefig(out, dpi=120, bbox_inches='tight')
print(f'[OK] 图已保存: {out}')
for g in graphs:
    A = make_graph(8, g); _, L = simulate(A)
    print(f'{labels[g]}: lambda_2 = {np.sort(np.linalg.eigvalsh(L))[1]:.4f}')
