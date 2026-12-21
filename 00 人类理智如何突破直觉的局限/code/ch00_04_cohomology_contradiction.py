# -*- coding: utf-8 -*-
"""8.8 矛盾与同调障碍：SO(2) 标量玩具示意

参考论文：Armstrong, Contradictions Live in Cohomology, arXiv:2612.07574 (2026)。
论文使用 SO(d) 连接、2-cell 细胞层和图上/2-复合体上的调和分析；本脚本不含
完整 HSR 模型，也不计算 2-cell cocycle curvature，只计算：
  1. 三角形环上的 SO(2) holonomy 偏离单位阵的范数；
  2. 固定边约束下，顶点标量最小二乘 L X ≈ b 的残差。
     一致环角度和 0 时残差 0；矛盾环角度和 2.1 时残差为 |sum|/sqrt(3)。
     该残差是标量玩具的守恒量，不能当作一般 HSR 的输出或认证。
  3. 在固定边下对顶点势做梯度下降：一致时残差降为0，矛盾时收敛到非零残差。
     这说明固定连接的调和/松弛限制，不证明“任何推理都无法解决矛盾”。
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

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(7574)

# SO(2) 指数映射与李代数角
def exp_so2(theta):
    return np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])


# 三角形图：3 节点 3 边，关系为旋转角
# 一致情形：theta12 + theta23 + theta31 = 0 (mod 2pi)
# 矛盾情形：和不为 0
def holonomy(thetas):
    R = np.eye(2)
    for t in thetas:
        R = R @ exp_so2(t)
    return R


cons_thetas = [0.5, 0.7, -1.2]        # 和 = 0
contra_thetas = [0.5, 0.7, 0.9]       # 和 = 2.1 ≠ 0

R_cons = holonomy(cons_thetas)
R_contra = holonomy(contra_thetas)
dev_cons = np.linalg.norm(R_cons - np.eye(2))
dev_contra = np.linalg.norm(R_contra - np.eye(2))
print("一致环 holonomy 偏离 I: %.6f" % dev_cons)
print("矛盾环 holonomy 偏离 I: %.6f" % dev_contra)

# ---------- 离散 Dirichlet 问题 L_0 X* = 0 上的残差 ----------
# 节点势 X_i ∈ so(2)（用标量角编码），边约束 X_j - X_i = theta_ij
# 无解当且仅当环上 theta 之和 ≠ 0；最小二乘残差 = |sum theta|/sqrt(3)
def dirichlet_residual(thetas):
    # 图拉普拉斯 L_0（三角形，每点度 2）
    L = np.array([[2, -1, -1], [-1, 2, -1], [-1, -1, 2]], dtype=float)
    # 边 (0->1)=t0, (1->2)=t1, (2->0)=t2；约束 b
    b = np.array([-thetas[0], -thetas[1], -thetas[2]], dtype=float)
    # 最小二乘解（L 奇异，用伪逆，固定规范）
    X = np.linalg.pinv(L) @ b
    res = np.linalg.norm(L @ X - b)
    return res, X

res_cons, X_cons = dirichlet_residual(cons_thetas)
res_contra, X_contra = dirichlet_residual(contra_thetas)
print("Dirichlet 残差: 一致 %.6f, 矛盾 %.6f" % (res_cons, res_contra))
print("理论残差 |sum theta|/sqrt(3): 一致 %.6f, 矛盾 %.6f" %
      (abs(sum(cons_thetas)) / np.sqrt(3), abs(sum(contra_thetas)) / np.sqrt(3)))

# ---------- 延长推理步数不能消除矛盾 ----------
# 用梯度下降在节点势上最小化残差，模拟"延长推理链"
def refine(thetas, steps=500, lr=0.1):
    X = np.zeros(3)
    rs = []
    for _ in range(steps):
        b = np.array([-thetas[0], -thetas[1], -thetas[2]], dtype=float)
        L = np.array([[2, -1, -1], [-1, 2, -1], [-1, -1, 2]], dtype=float)
        grad = 2 * L @ (L @ X - b)
        X -= lr * grad
        rs.append(np.linalg.norm(L @ X - b))
    return np.array(rs)

rs_cons = refine(cons_thetas)
rs_contra = refine(contra_thetas)
print("500 步后残差: 一致 %.6f -> %.6f, 矛盾 %.6f -> %.6f" %
      (rs_cons[0], rs_cons[-1], rs_contra[0], rs_contra[-1]))

# ---------- 绘图 ----------
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))

# 三角形图与环 holonomy 示意
angles = np.linspace(0, 2 * np.pi, 200)
ax[0].plot(np.cos(angles), np.sin(angles), 'k-', lw=1, alpha=0.3)
nodes = np.array([[np.cos(a), np.sin(a)] for a in [np.pi / 2, 7 * np.pi / 6, 11 * np.pi / 6]])
ax[0].plot(nodes[[0, 1, 2, 0], 0], nodes[[0, 1, 2, 0], 1], 'o-', c='steelblue', lw=2, ms=10)
for i, (x, y) in enumerate(nodes):
    ax[0].text(x * 1.12, y * 1.12, 'v%d' % i, fontsize=11)
ax[0].set_title('(a) 三角形关系环（SO(2) 玩具）')
ax[0].set_aspect('equal'); ax[0].axis('off')

ax[1].bar(['一致环', '矛盾环'], [dev_cons, dev_contra], color=['seagreen', 'crimson'], width=0.5)
ax[1].set_ylabel(r'holonomy 偏离 $\|R-I\|$')
ax[1].set_title('(b) holonomy 偏离（SO(2) 玩具）')
ax[1].grid(alpha=0.3, axis='y')

ax[2].semilogy(rs_cons, 'g-', lw=2, label='一致环')
ax[2].semilogy(rs_contra, 'r-', lw=2, label='矛盾环')
ax[2].set_xlabel('推理步数（梯度精化）')
ax[2].set_ylabel('Dirichlet 残差（对数轴）')
ax[2].set_title('(c) 固定边约束下的标量梯度松弛')
ax[2].legend(fontsize=9)
ax[2].grid(alpha=0.3, which='both')

plt.tight_layout()
out = os.path.join(HERE, 'fig_00_04_cohomology_contradiction.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
plt.close()
print("图已保存:", out)
