# -*- coding: utf-8 -*-
"""14.6 广义残差闭包：持续学习与递归自我改进的统一理论
论文：Generalized Residual Closure (arXiv:2612.04596)

核心结论：把学习系统视为"必须保持未来相关关系可用"的因果过程，原语是
**契约相对残差**（预测联合延续与世界返回延续之差）。递归半闭系统维持关系核、
扩张环、压缩闭包记忆、循环状态与表示语言；更新是一次最小的合法闭包操作。
梯度/回放/检索/贝叶斯/能量/扩散/RL/控制全部作为同一残差路由与授权循环的限制扇区。

本脚本数值验证：
  1. 构造一个简单预测任务，把三种学习更新（梯度下降、经验回放、贝叶斯更新）
     统一写成残差闭包操作 r = 预测延续 - 世界返回延续 的最小修正；
  2. 验证三种更新都降低同一残差，只是"闭包扇区"不同；
  3. 验证递归半闭系统的"关系核保持"——闭包后关系在未见数据上仍可用。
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
rng = np.random.default_rng(4596)

# ---------- 构造预测任务 ----------
# 真实关系：y = X @ w_star；"世界返回延续" = 真实标签
d = 5
w_star = rng.standard_normal(d)
X = rng.standard_normal((200, d))
y = X @ w_star + rng.normal(0, 0.1, 200)

# 契约相对残差 r = 预测联合延续 - 世界返回延续
def residual(w, Xb, yb):
    return Xb @ w - yb

def closure_objective(w, Xb, yb):
    return 0.5 * np.mean(residual(w, Xb, yb) ** 2)

# ---------- 三种闭包扇区 ----------
# 1. 梯度下降：沿残差梯度做最小闭包修正
def gradient_closure(w0, steps=100, lr=0.05):
    w = w0.copy()
    obj = [closure_objective(w, X, y)]
    for _ in range(steps):
        r = residual(w, X, y)
        w -= lr * (X.T @ r) / len(X)
        obj.append(closure_objective(w, X, y))
    return w, np.array(obj)

# 2. 经验回放：从记忆缓冲采样做闭包修正
def replay_closure(w0, steps=100, lr=0.05, buffer_size=40):
    w = w0.copy()
    obj = [closure_objective(w, X, y)]
    for _ in range(steps):
        idx = rng.choice(len(X), buffer_size, replace=False)
        r = residual(w, X[idx], y[idx])
        w -= lr * (X[idx].T @ r) / buffer_size
        obj.append(closure_objective(w, X, y))
    return w, np.array(obj)

# 3. 贝叶斯更新：带先验契约的闭式后验（岭回归 = Gaussian 后验均值）
# 契约 = 先验 w~N(0,alpha^-1 I)；闭包 = 用世界返回的残差做最小后验修正
def bayesian_closure(w0, steps=100, alpha=1.0):
    obj = []
    # 逐步增加观测，后验均值 = (X^T X + alpha I)^-1 X^T y
    for k in range(1, steps + 1):
        idx = rng.choice(len(X), 10, replace=False)
        Xb, yb = X[idx], y[idx]
        w_post = np.linalg.solve(Xb.T @ Xb + alpha * np.eye(d), Xb.T @ yb)
        obj.append(closure_objective(w_post, X, y))
    return w_post, np.array(obj)

w0 = rng.standard_normal(d) * 0.5
w_g, obj_g = gradient_closure(w0)
w_r, obj_r = replay_closure(w0)
w_b, obj_b = bayesian_closure(w0)
print("梯度闭包: 目标 %.5f -> %.5f" % (obj_g[0], obj_g[-1]))
print("回放闭包: 目标 %.5f -> %.5f" % (obj_r[0], obj_r[-1]))
print("贝叶斯闭包: 目标 %.5f -> %.5f" % (obj_b[0], obj_b[-1]))

# ---------- 关系核保持：在未见数据上的残差 ----------
X_test = rng.standard_normal((500, d))
y_test = X_test @ w_star + rng.normal(0, 0.1, 500)
print("未见数据残差: 梯度 %.5f, 回放 %.5f, 贝叶斯 %.5f" %
      (np.sqrt(np.mean(residual(w_g, X_test, y_test) ** 2)),
       np.sqrt(np.mean(residual(w_r, X_test, y_test) ** 2)),
       np.sqrt(np.mean(residual(w_b, X_test, y_test) ** 2))))

# ---------- 绘图 ----------
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))

ax[0].semilogy(obj_g, c='crimson', lw=2, label='梯度闭包')
ax[0].semilogy(obj_r, c='steelblue', lw=2, label='回放闭包')
ax[0].semilogy(obj_b, c='seagreen', lw=2, label='贝叶斯闭包')
ax[0].set_xlabel('闭包操作次数')
ax[0].set_ylabel('契约相对残差（对数轴）')
ax[0].set_title('(a) 三种更新 = 同一残差闭包')
ax[0].legend(fontsize=9); ax[0].grid(alpha=0.3, which='both')

labels = ['梯度', '回放', '贝叶斯']
final_obj = [obj_g[-1], obj_r[-1], obj_b[-1]]
ax[1].bar(labels, final_obj, color=['crimson', 'steelblue', 'seagreen'], width=0.5)
ax[1].set_ylabel('最终残差目标')
ax[1].set_title('(b) 不同扇区收敛到同一残差类')
ax[1].grid(alpha=0.3, axis='y')

test_res = [np.sqrt(np.mean(residual(w, X_test, y_test) ** 2)) for w in [w_g, w_r, w_b]]
ax[2].bar(labels, test_res, color=['crimson', 'steelblue', 'seagreen'], width=0.5)
ax[2].set_ylabel('未见数据残差 RMS')
ax[2].set_title('(c) 关系核保持：闭包后可泛化')
ax[2].grid(alpha=0.3, axis='y')

plt.tight_layout()
out = os.path.join(HERE, 'fig_07_06_residual_closure.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
plt.close()
print("图已保存:", out)
