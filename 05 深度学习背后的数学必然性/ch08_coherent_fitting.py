# -*- coding: utf-8 -*-
"""8.23 相干拟合：深度学习为何能泛化
论文：Why Does Deep Learning Generalize? Coherent Fitting (arXiv:2612.13660)

核心：内在 Kronecker 结构把网络分成嵌套阶段，Cancellation Tension（抵消张力）
沿这些阶段门控有效容量而与宽度无关。SGD 早期"捏紧"张力、交叉熵逐阶段释放张力，
解释"记忆随机标签却泛化结构化数据"。主定理在 Lean 4 中机器检验。

本脚本数值验证（用两层线性网络 + 结构化/随机标签）：
  1. 结构化标签（低秩/相干）：训练早期张力小，测试误差低（泛化）；
  2. 随机标签（非相干）：张力大，需要记忆，测试误差高；
  3. 有效容量由张力门控而非宽度：宽度增大但张力不变时，泛化差距不恶化。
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
rng = np.random.default_rng(13660)


def train_linear_net(X, Y, width, steps=300, lr=0.0008):
    """两层线性软标签拟合 W2 W1 X ≈ Y，返回训练/测试损失与张力。"""
    d, n = X.shape
    W1 = rng.normal(0, 0.3, (width, d))
    W2 = rng.normal(0, 0.3, (1, width))
    hist = []
    for t in range(steps):
        E = W2 @ W1 @ X - Y[None, :]
        gW2 = E @ X.T @ W1.T          # (1,n)(n,d)(d,w) = (1,w)
        gW1 = W2.T @ E @ X.T          # (w,1)(1,n)(n,d) = (w,d)
        W2 -= lr * gW2
        W1 -= lr * gW1
        # 抵消张力：_layer 输出的"抵消程度"，用 ||W2 W1|| 相对 ||W2|| ||W1|| 的比值
        prod_norm = np.linalg.norm(W2 @ W1)
        tension = prod_norm / (np.linalg.norm(W2) * np.linalg.norm(W1) + 1e-9)
        hist.append((float(np.mean(E ** 2)), tension))
    return hist, W1, W2


n_train, n_test, d = 80, 200, 20
Xtr = rng.normal(0, 1, (d, n_train)) / np.sqrt(d)
Xte = rng.normal(0, 1, (d, n_test)) / np.sqrt(d)

# 结构化标签：由少数主成分生成的低秩函数（相干）
v = rng.normal(0, 1, d)
v /= np.linalg.norm(v)
Ytr_struct = (v @ Xtr > 0).astype(float)
Yte_struct = (v @ Xte > 0).astype(float)
# 随机标签：与输入无关（非相干）
Ytr_rand = rng.integers(0, 2, n_train).astype(float)
Yte_rand = rng.integers(0, 2, n_test).astype(float)

print("=== 相干拟合 数值验证 ===")
width = 40
h_s, W1s, W2s = train_linear_net(Xtr, Ytr_struct, width)
h_r, W1r, W2r = train_linear_net(Xtr, Ytr_rand, width)

# 测试误差
def test_mse(W1, W2, X, Y):
    return float(np.mean((W2 @ W1 @ X - Y[None, :]) ** 2))

te_s = test_mse(W1s, W2s, Xte, Yte_struct)
te_r = test_mse(W1r, W2r, Xte, Yte_rand)
print(f"结构化标签：训练末 MSE={h_s[-1][0]:.4f}, 测试 MSE={te_s:.4f}, 张力={h_s[-1][1]:.4f}")
print(f"随机标签  ：训练末 MSE={h_r[-1][0]:.4f}, 测试 MSE={te_r:.4f}, 张力={h_r[-1][1]:.4f}")
assert te_r > te_s, "随机标签的测试误差应高于结构化标签（记忆 vs 泛化）"

# 宽度不变张力：宽度增大但张力门控下，泛化差距不应恶化
widths = [10, 20, 40, 80]
gaps = []
for w in widths:
    h, W1, W2 = train_linear_net(Xtr, Ytr_struct, w)
    te = test_mse(W1, W2, Xte, Yte_struct)
    tr = h[-1][0]
    gaps.append(te - tr)
    print(f"宽度 w={w:3d}: 张力={h[-1][1]:.4f}, 泛化差距={te-tr:.4f}")

# --- 可视化 ---
fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))

steps = np.arange(len(h_s))
axes[0].plot(steps, [x[0] for x in h_s], color='#2980b9', label='结构化（相干）')
axes[0].plot(steps, [x[0] for x in h_r], color='#c0392b', label='随机（非相干）')
axes[0].set_xlabel('SGD 步数')
axes[0].set_ylabel('训练 MSE')
axes[0].set_title('早期训练：张力被捏紧')
axes[0].legend()

axes[1].plot(steps, [x[1] for x in h_s], color='#2980b9', label='结构化')
axes[1].plot(steps, [x[1] for x in h_r], color='#c0392b', label='随机')
axes[1].set_xlabel('SGD 步数')
axes[1].set_ylabel('抵消张力')
axes[1].set_title('张力门控有效容量')
axes[1].legend()

labels = ['结构化训练', '结构化测试', '随机训练', '随机测试']
vals = [h_s[-1][0], te_s, h_r[-1][0], te_r]
cols = ['#2980b9', '#2980b9', '#c0392b', '#c0392b']
bars = axes[2].bar(labels, vals, color=cols, alpha=0.85)
for b, v in zip(bars, vals):
    axes[2].text(b.get_x()+b.get_width()/2, v, f'{v:.3f}', ha='center', va='bottom')
axes[2].set_ylabel('MSE')
axes[2].set_title('相干数据泛化，随机标签记忆')

plt.tight_layout()
out = os.path.join(HERE, 'fig_08_coherent_fitting.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
print(f"已保存：{out}")
