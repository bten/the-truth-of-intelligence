"""验证 d2l-zh《动手学深度学习》softmax 回归从零实现的关键：数值稳定性。

softmax(x)_i = exp(x_i)/Σ_j exp(x_j)。直接算 exp 在大 logits 下会溢出。
技巧：减去最大值（softmax 对平移不变）：softmax(x)=softmax(x-max(x))，
使最大 logit 为 0、exp≤1，绝不溢出。配套交叉熵用 log-sum-exp 稳定计算。
对应本书线性模型章" multinomial 逻辑回归 = 线性模型 + softmax 链接"。
"""
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(1)

def softmax_naive(x):
    e = np.exp(x)
    return e / e.sum()

def softmax_stable(x):
    z = x - x.max()
    e = np.exp(z)
    return e / e.sum()

# (1) 大 logits 下 naive 溢出 vs stable 正常
x_big = np.array([1000.0, 2000.0, 3000.0])
p_naive = softmax_naive(x_big)
p_stable = softmax_stable(x_big)
print("大 logits [1000,2000,3000]:")
print("  naive:", p_naive, "  (含 nan，溢出)")
print("  stable:", p_stable, "  (正常，和=", round(p_stable.sum(), 6), ")")

# (2) 平移不变性验证
x = np.random.randn(10) * 5
p1 = softmax_stable(x)
p2 = softmax_stable(x + 1000.0)   # 平移 1000
print(f"平移不变性: max|softmax(x)-softmax(x+1000)| = {np.abs(p1-p2).max():.2e}")

# (3) 交叉熵的稳定计算：CE = -log softmax(x)_y = -x_y + log Σexp(x)
def cross_entropy_stable(x, y):
    return -x[y] + np.log(np.exp(x - x.max()).sum()) + x.max()

x = np.random.randn(8) * 20
y = 3
ce_stable = cross_entropy_stable(x, y)
ce_via_softmax = -np.log(softmax_stable(x)[y])
print(f"交叉熵两法一致: stable={ce_stable:.6f}, via softmax={ce_via_softmax:.6f}")

# (4) softmax 回归训练：从零实现，看损失下降与决策边界
N, D, C = 300, 2, 3
X = np.random.randn(N, D)
Y = (X[:, 0] + X[:, 1] > 1).astype(int) * 1 + (X[:, 0] - X[:, 1] < -1).astype(int) * 2
Y = np.clip(Y, 0, C - 1)
W = np.zeros((D, C))
b = np.zeros(C)
lr = 0.1
losses = []
for _ in range(300):
    logits = X @ W + b                     # (N,C)
    logits -= logits.max(axis=1, keepdims=True)
    P = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    P[np.arange(N), Y] -= 1
    P /= N
    gradW = X.T @ P
    gradb = P.sum(axis=0)
    W -= lr * gradW
    b -= lr * gradb
    z = X @ W + b
    z -= z.max(axis=1, keepdims=True)
    loss = -np.log(np.exp(z).sum(axis=1) / np.exp(z).sum(axis=1) + np.exp(z[np.arange(N), Y]))
    # 更简洁的 CE
    loss = np.log(np.exp(z).sum(axis=1)) - z[np.arange(N), Y]
    losses.append(loss.mean())

pred = (X @ W + b).argmax(axis=1)
acc = (pred == Y).mean()
print(f"softmax 回归训练: 损失 {losses[0]:.3f}→{losses[-1]:.3f}, 准确率 {acc:.3f}")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].bar(range(3), p_stable, color=['#e74c3c', '#3498db', '#2ecc71'])
axes[0].set_title('稳定 softmax：大 logits 仍输出合法概率')
axes[0].set_ylabel('概率'); axes[0].set_xticklabels(['1000', '2000', '3000']); axes[0].grid(alpha=0.3, axis='y')

axes[1].plot(losses, 'b-', lw=2)
axes[1].set_title(f'softmax 回归从零训练（准确率 {acc:.1%}）')
axes[1].set_xlabel('迭代步'); axes[1].set_ylabel('交叉熵损失'); axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('fig_04_03_softmax_stable.png', dpi=150)
plt.show()
