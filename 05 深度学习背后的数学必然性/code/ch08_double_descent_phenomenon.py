import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Noto Sans CJK SC', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(42)
n_train = 35
n_test = 200
dim_in = 15

X_train = np.random.normal(0, 1, (n_train, dim_in))
y_train = np.sin(X_train[:, 0]) + 0.5 * X_train[:, 1] + np.random.normal(0, 0.4, n_train)

X_test = np.random.normal(0, 1, (n_test, dim_in))
y_test = np.sin(X_test[:, 0]) + 0.5 * X_test[:, 1]

widths_range = [2, 5, 10, 20, 30, 35, 40, 50, 70, 100, 150, 250, 300]
test_errors = []

for width in widths_range:
    W_feat = np.random.normal(0, 1.5, (dim_in, width))
    H_train = np.maximum(0, X_train @ W_feat)
    H_test = np.maximum(0, X_test @ W_feat)
    
    beta_star = np.linalg.pinv(H_train) @ y_train
    
    preds_test = H_test @ beta_star
    test_errors.append(np.mean((preds_test - y_test)**2))

plt.figure(figsize=(10, 5.5))
plt.plot(widths_range, test_errors, 'm-o', lw=3.0, markersize=8, label='测试集真实泛化均方误差 MSE')

plt.axvline(n_train, color='red', ls='--', lw=2.5, label=f'古典插值临界门槛 (宽度 N={n_train} = 样本数)')
plt.annotate('古典方差大崩溃\n(临界插值峰值尖刺)', xy=(n_train, max(test_errors)), xytext=(n_train+15, max(test_errors)*0.85),
             arrowprops=dict(arrowstyle="->", lw=2, color='darkred'), fontsize=11, color='darkred')
plt.annotate('双重下降第二曲线奇迹:\n极度过参数化下隐式平滑收敛!', xy=(250, test_errors[-1]), xytext=(150, test_errors[-1]+0.8),
             arrowprops=dict(arrowstyle="->", lw=2, color='blue'), fontsize=11, color='blue')

plt.title('超越古典统计！过参数化深度学习“双重下降”泛化相变全景图', fontsize=13)
plt.xlabel('神经网络模型隐藏层总神经元数宽度 $N$', fontsize=11)
plt.ylabel('未见数据测试集预测均方误差 Test MSE', fontsize=11)
plt.ylim(0, max(test_errors)*1.1)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('fig_05_08_01.png', dpi=150)
plt.show()