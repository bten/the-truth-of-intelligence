import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(42)
data_clean = np.array([12.0, 14.0, 15.0, 16.0, 18.0, 19.0, 20.0])

data_outlier = np.append(data_clean, 120.0)

def l2_loss(data, c_array):
    return np.array([np.sum((data - c)**2) for c in c_array])

def l1_loss(data, c_array):
    return np.array([np.sum(np.abs(data - c)) for c in c_array])

c_grid = np.linspace(10, 40, 500)

l2_clean = l2_loss(data_clean, c_grid)
l1_clean = l1_loss(data_clean, c_grid)
l2_out = l2_loss(data_outlier, c_grid)
l1_out = l1_loss(data_outlier, c_grid)

mean_clean, med_clean = np.mean(data_clean), np.median(data_clean)
mean_out, med_out = np.mean(data_outlier), np.median(data_outlier)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(c_grid, l2_clean, 'b-', lw=2, label='L2 损失 (平方和)')
axes[0].axvline(mean_clean, color='b', ls='--', label=f'L2 极小点 / 均值 = {mean_clean:.2f}')
axes[0].plot(c_grid, l1_clean * 5, 'g-', lw=2, label='L1 损失 (绝对值和 x5 缩放)')
axes[0].axvline(med_clean, color='g', ls=':', lw=2, label=f'L1 极小点 / 中位数 = {med_clean:.2f}')
axes[0].set_title('初始正常样本 (纯净数据)', fontsize=13)
axes[0].set_xlabel('压缩代表值 c', fontsize=11)
axes[0].set_ylabel('损失函数大小', fontsize=11)
axes[0].legend(loc='upper right')
axes[0].grid(True, alpha=0.3)

axes[1].plot(c_grid, l2_out, 'r-', lw=2, label='L2 损失 (含离群值)')
axes[1].axvline(mean_out, color='r', ls='--', lw=2, label=f'被拉伸的新均值 = {mean_out:.2f}')
axes[1].plot(c_grid, l1_out * 30, 'm-', lw=2, label='L1 损失 (含离群值 x30 缩放)')
axes[1].axvline(med_out, color='m', ls=':', lw=2, label=f'稳定新中位数 = {med_out:.2f}')
axes[1].set_title('加入单一极端值 (x=120) 后的几何偏转', fontsize=13)
axes[1].set_xlabel('压缩代表值 c', fontsize=11)
axes[1].legend(loc='upper right')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig_01_01_01.png', dpi=150, bbox_inches='tight')
plt.show()

print("=== 统计量压缩鲁棒性数值对比 ===")
print(f"原纯净数据：均值 = {mean_clean:.2f}, 中位数 = {med_clean:.2f}")
print(f"加离群点后：均值 = {mean_out:.2f}, 中位数 = {med_out:.2f}")
print(f"均值偏移幅度：{(mean_out - mean_clean):.2f} (剧烈被扯偏)")
print(f"中位数偏移幅度：{(med_out - med_clean):.2f} (纹丝不动极度鲁棒)")
