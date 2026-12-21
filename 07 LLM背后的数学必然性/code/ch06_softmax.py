import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os

def get_chinese_font():
    font_candidates = ['SimHei', 'Microsoft YaHei', 'SimSun', 'Noto Sans CJK SC', 'Source Han Sans SC', 'WenQuanYi Micro Hei']
    for name in font_candidates:
        try:
            fp = fm.FontProperties(family=name)
            actual_font = fm.findfont(fp)
            if actual_font and os.path.exists(actual_font):
                print(f"成功加载中文字体: {name} -> {actual_font}")
                return fp
        except Exception as e:
            continue
    
    import sys
    if sys.platform.startswith('win'):
        win_font_paths = ['C:/Windows/Fonts/simhei.ttf', 'C:/Windows/Fonts/msyh.ttc', 'C:/Windows/Fonts/simsun.ttc']
        for path in win_font_paths:
            if os.path.exists(path):
                fp = fm.FontProperties(fname=path)
                print(f"成功加载中文字体文件: {path}")
                return fp
    
    print("警告：未找到中文字体，使用默认字体")
    return fm.FontProperties(family='DejaVu Sans')

chinese_font = get_chinese_font()
plt.rcParams['font.sans-serif'] = [chinese_font.get_name(), 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

def softmax_naive(z):
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z)

def softmax_stable(z):
    c = np.max(z)
    exp_z = np.exp(z - c)
    return exp_z / np.sum(exp_z)

def softmax_temperature(z, T=1.0):
    return softmax_stable(z / T)

print("=== 数值稳定性对比 ===")
z_large = np.array([1000.0, 2000.0, 3000.0])
print(f"输入: {z_large}")
try:
    print(f"朴素实现: {softmax_naive(z_large)}")
except Exception as e:
    print(f"朴素实现: 错误 - {e}")
print(f"稳定实现: {softmax_stable(z_large)}")

z_small = np.array([-1000.0, -2000.0, -3000.0])
print(f"\n输入: {z_small}")
try:
    print(f"朴素实现: {softmax_naive(z_small)}")
except Exception as e:
    print(f"朴素实现: 错误 - {e}")
print(f"稳定实现: {softmax_stable(z_small)}")

z_example = np.array([2.0, 1.0, 0.5, 0.1])
temperatures = [0.1, 0.5, 1.0, 2.0, 10.0]

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

x = np.arange(len(z_example))
width = 0.15
for idx, T in enumerate(temperatures):
    p = softmax_temperature(z_example, T)
    offset = (idx - 2) * width
    axes[0].bar(x + offset, p, width, label=f'T={T}', alpha=0.7)
axes[0].set_xticks(x)
axes[0].set_xticklabels(['类别1\n(z=2.0)', '类别2\n(z=1.0)', '类别3\n(z=0.5)', '类别4\n(z=0.1)'])
axes[0].set_title('温度参数对分布的影响（低温→确定，高温→均匀）', fontproperties=chinese_font)
axes[0].set_ylabel('Softmax概率', fontproperties=chinese_font)
axes[0].legend(loc='upper right', fontsize=8)
axes[0].grid(True, alpha=0.3, axis='y')

T_range = np.logspace(-2, 2, 200)
entropies = []
for T in T_range:
    p = softmax_temperature(z_example, T)
    H = -np.sum(p * np.log(p + 1e-15))
    entropies.append(H)

axes[1].semilogx(T_range, entropies, 'b-', linewidth=2)
axes[1].axvline(x=1.0, color='red', linestyle='--', label='T=1（默认）')
axes[1].axhline(y=np.log(len(z_example)), color='green', linestyle='--', label=f'最大熵={np.log(len(z_example)):.2f}（均匀分布）')
axes[1].set_xlabel('温度 T（对数坐标）', fontproperties=chinese_font)
axes[1].set_ylabel('分布熵 H', fontproperties=chinese_font)
axes[1].set_title('温度单调控制分布熵（T↑ → 熵↑ → 更随机）', fontproperties=chinese_font)
axes[1].legend()
axes[1].grid(True, alpha=0.3)

z_test = np.linspace(-2, 2, 4)
axes[2].plot(z_test, softmax_stable(z_test), 'bo-', label='Softmax（T=1）', linewidth=2)
linear_probs = (z_test - z_test.min() + 0.1) / np.sum(z_test - z_test.min() + 0.1)
axes[2].plot(z_test, linear_probs, 'rs--', label='线性归一化', linewidth=2)
axes[2].set_xlabel('原始分数 z', fontproperties=chinese_font)
axes[2].set_ylabel('归一化后权重', fontproperties=chinese_font)
axes[2].set_title('Softmax vs 线性归一化（Softmax 放大差异）', fontproperties=chinese_font)
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
output_path = 'fig_07_06_01.png'
if os.path.exists(output_path):
    os.remove(output_path)
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"\n图表已保存至 {output_path}")
plt.show()