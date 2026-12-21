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

np.random.seed(42)

def true_function(x):
    return np.sin(2 * np.pi * x)

def generate_data(n_samples=50):
    x = np.random.uniform(0, 1, n_samples)
    y = true_function(x) + np.random.normal(0, 0.15, n_samples)
    return x, y

def fit_polynomial(x, y, degree):
    return np.polyfit(x, y, degree)

def predict_polynomial(x, coeffs):
    return np.polyval(coeffs, x)

n_train = 20
n_test = 100
n_trials = 50

degrees = [1, 2, 3, 5, 10, 15]
bias_squared = []
variance = []
mse = []

for degree in degrees:
    predictions = []
    for _ in range(n_trials):
        x_train, y_train = generate_data(n_train)
        coeffs = fit_polynomial(x_train, y_train, degree)
        x_test = np.linspace(0, 1, n_test)
        predictions.append(predict_polynomial(x_test, coeffs))
    
    pred_mean = np.mean(predictions, axis=0)
    pred_var = np.var(predictions, axis=0)
    y_true = true_function(np.linspace(0, 1, n_test))
    
    bias_squared.append(np.mean((pred_mean - y_true) ** 2))
    variance.append(np.mean(pred_var))
    mse.append(np.mean((np.array(predictions) - y_true)**2))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(degrees, bias_squared, 'r-', label='偏差²', linewidth=2)
axes[0].plot(degrees, variance, 'b-', label='方差', linewidth=2)
axes[0].plot(degrees, mse, 'g-', label='总误差', linewidth=2)
axes[0].set_xlabel('模型复杂度（多项式次数）', fontproperties=chinese_font)
axes[0].set_ylabel('误差', fontproperties=chinese_font)
axes[0].set_title('偏差-方差权衡', fontproperties=chinese_font)
axes[0].legend()
axes[0].grid(True, alpha=0.3)

x_test = np.linspace(0, 1, n_test)
y_true = true_function(x_test)
axes[1].plot(x_test, y_true, 'g-', label='真实函数', linewidth=2)

for degree in [1, 3, 15]:
    x_train, y_train = generate_data(n_train)
    coeffs = fit_polynomial(x_train, y_train, degree)
    axes[1].scatter(x_train, y_train, alpha=0.5)
    axes[1].plot(x_test, predict_polynomial(x_test, coeffs), label=f'{degree}次多项式', linewidth=2)
axes[1].set_xlabel('x', fontproperties=chinese_font)
axes[1].set_ylabel('y', fontproperties=chinese_font)
axes[1].set_title('不同复杂度模型的拟合效果', fontproperties=chinese_font)
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
output_path = 'fig_07_15_01.png'
if os.path.exists(output_path):
    os.remove(output_path)
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"图表已保存至 {output_path}")
plt.show()