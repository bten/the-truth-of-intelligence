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

def adam_update(theta, grad, m, v, t, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
    m = beta1 * m + (1 - beta1) * grad
    v = beta2 * v + (1 - beta2) * grad ** 2
    m_hat = m / (1 - beta1 ** t)
    v_hat = v / (1 - beta2 ** t)
    theta = theta - lr * m_hat / (np.sqrt(v_hat) + eps)
    return theta, m, v

def sgd_update(theta, grad, lr=0.001):
    return theta - lr * grad

np.random.seed(42)
theta_true = 2.5

def loss(theta):
    return (theta - theta_true) ** 2

def grad(theta):
    return 2 * (theta - theta_true)

theta_adam = 0.0
theta_sgd = 0.0
m, v = 0.0, 0.0

history_adam = [theta_adam]
history_sgd = [theta_sgd]

for t in range(1, 100):
    g = grad(theta_adam)
    theta_adam, m, v = adam_update(theta_adam, g, m, v, t)
    history_adam.append(theta_adam)
    
    g = grad(theta_sgd)
    theta_sgd = sgd_update(theta_sgd, g, lr=0.01)
    history_sgd.append(theta_sgd)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(history_adam, 'b-', label='Adam', linewidth=2)
axes[0].plot(history_sgd, 'r-', label='SGD', linewidth=2)
axes[0].axhline(y=theta_true, color='green', linestyle='--', label='真值')
axes[0].set_xlabel('迭代次数', fontproperties=chinese_font)
axes[0].set_ylabel('参数值', fontproperties=chinese_font)
axes[0].set_title('Adam vs SGD 收敛对比', fontproperties=chinese_font)
axes[0].legend()
axes[0].grid(True, alpha=0.3)

loss_adam = [loss(t) for t in history_adam]
loss_sgd = [loss(t) for t in history_sgd]
axes[1].plot(loss_adam, 'b-', label='Adam', linewidth=2)
axes[1].plot(loss_sgd, 'r-', label='SGD', linewidth=2)
axes[1].set_xlabel('迭代次数', fontproperties=chinese_font)
axes[1].set_ylabel('损失值（对数坐标）', fontproperties=chinese_font)
axes[1].set_yscale('log')
axes[1].set_title('损失下降对比', fontproperties=chinese_font)
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
output_path = 'fig_07_13_01.png'
if os.path.exists(output_path):
    os.remove(output_path)
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"图表已保存至 {output_path}")
plt.show()