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

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def preference_loss(log_p_ref, log_p_hypo, beta=0.1):
    return -np.log(sigmoid((log_p_ref - log_p_hypo) / beta))

def ppo_objective(log_p_new, log_p_old, reward, gamma=0.99, lambda_=0.95, clip_epsilon=0.2):
    ratio = np.exp(log_p_new - log_p_old)
    clipped_ratio = np.clip(ratio, 1 - clip_epsilon, 1 + clip_epsilon)
    return -np.minimum(ratio * reward, clipped_ratio * reward)

log_p_ref = np.linspace(-5, 5, 100)
log_p_hypo = np.linspace(-5, 5, 100)

X, Y = np.meshgrid(log_p_ref, log_p_hypo)
loss = preference_loss(X, Y)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

im = axes[0].contourf(X, Y, loss, levels=30, cmap='RdBu')
axes[0].plot([-5, 5], [-5, 5], 'black', linestyle='--', label='log_p_ref = log_p_hypo')
axes[0].set_xlabel('参考模型对数概率 log_p_ref', fontproperties=chinese_font)
axes[0].set_ylabel('假设模型对数概率 log_p_hypo', fontproperties=chinese_font)
axes[0].set_title('偏好损失（当log_p_ref > log_p_hypo时损失增大）', fontproperties=chinese_font)
axes[0].legend()
plt.colorbar(im, ax=axes[0])

log_p_old = 0.0
reward = np.linspace(-2, 2, 100)
log_p_new = np.linspace(-3, 3, 100)

X2, Y2 = np.meshgrid(log_p_new, reward)
ppo_loss = ppo_objective(X2, log_p_old, Y2)

im2 = axes[1].contourf(X2, Y2, ppo_loss, levels=30, cmap='RdBu')
axes[1].axvline(x=log_p_old, color='black', linestyle='--', label='旧策略概率')
axes[1].axvline(x=log_p_old+0.2, color='red', linestyle=':', label='裁剪边界')
axes[1].axvline(x=log_p_old-0.2, color='red', linestyle=':', label='裁剪边界')
axes[1].set_xlabel('新策略对数概率 log_p_new', fontproperties=chinese_font)
axes[1].set_ylabel('奖励 reward', fontproperties=chinese_font)
axes[1].set_title('PPO 目标函数（裁剪防止策略更新过大）', fontproperties=chinese_font)
axes[1].legend()
plt.colorbar(im2, ax=axes[1])

plt.tight_layout()
output_path = 'fig_07_17_01.png'
if os.path.exists(output_path):
    os.remove(output_path)
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"图表已保存至 {output_path}")
plt.show()