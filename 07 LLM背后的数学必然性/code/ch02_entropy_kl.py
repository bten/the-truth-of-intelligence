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

p_range = np.linspace(0.01, 1.0, 1000)
information = -np.log(p_range)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

axes[0].plot(p_range, information, 'b-', linewidth=2)
axes[0].set_xlabel('概率 p', fontproperties=chinese_font)
axes[0].set_ylabel('信息量 I(p) = -ln(p)', fontproperties=chinese_font)
axes[0].set_title('信息量：概率越小，信息量越大', fontproperties=chinese_font)
axes[0].axhline(y=0, color='gray', linestyle='--', alpha=0.5)
axes[0].annotate('P=1 → I=0\n（必然事件）', xy=(1, 0), xytext=(0.7, 1.5), arrowprops=dict(arrowstyle='->'))
axes[0].grid(True, alpha=0.3)

p_binary = np.linspace(0.001, 0.999, 1000)
entropy_binary = -(p_binary * np.log(p_binary) + (1-p_binary) * np.log(1-p_binary))
axes[1].plot(p_binary, entropy_binary, 'r-', linewidth=2)
axes[1].axvline(x=0.5, color='gray', linestyle='--', alpha=0.7, label='p=0.5时熵最大')
axes[1].set_xlabel('二值分布参数 p', fontproperties=chinese_font)
axes[1].set_ylabel('熵 H(p)', fontproperties=chinese_font)
axes[1].set_title('二值分布的熵（均匀分布时熵最大）', fontproperties=chinese_font)
axes[1].legend()
axes[1].grid(True, alpha=0.3)

p_true = np.array([0.4, 0.3, 0.2, 0.1])
qs = [
    np.array([0.4, 0.3, 0.2, 0.1]),
    np.array([0.25, 0.25, 0.25, 0.25]),
    np.array([0.6, 0.2, 0.1, 0.1]),
    np.array([0.1, 0.1, 0.2, 0.6]),
]
labels = ['q = p (KL=0)', '均匀分布', '偏向词1', '偏向词4']

kl_values = []
for q in qs:
    kl = np.sum(p_true * np.log(p_true / q))
    kl_values.append(kl)

bars = axes[2].bar(labels, kl_values, color=['green', 'orange', 'blue', 'red'], alpha=0.7)
axes[2].set_ylabel('KL散度 D_KL(p||q)', fontproperties=chinese_font)
axes[2].set_title('KL散度非负性验证（KL(p||q) ≥ 0）', fontproperties=chinese_font)
axes[2].axhline(y=0, color='black', linewidth=1)
for bar, val in zip(bars, kl_values):
    axes[2].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01, f'{val:.3f}', ha='center', va='bottom')
axes[2].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
output_path = 'fig_07_02_01.png'
if os.path.exists(output_path):
    os.remove(output_path)
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"图表已保存至 {output_path}")
plt.show()

print("\n=== 训练损失分解验证 ===")
print(f"真实分布 p_true: {p_true}")
print(f"真实语言熵 H(p_true) = {-np.sum(p_true * np.log(p_true)):.4f}")

for q, label in zip(qs, labels):
    cross_entropy = -np.sum(p_true * np.log(q))
    entropy_true = -np.sum(p_true * np.log(p_true))
    kl = np.sum(p_true * np.log(p_true / q))
    print(f"\n模型 [{label}]:")
    print(f"  交叉熵 H(p_true, q) = {cross_entropy:.4f}")
    print(f"  真实熵 H(p_true) = {entropy_true:.4f}")
    print(f"  KL散度 D_KL(p||q) = {kl:.4f}")
    print(f"  验证：H(p,q) = H(p) + KL? {np.isclose(cross_entropy, entropy_true + kl)}")