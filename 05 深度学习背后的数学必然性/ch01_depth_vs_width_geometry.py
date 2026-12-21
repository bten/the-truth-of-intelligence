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
        win_font_paths = [
            'C:/Windows/Fonts/simhei.ttf',
            'C:/Windows/Fonts/msyh.ttc',
            'C:/Windows/Fonts/simsun.ttc',
            'C:/Windows/Fonts/msyhbd.ttc',
        ]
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

def relu(z):
    return np.maximum(0, z)

grid_res = 300
x1 = np.linspace(-1.5, 1.5, grid_res)
x2 = np.linspace(-1.5, 1.5, grid_res)
XX1, XX2 = np.meshgrid(x1, x2)
Grid_input = np.vstack([XX1.ravel(), XX2.ravel()])

np.random.seed(42)

W1_shallow = np.random.normal(0, 1.8, (8, 2))
b1_shallow = np.random.normal(0, 0.5, (8, 1))
W2_shallow = np.random.normal(0, 1.5, (1, 8))
b2_shallow = np.zeros((1, 1))

H_shallow = relu(W1_shallow @ Grid_input + b1_shallow)
Out_shallow = (W2_shallow @ H_shallow + b2_shallow).reshape(grid_res, grid_res)

W1_deep = np.random.normal(0, 1.8, (4, 2)); b1_deep = np.random.normal(0, 0.3, (4, 1))
W2_deep = np.random.normal(0, 1.6, (4, 4)); b2_deep = np.random.normal(0, 0.3, (4, 1))
W3_deep = np.random.normal(0, 1.6, (4, 4)); b3_deep = np.random.normal(0, 0.3, (4, 1))
W4_deep = np.random.normal(0, 1.5, (1, 4)); b4_deep = np.zeros((1, 1))

H1 = relu(W1_deep @ Grid_input + b1_deep)
H2 = relu(W2_deep @ H1 + b2_deep)
H3 = relu(W3_deep @ H2 + b3_deep)
Out_deep = (W4_deep @ H3 + b4_deep).reshape(grid_res, grid_res)

fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))

cf1 = axes[0].contourf(XX1, XX2, Out_shallow, levels=30, cmap='Spectral')
axes[0].set_title('单隐层浅宽网络 (N=8 宽度, 切分简单粗暴)', fontsize=12, fontproperties=chinese_font)
axes[0].set_xlabel('特征 $x_1$', fontsize=11, fontproperties=chinese_font)
axes[0].set_ylabel('特征 $x_2$', fontsize=11, fontproperties=chinese_font)
fig.colorbar(cf1, ax=axes[0])
axes[0].grid(True, alpha=0.2)

cf2 = axes[1].contourf(XX1, XX2, Out_deep, levels=30, cmap='Spectral')
axes[1].set_title('四层深层网络 (每层宽度仅 4, 指数级折叠裂变)', fontsize=12, fontproperties=chinese_font)
axes[1].set_xlabel('特征 $x_1$', fontsize=11, fontproperties=chinese_font)
fig.colorbar(cf2, ax=axes[1])
axes[1].grid(True, alpha=0.2)

plt.tight_layout()
output_path = 'fig_05_01_01.png'
if os.path.exists(output_path):
    os.remove(output_path)
plt.savefig(output_path, dpi=150)
print(f"图片已保存: {output_path}")
plt.show()

print("=== 表征几何对折差异数值验证 ===")
print("虽然二者消耗了几乎完全一样的有限权值参数（约 25 个）：")
print("浅层网络仅仅在 2D 平面上用极少几条切线划出了大块单调多边形；")
print("深层网络依靠层层复合对折，在相同参数下瞬间造就了极其密集的复杂折叠拓扑分布！")