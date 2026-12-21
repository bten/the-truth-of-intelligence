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

def simulate_curse_of_dimensionality(n_points=1000, n_queries=100):
    dimensions = [2, 5, 10, 50, 100, 500, 1000]
    ratios = []
    
    for d in dimensions:
        data = np.random.uniform(0, 1, (n_points, d))
        queries = np.random.uniform(0, 1, (n_queries, d))
        
        ratio_sum = 0
        for q in queries:
            dists = np.linalg.norm(data - q, axis=1)
            d_min = np.min(dists)
            d_max = np.max(dists)
            if d_min > 0:
                ratio_sum += (d_max - d_min) / d_min
        
        ratios.append(ratio_sum / n_queries)
    
    return dimensions, ratios

def simulate_random_orthogonality(n_pairs=10000):
    dimensions = [2, 5, 10, 50, 100, 500, 1000, 4096]
    empirical_vars = []
    theoretical_vars = []
    
    for d in dimensions:
        u = np.random.randn(n_pairs, d)
        v = np.random.randn(n_pairs, d)
        u = u / np.linalg.norm(u, axis=1, keepdims=True)
        v = v / np.linalg.norm(v, axis=1, keepdims=True)
        inner_products = np.sum(u * v, axis=1)
        
        empirical_vars.append(np.var(inner_products))
        theoretical_vars.append(1.0 / d)
    
    return dimensions, empirical_vars, theoretical_vars

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

dims_cd, ratios_cd = simulate_curse_of_dimensionality()
axes[0].semilogx(dims_cd, ratios_cd, 'ro-', linewidth=2, markersize=8)
axes[0].set_xlabel('维度 d（对数坐标）', fontproperties=chinese_font)
axes[0].set_ylabel('(d_max - d_min) / d_min', fontproperties=chinese_font)
axes[0].set_title('维度诅咒（比值越低，最近邻越失去意义）', fontproperties=chinese_font)
axes[0].grid(True, alpha=0.3)
axes[0].annotate('比值趋近0\n最近邻距离\n失去区分度', xy=(1000, ratios_cd[-1]), xytext=(100, ratios_cd[-1]+0.5), arrowprops=dict(arrowstyle='->'))

dims_ro, emp_vars, theo_vars = simulate_random_orthogonality()
axes[1].loglog(dims_ro, emp_vars, 'bo-', label='实验值', linewidth=2)
axes[1].loglog(dims_ro, theo_vars, 'r--', label='理论值 1/d', linewidth=2)
axes[1].set_xlabel('维度 d（对数坐标）', fontproperties=chinese_font)
axes[1].set_ylabel('内积方差（对数坐标）', fontproperties=chinese_font)
axes[1].set_title('随机向量近乎正交（内积方差 → 1/d）', fontproperties=chinese_font)
axes[1].legend()
axes[1].grid(True, alpha=0.3)

dims_ball = np.arange(1, 2000)
epsilon = 0.05
shell_ratios = 1 - (1 - epsilon) ** dims_ball
axes[2].plot(dims_ball, shell_ratios, 'g-', linewidth=2)
axes[2].axhline(y=0.99, color='red', linestyle='--', label='99%占比阈值')
idx_99 = np.argmax(shell_ratios > 0.99)
axes[2].axvline(x=dims_ball[idx_99], color='orange', linestyle='--', label=f'd={dims_ball[idx_99]}时超过99%')
axes[2].set_xlabel('维度 d', fontproperties=chinese_font)
axes[2].set_ylabel(f'外层ε={epsilon}薄壳的体积占比', fontproperties=chinese_font)
axes[2].set_title(f'高维球体积集中于表面（ε={epsilon}的球壳占比）', fontproperties=chinese_font)
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
output_path = 'fig_07_04_01.png'
if os.path.exists(output_path):
    os.remove(output_path)
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"图表已保存至 {output_path}")
plt.show()

print("\n=== JL引理：嵌入维度的理论下界 ===")
import math
for vocab_size, eps in [(10000, 0.1), (50000, 0.1), (50000, 0.05), (100000, 0.1)]:
    d_min = 2 * math.log(vocab_size) / (eps ** 2)
    print(f"词表大小 n={vocab_size:>6}, 误差ε={eps}: 维度下界 d ≥ {d_min:.0f}")