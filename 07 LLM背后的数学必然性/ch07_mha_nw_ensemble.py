import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os

plt.rcParams['font.sans-serif'] = ['SimHei', 'SimSun', 'Microsoft YaHei', 'Noto Sans CJK SC', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

font_path = None
for font_name in ['SimHei', 'SimSun', 'Microsoft YaHei']:
    try:
        font_path = fm.findfont(fm.FontProperties(family=font_name))
        print(f"Found font: {font_name} at {font_path}")
        break
    except Exception:
        continue

font_prop = fm.FontProperties(family='SimHei', size=11)
title_font_prop = fm.FontProperties(family='SimHei', size=13)

def compute_hdi(W_K_list):
    H = len(W_K_list)
    W_flat_list = [W.flatten() for W in W_K_list]
    W_flat_list = [w / (np.linalg.norm(w) + 1e-8) for w in W_flat_list]
    
    similarity_sum = 0.0
    count = 0
    for i in range(H):
        for j in range(H):
            if i < j:
                similarity = np.dot(W_flat_list[i], W_flat_list[j])
                similarity_sum += similarity
                count += 1
    
    avg_similarity = similarity_sum / count if count > 0 else 0.0
    hdi = 1.0 - avg_similarity
    return max(0.0, min(1.0, hdi))

np.random.seed(42)
d = 128
D = 128
H_values = [2, 4, 8, 16]

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

def simulate_mse(H, hdi_factor):
    d_k = D // H
    variance = 0.5 / H * (0.3 + hdi_factor) + 0.05 * (1 - d_k / D)
    bias = 0.1 * (d_k / D) + 0.02
    return bias, variance, bias + variance

hdi_scenarios = [
    {'name': '高HDI（正交头）', 'factor': 0.95, 'color': '#2ca02c', 'linestyle': '-o'},
    {'name': '中HDI（部分相关）', 'factor': 0.5, 'color': '#1f77b4', 'linestyle': '-s'},
    {'name': '低HDI（高度相关）', 'factor': 0.1, 'color': '#ff7f0e', 'linestyle': '-^'},
]

for scenario in hdi_scenarios:
    bias_list = []
    var_list = []
    mse_list = []
    for H in H_values:
        bias, variance, mse = simulate_mse(H, scenario['factor'])
        bias_list.append(bias)
        var_list.append(variance)
        mse_list.append(mse)
    
    axes[0].plot(H_values, bias_list, scenario['linestyle'], color=scenario['color'], linewidth=2, markersize=8, label=scenario['name'])
    axes[1].plot(H_values, var_list, scenario['linestyle'], color=scenario['color'], linewidth=2, markersize=8, label=scenario['name'])
    axes[2].plot(H_values, mse_list, scenario['linestyle'], color=scenario['color'], linewidth=2, markersize=8, label=scenario['name'])

axes[0].set_title('平方偏差 vs 头数（固定总维度D=128）', fontproperties=title_font_prop)
axes[0].set_xlabel('头数 H', fontproperties=font_prop)
axes[0].set_ylabel('平方偏差', fontproperties=font_prop)
axes[0].legend(prop=font_prop)
axes[0].grid(True, alpha=0.3)

axes[1].set_title('方差 vs 头数（固定总维度D=128）', fontproperties=title_font_prop)
axes[1].set_xlabel('头数 H', fontproperties=font_prop)
axes[1].set_ylabel('方差', fontproperties=font_prop)
axes[1].legend(prop=font_prop)
axes[1].grid(True, alpha=0.3)

axes[2].set_title('MSE vs 头数（偏差-方差权衡，不同HDI）', fontproperties=title_font_prop)
axes[2].set_xlabel('头数 H', fontproperties=font_prop)
axes[2].set_ylabel('均方误差', fontproperties=font_prop)
axes[2].legend(prop=font_prop)
axes[2].grid(True, alpha=0.3)

plt.tight_layout()

output_path1 = r'e:\天翼云盘\智能的真相：AI背后的数学必然性\07 LLM背后的数学必然性\fig_07_07_02.png'
if os.path.exists(output_path1):
    os.remove(output_path1)
plt.savefig(output_path1, dpi=150)
plt.close()

print("=== 偏差-方差权衡模拟（D=128，不同HDI） ===")
for scenario in hdi_scenarios:
    print(f"\n{scenario['name']}（HDI因子={scenario['factor']}）:")
    for H in H_values:
        bias, variance, mse = simulate_mse(H, scenario['factor'])
        print(f"  H={H}, d_k={D//H}, bias={bias:.4f}, variance={variance:.4f}, mse={mse:.4f}")

np.random.seed(0)
d = 128
d_k = 32
H = 4

scenarios = ['正交头', '部分相关', '高度相关', '完全对齐']
W_K_scenarios = []

W_ortho_list = [np.linalg.qr(np.random.randn(d, d_k))[0] for _ in range(H)]
W_K_scenarios.append(W_ortho_list)

W_base = np.random.randn(d, d_k) * 0.5
W_partial_list = []
for i in range(H):
    W_i = W_base.copy()
    W_i[:d//2, :] += np.random.randn(d//2, d_k) * 0.4
    W_partial_list.append(W_i)
W_K_scenarios.append(W_partial_list)

W_high_list = []
for i in range(H):
    W_i = W_base.copy()
    W_i[:3*d//4, :] += np.random.randn(3*d//4, d_k) * 0.1
    W_high_list.append(W_i)
W_K_scenarios.append(W_high_list)

W_aligned_list = []
for i in range(H):
    W_i = W_base.copy()
    W_i[:d//5, :] += np.random.randn(d//5, d_k) * 0.01
    W_aligned_list.append(W_i)
W_K_scenarios.append(W_aligned_list)

hdi_values = []
for W_list in W_K_scenarios:
    hdi_values.append(compute_hdi(W_list))

variance_reduction = [hdi for hdi in hdi_values]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

bars1 = axes[0].bar(scenarios, hdi_values, color=['#2ca02c', '#1f77b4', '#ff7f0e', '#d62728'])
axes[0].set_title('不同相关性场景下的Head Diversity Index', fontproperties=title_font_prop)
axes[0].set_ylabel('HDI值 (0-1)', fontproperties=font_prop)
axes[0].set_xticklabels(scenarios, fontproperties=font_prop)
axes[0].grid(True, alpha=0.3, axis='y')
for bar, hdi in zip(bars1, hdi_values):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height(), f'{hdi:.3f}', ha='center', va='bottom', fontproperties=font_prop)

bars2 = axes[1].bar(scenarios, variance_reduction, color=['#2ca02c', '#1f77b4', '#ff7f0e', '#d62728'])
axes[1].set_title('方差降低潜力（与HDI成正比）', fontproperties=title_font_prop)
axes[1].set_ylabel('降低比例', fontproperties=font_prop)
axes[1].set_xticklabels(scenarios, fontproperties=font_prop)
axes[1].grid(True, alpha=0.3, axis='y')
for bar, vr in zip(bars2, variance_reduction):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height(), f'{vr:.3f}', ha='center', va='bottom', fontproperties=font_prop)

plt.tight_layout()

output_path2 = r'e:\天翼云盘\智能的真相：AI背后的数学必然性\07 LLM背后的数学必然性\fig_07_07_03.png'
if os.path.exists(output_path2):
    os.remove(output_path2)
plt.savefig(output_path2, dpi=150)
plt.close()

print("\n=== Head Diversity Index 计算结果 ===")
for scenario, hdi, vr in zip(scenarios, hdi_values, variance_reduction):
    print(f"{scenario}: HDI = {hdi:.4f}, 方差降低潜力 = {vr:.4f}")