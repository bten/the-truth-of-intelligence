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

fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.5))

seq_len = 100
w_rnn_gamma = 0.90
grad_flow_rnn = [ (w_rnn_gamma)**t for t in range(seq_len) ]

f_gate = 0.998
grad_flow_lstm = [ (f_gate)**t for t in range(seq_len) ]

axes[0].semilogy(range(seq_len), grad_flow_rnn, 'r-o', lw=2, markersize=4, label='普通 RNN (雅可比幂次急剧遗忘，50步跌至 $10^{-3}$)')
axes[0].semilogy(range(seq_len), grad_flow_lstm, 'b-', lw=3, label='LSTM 门控加性通道 (100步长记忆仍高达 0.82 稳健直通)')
axes[0].set_title('长时序序列反向传播雅可比梯度连乘衰减对决', fontsize=12, fontproperties=chinese_font)
axes[0].set_xlabel('时间序列步长间隔 $T - t$', fontsize=11, fontproperties=chinese_font)
axes[0].set_ylabel('回传雅可比梯度模长 (对数坐标)', fontsize=11, fontproperties=chinese_font)
axes[0].legend(prop=chinese_font)
axes[0].grid(True, alpha=0.3)

np.random.seed(42)
num_nodes = 50
feat_dim = 16
Adj = np.random.binomial(1, 0.25, (num_nodes, num_nodes))
Adj = np.maximum(Adj, Adj.T)
np.fill_diagonal(Adj, 1.0)

deg = np.sum(Adj, axis=1)
D_inv_sqrt = np.diag(1.0 / np.sqrt(deg))
P_operator = D_inv_sqrt @ Adj @ D_inv_sqrt

Node_features = np.random.normal(0, 5.0, (num_nodes, feat_dim))

feature_variance_evolution = []
cur_feat = Node_features

for l in range(25):
    feature_variance_evolution.append(np.mean(np.var(cur_feat, axis=0)))
    cur_feat = P_operator @ cur_feat

axes[1].plot(range(1, 26), feature_variance_evolution, 'm-s', lw=2.5, markersize=6)
axes[1].set_title('GCN 层数加深引发过平滑灾难：全图方差向零坍塌', fontsize=12, fontproperties=chinese_font)
axes[1].set_xlabel('GCN 空间信息聚合层数深度 $L$', fontsize=11, fontproperties=chinese_font)
axes[1].set_ylabel('全体节点表征特征方差 $\text{Var}(H^{(L)})$', fontsize=11, fontproperties=chinese_font)
axes[1].annotate('第10层后所有不同节点\n特征完全被搅拌为相同常数!', xy=(12, feature_variance_evolution[11]), xytext=(12, 12),
                 arrowprops=dict(arrowstyle="->", color='black', lw=1.5), fontsize=10.5, color='darkred', fontproperties=chinese_font)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
output_path = 'fig_05_04_01.png'
if os.path.exists(output_path):
    os.remove(output_path)
plt.savefig(output_path, dpi=150)
print(f"图片已保存: {output_path}")
plt.show()