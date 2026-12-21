"""抢15游戏（策梅洛定理/三连棋同构）与握手奇数次的人数（图论握手引理）。
对应文章：archives/1973, 1713
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os; os.chdir(os.path.dirname(os.path.abspath(__file__)))  # 图片保存到脚本所在分册目录
from itertools import combinations

# 1) 抢15游戏：1~9 选数使三数和为15，与 3x3 幻方（井字棋）同构
magic = np.array([[8, 1, 6], [3, 5, 7], [4, 9, 2]])
print('3x3 幻方每行/列/对角线和:')
lines = list(magic) + list(magic.T) + [np.diag(magic), np.diag(magic[:, ::-1])]
print('  所有线和 =', [int(np.sum(l)) for l in lines])
print('  全部等于 15:', all(np.sum(l)==15 for l in lines))
# 井字棋先手不败策略：中心或角开局可保证和局。用极小极大验证
LINES = []
for i in range(3):
    LINES.append([(i,j) for j in range(3)])
    LINES.append([(j,i) for j in range(3)])
LINES.append([(0,0),(1,1),(2,2)]); LINES.append([(0,2),(1,1),(2,0)])
def winner(b):
    for ln in LINES:
        s = [b[p] for p in ln]
        if s[0]!=0 and s[0]==s[1]==s[2]: return s[0]
    return 0
def full(b): return all(b[i,j]!=0 for i in range(3) for j in range(3))
def minimax(b, turn):
    w = winner(b)
    if w: return w
    if full(b): return 0
    best = -1 if turn==1 else 1
    for i in range(3):
        for j in range(3):
            if b[i,j]==0:
                b[i,j]=turn
                v=minimax(b, -turn)
                b[i,j]=0
                best = max(best,v) if turn==1 else min(best,v)
    return best
b = np.zeros((3,3), dtype=int)
print('井字棋（先手执1）极小极大结果：', minimax(b, 1), '（0=双方最优和局）')

# 2) 握手引理：奇数次顶点个数必为偶数
rng = np.random.default_rng(2026)
viol = 0
for _ in range(1000):
    n = 8
    A = rng.integers(0, 2, (n, n)); A = np.triu(A, 1); A = A + A.T
    deg = A.sum(1)
    odd = np.sum(deg % 2 == 1)
    if odd % 2 != 0: viol += 1
print('握手引理 1000 次随机图违例数（奇度顶点数须为偶）=', viol)

# 3) 军队握手场景：若每人握手次数为奇数，则这类人必为偶数个
print('结论：军训中“握手奇数次的人数”必为偶数（握手引理的直接推论）')

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
ax = axes[0]
ax.imshow(magic, cmap='YlGnBu')
for i in range(3):
    for j in range(3):
        ax.text(j, i, str(magic[i,j]), ha='center', va='center', fontsize=16)
ax.set_title('抢15 ↔ 3x3 幻方（1973）'); ax.axis('off')
ax = axes[1]
A = np.array([[0,1,1,0,1],[1,0,1,1,0],[1,1,0,1,0],[0,1,1,0,1],[1,0,0,1,0]])
deg = A.sum(1)
ax.bar(range(len(deg)), deg, color=['#1f77b4']*len(deg))
ax.axhline(0, color='k'); ax.set_xlabel('人'); ax.set_ylabel('握手次数')
ax.set_title('握手引理：奇度顶点个数为偶（1713）'); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig('fig_03_08_pick15_handshake.png', dpi=120)
print('图片已保存 fig_03_08_pick15_handshake.png')
