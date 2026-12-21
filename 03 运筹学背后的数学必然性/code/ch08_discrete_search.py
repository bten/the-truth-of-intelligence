# -*- coding: utf-8 -*-
"""
第8章 前沿进展配套代码：离散搜索——数独的自动推理与碎纸复原
复现 archives/2527（约束传播 + 随机试探）与 2067（碎纸复原的建模）：
1) 数独：候选集传播（唯一候选 + 唯一位置）+ 最小候选优先回溯；
2) 碎纸复原：边缘势函数 + 贪心 vs 动态规划全局最优 Hamilton 路径（n 小时可精确求解）。
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
rng = np.random.default_rng(2026)

PUZZLE = [
    [5,3,0,0,7,0,0,0,0],
    [6,0,0,1,9,5,0,0,0],
    [0,9,8,0,0,0,0,6,0],
    [8,0,0,0,6,0,0,0,3],
    [4,0,0,8,0,3,0,0,1],
    [7,0,0,0,2,0,0,0,6],
    [0,6,0,0,0,0,2,8,0],
    [0,0,0,4,1,9,0,0,5],
    [0,0,0,0,8,0,0,7,9],
]

def candidates(grid):
    out = np.zeros((9, 9, 9), dtype=bool)
    for i in range(9):
        for j in range(9):
            if grid[i][j]:
                out[i, j, grid[i][j]-1] = True
                continue
            used = set(grid[i]) | {grid[k][j] for k in range(9)}
            bi, bj = 3*(i//3), 3*(j//3)
            used |= {grid[x][y] for x in range(bi, bi+3) for y in range(bj, bj+3)}
            for v in range(1, 10):
                out[i, j, v-1] = v not in used
    return out

def propagate(grid):
    grid = [row[:] for row in grid]
    changed = True
    while changed:
        changed = False
        C = candidates(grid)
        # 唯一候选
        for i in range(9):
            for j in range(9):
                if grid[i][j] == 0 and C[i, j].sum() == 1:
                    grid[i][j] = int(np.argmax(C[i, j]))+1
                    changed = True
        # 唯一位置（行/列/宫）
        for k in range(9):
            for groups in [
                [(i,j) for j in range(9) if grid[i][j]==0] for i in range(9)
            ] + [
                [(i,j) for i in range(9) if grid[i][j]==0] for j in range(9)
            ]:
                for v in range(9):
                    slots = [p for p in groups if C[p[0], p[1], v]]
                    if len(slots)==1 and grid[slots[0][0]][slots[0][1]]==0:
                        grid[slots[0][0]][slots[0][1]] = v+1
                        changed = True
        for bi in range(0, 9, 3):
            for bj in range(0, 9, 3):
                cells = [(i,j) for i in range(bi,bi+3) for j in range(bj,bj+3) if grid[i][j]==0]
                for v in range(9):
                    slots = [p for p in cells if C[p[0],p[1],v]]
                    if len(slots)==1:
                        grid[slots[0][0]][slots[0][1]] = v+1
                        changed = True
    return grid

def valid(grid):
    for i in range(9):
        if set(grid[i]) != set(range(1,10)):
            return False
    for j in range(9):
        if {grid[i][j] for i in range(9)} != set(range(1,10)):
            return False
    for bi in range(0,9,3):
        for bj in range(0,9,3):
            if {grid[x][y] for x in range(bi,bi+3) for y in range(bj,bj+3)} != set(range(1,10)):
                return False
    return True

def solve(grid, use_propagate=False):
    if use_propagate:
        grid = propagate(grid)
    zeros = [(i,j) for i in range(9) for j in range(9) if grid[i][j]==0]
    if not zeros:
        return grid if valid(grid) else None
    C = candidates(grid)
    i, j = min(zeros, key=lambda p: C[p[0],p[1]].sum())
    if C[i,j].sum() == 0:
        return None
    for v in np.where(C[i,j])[0]+1:
        g2 = [row[:] for row in grid]
        g2[i][j] = int(v)
        r = solve(g2, use_propagate)
        if r:
            return r
    return None

sol = solve(PUZZLE)
print('数独求解成功 =', sol is not None)
if sol:
    ok = all(set(row)==set(range(1,10)) for row in sol) and \
         all({sol[i][j] for i in range(9)}==set(range(1,10)) for j in range(9))
    print('数独行列约束满足 =', ok)

# --- 碎纸复原：合成条带 ---
n = 9
H = 24
base = np.cumsum(rng.standard_normal((H, n)), axis=1) + np.linspace(0, 3, n)
frags = [base[:, k] for k in range(n)]
cost = np.zeros((n, n))
for i in range(n):
    for j in range(n):
        cost[i, j] = np.linalg.norm(frags[i]-frags[j]) if i != j else 1e6
# 贪心路径（从 0 开始）
path_g = [0]
while len(path_g) < n:
    cur = path_g[-1]
    nxt = min((j for j in range(n) if j not in path_g), key=lambda j: cost[cur, j])
    path_g.append(nxt)
# 精确 Held-Karp DP（固定起点 0，不固定终点）
dp = {}
parent = {}
for mask in range(1, 1 << n):
    if not (mask & 1):
        continue
    for last in range(1, n):
        if not (mask & (1 << last)):
            continue
        prev_mask = mask ^ (1 << last)
        if prev_mask == 1:
            dp[(mask,last)] = cost[0,last]
            parent[(mask,last)] = 0
        else:
            cand = [(dp[(prev_mask,k)] + cost[k,last], k) for k in range(1,n) if (prev_mask & (1<<k))]
            val, k = min(cand)
            dp[(mask,last)] = val
            parent[(mask,last)] = k
full = (1<<n)-1
last = min(range(1,n), key=lambda k: dp[(full,k)])
best_val = dp[(full,last)]
path_dp = [last]
mask = full
while parent[(mask,last)] != 0:
    p = parent[(mask,last)]
    path_dp.append(p)
    mask ^= (1<<last)
    last = p
path_dp.append(0)
path_dp = path_dp[::-1]
cost_g = sum(cost[path_g[i],path_g[i+1]] for i in range(n-1))
cost_dp = best_val
print('贪心路径 =', path_g, ' 代价 =', round(cost_g,3))
print('DP 最优路径 =', path_dp, ' 代价 =', round(cost_dp,3))

fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
ax[0].imshow(np.array(PUZZLE), cmap='Blues', vmin=0, vmax=9)
ax[0].set_title('数独题目')
ax[1].imshow(np.array(sol) if sol else np.zeros((9,9)), cmap='Greens', vmin=0, vmax=9)
ax[1].set_title('约束传播 + 回溯求解')
im = ax[2].imshow(cost, cmap='viridis')
ax[2].plot(path_dp, range(n), 'r-o', ms=4, label='DP 最优')
ax[2].legend(fontsize=8); ax[2].set_title('碎纸复原：边缘势')
plt.colorbar(im, ax=ax[2])
fig.suptitle('离散搜索：局部推理与全局最优的分工')
fig.tight_layout()
out = os.path.join(BASE_DIR, 'fig_03_08_discrete_search.png')
fig.savefig(out, dpi=140)
print('已生成', out)
