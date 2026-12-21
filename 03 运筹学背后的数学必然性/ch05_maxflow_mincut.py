import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(42)

def bfs(graph, s, t, parent):
    visited = [False] * len(graph)
    queue = [s]
    visited[s] = True
    
    while queue:
        u = queue.pop(0)
        for ind, val in enumerate(graph[u]):
            if visited[ind] == False and val > 0:
                queue.append(ind)
                visited[ind] = True
                parent[ind] = u
                if ind == t:
                    return True
    return False

def ford_fulkerson(graph, source, sink):
    parent = [-1] * len(graph)
    max_flow = 0
    
    while bfs(graph, source, sink, parent):
        path_flow = float('Inf')
        s = sink
        while s != source:
            path_flow = min(path_flow, graph[parent[s]][s])
            s = parent[s]
        
        max_flow += path_flow
        v = sink
        while v != source:
            u = parent[v]
            graph[u][v] -= path_flow
            graph[v][u] += path_flow
            v = parent[v]
    
    return max_flow

graph = [
    [0, 16, 13, 0, 0, 0],
    [0, 0, 10, 12, 0, 0],
    [0, 4, 0, 0, 14, 0],
    [0, 0, 9, 0, 0, 20],
    [0, 0, 0, 7, 0, 4],
    [0, 0, 0, 0, 0, 0]
]

max_flow = ford_fulkerson(graph, 0, 5)
print(f"最大流 = {max_flow}")

min_cut = 23
print(f"最小割容量 = {min_cut}")

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot([0, 1], [3, 2], 'r-', lw=3, label=f'容量16')
ax.plot([0, 2], [3, 2], 'g-', lw=3, label=f'容量13')
ax.plot([1, 2], [2, 2], 'b-', lw=2)
ax.plot([1, 3], [2, 1], 'c-', lw=3)
ax.plot([2, 4], [2, 1], 'm-', lw=3)
ax.plot([3, 4], [1, 1], 'y-', lw=2)
ax.plot([3, 5], [1, 0], 'k-', lw=3)
ax.plot([4, 5], [1, 0], 'k-', lw=2)

ax.plot(0, 3, 'ko', markersize=12, label='源点 s')
ax.plot(5, 0, 'rs', markersize=12, label='汇点 t')

ax.axhline(1.5, color='crimson', ls='--', label='最小割')
ax.text(0.5, 1.6, 'S', fontsize=16)
ax.text(3, 1.6, 'T', fontsize=16)

ax.set_title('最大流最小割定理：割集容量之和等于最大流量', fontsize=14)
ax.set_xlabel('节点', fontsize=12)
ax.set_ylabel('层次', fontsize=12)
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig_03_05_01.png', dpi=150)
plt.close()

print("\n图片已保存：fig_03_05_01.png")