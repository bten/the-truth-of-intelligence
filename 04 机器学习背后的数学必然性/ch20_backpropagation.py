import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(42)

class Value:
    def __init__(self, data):
        self.data = data
        self.grad = 0
        self.prev = []
        self.back = lambda: None
    
    def __mul__(self, o):
        out = Value(self.data * o.data)
        out.prev = [self, o]
        def back():
            self.grad += o.data * out.grad
            o.grad += self.data * out.grad
        out.back = back
        return out
    
    def __add__(self, o):
        out = Value(self.data + o.data)
        out.prev = [self, o]
        def back():
            self.grad += out.grad
            o.grad += out.grad
        out.back = back
        return out

x = Value(2)
w = Value(3)
b = Value(1)
y = x * w + b
y.grad = 1
y.back()

print('dy/dx =', x.grad)
print('dy/dw =', w.grad)
print('dy/db =', b.grad)

fig, ax = plt.subplots(figsize=(10, 6))

nodes = ['x=2', 'w=3', 'b=1', 'x*w', 'y=x*w+b']
x_pos = [0, 0, 2, 1, 2]
y_pos = [1, 0, 0, 0.5, 0]

for i, node in enumerate(nodes):
    ax.text(x_pos[i], y_pos[i], node, fontsize=12, 
            ha='center', va='center', 
            bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', alpha=0.5))

ax.arrow(0, 1, 0.8, -0.4, head_width=0.1, head_length=0.1, fc='k', ec='k')
ax.arrow(0, 0, 0.8, 0.4, head_width=0.1, head_length=0.1, fc='k', ec='k')
ax.arrow(1, 0.5, 0.8, -0.4, head_width=0.1, head_length=0.1, fc='k', ec='k')
ax.arrow(2, 0, 0, 0, head_width=0.1, head_length=0.1, fc='k', ec='k')
ax.arrow(2, 0, -0.8, 0.4, head_width=0.1, head_length=0.1, fc='red', ec='red', linestyle='--')

ax.set_title('反向传播：梯度从输出端反向流动', fontsize=14)
ax.set_xlim(-0.5, 3)
ax.set_ylim(-0.5, 1.5)
ax.axis('off')

plt.tight_layout()
plt.savefig('fig_04_20_01.png', dpi=150)
plt.close()

print("\n图片已保存：fig_04_20_01.png")