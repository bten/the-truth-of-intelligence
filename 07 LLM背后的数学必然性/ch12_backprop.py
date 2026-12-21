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

class Value:
    def __init__(self, data, _children=(), _op=''):
        self.data = data
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), '+')
        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def tanh(self):
        t = np.tanh(self.data)
        out = Value(t, (self,), 'tanh')
        def _backward():
            self.grad += (1 - t**2) * out.grad
        out._backward = _backward
        return out

    def backward(self):
        topo, visited = [], set()
        def build(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev: build(child)
                topo.append(v)
        build(self)
        self.grad = 1.0
        for node in reversed(topo):
            node._backward()

x = Value(2.0)
w1, w2 = Value(0.5), Value(-1.0)
h = (x * w1).tanh()
out = h * w2
out.backward()

print(f"out = {out.data:.4f}")
print(f"∂L/∂w1 = {w1.grad:.4f}")
print(f"∂L/∂w2 = {w2.grad:.4f}")

num_grad = ((x * Value(0.5+1e-5)).tanh() * w2).data - out.data
print(f"数值验证 (有限差分): {num_grad/1e-5:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

w_range = np.linspace(-2, 2, 100)
outputs = []
grads = []
for w in w_range:
    x_val = Value(2.0)
    w_val = Value(w)
    w2_val = Value(-1.0)
    h_val = (x_val * w_val).tanh()
    out_val = h_val * w2_val
    out_val.backward()
    outputs.append(out_val.data)
    grads.append(w_val.grad)

axes[0].plot(w_range, outputs, 'b-', linewidth=2)
axes[0].axvline(x=0.5, color='red', linestyle='--', label='当前w1=0.5')
axes[0].set_xlabel('w1 值', fontproperties=chinese_font)
axes[0].set_ylabel('输出值', fontproperties=chinese_font)
axes[0].set_title('损失函数关于 w1 的曲线', fontproperties=chinese_font)
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(w_range, grads, 'r-', linewidth=2)
axes[1].axvline(x=0.5, color='blue', linestyle='--', label='当前w1=0.5')
axes[1].axhline(y=0, color='black', linewidth=1)
axes[1].set_xlabel('w1 值', fontproperties=chinese_font)
axes[1].set_ylabel('梯度 ∂L/∂w1', fontproperties=chinese_font)
axes[1].set_title('反向传播计算的梯度', fontproperties=chinese_font)
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
output_path = 'fig_07_12_01.png'
if os.path.exists(output_path):
    os.remove(output_path)
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"\n图表已保存至 {output_path}")
plt.show()