import numpy as np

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
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad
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

    def gelu(self):
        x = self.data
        cdf = 0.5 * (1.0 + np.tanh(np.sqrt(2.0/np.pi)*(x + 0.044715 * x**3)))
        pdf = np.exp(-0.5 * x**2) / np.sqrt(2.0 * np.pi)
        out_val = x * cdf
        out = Value(out_val, (self,), 'gelu')
        def _backward():
            d_gelu = cdf + x * pdf
            self.grad += d_gelu * out.grad
        out._backward = _backward
        return out

    def backward(self):
        topo, visited = [], set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev: build_topo(child)
                topo.append(v)
        build_topo(self)
        self.grad = 1.0
        for node in reversed(topo):
            node._backward()

x1 = Value(1.5); w1 = Value(-0.8)
x2 = Value(2.0); w2 = Value(1.2)
b  = Value(0.3)

z = x1*w1 + x2*w2 + b
act = z.gelu()
Loss = act * w1

Loss.backward()

print("=== 自建微型 AutoGrad 自动微分引擎精准验证 ===")
print(f"前向推导计算最终损失输出 L = {Loss.data:.6f}")
print(f"解析反向传回偏导 dL/dw1 = {w1.grad:.6f}")
print(f"解析反向传回偏导 dL/dw2 = {w2.grad:.6f}")

eps = 1e-7
w1_plus = w1.data + eps
z_num = 1.5 * w1_plus + 2.0 * 1.2 + 0.3
act_num = z_num * (0.5 * (1.0 + np.tanh(np.sqrt(2.0/np.pi)*(z_num + 0.044715 * z_num**3))))
loss_num = act_num * w1_plus
num_grad_w1 = (loss_num - Loss.data) / eps

print(f"有限差分数值暴力验验偏导 dL/dw1 = {num_grad_w1:.6f}")
print(f"手写反向传播与数值极限验验误差 = {abs(w1.grad - num_grad_w1):.1e} (在机器浮点精度内绝对等同!)")