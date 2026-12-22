## 第6章　Softmax：把分数变成概率的数学选择

### 6.1 问题与挑战
Attention 计算出每对 (Query, Key) 的相似度分数后，这些分数是无界的实数（可以是任意正负值）。要用这些分数来做加权平均，我们需要将它们转化为合法的概率权重：非负，且加和为1。

归一化函数应该满足哪些条件？有无数种可能的归一化函数，为什么选择了 Softmax？

### 6.2 共识与争议
**共识：Softmax 是概率归一化的标准选择**

从信息理论和统计力学的角度，Softmax 不是工程师的任意选择，而是在特定约束下的最优解（最大熵原理，见定理6.1）。这一理论基础使 Softmax 在语言模型中成为不可替代的标准。

**争议①：Softmax 的"赢者通吃"特性是优点还是缺点？**

Softmax 对高分数有指数放大效应，会使最高分数对应的权重远大于其他权重（在极端情况下接近于1），形成近似的"选择"而非"混合"。对于需要精确定位单一关键信息的任务（如指代消解），这是优点；对于需要综合多个来源信息的任务，这可能是缺点。

**争议②：Sparsemax 等稀疏替代方案**

Sparsemax（Martins & Astudillo, 2016）通过求解投影问题，输出真正稀疏的概率向量（部分权重精确为零）。稀疏注意力在解释性上更强，但在实践中的性能提升不稳定。

### 6.3 直觉
**为什么不用线性归一化？**

最朴素的想法：先平移使所有分数非负，再除以总和。但这有一个严重问题：它是线性的，不能**放大差异**。

例如，三个分数 [1, 2, 3]，线性归一化得 [1/6, 2/6, 3/6] = [0.17, 0.33, 0.50]。最大分数是最小分数的3倍，归一化后的权重比也是3倍。

而 Softmax 得 $`[\frac{e^1}{e^1+e^2+e^3}, \frac{e^2}{e^1+e^2+e^3}, \frac{e^3}{e^1+e^2+e^3}] \approx [0.09, 0.24, 0.67]`$。最大权重是最小权重的7倍，**差异被放大了**。

这种放大效应使得注意力机制能够"聚焦"于最相关的信息，而不是均匀地对待所有输入。

**为什么是指数函数？**

指数函数 $`e^x`$ 恰好满足：

1. 输出始终为正（满足概率非负要求）
2. 保序：$`x \gt  y \iff e^x \gt  e^y`$（大分数对应大权重）
3. 对差异有放大效应：差异为 $`\Delta x`$ 时，权重比为 $`e^{\Delta x}`$（指数放大）

但为什么偏偏是 $`e^x`$ 而不是 $`2^x`$ 或 $`10^x`$？本质上，底数的选择等价于温度参数的选择，$`2^x = e^{x \ln 2}`$，等效于改变了温度。

### 6.4 数学
#### 定理6.1：最大熵原理推导 Softmax 的唯一性
**问题设定**

给定 $`n`$ 个类别的分数向量 $`\mathbf{z} = (z_1, \ldots, z_n)`$，我们需要一个函数 $`f: \mathbb{R}^n \to \Delta^{n-1}`$（$`\Delta^{n-1}`$ 为 $`n-1`$ 维概率单纯形）满足：

1. **归一化**：$`\sum_i f_i(\mathbf{z}) = 1`$ 且 $`f_i(\mathbf{z}) \geq 0`$
2. **可微分**：$`f`$ 对 $`\mathbf{z}`$ 的所有分量可微
3. **保序且放大差异**：若 $`z_i \gt  z_j`$，则 $`f_i(\mathbf{z}) \gt  f_j(\mathbf{z})`$，且差异被放大（即 $`f_i/f_j \gt  z_i/z_j`$ 当 $`z_i \gt  z_j \gt  0`$ 时）

**最大熵推导**

在约束1（归一化）和"与分数兼容"的约束下，选择**使输出分布熵最大**的函数（最大熵原理）。

具体地，求解以下优化问题：

$`\max_{p_1, \ldots, p_n} \quad H(p) = -\sum_i p_i \log p_i`$

$`\text{s.t.} \quad \sum_i p_i = 1, \quad p_i \geq 0, \quad \sum_i p_i z_i = \mu \text{（期望分数固定为某常数）}`$

使用拉格朗日乘数法：

$`\mathcal{L} = -\sum_i p_i \log p_i - \lambda\left(\sum_i p_i - 1\right) - \nu\left(\sum_i p_i z_i - \mu\right)`$

对 $`p_i`$ 求偏导并令其为零：

$`\frac{\partial \mathcal{L}}{\partial p_i} = -\log p_i - 1 - \lambda - \nu z_i = 0`$

解得：

$`\log p_i = -1 - \lambda - \nu z_i \implies p_i = e^{-1-\lambda} \cdot e^{-\nu z_i}`$

归一化后（令 $`-\nu = 1`$，即温度为1）：

$`\boxed{p_i = \text{Softmax}(z_i) = \frac{e^{z_i}}{\sum_j e^{z_j}}}`$

**必然性**

> Softmax 是在"归一化、可微分、最大化输出不确定性（熵）"约束下的唯一解。指数形式不是人为选择，而是最大熵原理在这三条约束下的数学推导结果。
>

**为什么线性归一化不满足约束3（放大差异）？**

线性归一化（Softmax 中 $`e^x`$ 替换为 $`x`$）：$`p_i = \frac{z_i}{\sum_j z_j}`$。这个函数不保持放大差异：当 $`z_i = 2, z_j = 1`$ 时，线性归一化权重比为2:1；而 Softmax 权重比为 $`e:1 \approx 2.72:1`$，差异被放大了。更重要的是，线性归一化要求所有输入非负，而 Softmax 对任意实数输入都适用（因为指数函数的值域始终为正）。

> **结论的边界**：最大熵推导成立于**约束为"得分向量的期望给定"、样本空间有限、熵取 Shannon 熵**时：$`\max_p H(p)`$ s.t. $`\mathbb E_p[s]=\bar s`$ 得 Gibbs 形式 $`p\propto\exp(\lambda^\top s)`$。换成 Tsallis/$`\alpha`$-熵得 sparsemax、entmax 等不同归一化；加入稀疏或结构约束又得别的解。因此 softmax 是**该变分问题的唯一解**（$`\lambda`$ 由对偶确定），不是所有注意力归一化的唯一选择；温度是拉格朗日乘子/尺度，不是自动确定的常数。

#### 定理6.2：温度参数的分布控制
**定义**

带温度 $`T \gt  0`$ 的 Softmax 为：

$`\text{Softmax}_T(z_i) = \frac{e^{z_i/T}}{\sum_j e^{z_j/T}}`$

**极限分析**

_当 _$`T \to 0`$_（低温）：_

设 $`z_{max} = \max_j z_j`$。对所有 $`i \neq \arg\max`$：

$`\frac{e^{z_i/T}}{e^{z_{max}/T}} = e^{(z_i - z_{max})/T} \to 0 \quad (T \to 0)`$

因此，低温 Softmax 趋向 **one-hot**（确定性选择最高分数的类别）。

_当 _$`T \to \infty`$_（高温）：_

$`\text{Softmax}_T(z_i) = \frac{e^{z_i/T}}{\sum_j e^{z_j/T}} \approx \frac{1 + z_i/T}{n + \sum_j z_j/T} \to \frac{1}{n}`$

高温 Softmax 趋向**均匀分布**（完全随机）。

**熵的精确控制**

输出分布的熵为：

$`H_T = -\sum_i \text{Softmax}_T(z_i) \log \text{Softmax}_T(z_i)`$

$`T`$ 单调地控制熵：$`T`$ 越大，熵越大（越随机）；$`T`$ 越小，熵越小（越确定）。

**必然性**

> 温度参数是控制"确定性与多样性权衡"的唯一自由度。在推理时，低温（$`T \lt  1`$）用于需要确定性答案的任务（如数学计算）；高温（$`T \gt  1`$）用于需要多样性的任务（如创意写作）。
>

> **结论的边界**：温度 $`T`$ 对 softmax 的单调控制成立于 **logits 固定、分布族为 $`\exp(z_i/T)/Z`$**：$`T\to0^+`$ 趋于 $`\arg\max`$（需最优 logit 唯一，否则为最优集合上均匀分布），$`T\to\infty`$ 趋于均匀分布，熵在 $`(0,\log|\mathcal V|)`$ 内连续变化。但"给定目标熵精确求解 $`T`$"受上界限制，且在 top-$`k`$/top-$`p`$/重复惩罚等后处理下不再是单一温度参数族；训练中 logits 与 $`T`$ 会共同自适应。

#### 数值稳定性：log-sum-exp trick
直接计算 $`\sum_j e^{z_j}`$ 时，若 $`z_j`$ 很大（例如 $`z_j = 1000`$），$`e^{1000}`$ 超过浮点数最大值，产生上溢（overflow）；若 $`z_j`$ 很小（例如 $`z_j = -1000`$），$`e^{-1000} = 0`$ 产生下溢（underflow）。

**Log-sum-exp trick**

设 $`c = \max_j z_j`$，则：

$`\log \sum_j e^{z_j} = \log \sum_j e^{z_j - c + c} = c + \log \sum_j e^{z_j - c}`$

由于 $`z_j - c \leq 0`$，$`e^{z_j - c} \in (0, 1]`$，数值安全。利用这个技巧计算 Softmax：

$`\text{Softmax}(z_i) = \frac{e^{z_i - c}}{\sum_j e^{z_j - c}}`$

这在数值上等价于原始定义，但避免了溢出问题。

> **数值配图**：[ch06_softmax.py](../code/ch06_softmax.py) 的独立实验展示温度对 softmax 分布与熵的单调控制、以及与线性归一化的对比，对应定理 6.1、6.2 的最大熵变分解与温度边界。
>
> ![图 07-06_01：softmax 温度对分布与熵的控制](../figures/fig_07_06_01.png)

### 6.5 代码
```python
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# 代码6.1：数值稳定的 Softmax 实现
# ============================================================

def softmax_naive(z):
    """朴素实现，存在数值稳定性问题"""
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z)

def softmax_stable(z):
    """数值稳定版本（log-sum-exp trick）"""
    c = np.max(z)
    exp_z = np.exp(z - c)
    return exp_z / np.sum(exp_z)

def softmax_temperature(z, T=1.0):
    """带温度参数的数值稳定 Softmax"""
    return softmax_stable(z / T)

# 演示数值稳定性问题
print("=== 数值稳定性对比 ===")
z_large = np.array([1000.0, 2000.0, 3000.0])  # 极大值
print(f"输入: {z_large}")
print(f"朴素实现: {softmax_naive(z_large)}")  # 会产生 NaN 或 inf
print(f"稳定实现: {softmax_stable(z_large)}")  # 正确结果

z_small = np.array([-1000.0, -2000.0, -3000.0])  # 极小值
print(f"\n输入: {z_small}")
print(f"朴素实现: {softmax_naive(z_small)}")  # 0/0 = NaN
print(f"稳定实现: {softmax_stable(z_small)}")  # 正确结果

# ============================================================
# 代码6.2：温度参数对输出分布的影响
# ============================================================

z_example = np.array([2.0, 1.0, 0.5, 0.1])
temperatures = [0.1, 0.5, 1.0, 2.0, 10.0]

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# 图1：不同温度下的分布
x = np.arange(len(z_example))
width = 0.15
for idx, T in enumerate(temperatures):
    p = softmax_temperature(z_example, T)
    offset = (idx - 2) * width
    axes[0].bar(x + offset, p, width, label=f'T={T}', alpha=0.7)
axes[0].set_xticks(x)
axes[0].set_xticklabels(['类别1\n(z=2.0)', '类别2\n(z=1.0)', '类别3\n(z=0.5)', '类别4\n(z=0.1)'])
axes[0].set_title('温度参数对分布的影响\n（低温→确定，高温→均匀）')
axes[0].set_ylabel('Softmax概率')
axes[0].legend(loc='upper right', fontsize=8)
axes[0].grid(True, alpha=0.3, axis='y')

# 图2：温度 vs 分布熵
T_range = np.logspace(-2, 2, 200)
entropies = []
for T in T_range:
    p = softmax_temperature(z_example, T)
    H = -np.sum(p * np.log(p + 1e-15))
    entropies.append(H)

axes[1].semilogx(T_range, entropies, 'b-', linewidth=2)
axes[1].axvline(x=1.0, color='red', linestyle='--', label='T=1（默认）')
axes[1].axhline(y=np.log(len(z_example)), color='green', linestyle='--', 
               label=f'最大熵={np.log(len(z_example)):.2f}（均匀分布）')
axes[1].set_xlabel('温度 T（对数坐标）')
axes[1].set_ylabel('分布熵 H')
axes[1].set_title('温度单调控制分布熵\n（T↑ → 熵↑ → 更随机）')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

# 图3：Softmax vs 线性归一化对比
z_test = np.linspace(-2, 2, 4)
T_compare = [0.5, 1.0, 2.0]
for T in T_compare:
    sm_probs = softmax_temperature(z_test, T)
    linear_probs = (z_test - z_test.min() + 0.1) / np.sum(z_test - z_test.min() + 0.1)
axes[2].plot(z_test, softmax_stable(z_test), 'bo-', label='Softmax（T=1）', linewidth=2)
axes[2].plot(z_test, (z_test - z_test.min() + 0.1) / np.sum(z_test - z_test.min() + 0.1), 
            'rs--', label='线性归一化', linewidth=2)
axes[2].set_xlabel('原始分数 z')
axes[2].set_ylabel('归一化后权重')
axes[2].set_title('Softmax vs 线性归一化\n（Softmax 放大差异）')
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('ch06_softmax.png', dpi=150, bbox_inches='tight')
plt.show()
```

### 6.6 当下最新研究与进展
**Flash Attention 中的 Softmax 优化**

Flash Attention（Dao et al., 2022）的核心技术之一是分块（tiling）计算 Softmax，避免将整个 $`n \times n`$ 的注意力矩阵写入 HBM（高带宽内存）。通过 online softmax 技术（Milakov & Gimelshein, 2018），可以在不存储完整注意力矩阵的情况下计算精确的 Softmax，大幅降低内存访问开销。

**推理阶段温度调整**

现代 LLM 的推理系统（如 vLLM、TGI）都支持动态温度调整。研究发现，对于不同类型的任务，最优温度差异显著：数学问题最优温度通常在 0.1-0.3，创意写作最优温度在 0.7-1.2，代码生成在 0.2-0.4。

### 6.7 前沿进展：Sparse Softmax——截断前 $`k`$ 个 logit 为什么能抑制过度学习

完整交叉熵在"目标类已经最大"（$`s_{\max}=s_t`$）时可以写成
```math
\mathrm{CE}=\log\sum_{i=1}^n e^{s_i}-s_t=\log\Big(1+\sum_{i\ne t}e^{s_i-s_{\max}}\Big)\ge\log\big(1+(n-1)e^{s_{\min}-s_{\max}}\big).
```
若要求 $`\mathrm{CE}\le\varepsilon`$，则必须有
```math
s_{\max}-s_{\min}\ge\log(n-1)-\log(e^\varepsilon-1);
```
取 $`\varepsilon=\ln2`$，右端恰为 $`\log(n-1)`$。也就是说，完整 softmax 为了把损失压到 $`0.693`$，会强迫目标 logit 比最小 logit 高出 $`\log(n-1)`$——类别越多，这个"无用的间隔"越大，正是过拟合的来源。Sparse Softmax 只保留 top-$`k`$ 的 logit 参与归一化，同一推导中的 $`n-1`$ 变成 $`k-1`$，所需间隔降为 $`\log(k-1)`$。**截断改变的不是温度，而是"参与竞争的类别数"，所以间隔需求按 $`\log`$ 的比例缩小。**

> **代码文件**：[ch06_sparse_softmax.py](../code/ch06_sparse_softmax.py)
> **环境要求**：需要安装依赖包：`pip install numpy matplotlib`

- **间隔需求**：$`n=1000,k=10`$ 时，完整 CE 首次达到 $`\ln2`$ 的实测间隔 $`6.909565`$（解析 $`\log999=6.906755`$），稀疏版 $`2.198083`$（解析 $`\log9=2.197225`$），两者相差 $`4.711482`$。
- **退化一致**：$`k=n`$ 时稀疏交叉熵与完整交叉熵最大偏差 $`0`$，截断是严格包含原式的推广。
- **梯度稀疏**：稀疏版非零梯度比例 $`0.0100`$，恰为 $`k/n=1\%`$；完整版为 $`1.0000`$。
- **解析对照**：$`\log(999/9)=\log111=4.709530`$，与实测差 $`4.711482`$ 的偏差来自有限步长的首次穿越。

![Sparse Softmax 的损失、间隔需求与梯度稀疏度](../figures/fig_07_06_sparse_softmax.png)

**必然性**：softmax 的分母是 $`n`$ 项之和，$`\log\sum e^{s_i}`$ 的下界由最小的非目标 logit 决定，因此"把损失压到给定值"必然要求一个随 $`\log n`$ 增长的间隔；截断到 top-$`k`$ 只是把这个下界里的 $`n`$ 换成 $`k`$。**所以 Sparse Softmax 的收益不是正则化技巧，而是"少让 $`n-k`$ 个类别参与托举目标类"的直接算术后果**——它适用于已经预训练充分、只需 finetune 的模型；从零训练时被截掉的类别永远学不到，反而欠拟合。

### 6.8 前沿进展：偶次泰勒展开为什么恒正——一个导数恒等式给出的概率合法性

Taylor-softmax 用 $`f_n(x)=\sum_{k=0}^n x^k/k!`$ 替换 $`e^x`$，但前提是 $`f_n(x)\gt 0`$：否则归一化后的"概率"会出负号。7.9 节已经把它列为 softmax 的替代品之一，却没有证明这个前提。证明只需一个恒等式：
```math
f_n'(x)=f_{n-1}(x).
```
当 $`n`$ 为偶数时，$`f_n`$ 是首项为正的偶次多项式，$`x\to\pm\infty`$ 时都趋于 $`+\infty`$，所以最小值必在某个极值点取得。在极值点 $`f_n'(x)=0`$，即 $`f_{n-1}(x)=0`$，于是
```math
f_n(x)=f_{n-1}(x)+\frac{x^n}{n!}=\frac{x^n}{n!}\ge 0.
```
又 $`f_n'(0)=f_{n-1}(0)=1\ne0`$，$`x=0`$ 不是极值点，故最小值严格大于 $`0`$。进一步，$`f_{n-1}'=f_{n-2}\gt 0`$（$`n-2`$ 仍为偶数），所以 $`f_{n-1}`$ 严格单调；它是奇次多项式，两端异号，故恰有一个实根 $`x_n^*`$。于是 $`f_n`$ 只有一个极小值点，最小值恰为 $`f_n(x_n^*)=(x_n^*)^n/n!`$。

奇次为什么不行：$`n`$ 为奇数时 $`x^n/n!`$ 在 $`x\lt 0`$ 为负，且 $`x\to-\infty`$ 时 $`f_n\to-\infty`$，最小值不存在，$`f_n`$ 必然取负值。$`n=3`$ 时 $`f_3(-10)=-125.667`$，就是一个反例。

代价是非单调：偶次多项式在负半轴会"回头上升"，于是 $`f_4(-10)=291\gt f_4(0)=1`$，最小的 logit 反而拿到最大的概率。把 $`x\le x_n^*`$ 的部分截断到 $`f_n(x_n^*)`$，即
```math
\tilde f_n(x)=\begin{cases}f_n(x),&x\gt x_n^*\\f_n(x_n^*),&x\le x_n^*\end{cases}
```
就恢复了单调性，同时保留 $`x\gt x_n^*`$ 上的多项式尾部。

> **代码文件**：[ch06_taylor_softmax.py](../code/ch06_taylor_softmax.py)
> **环境要求**：需要安装依赖包：`pip install numpy matplotlib`

- **极小值表**：$`n=2,4,6,8,10`$ 的 $`x_n^*`$ 为 $`-1,-1.59607,-2.18061,-2.75900,-3.33355`$，$`f_n(x_n^*)`$ 为 $`0.5,0.270395,0.149325,0.083272,0.046699`$，与 $`(x_n^*)^n/n!`$ 的偏差不超过 $`1.3\times10^{-8}`$；
- **导数恒等式**：$`f_8'(x)`$ 与 $`f_7(x)`$ 的最大数值偏差 $`1.463\times10^{-8}`$；奇次反例 $`f_3(-10)=-125.667`$；
- **过度自信**：logits $`[0,5,10]`$ 上 softmax 最大概率 $`0.993262`$、熵 $`0.040674`$；taylor-4 为 $`0.906607`$、熵 $`0.317617`$，尾部明显更重；
- **非单调与修复**：二分类 $`[x,0]`$、$`x=-10`$ 时 softmax 给第一类 $`4.540\times10^{-5}`$，taylor-4 反而给 $`0.996575`$；截断后为 $`0.212843`$，单调性违反点从 $`1040`$ 个降为 $`0`$。

![偶次泰勒展开的极小值与负半轴的非单调性](../figures/fig_07_06_taylor_softmax.png)

**必然性**：$`f_n`$ 在极值点的值恰好等于被"截掉"的那一项 $`x^n/n!`$，所以 $`n`$ 为偶数时正性是该恒等式的直接推论，而不是对系数的精细估计；$`n`$ 为奇数时同一项为负，正性必然破裂。也就是说，**"偶次"不是 Taylor-softmax 的经验选择，而是"极值点处只剩最高次项"这一代数事实的唯一符号条件**。代价同样由这个事实决定：偶次多项式在负半轴必然回头，要单调就只能截断，而截断又把尾部压成常数——正性、单调性与长尾三者不可能同时占全。

---
