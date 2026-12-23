# 附录
## 附录A：数学基础速查
### A.1 线性代数
**内积**：$`\mathbf{u} \cdot \mathbf{v} = \sum_i u_i v_i = \|\mathbf{u}\| \|\mathbf{v}\| \cos\theta`$

**矩阵乘法**：$`(AB)_{ij} = \sum_k A_{ik} B_{kj}`$，计算量 $`O(nmp)`$（$`n \times m`$ 矩阵乘 $`m \times p`$ 矩阵）

**奇异值分解（SVD）**：$`W = U\Sigma V^T`$，$`\sigma_1 \geq \sigma_2 \geq \cdots \geq 0`$

**低秩近似（Eckart-Young 定理）**：秩为 $`r`$ 的最优 Frobenius 范数近似是截断 SVD：$`W_r = U_r \Sigma_r V_r^T`$

**正交矩阵**：$`Q^T Q = I`$，保持向量长度和内积不变

**特征值分解**：$`A\mathbf{v} = \lambda\mathbf{v}`$，方阵 $`A`$ 的特征向量 $`\mathbf{v}`$ 在变换下只改变尺度

### A.2 概率论
**条件概率**：$`P(A|B) = P(A,B)/P(B)`$

**贝叶斯定理**：$`P(A|B) = P(B|A)P(A)/P(B)`$

**期望**：$`\mathbb{E}[X] = \sum_x x P(X=x)`$（离散）；$`\int x p(x) dx`$（连续）

**方差**：$`\text{Var}[X] = \mathbb{E}[X^2] - (\mathbb{E}[X])^2`$

**独立变量的方差**：若 $`X, Y`$ 独立，$`\text{Var}[X+Y] = \text{Var}[X] + \text{Var}[Y]`$

**KL散度**：$`D_{KL}(P\|Q) = \sum_x P(x)\log\frac{P(x)}{Q(x)} \geq 0`$

**Jensen不等式**：若 $`f`$ 为凸函数，$`f(\mathbb{E}[X]) \leq \mathbb{E}[f(X)]`$

### A.3 信息论
**信息量**：$`I(p) = -\log p`$（以 $`e`$ 为底，单位奈特；以2为底，单位比特）

**香农熵**：$`H(P) = -\sum_x P(x)\log P(x) = \mathbb{E}[-\log P(X)]`$

**交叉熵**：$`H(P, Q) = -\sum_x P(x)\log Q(x) = H(P) + D_{KL}(P\|Q)`$

**互信息**：$`I(X;Y) = D_{KL}(P(X,Y) \| P(X)P(Y)) \geq 0`$

### A.4 微积分与优化
**链式法则**：$`\frac{d}{dx}f(g(x)) = f'(g(x)) \cdot g'(x)`$

**梯度下降**：$`\mathbf{x}_{t+1} = \mathbf{x}_t - \eta \nabla f(\mathbf{x}_t)`$

**拉格朗日乘数法**：$`\min f(x)`$ s.t. $`g(x) = 0`$ → $`\nabla f = \lambda \nabla g`$

**凸函数**：$`f(\lambda x + (1-\lambda)y) \leq \lambda f(x) + (1-\lambda)f(y)`$（Jensen不等式的基础）
