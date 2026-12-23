# 附录

## 附录A：数学基础速查

### A.1 线性代数

**向量内积**：

```math
u^Tv=\sum_i u_iv_i=\|u\|\|v\|\cos\theta.
```

**范数**：$`\|x\|_2=\sqrt{\sum_i x_i^2}`$，$`\|x\|_1=\sum_i|x_i|`$。

**矩阵乘法**：$`(AB)_{ij}=\sum_k A_{ik}B_{kj}`$。

**特征值分解**：$`Av=\lambda v`$。

**奇异值分解**：$`X=U\Sigma V^T`$。

**低秩近似**：Eckart-Young 定理说明截断 SVD 是 Frobenius 范数下最优低秩近似。

### A.2 概率论

**条件概率**：$`P(A|B)=P(A,B)/P(B)`$。

**贝叶斯公式**：

```math
P(A|B)=\frac{P(B|A)P(A)}{P(B)}.
```

**期望**：$`\mathbb E[X]=\sum_x xP(x)`$。

**方差**：$`Var(X)=\mathbb E[X^2]-(\mathbb E[X])^2`$。

**常见分布**：Bernoulli、Categorical、Gaussian、Multinomial、Beta、Dirichlet。

### A.3 信息论

**信息量**：$`I(p)=-\log p`$。

**熵**：$`H(P)=-\sum_xP(x)\log P(x)`$。

**交叉熵**：$`H(P,Q)=-\sum_xP(x)\log Q(x)`$。

**KL 散度**：

```math
D_{KL}(P\|Q)=\sum_xP(x)\log\frac{P(x)}{Q(x)}\ge0.
```

### A.4 微积分与优化

**梯度下降**：$`x_{t+1}=x_t-\eta\nabla f(x_t)`$。

**链式法则**：$`\frac{d}{dx}f(g(x))=f'(g(x))g'(x)`$。

**拉格朗日乘数法**：约束优化 $`\min f(x)`$ s.t. $`g(x)=0`$，满足 $`\nabla f=\lambda\nabla g`$。

**凸性**：$`f(\lambda x+(1-\lambda)y)\le\lambda f(x)+(1-\lambda)f(y)`$。
