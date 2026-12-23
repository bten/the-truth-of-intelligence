# 附录

## 附录A：统计学必备数学速查

### A.1 多重积分换元法与雅可比行列式（Jacobian Matrix）
设连续随机向量 $`\mathbf{X} = (X_1, \ldots, X_k)`$ 的概率密度函数为 $`f_X(x_1, \ldots, x_k)`$。  
考虑一一映射非线性变换 $`\mathbf{Y} = g(\mathbf{X})`$。则新连续随机向量 $`\mathbf{Y}`$ 的概率密度函数必须乘以**逆映射导数雅可比矩阵行列式绝对值**：
```math
f_Y(y_1, \ldots, y_k) = f_X\left( g^{-1}(y_1, \ldots, y_k) \right) \cdot \left| \det \left( \frac{\partial (x_1, \ldots, x_k)}{\partial (y_1, \ldots, y_k)} \right) \right|
```
这反映了连续体积微元从原空间变形映射到新空间时产生的微分伸缩。

### A.2 欧氏空间正交投影与二次型型理论
对于任意实对称方阵 $`\mathbf{A} \in \mathbb{R}^{p \times p}`$，向量二次型表达为：
```math
\mathbf{x}^T \mathbf{A} \mathbf{x} = \sum_{i=1}^p \sum_{j=1}^p A_{ij} x_i x_j
```
正交矩阵 $`\mathbf{P}`$ 满足 $`\mathbf{P}^T\mathbf{P} = \mathbf{I}`$。通过谱定理（Spectral Theorem），实对称矩阵必能被正交对角化：
```math
\mathbf{A} = \mathbf{P} \mathbf{\Lambda} \mathbf{P}^T = \sum_{i=1}^p \lambda_i \mathbf{u}_i \mathbf{u}_i^T
```
如果所有特征值 $`\lambda_i \geq 0`$，则 $`\mathbf{A}`$ 为半正定矩阵，这也正是多维协方差阵必须严格遵守的空间正交能量边界。

### A.3 测度论基础概率三大公理
柯尔莫哥洛夫（Kolmogorov）概率公理体系是整座数理统计大厦的唯一绝对根基。设样本空间为 $`\Omega`$，$`\mathcal{F}`$ 为其上的 $`\sigma`$-代数可测集集族：
1. **非负测度性**：对任意可测事件 $`A \in \mathcal{F}`$，必有 $`P(A) \geq 0`$。
2. **全空间规范化**：全样本空间测度归一为 1，即 $`P(\Omega) = 1`$。
3. **可数可加性**：对于任意一组两两互不相交的可数事件序列 $`A_1, A_2, \ldots \in \mathcal{F}`$（即 $`A_i \cap A_j = \emptyset`$），有：
```math
P\left( \bigcup_{i=1}^\infty A_i \right) = \sum_{i=1}^\infty P(A_i)
```
