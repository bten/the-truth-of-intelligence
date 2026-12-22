## 第15章　Boosting 与梯度提升：弱学习器如何变强？

### 15.1 问题与挑战
如果一个模型只比随机猜测略好，能否通过组合变强？Boosting 的思想是序列式纠错：后一轮关注前一轮没处理好的样本或残差。

### 15.1.1 历史溯源：从 Boosting 到梯度提升

**1990年代**，Boosting算法提出。
当时面临的问题：如果一个模型只比随机猜测略好（弱学习器），能否通过组合变成高精度模型（强学习器）？传统集成方法（如Bagging）是并行训练，能否通过串行纠错进一步提升性能？
解决方案：Yoav Freund和Robert Schapire提出AdaBoost（Adaptive Boosting）算法，通过调整样本权重——增加前一轮错误分类样本的权重，减少正确分类样本的权重——使后续弱学习器专注于之前没学好的样本，最终通过加权投票组合所有弱学习器。
产生的影响：AdaBoost开创了序列集成学习的先河，证明了弱学习器可以被提升为强学习器，推动了集成学习领域的发展，也为后续梯度提升提供了思想基础。

**1997年**，Schapire证明强学习定理。
当时面临的问题：Boosting在实践中效果很好，但缺乏理论解释——为什么一系列弱学习器的组合能够达到任意高精度？
解决方案：Schapire证明了强学习可由弱学习构造的定理：如果存在一个多项式时间的弱学习算法（错误率略小于1/2），那么存在一个多项式时间的强学习算法（错误率任意接近0）。这为Boosting的有效性提供了理论保证。
产生的影响：强学习定理奠定了Boosting的理论基础，将Boosting从经验方法提升为理论严谨的算法，影响了后续计算学习理论的发展。

**2000年代**，梯度提升提出。
当时面临的问题：AdaBoost只适用于分类问题，且提升过程缺乏统一的数学框架。能否将Boosting推广到回归和更广泛的损失函数？
解决方案：Jerome Friedman提出梯度提升机（GBM），将Boosting理解为在函数空间进行梯度下降——每一轮拟合当前模型的负梯度（即残差），逐步逼近真实函数。这统一了各种Boosting方法，使其适用于任意可微损失函数。
产生的影响：梯度提升机成为工业级机器学习的核心工具，在金融、医疗、广告等领域取得了广泛成功，其思想也影响了后续XGBoost、LightGBM等工程优化版本的发展。

**2010年代**，XGBoost/LightGBM提出。
当时面临的问题：梯度提升机在大规模数据上训练效率低、内存消耗大，难以满足工业级应用的需求。如何在保持性能的同时提升训练效率？
解决方案：陈天奇提出XGBoost，通过预排序、缓存优化、并行计算、稀疏感知等工程优化实现高效训练；Microsoft提出LightGBM，采用直方图优化和按叶子生长策略大幅降低计算复杂度。两者都引入了正则化项和缺失值处理等改进。
产生的影响：XGBoost和LightGBM推动了机器学习在工业界的大规模应用，成为Kaggle竞赛和实际业务中的标准工具，其工程优化思路也影响了后续深度学习框架的设计。

### 演进史

| 时间 | 人物/应用 | 事件/模型 | 领域/关系 |
|---|---|---|---|
| **1990年代** | Freund & Schapire | AdaBoost | 集成学习、弱学习组合 |
| **1997年** | Schapire | 强学习定理 | 计算学习理论 |
| **2000年代** | Friedman | 梯度提升机 | 函数空间优化 |
| **2010年代** | Chen & Guestrin | XGBoost | 工业级模型 |
| **2017年** | Microsoft | LightGBM | 直方图优化 |
| **2024年** | 大模型 | 集成与微调 | 模型增强 |

### 15.2 共识与争议
共识：Boosting/GBDT 是工业表格建模核心工具。争议：其成功来自函数空间优化、正则化、特征交互还是工程细节的共同作用？

### 15.3 直觉
Bagging 是多人独立投票，Boosting 是一个学生不断订正错题。每一轮都补上当前模型最薄弱的部分。

### 15.4 数学
加性模型：

```math
F_M(x)=\sum_{m=1}^M\eta f_m(x).
```

梯度提升在函数空间做梯度下降，第 $`m`$ 轮拟合负梯度：

```math
r_i^{(m)}=-\left[\frac{\partial \ell(y_i,F(x_i))}{\partial F(x_i)}\right]_{F=F_{m-1}}.
```

平方损失下负梯度就是残差 $`y_i-F(x_i)`$。XGBoost 用二阶泰勒展开获得更精确的叶子权重和分裂增益。

**必然性**：只要模型是加性结构，逐步拟合损失函数负梯度就是最自然的改进方向。Boosting 是梯度下降在函数空间的版本。

> **结论的边界**："在函数空间做梯度下降"是函数级梯度与基学习器拟合之间的构造性类比（L3），实际每轮只能拟合经验负梯度的近似；XGBoost 的二阶泰勒是在当前预测处对损失函数的局部二阶近似，用于给出闭式叶子权重与分裂增益，并非"更精确"的无条件保证，收敛仍依赖学习率、正则与弱学习器容量。


### 15.5 代码：梯度提升与序列纠错

**代码文件**：[ch15_gradient_boosting.py](../code/ch15_gradient_boosting.py)

![图 04-15-01：梯度提升拟合效果](../figures/fig_04_15_01.png)

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(42)

X=np.linspace(-3,3,200)[:,None]; y=np.sin(X[:,0])+0.1*np.random.randn(200)
for m in [1,10,100]:
    reg=GradientBoostingRegressor(n_estimators=m,random_state=0).fit(X,y)
    print(m, reg.score(X,y))
```

**代码说明**：这段代码展示了梯度提升的序列纠错效果。目标是拟合正弦函数，运行结果显示，随着树数量从1增加到100，$`R^2`$ 分数从约0.5逐渐趋近于0.99。这验证了梯度提升通过逐步纠正残差来不断逼近真实函数的核心思想。

### 15.6 前沿进展
XGBoost、LightGBM、CatBoost 通过直方图、稀疏优化、类别特征处理和并行化成为工业标准。开放问题：深度模型何时能稳定取代 GBDT？

---

### 15.7 前沿进展：从 Boosting 到神经网络——同一个函数空间里的三种下降

AdaBoost 常被讲成"给错样本加权"，但它真正最小化的是指数损失：

```math
L(F)=\sum_{i=1}^{N}\exp\big(-y_iF(x_i)\big),\qquad F_m=F_{m-1}+\alpha_m h_m.
```

固定 $`h_m`$，对 $`\alpha`$ 做精确线搜索得到

```math
\alpha_m=\frac12\ln\frac{1-\varepsilon_m}{\varepsilon_m},\qquad Z_m=2\sqrt{\varepsilon_m(1-\varepsilon_m)},
```

其中 $`\varepsilon_m`$ 是以 $`h_m`$ 加权后的错误率。训练误差满足 $`\frac1N\sum_i\mathbb 1[y_iF_m(x_i)\lt 0]\le\prod_{m=1}^{M}Z_m`$，而 $`Z_m=\sqrt{1-4\gamma_m^2}\le e^{-2\gamma_m^2}`$，所以只要每轮比随机猜好一点（$`\gamma_m\gt 0`$），指数损失就必然被压到零。

梯度提升把这件事说得更直白：把 $`F`$ 当成自变量，残差就是负梯度

```math
r_i=-\frac{\partial L}{\partial F(x_i)},
```

平方损失下 $`r_i=y_i-F(x_i)`$，每棵树拟合残差，叶子值取残差均值。神经网络则把 $`F`$ 参数化为 $`F(x;\theta)`$，链式法则给出

```math
\frac{\partial L}{\partial\theta}=\sum_i\frac{\partial L}{\partial F(x_i)}\frac{\partial F(x_i)}{\partial\theta},
```

参数更新在函数空间里产生一个增量 $`df\approx-\eta\|\partial L/\partial F\|^2`$。三者的差别只是"沿哪个方向走"：AdaBoost 走一个 stump 坐标，GBDT 走一棵回归树，神经网络走参数流形上的切方向。

> **代码文件**：[ch15_boosting_to_nn.py](../code/ch15_boosting_to_nn.py)
> **环境要求**：需要安装依赖包：`pip install numpy matplotlib`

- **AdaBoost 的解析步长逐位吻合**：线搜索 $`\alpha^*`$ 与 $`\frac12\ln\frac{1-\varepsilon}{\varepsilon}`$ 的最大偏差 $`3.331\times10^{-16}`$；第 1 轮 $`\varepsilon=0.340000`$、$`\alpha=0.331647`$、$`Z=0.947418`$。
- **训练误差被 $`\prod Z_m`$ 夹住**：第 40 轮训练误差 $`0.0300`$，$`\prod Z_m=2.666454\times10^{-1}`$，训练误差 $`\lt \prod Z_m`$ 成立；$`\prod Z_m`$ 与平均指数损失的相对差 $`6.246\times10^{-16}`$。
- **残差就是负梯度**：未归一化权重与残差的最大相对偏差 $`2.186\times10^{-17}`$；指数损失上升轮数 $`0`$。
- **GBDT 的叶子值就是残差均值**：$`120`$ 轮 stump 后 MSE 从 $`1.000000`$ 降到 $`0.231662`$，$`R^2=0.768338`$，叶子值与残差均值的最大偏差 $`0.000\times10^{0}`$。
- **神经网络也是函数梯度下降**：函数增量 $`df`$ 与负梯度 $`-\partial L/\partial F`$ 的平均余弦 $`0.370721`$；给定 $`\eta=0.05`$ 时有效步长范围 $`[0.112536,4.323526]`$，单标量步长解释 $`df`$ 的相对残差平均 $`0.9160`$。

![AdaBoost 的指数损失、GBDT 的残差拟合与网络函数梯度的对照](../figures/fig_04_15_boosting_to_nn.png)

**必然性**：只要损失是 $`L(F)`$、模型是加性的 $`F_m=F_{m-1}+\Delta_m`$，"最优下一步"就必然是负梯度方向上的某个步长；AdaBoost、GBDT、神经网络分别选择了坐标、树、参数切方向这三种基，但更新式里都出现同一个量 $`-\partial L/\partial F`$。**所以"Boosting 看山是山"不是比喻：指数损失下 AdaBoost 的加权与重采样，正是函数空间梯度下降在坐标基下的展开；神经网络的误差反传，则是同一梯度在参数基下的链式分解。三者不是三种算法，而是同一个下降过程的三张坐标纸。**

---


### 15.8 前沿进展：从 xgboost 看叶权闭式解——函数空间最速下降的二阶形态

末节把"提升=函数空间梯度下降"推进到二阶。`dmlc/xgboost` 的核心更新是对叶权的闭式最优解：把模型看作 $`F(x)`$，逐轮加 $`F_t=F_{t-1}+\eta h_t`$，用二阶泰勒展开

```math
\ell\approx \textstyle\sum_i\big(g_i w+\tfrac12 h_i w^2\big),\qquad g_i=\partial_F\ell,\ h_i=\partial_F^2\ell,
```

对叶子 $`j`$ 最小化得

```math
w_j^*=-\frac{G_j}{H_j+\lambda},\qquad G_j=\sum_{i\in j}g_i,\ H_j=\sum_{i\in j}h_i.
```

脚本验证：平方损失下伪残差 $`y-F`$ 恰等于负梯度 $`-\partial_F\ell`$（差 $`0`$）；解析叶权 $`w^*=-1.367169`$ 与数值最小化完全一致（差 $`0`$）；$`\lambda=0\to10`$ 时 $`|w^*|`$ 从 $`1.374`$ 收缩到 $`1.307`$（正则使叶权收缩）；30 轮提升把平方损失从 $`0.653`$ 降到 $`0.220`$（$`3.0\times`$）。

**必然性**：叶权闭式解是"每片叶子内做一次牛顿步"的必然结果——平方近似的最优步长是 $`-g/h`$，加上叶复杂度正则 $`\lambda`$ 后分母变 $`h+\lambda`$，这是把牛顿法套在函数空间的叶子坐标上。**分子是负梯度、分母是曲率加正则**：曲率大的叶子（$`H`$ 大）步子小、更保守，正则 $`\lambda`$ 则统一压低所有步长以防过拟合——二阶信息比一阶 GBDT 只用一个常数步长更精细，这正是 XGBoost 精度的来源。伪残差=负梯度则说明"拟合残差"不是启发式：在平方损失下二者恒等，在一般损失下提升改成拟合 $`-g_i/h_i`$（牛顿残差），仍是同一个下降方向的二阶修正。这与 05 章自然梯度、03 章牛顿法共享"曲率校正步长"的同一数学骨架。

> **代码文件**：[ch04_15_xgboost_leaf_weight.py](../code/ch04_15_xgboost_leaf_weight.py)（源码依据：[dmlc/xgboost](https://github.com/dmlc/xgboost)）
> **环境要求**：需要安装依赖包：`pip install numpy matplotlib`

代码验证：

- 伪残差 = 负梯度（差 $`0`$）；解析叶权 $`-1.367169`$ = 数值最优（差 $`0`$）；
- $`\lambda=0\to10`$：$`|w^*|`$ 从 $`1.374`$ 收缩到 $`1.307`$；
- 30 轮提升平方损失 $`0.653\to0.220`$（降 $`3.0\times`$）。

![XGBoost 的叶权闭式解与函数空间下降](../figures/fig_04_15_xgboost_leaf_weight.png)
