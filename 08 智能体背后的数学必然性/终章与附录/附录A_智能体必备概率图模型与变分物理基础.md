# 附录

## 附录A：智能体必备概率图模型与变分物理基础

### A.1 变分推断与 KL 散度信息论对偶
设真实目标分布为 $`p(\mathbf{z}|\mathbf{x})`$，由于分母证据 $`\ln p(\mathbf{x})`$ 无解，选取一可跟踪简单变分分布族 $`q_\phi(\mathbf{z})`$。  
根据证据下界（ELBO, Evidence Lower Bound）恒等拆解式：
```math
\ln p(\mathbf{x}) = \mathcal{L}_{\text{ELBO}}(\phi) + D_{\text{KL}}\left( q_\phi(\mathbf{z}) \,\|\, p(\mathbf{z}|\mathbf{x}) \right)
```
在生成模型已知、$`q`$ 与后验有共同支撑且变分族足够表达时，极小化 $`D_{\rm KL}(q\|p(\mathbf s|\mathbf o))`$ **等价于**极大化证据下界 $`\mathcal{L}_{\text{ELBO}}`$（ELBO 恒等式）；把它称作"生命与大脑的第一物理支柱"属解释性类比（L5），不是物理学定理。

### A.2 李雅普诺夫稳定性（Lyapunov Stability）与能量吸引
设动力系统状态迭代方程为 $`\frac{d\mathbf{x}}{dt} = \mathbf{f}(\mathbf{x})`$。若能找到一个连续标量能量泛函 $`V(\mathbf{x}): \mathbb{R}^n \to \mathbb{R}`$，满足：
1. 局部正定性：$`V(\mathbf{x}) \gt  0 (\mathbf{x} \neq \mathbf{x}^*), \, V(\mathbf{x}^*) = 0`$；
2. 沿轨单调下降导数：$`\frac{dV(\mathbf{x})}{dt} = \nabla V(\mathbf{x})^T \mathbf{f}(\mathbf{x}) \leq 0`$；  
则在给定能量函数、$`\beta\gt 0`$ 与迭代规则（CCCP）下 $`\mathbf{x}^*`$ 为局部稳定的**吸引子点**；但该结论成立于吸引盆内、模式有界与容量足够时，存在伪吸引子，超出容量或吸引盆并不"不可逃逸"（见定理 6.1/6.2 的边界）。
