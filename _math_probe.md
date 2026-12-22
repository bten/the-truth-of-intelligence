# 数学公式渲染诊断（临时文件，测完即删）

## Q 组：10.23「必然性」段（Q01–Q57）与 10.24 全部行内公式

Q01: $`\mathcal B`$
Q02: $`\mathcal B\equiv0`$
Q03: $`w=\sigma^2`$
Q04: $`\delta(x)=0`$
Q05: $`K`$
Q06: $`e_k`$
Q07: $`z`$
Q08: $`z_q=z+\mathrm{sg}[e_k-z]`$
Q09: $`\partial z_q/\partial z=I`$
Q10: $`\beta\|e_k-\mathrm{sg}[z]\|^2+\gamma\|z-\mathrm{sg}[e_k]\|^2`$
Q11: $`d`$
Q12: $`K=L^d`$
Q13: $`L`$
Q14: $`i`$
Q15: $`L_i`$
Q16: $`\prod_iL_i`$
Q17: $`L=2`$
Q18: $`\|e_k-z\|^2`$
Q19: $`\beta\gt \gamma\gt 0`$
Q20: $`\beta`$
Q21: $`\|e_k-\mathrm{sg}[z]\|^2`$
Q22: $`e_k\leftarrow(1-\eta)e_k+\eta z`$
Q23: $`u(z)=(L-1)\sigma(z)`$
Q24: $`1`$
Q25: $`h`$
Q26: $`u'`$
Q27: $`L=5`$
Q28: $`2.3\%`$
Q29: $`I`$
Q30: $`0`$
Q31: $`0.000\sim0.548`$
Q32: $`0.109`$
Q33: $`2.14`$
Q34: $`d=\log_L K`$
Q35: $`K=1000`$
Q36: $`d=5`$
Q37: $`\sigma`$
Q38: $`K=25`$
Q39: $`25/25`$
Q40: $`0.0129`$
Q41: $`0.0047`$
Q42: $`[-0.4,0.4]`$
Q43: $`1/25`$
Q44: $`0.0065`$
Q45: $`0.00026`$
Q46: $`L=5,d=2\Rightarrow K=25`$
Q47: $`L=8,d=3\Rightarrow K=512`$
Q48: $`d=\log_5 1000=4.29\Rightarrow 5`$
Q49: $`2.33\times10^{-2}`$
Q50: $`\sqrt2`$
Q51: $`0.548`$
Q52: $`2.14,\,1.07,\,2.14`$
Q53: $`0.012887`$
Q54: $`0.004731`$
Q55: $`0.006545`$
Q56: $`0.000258`$
Q57: $`\log_L K`$

## 10.24 的显示块

Q61 块级：

```math
\mathrm{FSQ}(t)=\mathrm{Round}\big[(L-1)\sigma(t)\big]\in\{0,1,\dots,L-1\},\qquad \sigma(t)=\frac1{1+e^{-t}},
```

Q62 块级：

```math
\mathrm{FSQ}(z)=(L-1)\sigma(z)+\mathrm{sg}\Big[\mathrm{Round}\big[(L-1)\sigma(z)\big]-(L-1)\sigma(z)\Big].
```

Q63 块级：

```math
\|e_k-\mathrm{sg}[z]\|^2+\|z-\mathrm{sg}[e_k]\|^2,
```

Q64 块级：

```math
\frac1{|I|}\int_I\frac{\mathrm{Round}(u(z+h))-\mathrm{Round}(u(z))}{h}\,\mathrm dz=\frac{\Delta u}{|I|}=\bar u' .
```

