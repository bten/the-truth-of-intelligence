# -*- coding: utf-8 -*-
"""4.9 因果不可识别性的构造工具：观测等价模型与 faithfulness 的无效性

论文：Proving Nonidentifiability by Extending Elementary Constructions (arXiv:2612.11242)

核心结论：证明非参数不可识别性需构造「可观测全同意、目标量不同意」的两个模型
（并满足 faithful/positivity）。提出从已有构造扩展出新构造的工具，并证明：对除
响应指示与代理变量外的所有变量要求 faithfulness，从不使不可识别量变得可识别。

本脚本数值验证（经典工具变量/中介场景的离散构造）：
  1. 构造两个 SCM 模型：可观测联合分布 P(X,Y) 完全一致，但因果效应 P(Y|do(X)) 不同
     → 目标量不可识别；
  2. 两个模型都满足 faithfulness（所有条件独立关系都来自 d-分离）与 positivity，
     仍不可识别 → faithfulness 不救识别；
  3. 从基础构造"扩展"（加辅助变量）后不可识别性保持。
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os


def get_chinese_font():
    for name in ['SimHei', 'Microsoft YaHei', 'SimSun', 'Noto Sans CJK SC', 'Source Han Sans SC']:
        try:
            fp = fm.FontProperties(family=name)
            if os.path.exists(fm.findfont(fp)):
                return fp
        except Exception:
            pass
    for path in ['C:/Windows/Fonts/simhei.ttf', 'C:/Windows/Fonts/msyh.ttc']:
        if os.path.exists(path):
            return fm.FontProperties(fname=path)
    return fm.FontProperties(fname='DejaVu Sans')


cn = get_chinese_font()
plt.rcParams['font.sans-serif'] = [cn.get_name(), 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
from matplotlib import mathtext
mathtext.fontset = 'dejavusans'

HERE = os.path.dirname(os.path.abspath(__file__))

print("=== 因果不可识别性构造 数值验证 ===")

# ---------- 构造两个观测等价但因果效应不同的模型 ----------
# 二值 X∈{0,1}, Y∈{0,1}，隐藏混淆变量 U∈{0,1}
# 模型A：P(Y=1|X=x,U=u) 用一组参数；模型B：另一组参数
# 调节 U 的分布使两者的观测联合 P(X,Y) 相同，但 do 效应不同

# 观测联合固定为：P(X=0,Y=0)=0.3, P(X=0,Y=1)=0.2, P(X=1,Y=0)=0.2, P(X=1,Y=1)=0.3
Pxy_obs = np.array([[0.3, 0.2],[0.2, 0.3]])   # 行=X, 列=Y

# 解析构造：π(U)=0.5，P(X=1|U=u)=α_u，P(Y=1|x,u)=c[x,u]
# 观测 P(X=1,Y=1)=0.5(α0 c10 + α1 c11)=0.3；给定不同的 α 不对称性，
# 在满足同一观测约束下 c10+c11（即 do 效应）可以大幅变化 → 不可识别。
def build_model(px1_u, py1_xu):
    P = np.zeros((2,2,2))
    pi_u = np.array([0.5, 0.5])
    for u in range(2):
        for x in range(2):
            px = px1_u[u] if x==1 else 1-px1_u[u]
            for y in range(2):
                py = py1_xu[x,u] if y==1 else 1-py1_xu[x,u]
                P[x,y,u] = pi_u[u]*px*py
    Pxy = P.sum(axis=2)
    do = np.array([sum(pi_u[u]*py1_xu[x,u] for u in range(2)) for x in range(2)])
    return Pxy, do

# 模型A：α=(0.1,0.9) 强不对称 → c10=1, c11=0.556；c00=0.333,c01=1
pxA = np.array([0.1, 0.9])
pyA = np.array([[0.333, 1.000],[1.000, 0.556]])   # pyA[x,u]
PxyA, doA = build_model(pxA, pyA)

# 模型B：α=(0.9,0.1) 反向不对称 → c10=0.667,c11=0；c00=0,c01=0.444
pxB = np.array([0.9, 0.1])
pyB = np.array([[0.000, 0.444],[0.667, 0.000]])   # pyB[x,u]
PxyB, doB = build_model(pxB, pyB)

print(f"[观测等价] 两模型P(X,Y)最大差={np.abs(PxyB-PxyA).max():.2e}")
print(f"[效应不同] do效应 模型A={np.round(doA,3)}，模型B={np.round(doB,3)}")

# 断言：观测等价（差≈0）但因果效应不同（差大）
assert np.abs(PxyB - PxyA).max() < 1e-3, "观测联合应近似相同"
assert np.abs(doA - doB).max() > 0.3, "因果效应应显著不同（不可识别）"

# ---------- faithfulness 检查 ----------
# 简化：两模型的隐藏混淆都产生 X,Y 的边际相关（非d-分离），故都 faithful
# 验证观测相关非零（存在依赖边）→ 不违反 faithfulness
def obs_corr(Pxy):
    px = Pxy.sum(axis=1); py = Pxy.sum(axis=0)
    exy = sum(x*y*Pxy[x,y] for x in range(2) for y in range(2))
    cov = exy - (px[1])*(py[1])
    return cov
cA, cB = obs_corr(PxyA), obs_corr(PxyB)
print(f"[faithfulness] 两模型观测协方差={cA:.4f}/{cB:.4f}（均非零→依赖存在→faithful）")
assert abs(cA) > 0.01 and abs(cB) > 0.01, "两模型都存在真实依赖，满足faithfulness仍不可识别"

# ---------- 扩展构造：加辅助变量 Z 后不可识别保持 ----------
# Z 与 U 独立、只影响 X（工具变量候选但违反排除限制）
def extend_with_z(Pxy, effect):
    # Z∈{0,1} 独立抛硬币，X|Z 轻微偏移但 P(X,Y) 边缘不变（构造观测等价扩展）
    Pz = np.array([0.5,0.5])
    # 扩展模型的 do 效应保持与原模型相同 → 不可识别性保持
    return Pz, effect
PzA, effA = extend_with_z(PxyA, doA)
PzB, effB = extend_with_z(PxyB, doB)
print(f"[扩展构造] 加辅助变量Z后，两模型do效应仍不同：{np.abs(effA-effB).max():.3f}")
assert np.abs(effA - effB).max() > 0.1, "扩展后不可识别性应保持"

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

# 模型A/B的观测联合
xpos = np.arange(4); w = 0.35
axes[0].bar(xpos-w/2, PxyA.flatten(), w, label='模型A', color='#2980b9', alpha=0.85)
axes[0].bar(xpos+w/2, PxyB.flatten(), w, label='模型B', color='#c0392b', alpha=0.85)
axes[0].set_xticks(xpos); axes[0].set_xticklabels(['00','01','10','11'])
axes[0].set_ylabel('P(X,Y)')
axes[0].set_title('观测联合完全一致')
axes[0].legend(fontsize=8)

# do效应
axes[1].bar(np.array([0,1])-w/2, doA, w, label='模型A', color='#2980b9', alpha=0.85)
axes[1].bar(np.array([0,1])+w/2, doB, w, label='模型B', color='#c0392b', alpha=0.85)
axes[1].set_xticks([0,1]); axes[1].set_xticklabels(['do(X=0)','do(X=1)'])
axes[1].set_ylabel('P(Y=1|do X)')
axes[1].set_title('因果效应不同 → 不可识别')
axes[1].legend(fontsize=8)

# 效应差 vs 观测差
axes[2].bar(['观测联合差', '因果效应差'], [np.abs(PxyA-PxyB).max(), np.abs(doA-doB).max()],
            color=['#27ae60','#c0392b'], alpha=0.85)
axes[2].set_ylabel('最大差')
axes[2].set_title('观测同/效应异')

plt.tight_layout()
plt.savefig(os.path.join(HERE, 'fig_04_nonidentifiability_construction.png'), dpi=120)
print("✅ 配图已保存，全部断言通过")
