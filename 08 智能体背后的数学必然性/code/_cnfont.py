# -*- coding: utf-8 -*-
"""跨平台中文字体探测（授课包 demos/ 共用）。

问题：多数演示脚本写死 'C:/Windows/Fonts/simhei.ttf'，在 Linux/macOS 上
findfont('SimHei') 找不到、addfont 路径不存在，最终回退到 DejaVu Sans
（无中文字形）→ 图上出现方块字。

方案：按平台候选列表探测系统实际安装的中文字体，返回第一个可用者；
找不到时给出明确提示而不是静默回退到无中文字形的字体。
"""
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# 覆盖 Win / Linux / macOS 的常见中文字体，按优先级排列
_CANDIDATES = [
    "Microsoft YaHei", "SimHei", "SimSun",           # Windows
    "Noto Sans CJK SC", "Source Han Sans SC",         # Linux（思源/Noto）
    "WenQuanYi Micro Hei", "WenQuanYi Zen Hei",      # Linux（文泉驿）
    "PingFang SC", "Heiti SC", "STHeiti",            # macOS
    "Arial Unicode MS",                               # 兜底
]


def find_cn_font():
    """返回系统里第一个可用的中文字体名；找不到返回 None。"""
    available = {f.name for f in fm.fontManager.ttflist}
    for name in _CANDIDATES:
        if name in available:
            return name
    return None


def setup_cn_font(verbose=True):
    """配置 matplotlib 全局中文字体；找不到时打印明确警告。"""
    name = find_cn_font()
    if name:
        plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
    elif verbose:
        print("[字体警告] 未找到任何中文字体，图上中文可能显示为方块。"
              "请安装 Noto Sans CJK SC（Linux）或系统默认中文字体。")
    plt.rcParams["axes.unicode_minus"] = False
    return name
