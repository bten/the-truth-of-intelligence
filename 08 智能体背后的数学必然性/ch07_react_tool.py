import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from collections import defaultdict


from _cnfont import setup_cn_font
setup_cn_font()
plt.rcParams['axes.unicode_minus'] = False

class ToolInterface:
    def __init__(self):
        self.database = {
            'temperature': 25,
            'humidity': 60,
            'stock_price': 150.5,
            'time': '2024-01-15 10:30'
        }
    
    def query(self, key):
        if np.random.random() < 0.1:
            return f"Error: timeout"
        result = self.database.get(key, f"Error: {key} not found")
        return str(result) if not isinstance(result, str) else result
    
    def set(self, key, value):
        if np.random.random() < 0.05:
            return f"Error: access denied"
        self.database[key] = value
        return f"Success: {key} set to {value}"
    
    def calculate(self, expr):
        try:
            return str(eval(expr))
        except:
            return f"Error: invalid expression"

class BlindAgent:
    def __init__(self, tool):
        self.tool = tool
    
    def solve(self, target_temp=22):
        plan = [
            {"action": "query", "args": {"key": "temperature"}},
            {"action": "calculate", "args": {"expr": "25 - 22"}},
            {"action": "set", "args": {"key": "temperature", "value": 22}}
        ]
        errors = 0
        for step in plan:
            result = getattr(self.tool, step["action"])(**step["args"])
            if isinstance(result, int):
                result = str(result)
            if "Error" in result:
                errors += 1
        return errors

class ReActAgent:
    def __init__(self, tool):
        self.tool = tool
    
    def solve(self, target_temp=22):
        errors = 0
        
        result = self.tool.query("temperature")
        if "Error" in result:
            errors += 1
            result = self.tool.query("temperature")
        
        try:
            current_temp = float(result)
        except:
            errors += 1
            current_temp = 25
        
        diff = current_temp - target_temp
        result = self.tool.calculate(f"{current_temp} - {target_temp}")
        if "Error" in result:
            errors += 1
        
        result = self.tool.set("temperature", target_temp)
        if "Error" in result:
            errors += 1
            result = self.tool.set("temperature", target_temp)
        
        return errors

np.random.seed(42)
n_trials = 100
blind_errors = []
react_errors = []

for _ in range(n_trials):
    tool = ToolInterface()
    blind_agent = BlindAgent(tool)
    react_agent = ReActAgent(ToolInterface())
    
    blind_errors.append(blind_agent.solve())
    react_errors.append(react_agent.solve())

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

error_counts_blind = defaultdict(int)
error_counts_react = defaultdict(int)
for e in blind_errors:
    error_counts_blind[e] += 1
for e in react_errors:
    error_counts_react[e] += 1

max_errors = max(max(blind_errors), max(react_errors))
x = range(max_errors + 1)

ax1.bar([i - 0.2 for i in x], [error_counts_blind[i] for i in x], width=0.4, 
        label='盲打策略', color='red')
ax1.bar([i + 0.2 for i in x], [error_counts_react[i] for i in x], width=0.4, 
        label='ReAct策略', color='darkblue')
ax1.set_xlabel('错误数量')
ax1.set_ylabel('试验次数')
ax1.set_title('盲打策略 vs ReAct策略：错误数量分布')
ax1.legend()
ax1.grid(True, alpha=0.3)

cumulative_blind = np.cumsum([error_counts_blind[i] for i in x]) / n_trials
cumulative_react = np.cumsum([error_counts_react[i] for i in x]) / n_trials

ax2.plot(x, cumulative_blind, 'r-o', label='盲打策略')
ax2.plot(x, cumulative_react, 'b-s', label='ReAct策略')
ax2.set_xlabel('错误数量')
ax2.set_ylabel('累积成功率')
ax2.set_title('累积成功率对比')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig_08_07_01.png', dpi=150)
plt.show()

print(f"=== ReAct工具使用与盲打策略对比验证 ===")
print(f"试验次数: {n_trials}")
print(f"盲打策略平均错误: {np.mean(blind_errors):.2f}")
print(f"ReAct策略平均错误: {np.mean(react_errors):.2f}")
print(f"盲打策略零错误成功率: {error_counts_blind[0]/n_trials*100:.2f}%")
print(f"ReAct策略零错误成功率: {error_counts_react[0]/n_trials*100:.2f}%")
print()
print(f"图表已保存至 fig_08_07_01.png")