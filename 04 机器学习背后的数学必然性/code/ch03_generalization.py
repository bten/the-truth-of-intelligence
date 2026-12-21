import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(42)

rng = np.random.default_rng(1)
X_train = np.linspace(-3,3,30)[:,None]
y_train = np.sin(X_train[:,0]) + rng.normal(0,0.2,30)

X_test = np.linspace(-3,3,100)[:,None]
y_test = np.sin(X_test[:,0])

for degree in [1,3,15]:
    model = make_pipeline(PolynomialFeatures(degree), LinearRegression()).fit(X_train,y_train)
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    print(f'多项式次数={degree}: 训练误差={mean_squared_error(y_train,train_pred):.4f}, 测试误差={mean_squared_error(y_test,test_pred):.4f}')

plt.figure(figsize=(12,5))
plt.scatter(X_train, y_train, c='blue', label='训练数据')
plt.plot(X_test, y_test, 'g--', label='真实函数')
for degree, color in [(1,'red'), (3,'orange'), (15,'purple')]:
    model = make_pipeline(PolynomialFeatures(degree), LinearRegression()).fit(X_train,y_train)
    plt.plot(X_test, model.predict(X_test), color, label=f'多项式次数={degree}')
plt.legend()
plt.title('泛化与过拟合：模型复杂度对训练和测试误差的影响')
plt.xlabel('x')
plt.ylabel('y')
plt.savefig('fig_04_03_01.png', dpi=150, bbox_inches='tight')
print('图片已保存：fig_04_03_01.png')