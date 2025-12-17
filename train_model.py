import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import pickle

# 模拟医疗费用数据集（也可替换为真实数据集）
data = {
    'age': [18, 25, 30, 40, 50, 60],
    'bmi': [20.0, 22.5, 25.0, 28.0, 30.0, 32.0],
    'children': [0, 1, 2, 0, 1, 2],
    'sex_female': [1, 0, 1, 0, 1, 0],
    'sex_male': [0, 1, 0, 1, 0, 1],
    'smoke_no': [1, 1, 0, 1, 0, 1],
    'smoke_yes': [0, 0, 1, 0, 1, 0],
    'region_northeast': [1, 0, 0, 0, 0, 1],
    'region_southeast': [0, 1, 0, 0, 1, 0],
    'region_northwest': [0, 0, 1, 0, 0, 0],
    'region_southwest': [0, 0, 0, 1, 0, 0],
    'charges': [1000, 2000, 5000, 3000, 8000, 4000]  # 医疗费用（标签）
}
df = pd.DataFrame(data)

# 划分特征和标签
X = df.drop('charges', axis=1)
y = df['charges']

# 训练随机森林模型
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X, y)

# 保存模型到文件
with open('rfr_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("模型已保存为 rfr_model.pkl")
