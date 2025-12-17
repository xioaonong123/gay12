import streamlit as st
import pickle
import pandas as pd
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# ===================== 核心工具函数 =====================
def load_insurance_data(file_path="insurance.csv"):
    """读取医疗费用数据集（支持CSV，自动适配编码）"""
    try:
        # 优先utf-8编码
        df = pd.read_csv(file_path, encoding='utf-8')
        st.success(f"✅ 成功读取数据集：{file_path}，共 {len(df)} 条数据")
        return df
    except FileNotFoundError:
        st.warning(f"⚠️ 未找到默认数据集 {file_path}，将使用模拟数据训练模型")
        # 生成模拟数据
        return generate_simulate_data()
    except UnicodeDecodeError:
        # 适配gbk编码
        df = pd.read_csv(file_path, encoding='gbk')
        st.success(f"✅ 成功读取数据集（GBK编码）：{file_path}，共 {len(df)} 条数据")
        return df

def generate_simulate_data():
    """生成模拟医疗费用数据（无真实数据时备用）"""
    data = {
        'age': [18, 25, 30, 40, 50, 60, 35, 45, 28, 55],
        'bmi': [20.0, 22.5, 25.0, 28.0, 30.0, 32.0, 24.5, 29.0, 23.0, 31.0],
        'children': [0, 1, 2, 0, 1, 2, 1, 0, 2, 1],
        'sex': ['female', 'male', 'female', 'male', 'female', 'male', 'female', 'male', 'female', 'male'],
        'smoker': ['no', 'no', 'yes', 'no', 'yes', 'no', 'no', 'yes', 'no', 'yes'],
        'region': ['northeast', 'southeast', 'southwest', 'northwest', 'northeast', 'southeast', 'southwest', 'northwest', 'northeast', 'southeast'],
        'charges': [1121.87, 1998.04, 18393.25, 4239.89, 19023.26, 6406.41, 4882.45, 21098.55, 3876.54, 20145.78]
    }
    df = pd.DataFrame(data)
    st.info(f"📊 使用模拟数据训练模型，共 {len(df)} 条数据")
    return df

def train_model(df):
    """训练随机森林回归模型并保存"""
    # 数据预处理：独热编码分类特征
    df = pd.get_dummies(df, columns=['sex', 'smoker', 'region'], drop_first=False)
    
    # 特征和标签分离
    X = df.drop('charges', axis=1)
    y = df['charges']
    
    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 训练模型
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # 模型评估
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    st.success(f"🎯 模型训练完成！测试集MAE：{mae:.2f}，R²：{r2:.2f}")
    
    # 保存模型
    with open('rfr_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    st.success(f"💾 模型已保存为：{os.path.abspath('rfr_model.pkl')}")
    return model

def load_model():
    """加载模型（多路径检测，容错性更强）"""
    model_paths = [
        "rfr_model.pkl",  # 当前目录
        "./models/rfr_model.pkl"  # 子目录
    ]
    
    for path in model_paths:
        if os.path.exists(path):
            with open(path, 'rb') as f:
                model = pickle.load(f)
            st.success(f"✅ 成功加载模型：{os.path.abspath(path)}")
            return model
    
    # 无模型文件时，自动训练模型
    st.warning("⚠️ 未找到预训练模型，将自动训练新模型...")
    df = load_insurance_data()
    model = train_model(df)
    return model

# ===================== 页面展示函数 =====================
def introduce_page():
    """简介页面"""
    st.write("# 欢迎使用医疗费用预测系统！")
    st.sidebar.success("单击 ➡️ 预测医疗费用")
    st.markdown("""
    # 医疗费用预测应用
    这个应用利用机器学习模型来预测医疗费用，为保险公司的保险定价提供参考。

    ## 背景介绍
    - 开发目标：帮助保险公司合理定价保险产品，控制风险。
    - 模型算法：利用随机森林回归算法训练医疗费用预测模型。

    ## 使用指南
    - 输入准确完整的被保险人信息，可以得到更准确的费用预测。
    - 预测结果可以作为保险定价的重要参考，但需审慎决策。
    - 有任何问题欢迎联系我们的技术支持。

    技术支持:email:: support@example.com
    """)

def predict_page():
    """预测页面"""
    st.markdown("""
    ## 使用说明
    这个应用利用机器学习模型来预测医疗费用，为保险公司的保险定价提供参考。
    - **输入信息**：在下面输入被保险人的个人信息、疾病信息等。
    - **费用预测**：应用会预测被保险人的未来医疗费用支出。
    """)

    # 表单收集用户输入
    with st.form('user_inputs'):
        age = st.number_input('年龄', min_value=0, max_value=120, value=None, placeholder="请输入年龄")
        sex = st.radio('性别', options=['男性', '女性'], index=0)
        # 关键修改：BMI移除范围限制、默认值为空（value=None）、添加占位提示
        bmi = st.number_input('BMI', value=None, placeholder="请输入BMI值")
        children = st.number_input('子女数量：', step=1, min_value=0, max_value=20, value=None, placeholder="请输入子女数量")
        smoke = st.radio('是否吸烟：', ("是", "否"), index=1)
        region = st.selectbox('区域', ('东南部', '西南部', '东北部', '西北部'), index=0)
        submitted = st.form_submit_button('预测费用', type='primary')

    if submitted:
        # 校验必填项（避免空值提交）
        if age is None or bmi is None or children is None:
            st.error("❌ 年龄、BMI、子女数量为必填项，请补充输入！")
            return

        # 数据预处理：将用户输入转换为模型可识别的格式
        # 1. 性别编码（对应数据集的sex_female/sex_male）
        sex_female, sex_male = 0, 0
        if sex == '女性':
            sex_female = 1
        else:
            sex_male = 1

        # 2. 吸烟编码（对应数据集的smoker_no/smoker_yes）
        smoke_yes, smoke_no = 0, 0
        if smoke == '是':
            smoke_yes = 1
        else:
            smoke_no = 1

        # 3. 区域编码（对应数据集的region_xxx）
        region_northeast, region_southeast, region_northwest, region_southwest = 0, 0, 0, 0
        if region == '东北部':
            region_northeast = 1
        elif region == '东南部':
            region_southeast = 1
        elif region == '西北部':
            region_northwest = 1
        elif region == '西南部':
            region_southwest = 1

        # 构造特征数组
        format_data = [
            age, bmi, children, sex_female, sex_male,
            smoke_no, smoke_yes,
            region_northeast, region_southeast, region_northwest, region_southwest
        ]

        # 加载模型
        rfr_model = load_model()
        if rfr_model is None:
            st.error("❌ 模型加载失败，无法预测！")
            return

        # 转换为DataFrame（匹配模型特征名）
        try:
            format_data_df = pd.DataFrame(
                data=[format_data],
                columns=rfr_model.feature_names_in_
            )
        except Exception as e:
            st.error(f"❌ 特征格式错误：{e}")
            st.info(f"模型所需特征：{rfr_model.feature_names_in_}")
            return

        # 预测并展示结果
        predict_result = rfr_model.predict(format_data_df)[0]
        st.subheader(f"💰 预测医疗费用：{round(predict_result, 2)} 元")
        st.write("技术支持:email:: support@example.com")

# ===================== 主程序入口 =====================
if __name__ == "__main__":
    # 页面基础配置
    st.set_page_config(
        page_title="医疗费用预测",
        page_icon="🏥",
        layout="wide"
    )

    # 侧边栏导航
    nav = st.sidebar.radio("导航", ["简介", "预测医疗费用"], index=0)

    # 渲染对应页面
    if nav == "简介":
        introduce_page()
    else:
        predict_page()
