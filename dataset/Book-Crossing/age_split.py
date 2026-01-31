# import pandas as pd
#
# # 文件路径
# file_path = 'Book-Crossing.user'
#
# # 读取文件，使用制表符作为分隔符，忽略第一行
# df = pd.read_csv(file_path, delimiter='\t')
#
# # 将 age 列转换为浮动类型
# df['age:float'] = pd.to_numeric(df['age:float'], errors='coerce')
#
# # 定义年龄划分函数
# def age_to_category(age):
#     if age < 18:
#         return 0
#     elif 18 <= age < 25:
#         return 1
#     elif 25 <= age < 35:
#         return 2
#     elif 35 <= age < 45:
#         return 3
#     elif 45 <= age < 60:
#         return 4
#     else:
#         return 5
#
# # 应用年龄划分函数到age列
# df['age:float']= df['age:float'].apply(age_to_category)
#
# # 输出处理后的数据
# print(df.head())

# 如果需要保存新的文件
#df.to_csv('Book-Crossing.user', index=False, sep='\t')

import pandas as pd

# 文件路径
file_path = 'Book-Crossing.inter'  # 请修改为正确的文件路径

# 读取文件，使用制表符作为分隔符
df = pd.read_csv(file_path, delimiter='\t')

# 将 age 列转换为浮动类型
df['age:float'] = pd.to_numeric(df['age:float'], errors='coerce')

# 定义年龄划分函数
def age_to_category(age):
    if age < 18:
        return 0
    elif 18 <= age < 25:
        return 1
    elif 25 <= age < 35:
        return 2
    elif 35 <= age < 45:
        return 3
    elif 45 <= age < 60:
        return 4
    else:
        return 5

# 应用年龄划分函数到age列
df['age:float'] = df['age:float'].apply(age_to_category)

# 输出处理后的数据
print(df.head())

# 保存新的数据文件，仍然使用制表符作为分隔符
df.to_csv('Book-Crossing.inter', index=False, sep='\t')
