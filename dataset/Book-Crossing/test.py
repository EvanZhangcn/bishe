import pandas as pd

# 1. 处理 Book-Crossing.user 文件，筛选出有年龄的用户
user_data = pd.read_csv('Book-Crossing.user', sep='\t', header=None, names=['user_id', 'location', 'age'])

# 只保留有年龄值的用户
user_data = user_data.dropna(subset=['age'])

# 2. 获取有年龄的用户 ID
valid_user_ids = user_data['user_id'].tolist()

# 3. 处理 Book-Crossing.inter 文件，筛选出仅有有效用户的交互记录
inter_data = pd.read_csv('Book-Crossing.inter', sep='\t', header=None, names=['user_id', 'ISBN', 'rating'])

# 只保留 valid_user_ids 中的用户
filtered_inter_data = inter_data[inter_data['user_id'].isin(valid_user_ids)]

# 4. 保存处理后的数据为 .user 格式和 .inter 格式
user_data.to_csv('Book-Crossing.user', index=False, header=False, sep='\t')
filtered_inter_data.to_csv('Book-Crossing.inter', index=False, header=False, sep='\t')

print("处理完成：已保存处理后的用户数据和交互记录。")
