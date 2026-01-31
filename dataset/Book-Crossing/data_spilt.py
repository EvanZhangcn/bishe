import pandas as pd

# 加载数据集
item_data = pd.read_csv('Book-Crossing.item', delimiter='\t')  # 假设使用tab分隔符
inter_data = pd.read_csv('Book-Crossing.inter', delimiter='\t')  # 同样假设使用tab分隔符

# 合并两个数据集，按 ISBN 列进行连接
merged_data = pd.merge(inter_data, item_data, on='ISBN:token', how='left')
#按照出版商分组

# 输出合并后的数据集
print(merged_data)
