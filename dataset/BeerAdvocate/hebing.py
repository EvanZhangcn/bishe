import pandas as pd

# 1. 读交互文件（inter）
df_inter = pd.read_csv(
    'BeerAdvocate.inter',
    sep='\t',           # 若文件是空格分隔，请改为 sep='\\s+'
    header=0            # 第一行是列名
)

# 2. 读物品文件（item）
df_item = pd.read_csv(
    'BeerAdvocate.item',
    sep='\t',           # 同样按实际分隔符调整
    header=0
)

# 3. 左连接：以 item_id 为键，把物品信息拼到交互记录右侧
df_new = pd.merge(
    df_inter,
    df_item,
    on='item_id:token',
    how='left'
)

# 4. 保存结果（可选）
#df_new.to_csv('BeerAdvocate_left_joined.csv', sep='\t', index=False)

# 假设已得到左连接后的 DataFrame df_new
brewer_counts = df_new['brewer_id:token'].value_counts()

# 3. 查看或保存
print(brewer_counts.head())                 # 控制台预览

