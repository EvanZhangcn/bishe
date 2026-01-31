import pandas as pd

# 1. 读入已左连接的数据
df = pd.read_csv('BeerAdvocate_left_joined.tsv', sep='\t')

# 2. 计算全局 Top-20 品牌
top20_brewers = df['brewer_id:token'].value_counts().head(20).index

# 3. 提取用户 37 且品牌不在 Top-20 的 item_id（去重）
items_user37_non_top20 = (
    df[(df['user_id:token'] == 37) &
       (~df['brewer_id:token'].isin(top20_brewers))]
    ['item_id:token']
    .drop_duplicates()
)

# 4. 保存结果
items_user37_non_top20.to_csv('user37_non_top20_items.tsv',
                              sep='\t',
                              index=False,
                              header=['item_id:token'])

print(f"共 {len(items_user37_non_top20)} 个 item_id 已写入 user37_non_top20_items.tsv")