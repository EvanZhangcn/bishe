import pandas as pd

# 1. 读入数据
df = pd.read_csv('BeerAdvocate_left_joined.tsv', sep='\t')

# 2. 计算全局品牌交互量并取前 20
top20_brewers = (
    df['brewer_id:token']
    .value_counts()
    .head(20)
    .index
    .tolist()
)

# 3. 计算每个用户的交互次数
user_counts = df.groupby('user_id:token').size().rename('total_inter')

# 4. 计算每个用户落在非前 20 品牌的交互次数
user_non_top20_counts = (
    df[~df['brewer_id:token'].isin(top20_brewers)]
    .groupby('user_id:token')
    .size()
    .rename('non_top20_inter')
)

# 5. 合并并计算比例
user_stats = (
    user_counts
    .to_frame()
    .join(user_non_top20_counts, how='left')
    .fillna({'non_top20_inter': 0})
    .query('total_inter >= 100')               # 交互次数门槛
    .assign(ratio=lambda x: x['non_top20_inter'] / x['total_inter'])
    .query('ratio >= 0.8')                    # 80% 以上交互落在非前 20
    .sort_values('total_inter', ascending=False)
)

# 6. 结果
print(user_stats)
user_stats.to_csv('users_high_inter_non_top20.tsv', sep='\t')

