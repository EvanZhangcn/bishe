import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 1. 读入数据 --------------------------------------------------------------
# BeerAdvocate.inter
inter = pd.read_csv('BeerAdvocate.inter', sep='\t')

# BeerAdvocate.item
item  = pd.read_csv('BeerAdvocate.item', sep='\t', encoding='utf-8')

# 2. 用户交互次数统计 ------------------------------------------------------
user_counts = inter['user_id:token'].value_counts().sort_values(ascending=False)

# 3. 品牌（brewer）被购买次数统计 ------------------------------------------
# 先把交互与物品信息 merge，再按 brewer 聚合
merged = inter.merge(item, on='item_id:token')
brewer_counts = merged['brewer_id:token'].value_counts().sort_values(ascending=False)

# 4. 可视化 ---------------------------------------------------------------
sns.set_style('whitegrid')

# 图1：用户交互次数分布（Top 30 用户）
plt.figure(figsize=(12,4))
sns.barplot(x=user_counts.index[:30], y=user_counts.values[:30], palette='viridis')
plt.title('Top 30 Users by Interaction Count')
plt.xlabel('User ID')
plt.ylabel('#Interactions')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('user_interactions_top30.png', dpi=300)
plt.show()
top20 = brewer_counts.head(20)
print("Top 20 Brewers (ID -> Purchases):")
for bid, cnt in top20.items():
    print(f"{bid} -> {cnt}")
# 图2：品牌被购买次数分布（Top 20 品牌）
plt.figure(figsize=(12,4))
sns.barplot(x=brewer_counts.index[:20], y=brewer_counts.values[:20], palette='rocket')
plt.title('Top 20 Brewers by Purchase Count')
plt.xlabel('Brewer ID')
plt.ylabel('#Purchases')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('brewer_purchases_top20.pdf', dpi=300)
plt.show()

# 5. 可选：整体分布直方图 ---------------------------------------------------
plt.figure(figsize=(10,3))
sns.histplot(user_counts, bins=50, kde=True, color='skyblue')
plt.title('Distribution of User Interaction Counts')
plt.xlabel('#Interactions')
plt.ylabel('#Users')
plt.tight_layout()
plt.savefig('user_interactions_hist.png', dpi=300)
plt.show()

# 品牌分布直方图
plt.figure(figsize=(10,3))
sns.histplot(brewer_counts, bins=50, kde=True, color='salmon')
plt.title('Distribution of Brewer Purchase Counts')
plt.xlabel('#Purchases')
plt.ylabel('#Brewers')
plt.tight_layout()
plt.savefig('brewer_purchases_hist.png', dpi=300)
plt.show()

# 1. 先拿到 Top-20 的品牌列表
top20_brewers = set(brewer_counts.head(20).index)

# 2. 为每条交互打标：是否属于 Top-20 品牌
merged['is_top20'] = merged['brewer_id:token'].isin(top20_brewers)

# 3. 按 user 聚合：总交互数 + 落入 Top-20 的交互数
user_agg = merged.groupby('user_id:token').agg(
    total_interactions=('item_id:token', 'count'),
    top20_interactions=('is_top20', 'sum')
)

# 4. 过滤：交互数 ≥ 阈值 且 0 次落在 Top-20 品牌
#   这里把“很多”设为 ≥ 20 次，可自行调整
threshold = 20
rare_users = user_agg[
    (user_agg['total_interactions'] >= threshold) &
    (user_agg['top20_interactions'] <= 100)
    ]

print(rare_users.head())


import matplotlib.pyplot as plt

# 如果 rare_users 只有一行，直接取出
uid   = rare_users.index[0]           # 0
total = rare_users.iloc[0]['total_interactions']  # 1788
top20 = rare_users.iloc[0]['top20_interactions']  # 27

labels = ['total_interactions', 'top20_interactions']
values = [total, top20]

plt.figure(figsize=(4,6))
plt.bar(labels, values, color=['steelblue', 'salmon'])
plt.title(f'User {uid} interaction counts')
plt.ylabel('Count')
plt.ylim(0, max(values)*1.1)
for x, y in zip(labels, values):
    plt.text(x, y + 30, str(y), ha='center', va='bottom')

plt.tight_layout()
plt.savefig('user0_interactions.png', dpi=300)
plt.show()