import pandas as pd

# 1. 读取已左连接的数据
df = pd.read_csv('BeerAdvocate_left_joined.tsv', sep='\t')

# 2. 计算总用户数 |U|
total_users = df['user_id:token'].nunique()

# 3. 计算每个 item 的交互用户数 |U_i| 和 g_i
item_counts = df.groupby('item_id:token')['user_id:token'].nunique()
gi = item_counts / total_users

# 4. 提取 item_id = 104 和 58046 的 g_i
g_104   = gi.get(104, 0)
g_58046 = gi.get(58046, 0)

print(f"g_104   = {g_104:.6f}")
print(f"g_58046 = {g_58046:.6f}")


import pandas as pd

# 1. 读入数据
df = pd.read_csv('BeerAdvocate_left_joined.tsv', sep='\t')

# 2. 为每个用户收集其交互过的 brewer_id 集合
user2brewers = df.groupby('user_id:token')['brewer_id:token'].apply(lambda x: set(x.unique()))

# 3. 计算任意两用户间的 Jaccard 相似度
def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 0.0

# 4. 为 user 37 生成 k-相似用户集 S_37^p
k = 50
u = 37
Pu = user2brewers.get(u, set())
sim_list = [(v, jaccard(Pu, Pv)) for v, Pv in user2brewers.items() if v != u]
S_37_p = set([v for v, _ in sorted(sim_list, key=lambda x: x[1], reverse=True)[:k]])

# 5. 构造 brewer_id -> 交互用户集合
brewer2users = df.groupby('brewer_id:token')['user_id:token'].apply(lambda x: set(x.unique()))

# 6. 计算 PBE
def calc_pbe(u, i):
    # 找到物品 i 的 brewer_id
    brew_i = df.loc[df['item_id:token'] == i, 'brewer_id:token'].values
    if len(brew_i) == 0:
        return 0.0
    brew_i = brew_i[0]
    # 与同一 brewer 交互过的所有用户
    users_brew = brewer2users.get(brew_i, set())
    # 落在 S_u^p 中的用户
    S_i_u = users_brew & S_37_p
    return len(S_i_u) / k

# 7. 计算 PBE 值
pbe_37_104   = calc_pbe(37, 104)
pbe_37_58046 = calc_pbe(37, 58046)

# 8. 输出结果
print(f'Similar user set S_37^p: {S_37_p}')
print(f'pbe_37_104   = {pbe_37_104:.4f}')
print(f'pbe_37_58046 = {pbe_37_58046:.4f}')