#计算提供商的全局流行度和个性化流行度
import torch
import os
import numpy as np
import collections
from tqdm import tqdm
import scipy.sparse as sp
def read_BOOK_dataset(dataset):
    #对于每一键值是一个列表
    train_records = collections.defaultdict(list)
    # test_records = collections.defaultdict(list)
    train_records_provider = collections.defaultdict(list)

    file_m = open(f'dataset/Book-Crossing/Book-Crossing_cleaned.item', 'r', encoding='utf-8')
    next(file_m)
    bid = 0
    uid = 0
    item_dict = dict()
    publisher_dict = dict()
    train_item_set = set()
    train_publisher_set = set()
    for line in file_m.readlines():
        ele = line.strip().split('\t')
        item_dict[ele[0]] = bid
        pid=len(publisher_dict)
        publisher_dict[ele[4]] =pid
        bid += 1
    file_m.close()

    file = open(f'dataset/Book-Crossing/filter_Book-Crossing_with_publisher.inter', 'r',encoding='utf-8')
    next(file)
    for line in file.readlines():
        ele = line.strip().split('\t')
        train_records[int(ele[0]) - 1].append(item_dict[ele[1]])
        train_item_set.add(item_dict[ele[1]])
        if int(ele[0]) > uid:
            uid = int(ele[0])
    file.close()

    file_p = open(f'dataset/Book-Crossing/filter_Book-Crossing_with_publisher.inter', 'r',encoding='utf-8')
    next(file_p)
    for line in file_p.readlines():
        ele = line.strip().split('\t')
        train_records_provider[int(ele[0]) - 1].append(publisher_dict[ele[3]])
        train_publisher_set.add(publisher_dict[ele[3]])
        if int(ele[0]) > uid:
            uid = int(ele[0])
    file_p.close()
    u_num = uid
    i_num = bid
    p_num = len( publisher_dict )+1
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    params = {'num_users': u_num,
              'num_items': i_num,
              'num_provider':p_num,
              'device': device,
              'dataset': dataset}
    return  train_records_provider,train_records, device, i_num, p_num,params

def cal_global_nov(train_records, num_items):
    pop = [0] * (num_items)
    nov = [1] * (num_items)
    for user in train_records:
        for item in train_records[user]:
            pop[item] += 1
    u_num = len(train_records)
    #nov是物品的新颖度吗
    for i in range(num_items):
        if pop[i] > 0:
            nov[i] = -(1 / np.log2(u_num)) * np.log2(pop[i] / u_num)
    return torch.tensor(nov), torch.tensor(pop)
def cal_provider_global_nov(train_records_provider, num_providers):
    pop = [0] * num_providers
    nov = [1] * num_providers
    for user in train_records_provider:
        for item in train_records_provider[user]:
            pop[item] += 1
    u_num = len(train_records_provider)
    #nov是物品的新颖度吗
    for i in range(num_providers):
        if pop[i] > 0:
            nov[i] = -(1 / np.log2(u_num)) * np.log2(pop[i] / u_num)
    return torch.tensor(nov), torch.tensor(pop)
def cal_sim_users(dataset, similarity_coe, train_records,batch_size=100):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if os.path.exists(f'co_items/sim_users-{dataset}-{similarity_coe}.npy'):
        similar_users = np.load(f'co_items/sim_users-{dataset}-{similarity_coe}.npy', allow_pickle=True).item()
        for u in list(similar_users.keys()):
            if len(similar_users[u]) == 0:
                del similar_users[u]
    else:
        similar_users= collections.defaultdict(list)
        us = list(train_records.keys())
        for m in tqdm(range(0, len(us), batch_size)):
            batch_users = us[m:m+batch_size]
            sim_dict_m = collections.defaultdict(list)
            similar_users_m = collections.defaultdict(list)

            for i in batch_users:
                for j in us:
                    if i>=j:
                        continue
                    jar_sim = len(set(train_records[i]).intersection(set(train_records[j]))) / len(
                        set(train_records[i]).union(set(train_records[j])))
                    if jar_sim > 0:
                        sim_dict_m[i].append((jar_sim, j))
                        sim_dict_m[j].append((jar_sim, i))

            for u in sim_dict_m:
                sim_dict_m[u] = sorted(sim_dict_m[u])
                for _, i in sim_dict_m[u][-similarity_coe:]:
                   similar_users_m[u].append(i)
            for u in list(similar_users_m.keys()):
                if len(similar_users_m[u]) == 0:
                    del similar_users_m[u]
            similar_users.update(similar_users_m)
            del similar_users_m
        np.save(f'co_items/sim_users-{dataset}-{similarity_coe}.npy', similar_users)
    return similar_users
    #     for u in list(similar_users.keys()):
    #         if len(similar_users[u]) == 0:
    #             del similar_users[u]
    #
    #     print(f'len(similar_users): {len(similar_users)}, len(train_records): {len(train_records)}')
    #     print(
    #         f'avg #similar users per usr: {sum([len(similar_users[u]) for u in similar_users]) / len(similar_users)}:.4f')
    #
        #np.save(f'co_items/sim_users-{dataset}-{similarity_coe}.npy', similar_users)
    # return similar_users
#
# def cal_local_nov(dataset,sim_users, train_records, num_items):
#     sim_coe = len(max(sim_users.values(), key=len))
#     local_nov, local_pop = None, None
#     if os.path.exists(f'co_items/local_nov-{dataset}-{sim_coe}.npy'):
#         local_nov = np.load(f'co_items/local_nov-{dataset}-{sim_coe}.npy', allow_pickle=True)
#     if os.path.exists(f'co_items/local_pop-{dataset}-{sim_coe}.npy'):
#         local_pop = np.load(f'co_items/local_pop-{dataset}-{sim_coe}.npy', allow_pickle=True)
#     if local_nov is None or local_pop is None:
#         #用户的数量
#         batchsize=500
#         u_num = max(train_records.keys()) + 1
#         train_item_records = collections.defaultdict(set)
#         for user in train_records:
#             for item in train_records[user]:
#                 train_item_records[item].add(user)
#         local_nov = sp.dok_matrix((u_num, num_items), dtype=np.float32)
#         local_pop = sp.dok_matrix((u_num, num_items), dtype=np.int32)
#         for i in range(0,u_num,batchsize):
#             start, end = i, min(i + batchsize, u_num)
#             local_nov_i = [[1] * num_items for _ in range(batchsize)]
#             local_pop_i = [[0] * num_items for _ in range(batchsize)]
#             for item in tqdm(train_item_records):
#                 for user in range(start, end):
#                     di = len(train_item_records[item].intersection(sim_users[user]))
#                     if di != 0:
#                         local_pop_i[user-start][item] = di
#                         local_nov_i[user-start][item] = -(1 / np.log2(len(sim_users[user]))) * np.log2(di / len(sim_users[user]))
#         #train_item_records每个项目交互过的用户 项目流行度
#                 local_nov+=local_nov_i
#                 local_pop+=local_pop_i
#         np.save(f'co_items/local_nov-{dataset}-{sim_coe}.npy', local_nov)
#         np.save(f'co_items/local_pop-{dataset}-{sim_coe}.npy', local_pop)
#     return torch.tensor(local_nov).to('cuda'), torch.tensor(local_pop).to('cuda')
import os
import numpy as np
import torch
import scipy.sparse as sp
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
import collections

def process_batch(start, end, train_item_records, sim_users, user_log_vals, u_num):
    nov_batch = {}
    pop_batch = {}
    for item, item_users in train_item_records.items():
        for user in range(start, end):
            di = len(item_users.intersection(sim_users[user]))
            if di > 0:
                pop_batch[(user, item)] = di
                nov_batch[(user, item)] = -user_log_vals[user] * np.log2(di / len(sim_users[user]))
    return nov_batch, pop_batch
def cal_local_nov(dataset, sim_users, train_records, num_items):
    sim_coe = len(max(sim_users.values(), key=len))
    local_nov, local_pop = None, None
    if os.path.exists(f'co_items/local_nov-{dataset}-{sim_coe}.npz'):
        local_nov = sp.load_npz(f'co_items/local_nov-{dataset}-{sim_coe}.npz')
    if os.path.exists(f'co_items/local_pop-{dataset}-{sim_coe}.npz'):
        local_pop = sp.load_npz(f'co_items/local_pop-{dataset}-{sim_coe}.npz')
    if local_nov is None or local_pop is None:
        batchsize = 10000
        u_num = max(train_records.keys()) + 1
        #u_num=500
        train_item_records = collections.defaultdict(set)
        for user in train_records:
            for item in train_records[user]:
                train_item_records[item].add(user)
        local_nov = sp.dok_matrix((u_num, num_items), dtype=np.float32)
        local_pop = sp.dok_matrix((u_num, num_items), dtype=np.int32)
        for i in range(0, u_num, batchsize):
            print(i)
            start, end = i, min(i + batchsize, u_num)
            for item in tqdm(train_item_records):
                for user in range(start, end):
                    di = len(train_item_records[item].intersection(sim_users[user]))
                    if di != 0:
                        local_pop[user, item] = di
                        local_nov[user, item] = -(1 / np.log2(len(sim_users[user]))) * np.log2(di / len(sim_users[user]))
        sp.save_npz(f'co_items/local_nov-{dataset}-{sim_coe}.npz', local_nov.tocsr())
        sp.save_npz(f'co_items/local_pop-{dataset}-{sim_coe}.npz', local_pop.tocsr())
    return torch.tensor(local_nov.toarray()).to('cuda'), torch.tensor(local_pop.toarray()).to('cuda')

def cal_local_provider_nov(dataset, sim_users,train_records, provider_items):
    sim_coe = len(max(sim_users.values(), key=len))
    local_nov, local_pop = None, None
    if os.path.exists(f'co_items/local_nov_provider-{dataset}-{sim_coe}.npy'):
        local_nov = np.load(f'co_items/local_nov_provider-{dataset}-{sim_coe}.npy', allow_pickle=True)
    if os.path.exists(f'co_items/local_pop_provider-{dataset}-{sim_coe}.npy'):
        local_pop = np.load(f'co_items/local_pop_provider-{dataset}-{sim_coe}.npy', allow_pickle=True)
    if local_nov is None or local_pop is None:
        #用户的数量
        u_num = max(train_records.keys()) + 1
        local_nov = [[1] * provider_items for _ in range(u_num)]
        local_pop = [[0] * provider_items for _ in range(u_num)]
        train_provider_records = collections.defaultdict(set)
        for user in train_records:
            for item in train_records[user]:
                train_provider_records[item].add(user)
        for item in tqdm(train_provider_records):
            for user in range(u_num):
                di = len(train_provider_records[item].intersection(sim_users[user]))
                if di != 0:
                    local_pop[user][item] = di
                    local_nov[user][item] = -(1 / np.log2(len(sim_users[user]))) * np.log2(di / len(sim_users[user]))
        np.save(f'co_items/local_nov_provider-{dataset}-{sim_coe}.npy', local_nov)
        np.save(f'co_items/local_pop_provider-{dataset}-{sim_coe}.npy', local_pop)
    return torch.tensor(local_nov).to('cuda'), torch.tensor(local_pop).to('cuda')
train_records_provider,train_records, device, i_num, p_num,params = read_BOOK_dataset('Book-Crossing')
#分别计算项目流行度和提供商流行度
i_global_nov,i_global_pop = cal_global_nov(train_records,  i_num)
p_global_nov,p_global_pop = cal_provider_global_nov(train_records_provider, p_num)
print(i_global_pop)
dataset='Book-Crossing'
#计算相似用户
similar_users_item=cal_sim_users(dataset, 20, train_records)
#计算提供商相似度用户
similar_users_item=cal_sim_users(dataset, 20, train_records_provider)
#计算个性化项目流行度
a=cal_local_nov(dataset,similar_users_item,train_records, i_num)[1].cpu()
print(a)
#计算个性化提供商流行度
#cal_local_nov(dataset,train_records, p_num)[1].cpu()