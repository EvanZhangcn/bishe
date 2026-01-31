import os
import importlib
from recbole.utils import get_model as recbole_get_model


def check_path(path):
    if not os.path.exists(path):
        os.makedirs(path)


def get_model(model_name):
    if importlib.util.find_spec(f"model.{model_name.lower()}", __name__):
        model_module = importlib.import_module(f"model.{model_name.lower()}", __name__)
        model_class = getattr(model_module, model_name)
        return model_class
    else:
        return recbole_get_model(model_name)
from recbole.utils import ModelType, ensure_dir, get_local_time, set_color
import importlib
import os
import pickle
from recbole.data.dataloader import *
from recbole.utils.argument_list import dataset_arguments
import numpy as np
import torch
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import pairwise_distances
def create_dataset(config):
    """Create dataset according to :attr:`config['model']` and :attr:`config['MODEL_TYPE']`.
    If :attr:`config['dataset_save_path']` file exists and
    its :attr:`config` of dataset is equal to current :attr:`config` of dataset.
    It will return the saved dataset in :attr:`config['dataset_save_path']`.

    Args:
        config (Config): An instance object of Config, used to record parameter information.

    Returns:
        Dataset: Constructed dataset.
    """
    dataset_module = importlib.import_module("recbole.data.dataset")
    if hasattr(dataset_module, config["model"] + "Dataset"):
        dataset_class = getattr(dataset_module, config["model"] + "Dataset")
    else:
        model_type = config["MODEL_TYPE"]
        type2class = {
            ModelType.GENERAL: "Dataset",
            ModelType.SEQUENTIAL: "SequentialDataset",
            ModelType.CONTEXT: "Dataset",
            ModelType.KNOWLEDGE: "KnowledgeBasedDataset",
            ModelType.TRADITIONAL: "Dataset",
            ModelType.DECISIONTREE: "Dataset",
        }
        dataset_class = getattr(dataset_module, type2class[model_type])

    default_file = os.path.join(
        config["checkpoint_dir"], f'{config["dataset"]}-{dataset_class.__name__}.pth'
    )
    file = config["dataset_save_path"] or default_file
    if os.path.exists(file):
        with open(file, "rb") as f:
            dataset = pickle.load(f)
        dataset_args_unchanged = True
        for arg in dataset_arguments + ["seed", "repeatable"]:
            if config[arg] != dataset.config[arg]:
                dataset_args_unchanged = False
                break
        if dataset_args_unchanged:
            logger = getLogger()
            logger.info(set_color("Load filtered dataset from", "pink") + f": [{file}]")
            return dataset

    dataset = dataset_class(config)
    if config["save_dataset"]:
        dataset.save()
    return dataset
def compute_novelty_popularity_user(interaction_matrix):
    """
    计算稀疏交互矩阵的流行度和新颖度，以及用户的流行度。

    参数:
        interaction_matrix (scipy.sparse.coo_matrix): 稀疏交互矩阵，形状为 (num_users, num_items)

    返回:
        torch.Tensor: 新颖度张量，形状为 (num_items,)
        torch.Tensor: 项目流行度张量，形状为 (num_items,)
        torch.Tensor: 用户流行度张量，形状为 (num_users,)
    """
    if not hasattr(interaction_matrix, "col") or not hasattr(interaction_matrix, "data") or not hasattr(interaction_matrix, "row"):
        raise ValueError("输入矩阵必须为 COO 格式的稀疏矩阵")

    # 计算每个项目的流行度（列维度的非零值加权求和）
    num_items = interaction_matrix.shape[1]
    popularity = np.bincount(
        interaction_matrix.col,
        weights=interaction_matrix.data,
        minlength=num_items
    )

    # 总交互次数
    total_interactions = np.sum(popularity)
    if total_interactions == 0:
        raise ValueError("交互矩阵中没有有效的交互数据")

    # 避免 log 计算问题 (popularity + 1 防止出现 log(0))
    novelty = -np.log2((popularity + 1) / total_interactions)

    # 计算每个用户的流行度（行维度的非零值加权求和）
    num_users = interaction_matrix.shape[0]
    user_popularity = np.bincount(
        interaction_matrix.row,
        weights=interaction_matrix.data,
        minlength=num_users
    )

    # 转换为 PyTorch 张量
    nov = torch.tensor(novelty, dtype=torch.float32)
    pop = torch.tensor(popularity, dtype=torch.float32)
    user_pop = torch.tensor(user_popularity, dtype=torch.float32)

    return nov, pop, user_pop

def compute_novelty_popularity(interaction_matrix):
    """
    计算稀疏交互矩阵的流行度和新颖度。

    参数:
        interaction_matrix (scipy.sparse.coo_matrix): 稀疏交互矩阵，形状为 (num_users, num_items)

    返回:
        torch.Tensor: 新颖度张量，形状为 (num_items,)
        torch.Tensor: 流行度张量，形状为 (num_items,)
    """
    if not hasattr(interaction_matrix, "col") or not hasattr(interaction_matrix, "data"):
        raise ValueError("输入矩阵必须为 COO 格式的稀疏矩阵")

    # 计算每个项目的流行度（列维度的非零值加权求和）
    num_items = interaction_matrix.shape[1]
    popularity = np.bincount(
        interaction_matrix.col,
        weights=interaction_matrix.data,
        minlength=num_items
    )

    # 总交互次数
    total_interactions = np.sum(popularity)
    if total_interactions == 0:
        raise ValueError("交互矩阵中没有有效的交互数据")

    # 避免 log 计算问题 (popularity + 1 防止出现 log(0))
    novelty = -np.log2((popularity + 1) / total_interactions)

    # 转换为 PyTorch 张量
    nov = torch.tensor(novelty, dtype=torch.float32)
    pop = torch.tensor(popularity, dtype=torch.float32)

    return nov, pop


def calculate_user_similarity(interaction_matrix, method="cosine", top_n=5):
    # interaction_matrix 是稀疏矩阵，先转换为稠密矩阵
    dense_matrix = interaction_matrix.toarray()

    if method == "cosine":
        # 计算余弦相似度
        similarity_matrix = cosine_similarity(dense_matrix)
    elif method == "jaccard":
        # 计算 Jaccard 相似度
        binary_matrix = (dense_matrix > 0).astype(int)
        similarity_matrix = 1 - pairwise_distances(binary_matrix, metric="jaccard")
    else:
        raise ValueError("Unsupported method. Use 'cosine' or 'jaccard'.")

    # 找到每个用户最相似的 top_n 个用户
    similar_users = np.argsort(-similarity_matrix, axis=1)[:, 1 : top_n + 1]
    return similar_users, similarity_matrix
import numpy as np
import torch
from tqdm import tqdm
from scipy.sparse import csr_matrix

def compute_local_nov_pop(dataset,similar_users, interaction_matrix):
    """
    计算局部新颖度和局部流行度
    :param similar_users: numpy array, 每行是某个用户的相似用户索引
    :param interaction_matrix: scipy.sparse.csr_matrix, 用户-物品交互稀疏矩阵
    :return: local_nov (Tensor), local_pop (Tensor)
    """
    sim_coe = 20
    local_nov, local_pop = None, None
    if os.path.exists(f'co_items/local_nov-{dataset}-{sim_coe}.npy'):
        local_nov = np.load(f'co_items/local_nov-{dataset}-{sim_coe}.npy', allow_pickle=True)
    if os.path.exists(f'co_items/local_pop-{dataset}-{sim_coe}.npy'):
        local_pop = np.load(f'co_items/local_pop-{dataset}-{sim_coe}.npy', allow_pickle=True)
    # 确保稀疏矩阵是 CSR 格式
    if local_nov is None or local_pop is None:
        if not isinstance(interaction_matrix, csr_matrix):
            interaction_matrix = interaction_matrix.tocsr()

    # 矩阵维度
        num_users, num_items = interaction_matrix.shape

    # 初始化局部新颖度和局部流行度
        local_pop = np.zeros((num_users, num_items), dtype=np.int32)
        local_nov = np.zeros((num_users, num_items), dtype=np.float32)

    # 遍历每个用户，计算其对每个物品的局部流行度和局部新颖度
        for user in tqdm(range(num_users), desc="Computing local novelty and popularity"):
        # 获取当前用户的相似用户集合
            sim_users = similar_users[user]

        # 构建相似用户的交互记录
            sim_user_interactions = interaction_matrix[sim_users].sum(axis=0).A1  # 按列求和，得到物品的交互数量

        # 局部流行度：相似用户中交互某物品的用户数量
            local_pop[user] = sim_user_interactions

        # 计算局部新颖度
            nonzero_indices = np.where(sim_user_interactions > 0)[0]  # 仅对非零流行度的物品计算
            for item in nonzero_indices:
                di = sim_user_interactions[item]
                sim_user_count = len(sim_users)
                if sim_user_count > 0:
                    local_nov[user, item] = - (1 / np.log2(sim_user_count)) * np.log2(di / sim_user_count)
        np.save(f'co_items/local_nov-{dataset}-{sim_coe}.npy', local_nov)
        np.save(f'co_items/local_pop-{dataset}-{sim_coe}.npy', local_pop)
    # 返回 Torch Tensors
    return torch.tensor(local_nov, dtype=torch.float32), torch.tensor(local_pop, dtype=torch.int32)
def compute_local_nov_pop_ppac(dataset,similar_users, interaction_matrix):
    """
    计算局部新颖度和局部流行度
    :param similar_users: numpy array, 每行是某个用户的相似用户索引
    :param interaction_matrix: scipy.sparse.csr_matrix, 用户-物品交互稀疏矩阵
    :return: local_nov (Tensor), local_pop (Tensor)
    """
    sim_coe = 20
    local_nov, local_pop = None, None
    if os.path.exists(f'co_items/local_nov_ppac-{dataset}-{sim_coe}.npy'):
        local_nov = np.load(f'co_items/local_nov_ppac-{dataset}-{sim_coe}.npy', allow_pickle=True)
    if os.path.exists(f'co_items/local_pop_ppac-{dataset}-{sim_coe}.npy'):
        local_pop = np.load(f'co_items/local_pop_ppac-{dataset}-{sim_coe}.npy', allow_pickle=True)
    # 确保稀疏矩阵是 CSR 格式
    if local_nov is None or local_pop is None:
        if not isinstance(interaction_matrix, csr_matrix):
            interaction_matrix = interaction_matrix.tocsr()

        # 矩阵维度
        num_users, num_items = interaction_matrix.shape

        # 初始化局部新颖度和局部流行度
        local_pop = np.zeros((num_users, num_items), dtype=np.int32)
        local_nov = np.zeros((num_users, num_items), dtype=np.float32)

        # 遍历每个用户，计算其对每个物品的局部流行度和局部新颖度
        for user in tqdm(range(num_users), desc="Computing local novelty and popularity"):
            # 获取当前用户的相似用户集合
            sim_users = similar_users[user]

            # 构建相似用户的交互记录
            sim_user_interactions = interaction_matrix[sim_users].sum(axis=0).A1  # 按列求和，得到物品的交互数量

            # 局部流行度：相似用户中交互某物品的用户数量
            local_pop[user] = sim_user_interactions

            # 计算局部新颖度
            nonzero_indices = np.where(sim_user_interactions > 0)[0]  # 仅对非零流行度的物品计算
            for item in nonzero_indices:
                di = sim_user_interactions[item]
                sim_user_count = len(sim_users)
                if sim_user_count > 0:
                    local_nov[user, item] = - (1 / np.log2(sim_user_count)) * np.log2(di / sim_user_count)
        np.save(f'co_items/local_nov_ppac-{dataset}-{sim_coe}.npy', local_nov)
        np.save(f'co_items/local_pop_ppac-{dataset}-{sim_coe}.npy', local_pop)
    # 返回 Torch Tensors
    return torch.tensor(local_nov, dtype=torch.float32), torch.tensor(local_pop, dtype=torch.int32)
from scipy.sparse import coo_matrix, csr_matrix
import pandas as pd
import numpy as np

# def user_provider_interaction(user_item_matrix, item_provider):
#     """
#     将用户-项目交互矩阵转换为用户-提供商交互矩阵。
#
#     Args:
#         user_item_matrix (scipy.sparse.coo_matrix): 用户-项目交互矩阵，大小为 (num_users, num_items)。
#         item_provider (pd.Series): 项目到提供商的映射，长度为 num_items，索引为项目ID，值为提供商ID。
#
#     Returns:
#         scipy.sparse.coo_matrix: 用户-提供商交互矩阵，大小为 (num_users, num_providers)。
#     """
#     # 1. 确保输入矩阵为CSR格式以提高效率
#     user_item_csr = user_item_matrix.tocsr()
#
#     # 2. 提供商相关数据准备
#     provider_ids = item_provider.unique()  # 获取所有提供商ID
#     provider_mapping = {pid: idx for idx, pid in enumerate(provider_ids)}  # 提供商ID到列索引的映射
#     num_providers = len(provider_ids)
#
#     # 将项目映射到提供商的列索引
#     mapped_provider_ids = item_provider.map(provider_mapping).to_numpy()
#
#     # 3. 构造用户-提供商交互矩阵
#     rows, cols, data = [], [], []
#     for i in range(user_item_csr.shape[0]):  # 遍历每个用户
#         user_row = user_item_csr.getrow(i).tocoo()  # 提取用户的非零项目交互
#         for item_idx, interaction in zip(user_row.col, user_row.data):
#             provider_idx = mapped_provider_ids[item_idx]  # 找到项目对应的提供商
#             rows.append(i)
#             cols.append(provider_idx)
#             data.append(interaction)
#
#     # 构造稀疏的用户-提供商交互矩阵
#     user_provider_matrix = coo_matrix(
#         (data, (rows, cols)), shape=(user_item_csr.shape[0], num_providers), dtype=np.float32
#     )
#
#     return user_provider_matrix

import numpy as np
from scipy.sparse import csr_matrix

def user_provider_interaction(user_item_csr, item_provider):
    """
    更新用户-项目交互矩阵：所有与某项目交互的用户，也与该项目所属提供商的所有项目交互。

    参数：
        user_item_csr (csr_matrix): 用户-项目交互矩阵。
        item_provider (pd.Series): 项目对应的提供商，索引是项目 ID，值是提供商 ID。

    返回：
        csr_matrix: 更新后的用户-项目交互矩阵。
    """
    # 转为 dense 矩阵操作更方便（注意：数据量大时需要优化）
    user_item_matrix = user_item_csr.toarray()

    # 遍历每个提供商的所有项目
    for provider_id, provider_items in item_provider.groupby(item_provider):
        # 提供商的所有项目索引
        provider_item_indices = provider_items.index.tolist()

        # 找到用户与这些项目的交互
        provider_user_interactions = user_item_matrix[:, provider_item_indices]

        # 只要用户对提供商任一项目有交互，就标记为1
        provider_user_flags = np.any(provider_user_interactions, axis=1)
        #print("Shape of provider_user_flags:", provider_user_flags.shape)
        #print("Shape of provider_item_indices:", provider_item_indices.shape)

# 更新交互矩阵：将用户与该提供商的所有项目交互置为1
        user_item_matrix[np.ix_(provider_user_flags, provider_item_indices)] = 1
    user_item_matrix = coo_matrix(user_item_matrix)

    # 转回稀疏矩阵
    return user_item_matrix
