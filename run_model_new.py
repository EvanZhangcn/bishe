import sys
from logging import getLogger
import argparse
from config import Config
from recbole.data import create_dataset, data_preparation
from recbole.utils import init_logger, init_seed, set_color
import os
import json
import pickle
from utils import *
from scipy.sparse import coo_matrix, csr_matrix
from utils import get_model
from trainer import Trainer

from llm_atributes.generate_age import *
from llm_atributes.BeerAdvocate.generate_user_prompt import *


def run_model(model_name, dataset_name, fairness_type):
    # 配置文件：整体配置、数据集配置、模型配置
    props = [
        "props/overall.yaml",  # 整体配置文件
        f"props/{dataset_name}.yaml",  # 数据集配置文件
        f"props/{model_name}.yaml",  # 模型配置文件
    ]
    print(props)

    model_class = get_model(model_name)

    # 配置初始化
    config = Config(
        model=model_class,
        dataset=dataset_name,
        config_file_list=props,  # 配置文件列表
        config_dict={"fairness_type": fairness_type},  # 公平性配置
    )
    init_seed(config["seed"], config["reproducibility"])  # 初始化随机种子，保证实验可重复性
    # logger 初始化
    init_logger(config)
    logger = getLogger()
    logger.info(sys.argv)
    logger.info(config)

    # 数据集加载与过滤
    dataset = create_dataset(config)
    logger.info(dataset)

    # 语义信息加载：用户和物品的嵌入向量
    # usrprf_embeds_path = f"D:/study/Ada2Fair-main/llm_atributes/{dataset_name}/usr_emb_np.pkl"
    usrprf_embeds_path = f"E:/Desktop/Ada2Fair-main/llm_atributes/{dataset_name}/usr_emb_np.pkl"
    with open(usrprf_embeds_path, 'rb') as f:
        usrprf_embeds = pickle.load(f)

    # itemprf_embeds_path=f"D:/study/Ada2Fair-main/llm_atributes/{dataset_name}/item_emb_np.pkl"
    itemprf_embeds_path = f"E:/Desktop/Ada2Fair-main/llm_atributes/{dataset_name}/item_emb_np.pkl"
    with open(itemprf_embeds_path, 'rb') as f:
        itemprf_embeds = pickle.load(f)

    # 年龄信息处理（基于用户资料）
    # user_profile_file_beer='D:/study/Ada2Fair-main/llm_atributes/BeerAdvocate/user_profiles.json'
    user_profile_file_beer = 'E:/Desktop/Ada2Fair-main/llm_atributes/BeerAdvocate/user_profiles.json'
    age, age_mean = generate_age(user_profile_file_beer)  # 生成年龄信息，参考论文中的敏感属性分析

    # 数据集拆分：训练集、验证集和测试集
    train_data, valid_data, test_data = data_preparation(config, dataset)

    # 获取物品与提供商的对应关系
    item_provider = dataset.get_item_feature()[config["PRODIVER_ID_FIELD"]]

    # #1.在这里计算相似用户
    # interaction_matrix=dataset.inter_matrix(form="coo").astype(np.float32)
    # # 1. 将稀疏矩阵转换为CSR格式以加速行操作
    # user_item_csr = interaction_matrix.tocsr()
    # # 2. 获取提供商数量
    # provider_ids = item_provider.unique().numpy()  # 唯一的提供商ID
    # provider_mapping = {pid: idx for idx, pid in enumerate(provider_ids)}  # 提供商ID到矩阵列索引的映射
    # num_providers = len(provider_ids)
    # # 3. 将项目对应的提供商映射到列索引
    # mapped_provider_ids = torch.tensor([provider_mapping[int(item)] for item in item_provider])
    # #mapped_provider_ids = item_provider.map(provider_mapping).to_numpy()
    # # 4. 构造用户-提供商交互矩阵
    # rows, cols, data = [], [], []
    # for i in range(user_item_csr.shape[0]):  # 遍历每个用户
    #     user_row = user_item_csr.getrow(i).tocoo()  # 提取用户的非零项目交互
    #     for item_idx, interaction in zip(user_row.col, user_row.data):
    #         provider_idx = mapped_provider_ids[item_idx]  # 找到项目对应的提供商
    #         rows.append(i)
    #         cols.append(provider_idx)
    #         data.append(interaction)
    # # user_provider_matrix = coo_matrix(
    # #     (data, (rows, cols)), shape=(6401, num_providers), dtype=np.float32
    # # )
    # user_provider_matrix = coo_matrix(
    #     (data, (rows, cols)), shape=(dataset.user_num, num_providers), dtype=np.float32
    # )
    # sim_users = calculate_user_similarity(user_provider_matrix, method="cosine", top_n=30)[0]
    # 相似提供商
    # sim_providers = calculate_user_similarity(user_provider_matrix.T, method="cosine", top_n=30)[0]

    # 这一段被注释掉的代码是用来计算用户之间基于提供商的相似度的。
    # 在推荐系统中，我们通常根据用户与物品的交互来构建用户的兴趣模型，代码中的 `interaction_matrix` 就是构建了一个用户与物品的交互矩阵。
    # 在这段注释掉的代码中，我们将交互矩阵转化为 CSR 格式，这样可以加速稀疏矩阵的行操作。
    # 接下来，我们根据项目的提供商信息，将提供商与用户的交互信息进行映射，并构建出一个“用户-提供商”交互矩阵，这个矩阵记录了每个用户与各个提供商的交互。
    # 最后，通过计算用户之间的相似度（例如通过余弦相似度），我们可以获得与目标用户相似的用户（`sim_users`）。
    # 根据论文中的方法，这样可以增强对用户兴趣的建模，特别是在公平性推荐中，帮助缓解提供商之间的不平等曝光。

    # 使用PPAC方法计算相似用户
    interaction_matrix = dataset.inter_matrix(form="coo").astype(np.float32)
    sim_users = calculate_user_similarity(interaction_matrix, method="cosine", top_n=50)[0]  # 计算用户相似性

    # 模型加载与初始化
    init_seed(config["seed"] + config["local_rank"], config["reproducibility"])  # 初始化种子
    model = model_class(config, train_data._dataset, sim_users, usrprf_embeds, itemprf_embeds, age).to(
        config["device"])  # 初始化模型
    logger.info(model)  # 打印模型信息

    # 初始化训练器
    trainer = Trainer(config, model)

    # 模型训练
    best_valid_score, best_valid_result = trainer.fit(
        train_data, valid_data, saved=True, show_progress=config["show_progress"]
    )

    # 模型评估
    test_result = trainer.evaluate(
        test_data, load_best_model=True, show_progress=config["show_progress"]
    )

    logger.info(set_color("best valid ", "yellow") + f": {best_valid_result}")
    logger.info(set_color("test result", "yellow") + f": {test_result}")

    return (
        model_name,
        dataset_name,
        {
            "best_valid_score": best_valid_score,
            "valid_score_bigger": config["valid_metric_bigger"],
            "best_valid_result": best_valid_result,
            "test_result": test_result,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", "-m", type=str, default="BPR", help="模型名称")  # 默认使用 BPR 模型
    parser.add_argument(
        "--dataset", "-d", type=str, default="Book-Crossing", help="数据集名称"  # 默认使用 Book-Crossing 数据集
    )
    parser.add_argument(
        "--fairness_type", "-f", type=str, default=None, help="选择的公平性类型"  # 公平性类型
    )

    args, _ = parser.parse_known_args()

    run_model(args.model, args.dataset, args.fairness_type)
