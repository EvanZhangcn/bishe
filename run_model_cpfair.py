import sys
from logging import getLogger
import argparse

import numpy as np

from config import Config
from recbole.data import create_dataset, data_preparation
from recbole.utils import init_logger, init_seed, set_color

from utils import get_model
from trainer import Trainer
from mip import Model, xsum, maximize, BINARY
def eval():

    return
def fairness_optimisation(fairness='N', uepsilon=0.000005, iepsilon = 0.0000005,total_users=6400,topk=20,no_user_groups=2,no_item_groups=2):
    print(f"Runing fairness optimisation on '{fairness}', {format(uepsilon, 'f')}, {format(iepsilon, 'f')}")
    # V1: No. of users
    # V2: No. of top items (topk)
    # V3: No. of user groups
    # V4: no. og item groups
    V1, V2, V3, V4 = set(range(total_users)), set(range(topk)), set(range(no_user_groups)), set(range(no_item_groups))

    # initiate model
    model = Model()

    # W is a matrix (size: user * top items) to be learned by model
    #W = [[model.add_var(var_type=BINARY) for j in V2] for i in V1]
    W = [[model.add_var() for j in V2] for i in V1]
    user_dcg = [model.add_var() for i in V1]
    user_ndcg = [model.add_var() for i in V1]
    group_ndcg_v = [model.add_var() for k in V3]
    item_group = [model.add_var() for k in V4]

    user_precision=[model.add_var() for i in V1]
    group_precision=[model.add_var() for k in V3]

    user_recall=[model.add_var() for i in V1]
    group_recall= [model.add_var() for k in V3]
    model.objective = maximize(xsum((S[i][j] * W[i][j]) for i in V1 for j in V2) - uepsilon * (group_ndcg_v[1] - group_ndcg_v[0]) - iepsilon * (item_group[0] - item_group[1]))

    # first constraint: the number of 1 in W should be equal to top-k, recommending top-k best items
    k = 10
    for i in V1:
        model += xsum(W[i][j] for j in V2) == k

    for i in V1:
        user_idcg_i = 7.137938133620551

        model += user_dcg[i] == xsum((W[i][j] * Ahelp[i][j]) for j in V2)
        model += user_ndcg[i] == user_dcg[i] / user_idcg_i

        model += user_precision[i]==xsum((W[i][j] * Ahelp[i][j]) for j in V2) / k
        model += user_recall[i]==xsum((W[i][j] * Ahelp[i][j]) for j in V2) / len(train_checkins[i])

    for k in V3:
        model += group_ndcg_v[k] == xsum(user_dcg[i] * U[i][k] for i in V1)
        model += group_precision[k] == xsum(user_precision[i] * U[i][k] for i in V1)
        model += group_recall[k] == xsum(user_recall[i] * U[i][k] for i in V1)

    for k in V4:
        model += item_group[k]== xsum(W[i][j] * Ihelp[i][j][k] for i in V1 for j in V2)

    for i in V1:
        for j in V2:
            model += W[i][j] <= 1
    # optimizing
    model.optimize()

    return W, item_group
def run_model(model_name, dataset_name, fairness_type):
    #配置文件：整体配置、数据集配置、模型配置
    props = [
        "props/overall.yaml",
        f"props/{dataset_name}.yaml",
        f"props/{model_name}.yaml",
    ]
    print(props)

    model_class = get_model(model_name)

    # configurations initialization
    config = Config(
        model=model_class,
        dataset=dataset_name,
        config_file_list=props,
        config_dict={"fairness_type": fairness_type},
    )
    init_seed(config["seed"], config["reproducibility"])
    # logger initialization
    init_logger(config)
    logger = getLogger()
    logger.info(sys.argv)
    logger.info(config)

    # dataset filtering
    dataset = create_dataset(config)
    logger.info(dataset)

    # dataset splitting
    train_data, valid_data, test_data = data_preparation(config, dataset)

    # model loading and initialization
    init_seed(config["seed"] + config["local_rank"], config["reproducibility"])
    model = model_class(config, train_data._dataset).to(config["device"])
    logger.info(model)

    # trainer loading and initialization
    trainer = Trainer(config, model)

    # model training
    best_valid_score, best_valid_result = trainer.fit(
        train_data, valid_data, saved=True, show_progress=config["show_progress"]
    )


    #梳理CP-Fair的思路
    #cp-fair模型应该只修改测试部分即可
    #1.将用户分为活跃组 5% 其余为不活跃组 95% 2.将项目分为长尾项目和头部项目 头部项目20%

    no_user_groups=2 #active inactive
    no_item_groups=2 #longtail shorttail
    U=np.zeros((test_data.dataset.user_num, no_user_groups))
    I=np.zeros((test_data.dataset.item_num, no_item_groups))
    inter_id=test_data.dataset.inter_feat.interaction['user_id'].numpy()
    user_interactions=test_data.dataset.user_counter
    # 设置阈值来划分活跃和非活跃用户
    threshold = 5
    active_user_ids = set()
    inactive_user_ids = set()
    # 划分用户组
    for user_id, count in user_interactions.items():
        if count > threshold:
            active_user_ids.add(user_id)
            U[user_id][0] = 1  # 第 0 列为活跃组
        else:
            inactive_user_ids.add(user_id)
            U[user_id][1] = 1  # 第 1 列为非活跃组
    active_len=len(active_user_ids)
    inactive_len=len(inactive_user_ids)
    inter_item=test_data.dataset.inter_feat.interaction['ISBN'].numpy()
    item_interactions=test_data.dataset.item_counter
    # 设置阈值来划分长尾和头部项目
    threshold_item = 5
    head_item_ids = set()
    tail_item_ids = set()
    for item_id, count in item_interactions.items():
        if count > threshold_item:
            head_item_ids.add(item_id)
            I[item_id][0] = 1  # 第 0 列为活跃组
        else:
            tail_item_ids.add(item_id)
            I[item_id][1] = 1  # 第 1 列为非活跃组
    head_len=len(head_item_ids)
    tail_len=len(tail_item_ids)

    #2.load matrix S and P 评分矩阵和推荐列表

    # model evaluation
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
    parser.add_argument("--model", "-m", type=str, default="BPR", help="name of models")
    parser.add_argument(
        "--dataset", "-d", type=str, default="Book-Crossing", help="name of datasets"
    )
    parser.add_argument(
        "--fairness_type", "-f", type=str, default=None, help="choice of fairness type"
    )

    args, _ = parser.parse_known_args()

    run_model(args.model, args.dataset, args.fairness_type)
