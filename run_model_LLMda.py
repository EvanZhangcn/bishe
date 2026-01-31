import sys
from logging import getLogger
import argparse
from config import Config
from recbole.data import create_dataset, data_preparation
from recbole.utils import init_logger, init_seed, set_color
import os
from utils import get_model
from trainer import Trainer
import numpy as np
from scipy.spatial.distance import cosine
from collections import defaultdict

import pandas as pd
from transformers import pipeline

from llm_atributes.BeerAdvocate.generate_user_prompt import *
def augment_data(data, llm, top_k=10):
    """数据增强逻辑"""
    augmented_data = []
    for user_id, group in data.groupby('user_id'):
        history = group['ISBN'].tolist()
        prompt = f"User {user_id} has interacted with items {history}. Based on this, the user might like:"
        generated_items = llm(prompt, max_length=50)[0]['generated_text'].split(',')
        generated_items = [item.strip() for item in generated_items if item.strip() in data['ISBN'].unique()]
        for item in generated_items[:top_k]:  # 假设生成 10 个候选物品
            augmented_data.append({'user_id': user_id, 'ISBN': item, 'rating': 1.0, 'age': group['age'].iloc[0]})
    return pd.DataFrame(augmented_data)

def preprocess_and_save_data(config):
    """在 create_dataset 之前进行数据增强并保存增强后的数据"""
    # 加载原始数据
    data = pd.read_csv(config['data_path'], sep='\t', names=['user_id', 'ISBN', 'rating', 'age'])

    # 初始化 LLM
    llm = pipeline('text-generation', model='gpt-3.5-turbo')

    # 数据增强
    augmented_data = augment_data(data, llm, top_k=config.get('augmentation_top_k', 10))

    # 合并原始数据和增强数据
    data = pd.concat([data, augmented_data])

    # 保存增强后的数据
    augmented_data_path = config['data_path'].replace('.inter', '_augmented.inter')
    data.to_csv(augmented_data_path, sep='\t', index=False)

    # 更新配置文件中的数据路径
    config['data_path'] = augmented_data_path

import pandas as pd
import torch

def generate_user_item_matrix(minority_interactions):
    user_ids = sorted(minority_interactions.keys())
    item_ids = sorted(set([item['ISBN'] for interactions in minority_interactions.values() for item in interactions]))
    user_item_matrix = np.zeros((len(user_ids), len(item_ids)))
    for user_idx, user_id in enumerate(user_ids):
        for interaction in minority_interactions[user_id]:
            item_idx = item_ids.index(interaction['ISBN'])
            user_item_matrix[user_idx, item_idx] = interaction['rating']
    return user_ids, item_ids, user_item_matrix

def calculate_similarity(user_item_matrix):
    num_users = user_item_matrix.shape[0]
    similarity_matrix = np.zeros((num_users, num_users))
    for i in range(num_users):
        for j in range(num_users):
            if i != j:
                similarity_matrix[i][j] = 1 - cosine(user_item_matrix[i], user_item_matrix[j])
    return similarity_matrix

def generate_recommendations(user_item_matrix, similarity_matrix, item_ids, k=5):
    num_users = user_item_matrix.shape[0]
    num_items = user_item_matrix.shape[1]
    recommendations = {}

    for user_idx in range(num_users):
        # 只选择用户实际评分过的物品
        user_ratings = user_item_matrix[user_idx, :]
        rated_indices = np.where(user_ratings != 0)[0]  # 用户实际评分过的物品索引
        user_ratings = user_ratings[rated_indices]

        # 如果用户没有评分过任何物品，跳过
        if len(user_ratings) == 0:
            continue

        # 计算基于相似度的加权评分
        scores = np.zeros(num_items)
        for other_user_idx in range(num_users):
            if other_user_idx != user_idx:
                other_user_ratings = user_item_matrix[other_user_idx, :]
                similarity = similarity_matrix[user_idx, other_user_idx]
                scores[rated_indices] += similarity * other_user_ratings[rated_indices]

        # 移除以用户自己的评分，得到预测评分
        scores[rated_indices] /= np.sum(similarity_matrix[user_idx, :] != 0)

        # 获取预测评分最高的k个物品索引
        top_k_indices = np.argsort(-scores)[:k]
        recommendations[user_idx] = [item_ids[i] for i in top_k_indices]

    return recommendations

def recommend_for_minority_users(minority_interactions, k=5):
    user_ids, item_ids, user_item_matrix = generate_user_item_matrix(minority_interactions)
    if os.path.exists('similarity_matrix.npy'):
        # 如果文件存在，直接加载
        similarity_matrix = np.load('similarity_matrix.npy')
        print("Loaded similarity_matrix from file.")
    else:
    # 如果文件不存在，调用函数生成
        similarity_matrix = calculate_similarity(user_item_matrix)
        # 保存生成的 similarity_matrix
        np.save('similarity_matrix.npy', similarity_matrix)
        print("Generated and saved similarity_matrix.")
    return generate_recommendations(user_item_matrix, similarity_matrix,item_ids, k)

def split_users_by_activity(interaction_data, threshold=None):
    """
    根据用户的交互次数将用户划分为活跃用户和不活跃用户。

    :param interaction_data: 一个字典，包含用户交互数据，格式如下：
                             {'user_id': tensor([...]),
                              'item_id': tensor([...]),
                              'rating': tensor([...])}
    :param threshold: 交互次数的阈值。如果为 None，则使用交互次数的中位数作为阈值。
    :return: 两个列表，分别包含活跃用户ID和不活跃用户ID。
    """
    # 将数据转换为 Pandas DataFrame
    df = pd.DataFrame({
        'user_id': interaction_data['user_id'].cpu().numpy(),
        'item_id': interaction_data['ISBN'].cpu().numpy(),
        'rating': interaction_data['rating'].cpu().numpy()
    })

    # 统计每个用户的交互次数
    user_interaction_count = df.groupby('user_id').size().reset_index(name='interaction_count')

    # 如果没有指定阈值，则使用交互次数的中位数作为阈值
    if threshold is None:
        threshold = user_interaction_count['interaction_count'].median()

    # 划分活跃用户和不活跃用户
    active_users = user_interaction_count[user_interaction_count['interaction_count'] >= threshold]['user_id'].tolist()
    inactive_users = user_interaction_count[user_interaction_count['interaction_count'] < threshold]['user_id'].tolist()

    return active_users, inactive_users

def get_minority_user_interactions(interaction_data, minority_users):
    """
    获取小众用户的交互记录。
    :param interaction_data: 用户交互数据的字典。
    :param minority_users: 小众用户的列表。
    :return: 包含小众用户交互记录的字典。
    """
    # 将tensor转换为列表
    user_ids = interaction_data['user_id'].cpu().tolist()
    item_ids = interaction_data['ISBN'].cpu().tolist()
    rating = interaction_data['rating'].cpu().tolist()  # 假设有genre信息

    # 筛选出小众用户的交互记录
    minority_interactions = {user: [] for user in minority_users}
    for user, item, genre in zip(user_ids, item_ids,rating):
        if user in minority_users:
            minority_interactions[user].append({'ISBN': item, 'rating':genre})
    return minority_interactions

import json

def load_item_books(filename):
    """
    从文件中加载书籍信息，并转换为字典格式。
    :param filename: 文件的名称。
    :return: 包含书籍信息的字典。
    """
    item_books_dict = {}
    with open(filename, 'r', encoding='utf-8') as f:
        for line in f:
            book = json.loads(line)
            item_books_dict[book['item_id']] = book
    return item_books_dict


def generate_prompt(minority_interactions, recommendations, filename):
    """
    为每个小众用户生成包含交互记录、推荐列表和候选列表的提示并保存到文件中。
    :param minority_interactions: 包含小众用户交互记录的字典。
    :param recommendations: 包含每个用户的推荐列表的列表。
    :param filename: 保存文件的名称。
    """
    with open(filename, 'w') as f:
        for rec in recommendations:
            user_id = rec['user_id']
            interactions = minority_interactions.get(user_id, [])
            interaction_history = ', '.join(
                f"{{'ISBN': {item['ISBN']}, 'rating': {item['rating']}, 'title': '{item.get('title', 'Unknown Title')}', 'author': '{item.get('author', 'Unknown Author')}', "
                f"'public_year': '{item.get('public_year', 'Unknown Year')}', 'publisher': '{item.get('publisher', 'Unknown Publisher')}'}}"
                for item in interactions
            )
            rec_list = rec['recommendations']
            candidate_list = [item['ISBN'] for item in interactions]

            # 构建完整的提示
            prompt = (
                f"User's viewing history: [{interaction_history}], Recommendations: {rec_list}, "
                f"Candidate items: {candidate_list}"
            )
            json_prompt = json.dumps({"user_id": user_id, "prompt": prompt})
            f.write(json_prompt + '\n')  # 每个提示后添加换行符

def enrich_minority_interactions(minority_interactions, item_books_dict):
    """
    将书籍信息与小众用户的交互记录结合。
    :param minority_interactions: 小众用户的交互记录字典。
    :param item_books_dict: 书籍信息字典。
    :return: 包含丰富信息的小众用户交互记录字典。
    """
    enriched_interactions = {}
    for user, interactions in minority_interactions.items():
        enriched_user_interactions = []
        for interaction in interactions:
            isbn = interaction['ISBN']
            book_info = item_books_dict.get(isbn, {})  # 获取书籍信息，如果没有找到则返回空字典
            # 更新交互记录，添加书籍信息
            enriched_interaction = {**interaction, **book_info}
            enriched_user_interactions.append(enriched_interaction)
        enriched_interactions[user] = enriched_user_interactions
    return enriched_interactions

def save_enriched_interactions(enriched_interactions, filename='enriched_minority_interactions.json'):
    """
    保存丰富的交互记录到文件。
    :param enriched_interactions: 包含丰富信息的小众用户交互记录字典。
    :param filename: 保存文件的名称。
    """
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(enriched_interactions, f, ensure_ascii=False, indent=4)

def save_recommendations_to_file(recommendations, filename='recommendations.json'):
    """
    将候选集结果保存到文件中。
    :param recommendations: 包含候选集的字典。
    :param filename: 保存文件的名称。
    """
    with open(filename, 'w') as f:
        for user_id, recs in recommendations.items():
            # 将候选集转换为JSON格式的字符串
            json_str = json.dumps({"user_id": user_id, "recommendations": recs})
            # 写入文件
            f.write(json_str + '\n')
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

    #识别训练数据集中的小众用户
    active_users,minority_users = split_users_by_activity(train_data.dataset.inter_feat.interaction, threshold=10)

    #统计小众用户的交互记录
    minority_interactions=get_minority_user_interactions(train_data.dataset.inter_feat.interaction,minority_users)

    # 定义保存候选集的文件名
    filename = 'recommendations.json'

    # 检查文件是否存在，如果存在则直接打开，不存在则生成候选集并保存
    if os.path.exists(filename):
        with open(filename, 'r') as f:
            recommendations = [json.loads(line) for line in f]
            print("Loaded recommendations from file.")
    else:
        recommendations = recommend_for_minority_users(minority_interactions, k=5)
        save_recommendations_to_file(recommendations)
    #丰富交互记录的信息
    item_books_dict = load_item_books('D:\study\Ada2Fair-main\llm_atributes\item_books_prompt.json')
    enriched_minority_interactions = enrich_minority_interactions(minority_interactions, item_books_dict)
    # save_enriched_interactions(enriched_minority_interactions)

    #load recommendations


    #生成prompt
    generate_prompt(enriched_minority_interactions, recommendations, 'inactive_user_prompts.json')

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
