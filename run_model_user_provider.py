import sys
from logging import getLogger
import argparse
from config import Config
from recbole.data import create_dataset, data_preparation
from recbole.utils import init_logger, init_seed, set_color

from utils import get_model
from recbole.data import Interaction
from utils import *
from trainer import Trainer
from scipy.sparse import coo_matrix, csr_matrix

import json
from llm_atributes.generate_user_prompt import generate_user_books_json
from llm_atributes.generate_profile import generate_user_profiles
from llm_atributes.generate_every_user_embeding import *
from llm_atributes.generate_age import *
from llm_atributes.generate_item_prompt import *
#from llm_atributes.generate_item_profiles import *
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
    #generate item prompt
    # item_prompt_file='D:/study/Ada2Fair-main/llm_atributes/item_books_prompt.json'
    # if not os.path.exists(item_prompt_file):
    #    dataset2 = create_dataset(config)
    #    generate_item_json( dataset2,"dataset/Book-Crossing/Book-Crossing.item",item_prompt_file)
    # #generate item profile
    # item_profile_file='D:/study/Ada2Fair-main/llm_atributes/item_profiles_test.json'
    # if not os.path.exists(item_profile_file):
    #     system_item_prompt_file = 'D:/study/Ada2Fair-main/llm_atributes/item_system_prompt.txt'
    #     input_file = 'D:/study/Ada2Fair-main/llm_atributes/item_books_prompt.json'
    #     output_file = 'D:/study/Ada2Fair-main/llm_atributes/item_profiles.json'
    #     api_key = "sk-0f6e72be94de486a9a0b7862b74a5b99"
    #     generate_item_profiles(system_item_prompt_file, input_file, output_file, api_key)
    #如果prompt不存在
    # 检查文件是否存在，若不存在则生成
    # user_prompt_file = 'D:/study/Ada2Fair-main/llm_atributes/user_books_prompt.json'
    # if not os.path.exists(user_prompt_file):
    # # 假设 dataset 是你传入的 dataset 对象，file_path 是 Book-Crossing.item 的路径
    #    dataset2 = create_dataset(config)
    #    generate_user_books_json(dataset2, "dataset/Book-Crossing/Book-Crossing.item", user_prompt_file)
    # #如果profile文件不存在
    #user_profile_file_book='D:/study/Ada2Fair-main/llm_atributes/user_profiles_test.json'
    user_profile_file_beer='D:/study/Ada2Fair-main/llm_atributes/BeerAdvocate/user_profiles.json'
   # user_profile_file_beer='D:/study/Ada2Fair-main/llm_atributes/BeerAdvocate/user_profiles.json'
    # if not os.path.exists(user_profile_file):
    #     system_prompt_file = 'user_system_prompt.txt'
    #     input_file = 'user_books_test.json'
    #     output_file = 'user_profiles_test.json'
    #     api_key = "sk-0f6e72be94de486a9a0b7862b74a5b99"
    #     generate_user_profiles(system_prompt_file, input_file, output_file, api_key)
    # user_emb_file="D:/study/Ada2Fair-main/llm_atributes/usr_emb_np.pkl"
    # if not os.path.exists(user_prompt_file):
    #     model_dir = 'D:/study/Ada2Fair-main/bert_base'  # 这是包含模型和配置文件的目录路径
    #     config2 = AutoConfig.from_pretrained(model_dir)
    #     tokenizer = AutoTokenizer.from_pretrained(model_dir)
    #     model = AutoModel.from_pretrained(model_dir, config=config2)
    #     generate_embeding_all(user_profile_file,user_emb_file)

    # semantic embeddings-user
    # usrprf_embeds_path = "D:/study/Ada2Fair-main/llm_atributes/usr_emb_np.pkl"
    # with open(usrprf_embeds_path, 'rb') as f:
    #     usrprf_embeds = pickle.load(f)
    # # semantic embedings-item
    # itemprf_embeds_path="D:/study/Ada2Fair-main/llm_atributes/item_emb_np.pkl"
    # with open(itemprf_embeds_path, 'rb') as f:
    #     itemprf_embeds = pickle.load(f)
    usrprf_embeds_path = "D:/study/Ada2Fair-main/llm_atributes/{dataset_name}/usr_emb_np.pkl"
    with open(usrprf_embeds_path, 'rb') as f:
        usrprf_embeds = pickle.load(f)
    # semantic embedings-item
    itemprf_embeds_path="D:/study/Ada2Fair-main/llm_atributes/{dataset_name}/item_emb_np.pkl"
    with open(itemprf_embeds_path, 'rb') as f:
        itemprf_embeds = pickle.load(f)
    #敏感信息补充（年龄）
    # age,age_mean=generate_age(user_profile_file_book)
    age,age_mean=generate_age(user_profile_file_beer)

    #项目和提供商一一对应
    item_provider = dataset.get_item_feature()[
        config["PRODIVER_ID_FIELD"]
    ]
    # dataset splitting
    train_data, valid_data, test_data = data_preparation(config, dataset)

    #1.在这里计算相似用户
    interaction_matrix=dataset.inter_matrix(form="coo").astype(np.float32)
    # 1. 将稀疏矩阵转换为CSR格式以加速行操作
    user_item_csr = interaction_matrix.tocsr()
    # 2. 获取提供商数量
    provider_ids = item_provider.unique()  # 唯一的提供商ID
    provider_mapping = {pid: idx for idx, pid in enumerate(provider_ids)}  # 提供商ID到矩阵列索引的映射
    num_providers = len(provider_ids)
    # 3. 将项目对应的提供商映射到列索引
    mapped_provider_ids = item_provider.map(provider_mapping).to_numpy()
    # 4. 构造用户-提供商交互矩阵
    rows, cols, data = [], [], []
    for i in range(user_item_csr.shape[0]):  # 遍历每个用户
        user_row = user_item_csr.getrow(i).tocoo()  # 提取用户的非零项目交互
        for item_idx, interaction in zip(user_row.col, user_row.data):
            provider_idx = mapped_provider_ids[item_idx]  # 找到项目对应的提供商
            rows.append(i)
            cols.append(provider_idx)
            data.append(interaction)
    # user_provider_matrix = coo_matrix(
    #     (data, (rows, cols)), shape=(6401, num_providers), dtype=np.float32
    # )
    user_provider_matrix = coo_matrix(
        (data, (rows, cols)), shape=(14041, num_providers), dtype=np.float32
    )
    sim_users = calculate_user_similarity(user_provider_matrix, method="cosine", top_n=30)[0]
    #相似提供商
    sim_providers=calculate_user_similarity(user_provider_matrix.T, method="cosine", top_n=30)[0]
    # model loading and initialization
    init_seed(config["seed"] + config["local_rank"], config["reproducibility"])
    model = model_class(config, train_data._dataset,sim_users,sim_providers,usrprf_embeds,itemprf_embeds,age).to(config["device"])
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
