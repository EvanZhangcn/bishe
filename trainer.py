import os
import numpy as np
from tqdm import tqdm
import torch
import torch.optim as optim
from torch.nn.utils.clip_grad import clip_grad_norm_
from logging import getLogger
from time import time
from evaluator import Evaluator, Collector
from recbole.trainer import Trainer as RecBole_Trainer
from recbole.data.dataloader import UserDataLoader
from recbole.utils import (
    ensure_dir,
    get_local_time,
    early_stopping,
    dict2str,
    get_tensorboard,
    set_color,
    WandbLogger,
)


class Trainer(RecBole_Trainer):
    def __init__(self, config, model):
        self.config = config
        self.model = model
        self.logger = getLogger()
        #可视化训练过程中的各种指标
        self.tensorboard = get_tensorboard(self.logger)
        #设置Weight&Bais日志记录器，用于实验跟踪
        self.wandblogger = WandbLogger(config)
        #学习器类型
        self.learner = config["learner"]
        #学习率
        self.learning_rate = config["learning_rate"]
        #学习轮数
        self.epochs = config["epochs"]
        self.eval_step = min(config["eval_step"], self.epochs)
        self.stopping_step = config["stopping_step"]
        #控制梯度裁剪 以防止梯度爆炸
        self.clip_grad_norm = config["clip_grad_norm"]
        self.valid_metric = config["valid_metric"].lower()
        self.valid_metric_bigger = config["valid_metric_bigger"]
        self.test_batch_size = config["eval_batch_size"]
        self.gpu_available = torch.cuda.is_available() and config["use_gpu"]
        self.device = config["device"]
        #指定模型检查点的保存位置
        self.checkpoint_dir = config["checkpoint_dir"]
        #启用AMP以便在GPU上加速
        self.enable_amp = config["enable_amp"]
        self.enable_scaler = torch.cuda.is_available() and config["enable_scaler"]
        ensure_dir(self.checkpoint_dir)
        saved_model_file = "{}-{}.pth".format(self.config["model"], get_local_time())
        self.saved_model_file = os.path.join(self.checkpoint_dir, saved_model_file)
        self.weight_decay = config["weight_decay"]

        self.start_epoch = 0
        self.cur_step = 0
        self.best_valid_score = -np.inf if self.valid_metric_bigger else np.inf
        self.best_valid_result = None
        self.train_loss_dict = dict()
        self.optimizer = self._build_optimizer()
        self.eval_type = config["eval_type"]
        self.eval_collector = Collector(config)
        self.evaluator = Evaluator(config)
        self.item_tensor = None
        self.tot_item_num = None
    #训练权重
    def train_weight_epoch(
        self, weight_epoch_idx=0, weight_data=None, show_progress=False
    ):
        self.model.train()
        total_loss = None
        iter_data = (
            tqdm(
                weight_data,
                total=len(weight_data),
                ncols=100,
                desc=set_color(f"Train weight epoch {weight_epoch_idx:>5}", "pink"),
            )
            if show_progress
            else weight_data
        )
        optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        for batch_idx, interaction in enumerate(iter_data):
            interaction = interaction.to(self.device)
            optimizer.zero_grad()
            #计算当前批次的损失
            losses = self.model.weight_loss(interaction)
            #如果损失是元组类型，将所有损失项加和，并更新total_loss
            if isinstance(losses, tuple):
                loss = sum(losses)
                loss_tuple = tuple(per_loss.item() for per_loss in losses)
                total_loss = (
                    loss_tuple
                    if total_loss is None
                    else tuple(map(sum, zip(total_loss, loss_tuple)))
                )
            else:
                loss = losses
                total_loss = (
                    losses.item() if total_loss is None else total_loss + losses.item()
                )
            self._check_nan(loss)
            loss.backward()
            #根据设定裁剪梯度，防止梯度过大导致梯度爆炸
            if self.clip_grad_norm:
                clip_grad_norm_(self.model.parameters(), **self.clip_grad_norm)
            #通过梯度更新模型的参数
            optimizer.step()
        self.logger.info(
            "Train Weiht Loss " + str(weight_epoch_idx) + " loss: " + str(total_loss)
        )
        return total_loss
    #得到权重
    def get_fairness_weight(self, item_provider, used_ids):
        # get the user scores of all items
        interaction = {}
        interaction["user_id"] = torch.arange(1, self.model.n_users).to(
            self.model.device
        )
        #这一步相当于用lightGCN跑了一下数据 得到有偏差的推荐数据
        user_scores = (
            # 方法通过将用户嵌入与项目嵌入矩阵相乘，以高效方式计算用户对所有项目的评分。
            self.model.full_sort_predict(interaction).view(-1)
            .reshape(-1, self.model.n_items)
            .detach()
        )
        user_scores[:, 0] = 0
        #获取每个用户评分最高的前100个项目，存储起来
        _, item_matrix = torch.topk(user_scores, 100, dim=-1)
        item_matrix = np.array(item_matrix.cpu())
        #获取列数 这个值表示每个用户的推荐项目数量
        k = item_matrix.shape[1]
        #获取行数，表示用户
        user_num = item_matrix.shape[0]

        score = 1 / np.log2(np.arange(2, 2 + k))
        item_cnt = len(item_provider)
        #初始化项目的曝光度和用户效用矩阵
        exposure_score = np.zeros(item_cnt)
        user_utility = np.zeros(user_num)
        #计算每个项目的曝光分数和用户效用分数
        for idx, rec_u in enumerate(item_matrix):
            #used_ids是实际真实的用户交互过的项目
            history_item_id = set(used_ids[idx + 1])
            for i in range(k):
                #前100个项目 每个项目的曝光分数
                exposure_score[rec_u[i]] += score[i]
                if rec_u[i] in history_item_id:
                    user_utility[idx] += score[i]
            if history_item_id:
                user_utility[idx] = user_utility[idx] / len(history_item_id)

        # count item num of each provider
        #获取提供者总数，并统计每个提供者的项目数量 607个提供者
        provider_cnt = np.max(item_provider) + 1
        provider_num_items = np.zeros((provider_cnt,))
       #统计每个提供者的数量
        for _, provider in enumerate(item_provider):
            provider_num_items[provider] += 1
        provider_num_items[0] = 1

        # calculate the exposure score of each provider
        provider_exposure_score = np.zeros((item_cnt, len(provider_num_items)))
        provider_exposure_score[np.arange(item_cnt), item_provider] = exposure_score
        provider_exposure_score = provider_exposure_score.sum(0)
        provider_exposure_score = provider_exposure_score / provider_num_items

        # estimate provider-side exposure score
        provider_exposure_score = pow(
            provider_exposure_score, self.config["provider_eta"]
        )
        provider_exposure_score = 1 / (provider_exposure_score + self.config["delta"])
        provider_fairness_weight = provider_exposure_score[item_provider]
        provider_fairness_weight = torch.tensor(provider_fairness_weight).to(
            self.model.device
        )

        # estimate customer-side utility score
        user_utility = pow(user_utility, self.config["user_eta"])
        user_utility = 1 / (user_utility + self.config["delta"])
        user_utility = np.concatenate((np.zeros(1), user_utility))
        user_utility = torch.tensor(user_utility).to(self.model.device)
        return provider_fairness_weight, user_utility

    def fit(
        self,
        train_data,
        valid_data=None,
        verbose=True,
        saved=True,
        show_progress=False,
        callback_fn=None,
    ):
        r"""Train the model based on the train data and the valid data.

        Args:
            train_data (DataLoader): the train data
            valid_data (DataLoader, optional): the valid data, default: None.
                                               If it's None, the early_stopping is invalid.
            verbose (bool, optional): whether to write training and evaluation information to logger, default: True
            saved (bool, optional): whether to save the model parameters, default: True
            show_progress (bool): Show the progress of training epoch and evaluate epoch. Defaults to ``False``.
            callback_fn (callable): Optional callback function executed at end of epoch.
                                    Includes (epoch_idx, valid_score) input arguments.

        Returns:
             (float, dict): best valid score and best valid result. If valid_data is None, it returns (-1, None)
        """
        #检查是否需要保存模型，若训练已经达到指定epoch则保存
        if saved and self.start_epoch >= self.epochs:
            self._save_checkpoint(-1, verbose=verbose)
        #收集训练数据的统计信息
        self.eval_collector.data_collect(train_data)
        #检查是否启用了动态负采样
        if self.config["train_neg_sample_args"].get("dynamic", "none") != "none":
            train_data.get_model(self.model)
        valid_step = 0

        num_users = train_data.dataset.num(self.config["USER_ID_FIELD"])
        #记录每个用户在数据集中交互次数的统计
        user_counter = train_data.dataset.user_counter

        # get the user popularity for fairness sampling
        user_popularity = np.zeros(num_users)
        for user_id, count_user in user_counter.items():
            user_popularity[user_id] = count_user
        #1用户交互为0 2号用户交互8次
        num_items = train_data.dataset.num(self.config["ITEM_ID_FIELD"])
        item_counter = train_data.dataset.item_counter

        # get the item popularity for fairness sampling
        item_popularity = np.zeros(num_items)
        for item_id, count_item in item_counter.items():
            item_popularity[item_id] = count_item
        item_popularity = item_popularity / item_popularity.sum()

        for epoch_idx in range(self.start_epoch, self.epochs):
            # train
            training_start_time = time()

            if self.config["fairness_type"] is not None:
                #这里应该是每个项目的提供商所以是和项目数量是一致的
                item_provider = train_data.dataset.get_item_feature()[
                    self.config["PRODIVER_ID_FIELD"]
                ].numpy()
                used_ids = train_data._sampler.get_used_ids()["train"]
                #估计公平性权重
                (
                    provider_fairness_weight,
                    user_fairness_weight,
                ) = self.get_fairness_weight(item_provider, used_ids)

                # weight normalization对提供者的公平性权重进行归一化，以确保模型在训练过程中能更公平地对待不同的提供者

                provider_fairness_weight[0] = 0
                provider_fairness_weight_sum = provider_fairness_weight[
                    train_data.dataset.inter_feat[self.config["ITEM_ID_FIELD"]]
                    .cpu()
                    .numpy()
                ].sum()
                provider_fairness_weight = (
                    provider_fairness_weight
                    / provider_fairness_weight_sum
                    * len(train_data.dataset)
                )

                user_fairness_weight[0] = 0
                user_fairness_weight_sum = user_fairness_weight[
                    train_data.dataset.inter_feat[self.config["USER_ID_FIELD"]]
                    .cpu()
                    .numpy()
                ].sum()
                user_fairness_weight = (
                    user_fairness_weight
                    / user_fairness_weight_sum
                    * len(train_data.dataset)
                )

                # weight update for iterative models
                self.model.fairness_weight = (
                    provider_fairness_weight,
                    user_fairness_weight,
                )
               #按批次加载用户数据
                weight_data = UserDataLoader(
                    self.config, train_data.dataset, train_data.sampler, shuffle=True
                )
                # Two-sided fairness aware weight generation
                for weight_epoch_idx in range(self.config["weight_epochs"]):
                    weight_loss = self.train_weight_epoch(
                        weight_epoch_idx, weight_data, show_progress=show_progress
                    )
                    #这里模型更新了以后，模型的参数已经改变，用于后续放入用户数据进行更新生成，每个epoch都会生成一个新的生成器，这个新的生成器来指导生成公平性权重，再将这个公平性权重加入到基础模型的损失中，来优化原有模型
                #这是第一个epoch的公平性估计值 所以可以删掉 因为没经历一次epoch都会改变一次估计值的计算 因为基础模型的参数也在变化
                #而且这个只是指导公平性权重的生成，公平性权重生成了以后就没有用了
                del provider_fairness_weight
                del user_fairness_weight
                #这里对公平性权重重新赋值了
                self.model.fairness_weight = torch.zeros(num_users, num_items)
                for _, interaction in enumerate(weight_data):
                    user = interaction[self.model.USER_ID]
                    # self.model.fairness_weight[user] = (
                    #     self.model.encoder(self.model.rating_matrix[user].float())
                    #     .detach()
                    #     .cpu
                    # )
                    self.model.fairness_weight[user.to(self.model.fairness_weight.device)] = (
                        self.model.encoder(self.model.rating_matrix[user.to(self.model.fairness_weight.device)].float())
                        .detach()
                        .to(self.model.fairness_weight.device)
                    )

                train_loss = self._train_epoch(
                    train_data, epoch_idx, show_progress=show_progress
                )
            else:
                train_loss = self._train_epoch(
                    train_data, epoch_idx, show_progress=show_progress
                )#训练损失

            self.train_loss_dict[epoch_idx] = (
                sum(train_loss) if isinstance(train_loss, tuple) else train_loss
            )
            training_end_time = time()
            train_loss_output = self._generate_train_loss_output(
                epoch_idx, training_start_time, training_end_time, train_loss
            )
            if verbose:
                self.logger.info(train_loss_output)

            self._add_train_loss_to_tensorboard(epoch_idx, train_loss)
            self.wandblogger.log_metrics(
                {"epoch": epoch_idx, "train_loss": train_loss, "train_step": epoch_idx},
                head="train",
            )

            # eval
            if self.eval_step <= 0 or not valid_data:
                if saved:
                    self._save_checkpoint(epoch_idx, verbose=verbose)
                continue
            if (epoch_idx + 1) % self.eval_step == 0:
                valid_start_time = time()

                valid_score, valid_result = self._valid_epoch(
                    valid_data, show_progress=show_progress
                )
                #敏感属性的列表
                #fisced_list = [int(x) for x in valid_data.user_df.age.tolist()]
                #将验证数据集划分成三种
                (
                    self.best_valid_score,
                    self.cur_step,
                    stop_flag,
                    update_flag,
                ) = early_stopping(
                    valid_score,
                    self.best_valid_score,
                    self.cur_step,
                    max_step=self.stopping_step,
                    bigger=self.valid_metric_bigger,
                )
                valid_end_time = time()
                valid_score_output = (
                    set_color("epoch %d evaluating", "green")
                    + " ["
                    + set_color("time", "blue")
                    + ": %.2fs, "
                    + set_color("valid_score", "blue")
                    + ": %f]"
                ) % (epoch_idx, valid_end_time - valid_start_time, valid_score)
                valid_result_output = (
                    set_color("valid result", "blue") + ": \n" + dict2str(valid_result)
                )
                if verbose:
                    self.logger.info(valid_score_output)
                    self.logger.info(valid_result_output)
                self.tensorboard.add_scalar("Vaild_score", valid_score, epoch_idx)
                self.wandblogger.log_metrics(
                    {**valid_result, "valid_step": valid_step}, head="valid"
                )

                if update_flag:
                    if saved:
                        self._save_checkpoint(epoch_idx, verbose=verbose)
                    self.best_valid_result = valid_result

                if callback_fn:
                    callback_fn(epoch_idx, valid_score)

                if stop_flag:
                    stop_output = "Finished training, best eval result in epoch %d" % (
                        epoch_idx - self.cur_step * self.eval_step
                    )
                    if verbose:
                        self.logger.info(stop_output)
                    break

                valid_step += 1

        self._add_hparam_to_tensorboard(self.best_valid_score)
        return self.best_valid_score, self.best_valid_result
