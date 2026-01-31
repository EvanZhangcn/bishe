r"""
BPR
################################################
Reference:
    Steffen Rendle et al. "BPR: Bayesian Personalized Ranking from Implicit Feedback." in UAI 2009.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np
from collections import Counter
from .loss import BPRLoss

from recbole.model.abstract_recommender import GeneralRecommender
from recbole.model.init import xavier_normal_initialization
from recbole.model.layers import activation_layer
from recbole.utils import InputType
import json

from utils import *
with open('dataset/dataset_info.json', 'r', encoding='utf-8') as file:
    dataset_info = json.load(file)

class BPR(GeneralRecommender):
    r"""BPR is a basic matrix factorization model that be trained in the pairwise way."""

    input_type = InputType.PAIRWISE

    def __init__(self, config, dataset,sim_users,usrprf_embeds,itemprf_embeds,sensitive,dataset_index=1,sensitive_name='age',datasetname='book'):
        super(BPR, self).__init__(config, dataset)
        #ppac的参数
        self.gamma =-0.2#0.05 0.1 0.2 0.3 0.4 0.5
        self.beta2= 1#-0.03 -0.3 -0.1 -0.5 -0.6 -0.8 0.5 0.8 1
        self.d = 0
        #流行度损失函数的权重
        self.a = 1
        self.b = 1
        self.c = 1
        self.data_name = datasetname
        self.num_items = len(dataset.item_counter)
        #DP模块-yuyi-超参数
        self.kd_temperature = 0.2
        self.kd_weight=1.0e-1
        # load dataset info
        self.interaction_matrix = dataset.inter_matrix(form="coo").astype(np.float32)
        item_provider = pd.Series(dataset.item_feat.interaction['publisher'].numpy())
        self.user_provider_matrix=user_provider_interaction(self.interaction_matrix , item_provider)
        #计算提供商流行度
        self.global_nov,self.global_pop_provider= compute_novelty_popularity(self.user_provider_matrix)
        self.local_nov,self.local_pop_provider= compute_local_nov_pop(self.data_name,sim_users,self.interaction_matrix)
        #计算项目流行度
        self.global_item_nov,self.global_item_pop = compute_novelty_popularity(self.interaction_matrix)
        #归一化操作
        #对每个提供商的流行度在全体提供商中进行标准化
        self.global_pop = F.normalize(self.global_pop_provider.float(), dim=0).to(self.device)
        #对每个项目的流行度在全体项目中进行标准化
        self.global_item_pop = F.normalize(self.global_item_pop.float(), dim=0).to(self.device)
        #沿着维度1进行归一化，对每个用户
        self.local_pop = F.normalize(self.local_pop_provider.float(), dim=1).to(self.device)

        self.f = nn.Sigmoid()
        self.reg_loss_fn = nn.MSELoss()
        #provider_total_weight
        self.reg_coe=1
        # load parameters info
        self.embedding_size = config["embedding_size"]
        self.fairness_type = config["fairness_type"]
        self.fairness_weight = None

        #敏感属性eo_weight
        self.eo_weight=1
        self.ud_eo_loss=1
        #反事实解耦的forward beat权重
        self.beta_weight=1
        # define layers and loss
        self.user_embedding = nn.Embedding(self.n_users, self.embedding_size)
        self.item_embedding = nn.Embedding(self.n_items, self.embedding_size)

        self.loss = BPRLoss()
        self.other_parameter()

        # parameters initialization
        self.apply(xavier_normal_initialization)
        self.local_pred = nn.Sequential(
            nn.Linear(self.embedding_size, self.embedding_size * 2),
            nn.ReLU(),
            nn.Linear(self.embedding_size * 2, self.embedding_size)
        )#品牌效应预测器
        self.global_pred = nn.Sequential(
            nn.Linear(self.embedding_size, self.embedding_size * 2),
            nn.ReLU(),
            nn.Linear(self.embedding_size* 2, 1),
            nn.Sigmoid(),
            nn.Flatten(start_dim=0)

        )#提供商流行度预测器
        # self.global_item_pred = nn.Sequential(
        #     nn.Linear(self.embedding_size, self.embedding_size * 2),
        #     nn.ReLU(),
        #     nn.Linear(self.embedding_size* 2, 1),
        #     nn.Sigmoid(),
        #     nn.Flatten(start_dim=0)
        # )#项目流行度预测器
        #获取敏感属性
        self.dataset_index = dataset_index
        self.sensitive_name = sensitive_name
        self.sensitive=dataset.user_feat.age
        #将sensitive转化为tensor.int64
        self.sensitive = self.sensitive.to(torch.int64).to('cuda:0') # Convert to int64 tensor
        self.hidden_size = 512
        self.fisced = nn.Embedding(6, 1)
        #联合用户id和敏感特征
        #这是一个多层感知机
        self.mlp_combine = nn.Sequential(
            nn.Linear(128, self.hidden_size),
            nn.BatchNorm1d(self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, self.hidden_size//2),
            nn.BatchNorm1d(self.hidden_size//2),
            nn.ReLU(),
            nn.Linear(self.hidden_size//2, 64),
            nn.BatchNorm1d(64),
        )
        #只针对敏感特征进行编码
        self.mlp_sensitive = nn.Sequential(
            nn.Linear(64, self.hidden_size),
            nn.BatchNorm1d(self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, self.hidden_size//2),
            nn.BatchNorm1d(self.hidden_size//2),
            nn.ReLU(),
            nn.Linear(self.hidden_size//2, 64),
            nn.BatchNorm1d(64),
        )
        #针对敏感特征进行更近一个维度的编码
        self.mlp_sensitive_dense = nn.Sequential(
            nn.Linear(64, self.hidden_size),
            nn.BatchNorm1d(self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, self.hidden_size//2),
            nn.BatchNorm1d(self.hidden_size//2),
            nn.ReLU(),
            nn.Linear(self.hidden_size//2, 64),
            nn.BatchNorm1d(64),
        )
        self.binary_classifiers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(64, self.hidden_size),
                nn.BatchNorm1d(self.hidden_size),#批标准化层，用户规范化隐藏层输出，减少内部协方差偏移，加速训练并有助于正则化
                nn.ReLU(),#使用Relu来增加网络的非线性
                nn.Linear(self.hidden_size, 1),
                nn.Sigmoid()#将输出值映射到01区间，适用于二分类任务的概率输出
            ) for i in range(5)
        ])
        self.mlp_sensitive_reverse = nn.Sequential(
            nn.Linear(64, self.hidden_size),
            nn.BatchNorm1d(self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, self.hidden_size//2),
            nn.BatchNorm1d(self.hidden_size//2),
            nn.ReLU(),
            nn.Linear(self.hidden_size//2, 6),
            nn.Softmax(dim=1)
        )
        self.last_combine = nn.Sequential(
            nn.Linear(2, self.hidden_size),
            nn.BatchNorm1d(self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, self.hidden_size//2),
            nn.BatchNorm1d(self.hidden_size//2),
            nn.ReLU(),
            nn.Linear(self.hidden_size//2, 1),
            nn.BatchNorm1d(1),
        )
        self.alpha = torch.nn.Embedding(
            num_embeddings=self.n_users, embedding_dim=self.embedding_size
        )
        self.beta = torch.nn.Embedding(
            num_embeddings=self.n_users, embedding_dim=self.embedding_size
        )

        # storage variables for full sort evaluation acceleration
        self.restore_user_e = None
        self.restore_item_e = None
    def calc_eo2(self,sensitive, pred):
            # Map original escs to new groups
            disadv_indices1 = torch.nonzero(sensitive == 0).squeeze()
            disadv_indices2= torch.nonzero(sensitive == 1).squeeze()
            mid_indices1 = torch.nonzero(sensitive == 2).squeeze()
            mid_indices2= torch.nonzero(sensitive == 3).squeeze()
            adv_indices1 = torch.nonzero(sensitive== 4).squeeze()
            adv_indices2 = torch.nonzero(sensitive == 5).squeeze()

            # Use indices to get corresponding pred values
            tpr_disadv1 = torch.mean(pred[disadv_indices1])
            tpr_disadv2 = torch.mean(pred[disadv_indices2])
            tpr_mid1= torch.mean(pred[mid_indices1])
            tpr_mid2 = torch.mean(pred[mid_indices2])
            tpr_adv1 = torch.mean(pred[adv_indices1])
            tpr_adv2 = torch.mean(pred[adv_indices2])

            # Calculate Equal Opportunity
            EO = torch.std(torch.stack([tpr_disadv1,tpr_disadv2, tpr_mid1,tpr_mid2, tpr_adv1,tpr_adv2]))
            return EO

    def mlp_layers(self, layer_dims, activations, dropouts):
        mlp_modules = []
        for i, (d_in, d_out) in enumerate(zip(layer_dims[:-1], layer_dims[1:])):
            mlp_modules.append(nn.Linear(d_in, d_out))
            mlp_modules.append(activation_layer(activations[i]))
            if i != len(layer_dims[:-1]) - 1:
                mlp_modules.append(nn.Dropout(p=dropouts[i]))
        return nn.Sequential(*mlp_modules)

    def get_rating_matrix(self, dataset):
        history_item_id, history_item_value, _ = dataset.history_item_matrix()

        # Following lines construct tensor of shape [B,n_items] using the tensor of shape [B,H]
        col_indices = history_item_id.flatten()
        row_indices = torch.arange(self.n_users).repeat_interleave(
            history_item_id.shape[1], dim=0
        )
        rating_matrix = torch.zeros(1).repeat(self.n_users, self.n_items)
        rating_matrix.index_put_(
            (row_indices, col_indices), history_item_value.flatten()
        )
        return rating_matrix.to(self.device)

    def get_all_weights(self):
        h_encode = self.encoder(self.rating_matrix)
        return h_encode
    def get_user_embedding(self, user):
        r"""Get a batch of user embedding tensor according to input user's id.

        Args:
            user (torch.LongTensor): The input tensor that contains user's id, shape: [batch_size, ]

        Returns:
            torch.FloatTensor: The embedding tensor of a batch of user, shape: [batch_size, embedding_size]
        """
        return self.user_embedding(user)

    def get_item_embedding(self, item):
        r"""Get a batch of item embedding tensor according to input item's id.

        Args:
            item (torch.LongTensor): The input tensor that contains item's id, shape: [batch_size, ]

        Returns:
            torch.FloatTensor: The embedding tensor of a batch of item, shape: [batch_size, embedding_size]
        """
        return self.item_embedding(item)

    def forward(self, user, item):
        sensitive_feature = self.fisced(self.sensitive).to('cuda:0')
        sensitive_feature = sensitive_feature.expand(-1, 64)
        sensitive_feature = self.mlp_sensitive(sensitive_feature).to('cuda:0')[user]
        user_e = self.get_user_embedding(user)
        item_e = self.get_item_embedding(item)
        # 确保 sensitive_feature 的形状与 user_all_embeddings 匹配
        sensitive_feature = sensitive_feature.expand_as(user_e)
        #用户公平特征就是用户ID和敏感特征的嵌入
        Uf_features = self.mlp_combine(torch.cat([user_e, sensitive_feature ], dim=-1))
        #敏感特征的直接影响就是敏感特征输入
        #使得 ud_feature捕捉更多更复杂的信息
        Ud_features = self.mlp_sensitive_dense(sensitive_feature).to('cuda:0')
        #𝑼𝑑 可以学习到与敏感属性相关的信息。这使得 𝑼𝑑 能够更好地编码与 敏感属性 相关的特征。
        Uf_reverse_sensitive = self.mlp_sensitive_reverse(Uf_features).to('cuda:0')
        #We first send 𝑼𝑑 to an MLP to predict sensitive attributes, so that 𝑼𝑑 can be better learned to represent sensitive attributes.we send 𝑼𝑓 to the same MLP to predict the counterfactual sensitive attributes.
        Ud_reverse_sensitive = self.mlp_sensitive_reverse(Ud_features).to('cuda:0')
        criterion = nn.CrossEntropyLoss()
        loss_Uf_reverse = -torch.mean(torch.sum(Uf_reverse_sensitive * torch.log(Uf_reverse_sensitive + 1e-8), dim=1))
        loss_Ud_reverse = criterion(Ud_reverse_sensitive, self.sensitive[user])

        reverse_loss = loss_Uf_reverse + loss_Ud_reverse
        sensitive = torch.squeeze(self.sensitive[user], dim=-1)
        Uf = torch.squeeze(Uf_features, dim=-1).to('cuda:0')
        Ud = torch.squeeze(Ud_features, dim=-1).to('cuda:0')
        Uf = torch.sigmoid(Uf)
        Ud = torch.sigmoid(Ud)
        indices = torch.arange(self.n_users, dtype=torch.long).to('cuda:0')[user]  # 确保索引是 Tensor
        alpha = torch.squeeze(torch.sigmoid(self.alpha(indices)), -1)
        user_all_embeddings = (1-alpha) * Uf + alpha * Ud
        con_theta = torch.mean(self.user_embedding.weight.data, dim=0)
        con_theta = con_theta.expand(sensitive.size(0), -1)
        con_sensitive = torch.mean(self.fisced.weight.data, dim=0)
        con_sensitive = con_sensitive.expand(self.sensitive.size(0), -1)
        con_sensitive_expanded = con_sensitive.expand(-1, 64)
        con_sensitive = self.mlp_sensitive(con_sensitive_expanded)[user]
        #we use the mean representation of all student representations to realize 𝒖∗, and use the mean representation of corresponding sensitive attributes to calculate 𝑼 ∗ 𝑑
        con_Uf = torch.squeeze(self.mlp_combine(torch.cat([con_theta, con_sensitive], dim=-1)), dim=-1)
        con_Uf = torch.sigmoid(con_Uf)
        #con_theta = torch.sigmoid((1-alpha) * con_Uf + alpha * Ud)
        con_theta = (1-alpha) * con_Uf +alpha * Ud
        beta = torch.squeeze(torch.sigmoid(self.beta(indices)), -1)
        debias_theta = user_all_embeddings-self.beta_weight*beta * con_theta
        return debias_theta, item_e,Uf,Ud,sensitive,reverse_loss

    def calculate_loss(self, interaction):
        user = interaction[self.USER_ID]
        pos_item = interaction[self.ITEM_ID]
        neg_item = interaction[self.NEG_ITEM_ID]
        user_e,pos_e,Uf_user_embeding,Ud_user_embeding,sensitive,reverse_loss  = self.forward(user, pos_item)
        neg_e = self.get_item_embedding(neg_item)
        pos_item_score, neg_item_score = torch.mul(user_e, pos_e).sum(dim=1), torch.mul(user_e, neg_e).sum(dim=1)
        pos_item_score_Uf, neg_item_score_Uf = torch.mul(Uf_user_embeding, pos_e).sum( dim=1), torch.mul(Uf_user_embeding, neg_e).sum(dim=1)
        pos_item_score_Ud, neg_item_score_Ud = torch.mul(Ud_user_embeding, pos_e).sum(dim=1), torch.mul(Ud_user_embeding, neg_e).sum(dim=1)
        #流行度表示学习
        usr_ci_emb = self.local_pred(user_e)
        pos_ci_emb = self.local_pred(pos_e)
        neg_ci_emb = self.local_pred(neg_e)
        pos_ci_local = self.f(torch.mul(usr_ci_emb, pos_ci_emb).sum(1))
        neg_ci_local = self.f(torch.mul(usr_ci_emb, neg_ci_emb).sum(1))
        pos_ci_global = self.global_pred(pos_e)
        neg_ci_global = self.global_pred(neg_e)
        # pos_ci_item_global = self.global_item_pred(pos_e)
        # neg_ci_item_global = self.global_item_pred(neg_e)
        #pos_scores = pos_item_score
        #neg_scores = neg_item_score
        pos_scores = pos_item_score*pos_ci_local* pos_ci_global
        neg_scores = neg_item_score*neg_ci_local* neg_ci_global
        local_reg_loss = (self.reg_loss_fn(pos_ci_local, self.local_pop[user.cpu(), pos_item.cpu()].to(self.device)) +
                          self.reg_loss_fn(neg_ci_local, self.local_pop[user.cpu(), neg_item.cpu()].to(self.device))) / 2
        global_reg_loss = (self.reg_loss_fn(pos_ci_global, self.global_pop[pos_item.cpu()].to(self.device)) +
                           self.reg_loss_fn(neg_ci_global, self.global_pop[neg_item.cpu()].to(self.device))) / 2
        # global_item_reg_loss=(self.reg_loss_fn(pos_ci_item_global, self.global_item_pop[pos_item.cpu()].to(self.device)) +
        #               self.reg_loss_fn(neg_ci_item_global, self.global_item_pop[neg_item.cpu()].to(self.device))) / 2
        linreg_loss = self.a*local_reg_loss+self.b*global_reg_loss
        loss = self.loss(pos_item_score, neg_item_score)
        loss_uf= self.loss(pos_item_score_Uf, neg_item_score_Ud)
        loss_ud = self.loss(pos_item_score_Ud, neg_item_score_Ud)
        loss = loss + loss_uf + loss_ud
        pred_f,pred_d= torch.matmul(Uf_user_embeding, pos_e.transpose(0, 1)), torch.matmul(Ud_user_embeding, pos_e.transpose(0, 1))
        sensitive=interaction.interaction['age']
        theta_eo_loss = self.calc_eo2(sensitive, pred_f)
        Ud_eo_loss = self.calc_eo2(sensitive, pred_d)
        loss=loss+self.eo_weight*theta_eo_loss+self.ud_eo_loss*Ud_eo_loss + linreg_loss * self.reg_coe
        return loss

    def predict(self, interaction):
        user = interaction[self.USER_ID]
        item = interaction[self.ITEM_ID]
        user_e, item_e,Uf_user_embeding,Ud_user_embeding,sensitive,reverse_loss = self.forward(user, item)
        scores = torch.mul(user_e, item_e).sum(dim=1)
        user_ci_emb = self.local_pred(user_e)
        item_ci_emb = self.local_pred(item_e)
        pred_local = self.f(torch.matmul(user_ci_emb, item_ci_emb.T))
        pred_global = self.global_pred(item_e).expand(scores.shape)
        real_local = self.local_pop[user.cpu()].to(self.device)
        real_global = self.global_pop.expand(scores.shape).to(self.device)
        scores = scores* pred_local*pred_global-(self.gamma * real_local+self.beta2 * real_global)
        return torch.mul(user_e, item_e).sum(dim=1)

    def full_sort_predict(self, interaction):
        user = interaction[self.USER_ID]
        user_e = self.get_user_embedding(user)
        all_item_e = self.item_embedding.weight
        score = torch.matmul(user_e, all_item_e.transpose(0, 1))
        #加上反事实推断
        user_ci_emb = self.local_pred(user_e)
        item_ci_emb = self.local_pred(all_item_e)
        pred_local = self.f(torch.matmul(user_ci_emb, item_ci_emb.T))
        pred_global = self.global_pred(all_item_e).expand(score.shape)
        # pred_item_global= self.global_item_pred(all_item_e).expand(score.shape)
        real_local = self.local_pop[user.cpu()].to(self.device)
        real_global = self.global_pop.expand(score.shape).to(self.device)
        # real_item_global= self.global_item_pop.expand(score.shape).to(self.device)
        score = score* pred_local*pred_global-(self.gamma * real_local+self.beta2 * real_global)
        #score = score* (pred_local*pred_global*pred_item_global)-(self.gamma * real_local + self.beta2 * real_global+self.d*real_item_global)
        return score.view(-1)
    def full_sort_predict2(self, interaction):
        user = interaction[self.USER_ID]
        user_e = self.get_user_embedding(user)
        all_item_e = self.item_embedding.weight
        score = torch.matmul(user_e, all_item_e.transpose(0, 1))
        return score.view(-1)