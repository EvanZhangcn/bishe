r"""
BPR
################################################
Reference:
    Steffen Rendle et al. "BPR: Bayesian Personalized Ranking from Implicit Feedback." in UAI 2009.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from utils import *
import numpy as np
from collections import Counter
from .loss import BPRLoss

from recbole.model.abstract_recommender import GeneralRecommender
from recbole.model.init import xavier_normal_initialization
from recbole.model.layers import activation_layer
from recbole.utils import InputType


class BPR(GeneralRecommender):
    r"""BPR is a basic matrix factorization model that be trained in the pairwise way."""

    input_type = InputType.PAIRWISE

    def __init__(self, config, dataset,sim_users,usrprf_embeds,itemprf_embeds,age,dataset_index=1,datasetname='book',sensitive_name='age'):
        super(BPR, self).__init__(config, dataset)
        #ppac的参数
        self.gamma =-100#0.05 0.1 0.2 0.3 0.4 0.5
        self.beta2= 0#-0.03 -0.3 -0.1 -0.5 -0.6 -0.8 0.5 0.8 1
        self.d =10#这是item_pop的参数
        #流行度损失函数的权重
        self.a = 1
        self.b = 1
        self.c = 1
        self.data_name = datasetname
        self.num_items = len(dataset.item_counter)
        # load dataset info
        self.interaction_matrix = dataset.inter_matrix(form="coo").astype(np.float32)
        #item_provider = pd.Series(dataset.item_feat.interaction['publisher'].numpy())
        if datasetname=='beer':
            item_provider = pd.Series(dataset.item_feat.interaction['brewer_id'].numpy())
        if datasetname=='brand':
            item_provider = pd.Series(dataset.item_feat.interaction['brand'].numpy())
        if datasetname=='book':
            item_provider = pd.Series(dataset.item_feat.interaction['publisher'].numpy())
        self.user_provider_matrix=user_provider_interaction(self.interaction_matrix , item_provider)
        self.dataset_index = dataset_index
        self.sensitive_name = sensitive_name
        self.sensitive=torch.tensor(age)
        #dataset.user_feat.age=self.sensitive
        #self.sensitive=dataset.user_feat.age
        #将sensitive转化为tensor.int64
        self.sensitive = self.sensitive.to(torch.int64).to('cuda:0') # Convert to int64 tensor
        #ppac_个性化流行度
        self.local_nov,self.local_pop= compute_local_nov_pop_ppac(self.data_name,sim_users,self.interaction_matrix)
        #计算项目流行度
        self.global_item_nov,self.global_item_pop = compute_novelty_popularity(self.interaction_matrix)
        #归一化操作
        #对每个项目的流行度在全体项目中进行标准化
        self.global_item_pop = F.normalize(self.global_item_pop.float(), dim=0).to(self.device)
        #沿着维度1进行归一化，对每个用户
        self.local_pop = F.normalize(self.local_pop.float(), dim=1).to(self.device)
        self.f = nn.Sigmoid()
        self.reg_loss_fn = nn.MSELoss()
        #provider_total_weight
        self.reg_coe=1
        # load parameters info
        self.embedding_size = config["embedding_size"]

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
        )

        #提供商流行度预测器
        self.global_item_pred = nn.Sequential(
            nn.Linear(self.embedding_size, self.embedding_size * 2),
            nn.ReLU(),
            nn.Linear(self.embedding_size* 2, 1),
            nn.Sigmoid(),
            nn.Flatten(start_dim=0)
       )#项目流行度预测器
    def cal_infonce_loss(self,embeds1, embeds2, all_embeds2, temp=1.0):
        normed_embeds1 = embeds1 / (torch.sqrt(1e-8 + embeds1.square().sum(-1, keepdim=True)))
        normed_embeds2 = embeds2 / (torch.sqrt(1e-8 + embeds2.square().sum(-1, keepdim=True)))
        normed_all_embeds2 = all_embeds2 / torch.sqrt(1e-8 + all_embeds2.square().sum(-1, keepdim=True))
        nume_term = -(normed_embeds1 * normed_embeds2 / temp).sum(-1)
        deno_term = torch.log(torch.sum(torch.exp(normed_embeds1 @ normed_all_embeds2.T / temp), dim=-1))
        cl_loss = (nume_term + deno_term).sum()
        return cl_loss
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
        user_e = self.get_user_embedding(user)
        item_e = self.get_item_embedding(item)
        return user_e, item_e

    def calculate_loss(self, interaction):
            user = interaction[self.USER_ID]
            pos_item = interaction[self.ITEM_ID]
            neg_item = interaction[self.NEG_ITEM_ID]
            user_e, pos_e = self.forward(user, pos_item)
            neg_e = self.get_item_embedding(neg_item)
            pos_item_score, neg_item_score = torch.mul(user_e, pos_e).sum(dim=1), torch.mul(user_e, neg_e).sum(dim=1)
            #流行度表示学习
            usr_ci_emb = self.local_pred(user_e)
            pos_ci_emb = self.local_pred(pos_e)
            neg_ci_emb = self.local_pred(neg_e)
            pos_ci_local = self.f(torch.mul(usr_ci_emb, pos_ci_emb).sum(1))
            neg_ci_local = self.f(torch.mul(usr_ci_emb, neg_ci_emb).sum(1))
            pos_ci_item_global = self.global_item_pred(pos_e)
            neg_ci_item_global = self.global_item_pred(neg_e)
            pos_scores = pos_item_score *pos_ci_local * pos_ci_item_global
            neg_scores = neg_item_score *neg_ci_local * neg_ci_item_global
            loss1 = self.loss(pos_scores, neg_scores)
            local_reg_loss = (self.reg_loss_fn(pos_ci_local, self.local_pop[user.cpu(), pos_item.cpu()].to(self.device)) +
                              self.reg_loss_fn(neg_ci_local, self.local_pop[user.cpu(), neg_item.cpu()].to(self.device))) / 2

            global_item_reg_loss=(self.reg_loss_fn(pos_ci_item_global, self.global_item_pop[pos_item.cpu()].to(self.device)) +
                          self.reg_loss_fn(neg_ci_item_global, self.global_item_pop[neg_item.cpu()].to(self.device))) / 2
            linreg_loss = self.a*local_reg_loss+ self.c*global_item_reg_loss
            loss=loss1 + linreg_loss * self.reg_coe
            print(loss1)
            print(linreg_loss * self.reg_coe)
            print(loss)
            return loss

    def predict(self, interaction):
        user = interaction[self.USER_ID]
        item = interaction[self.ITEM_ID]
        user_e, item_e = self.forward(user, item)
        scores = torch.mul(user_e, item_e).sum(dim=1)
        #加上反事实推断
        user_ci_emb = self.local_pred(user_e)
        item_ci_emb = self.local_pred(item_e)
        pred_local = self.f(torch.matmul(user_ci_emb, item_ci_emb.T))
        pred_item_global= self.global_item_pred(item_e).expand(scores.shape)
        real_local = self.local_pop[user.cpu()].to(self.device)
        real_item_global= self.global_item_pop.expand(scores.shape).to(self.device)
        scores = scores* (pred_local*pred_item_global)-(self.gamma * real_local+self.d*real_item_global)
        return scores

    def full_sort_predict(self, interaction):
        user = interaction[self.USER_ID]
        user_e = self.get_user_embedding(user)
        all_item_e = self.item_embedding.weight
        score = torch.matmul(user_e, all_item_e.transpose(0, 1))
        #加上反事实推断
        user_ci_emb = self.local_pred(user_e)
        item_ci_emb = self.local_pred(all_item_e)
        pred_local = self.f(torch.matmul(user_ci_emb, item_ci_emb.T))
        pred_item_global= self.global_item_pred(all_item_e).expand(score.shape)
        real_local = self.local_pop[user.cpu()].to(self.device)
        real_item_global= self.global_item_pop.expand(score.shape).to(self.device)
        score = score* (pred_local*pred_item_global)-(self.gamma * real_local +self.d*real_item_global)
        return score.view(-1)
