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


class BPR(GeneralRecommender):
    r"""BPR is a basic matrix factorization model that be trained in the pairwise way."""

    input_type = InputType.PAIRWISE

    def __init__(self, config, dataset,sim_users,usrprf_embeds,itemprf_embeds,age,dataset_index=1,sensitive_name='age'):
        super(BPR, self).__init__(config, dataset)

        # load parameters info
        self.embedding_size = config["embedding_size"]
        # define layers and loss
        self.user_embedding = nn.Embedding(self.n_users, self.embedding_size)
        self.item_embedding = nn.Embedding(self.n_items, self.embedding_size)

        self.loss = BPRLoss()
        self.other_parameter()

        # parameters initialization
        self.apply(xavier_normal_initialization)
        #DP模块-yuyi-超参数
        self.kd_temperature = 0.01
        self.kd_weight=1.0e-2
        # semantic-embeddings
        self.usrprf_embeds = torch.tensor(usrprf_embeds).float().cuda()
        self.mlp = nn.Sequential(
            nn.Linear(self.usrprf_embeds.shape[1], (self.usrprf_embeds.shape[1] + self.embedding_size ) // 2),
            nn.LeakyReLU(),
            nn.Linear((self.usrprf_embeds.shape[1] + self.embedding_size ) // 2, self.embedding_size )
        )
        self.itmprf_embeds = torch.tensor(itemprf_embeds).float().cuda()
        self.mlp_i = nn.Sequential(
            nn.Linear(self.itmprf_embeds.shape[1], (self.itmprf_embeds.shape[1] + self.embedding_size ) // 2),
            nn.LeakyReLU(),
            nn.Linear((self.itmprf_embeds.shape[1] + self.embedding_size ) // 2, self.embedding_size )
        )

        #获取敏感属性
        self.dataset_index = dataset_index
        self.sensitive_name = sensitive_name
        self.sensitive=torch.tensor(age)
        #self.sensitive=dataset.user_feat.age
        #将sensitive转化为tensor.int64
        self.sensitive = self.sensitive.to(torch.int64).to('cuda:0') # Convert to int64 tensor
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
    def cal_infonce_loss(self,embeds1, embeds2, all_embeds2, temp=1.0):
        normed_embeds1 = embeds1 / (torch.sqrt(1e-8 + embeds1.square().sum(-1, keepdim=True)))
        normed_embeds2 = embeds2 / (torch.sqrt(1e-8 + embeds2.square().sum(-1, keepdim=True)))
        normed_all_embeds2 = all_embeds2 / torch.sqrt(1e-8 + all_embeds2.square().sum(-1, keepdim=True))
        nume_term = -(normed_embeds1 * normed_embeds2 / temp).sum(-1)
        deno_term = torch.log(torch.sum(torch.exp(normed_embeds1 @ normed_all_embeds2.T / temp), dim=-1))
        cl_loss = (nume_term + deno_term).sum()
        return cl_loss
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
            pos_item_score, neg_item_score = torch.mul(user_e, pos_e).sum(
                dim=1
            ), torch.mul(user_e, neg_e).sum(dim=1)
            #语义增强模块-loss
            usrprf_embeds = self.mlp(self.usrprf_embeds)
            itmprf_embeds = self.mlp_i(self.itmprf_embeds)
            ancprf_embeds=usrprf_embeds[user]
            posprf_embeds=itmprf_embeds[pos_item]
            negprf_embeds=itmprf_embeds[neg_item]
            kd_loss =self.cal_infonce_loss(user_e,ancprf_embeds, usrprf_embeds, self.kd_temperature)
            # kd_loss =self.cal_infonce_loss(user_e,ancprf_embeds, usrprf_embeds, self.kd_temperature)+ \
            #          self.cal_infonce_loss(pos_e, posprf_embeds, posprf_embeds, self.kd_temperature) + \
            #          self.cal_infonce_loss(neg_e , negprf_embeds, negprf_embeds, self.kd_temperature)
            kd_loss /= user_e.shape[0]
            kd_loss *= self.kd_weight
            loss = self.loss(pos_item_score, neg_item_score)+kd_loss
            print(loss)
            return loss

    def predict(self, interaction):
        user = interaction[self.USER_ID]
        item = interaction[self.ITEM_ID]
        user_e, item_e = self.forward(user, item)
        return torch.mul(user_e, item_e).sum(dim=1)

    def full_sort_predict(self, interaction):
        user = interaction[self.USER_ID]
        user_e = self.get_user_embedding(user)
        all_item_e = self.item_embedding.weight
        score = torch.matmul(user_e, all_item_e.transpose(0, 1))
        return score.view(-1)
