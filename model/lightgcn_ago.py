import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
from collections import Counter
import torch.nn.functional as F

from .loss import BPRLoss
from recbole.model.abstract_recommender import GeneralRecommender
from recbole.model.init import xavier_uniform_initialization
from recbole.model.layers import activation_layer
from recbole.model.loss import EmbLoss
from recbole.utils import InputType
import pickle
import os
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

# semantic embeddings
# usrprf_embeds_path = "D:/study/Ada2Fair-main/llm_atributes/usr_emb_np.pkl"
# with open(usrprf_embeds_path, 'rb') as f:
#     usrprf_embeds = pickle.load(f)
# itemprf_embeds_path = "D:/study/Ada2Fair-main/llm_atributes/item_emb_np.pkl"
# with open(itemprf_embeds_path , 'rb') as f:
#     itemprf_embeds = pickle.load(f)
#GeneralRecommender用于实现通用的推荐系统模型，GeneralRecommender 提供了一些基本的功能和结构，供具体的推荐模型继承和实现
class LightGCN(GeneralRecommender):
    r"""LightGCN is a GCN-based recommender model.

    LightGCN includes only the most essential component in GCN — neighborhood aggregation — for
    collaborative filtering. Specifically, LightGCN learns user and item embeddings by linearly
    propagating them on the user-item interaction graph, and uses the weighted sum of the embeddings
    learned at all layers as the final embedding.

    We implement the model following the original author with a pairwise training mode.
    """

    input_type = InputType.PAIRWISE

    def __init__(self, config, dataset,sim_users,usrprf_embeds,itemprf_embeds,sensitive,datasetname='brand',dataset_index=1,sensitive_name='age'):
        super(LightGCN, self).__init__(config, dataset)

        # load dataset info
        self.interaction_matrix = dataset.inter_matrix(form="coo").astype(np.float32)

        # load parameters info
        self.latent_dim = config[
            "embedding_size"
        ]  # int type:the embedding size of lightGCN
        self.n_layers = config["n_layers"]  # int type:the layer num of lightGCN
        #获取正则化权重防止过拟合和
        self.reg_weight = config[
            "reg_weight"
        ]  # float32 type: the weight decay for l2 normalization
        self.require_pow = config["require_pow"]
        self.alpha = config["alpha"]
        self.fairness_type = config["fairness_type"]
        self.fairness_weight = None
        #yuyi-超参数
        self.kd_temperature = 0.2
        self.kd_weight=1.0e-2
        #如果fairness——type不是None将考虑公平性指标
        if self.fairness_type is not None:
            self.dropout_prob = config["dropout_prob"]
            self.encoder_layers = config["encoder_layers"]
            self.encoder_activations = config["encoder_activations"]
            #获取解码器的相关参数
            self.decoder_layers_acc = config["decoder_layers_acc"]
            self.decoder_activations_acc = config["decoder_activations_acc"]
            #处理提供商端公平的参数
            self.decoder_layers_pfair = config["decoder_layers_pfair"]
            self.decoder_activations_pfair = config["decoder_activations_pfair"]
            #处理用户端公平性的参数
            self.decoder_layers_ufair = config["decoder_layers_ufair"]
            self.decoder_activations_ufair = config["decoder_activations_ufair"]
            #得到评分矩阵

            self.rating_matrix = self.get_rating_matrix(dataset)
            #编码器的构造
            #定义输入层维度和隐藏层维度和输出层维度；指定每层的激活函数
            self.encoder = self.mlp_layers(
                [self.n_items] + self.encoder_layers + [self.n_items],
                self.encoder_activations,
                [self.dropout_prob] * (len(self.encoder_layers) + 1),
            )
            #解码器分别为提供商端和客户端构建解码器
            self.decoder_pfair = self.mlp_layers(
                [self.n_items] + self.decoder_layers_pfair,
                self.decoder_activations_pfair,
                [self.dropout_prob] * len(self.decoder_layers_pfair),
            )
            self.decoder_ufair = self.mlp_layers(
                [self.n_items] + self.decoder_layers_ufair,
                self.decoder_activations_ufair,
                [self.dropout_prob] * len(self.decoder_layers_ufair),
            )
            self.loss_func = torch.nn.MSELoss(reduction="sum")

        # define layers and loss
        self.user_embedding = torch.nn.Embedding(
            num_embeddings=self.n_users, embedding_dim=self.latent_dim
        )
        self.item_embedding = torch.nn.Embedding(
            num_embeddings=self.n_items, embedding_dim=self.latent_dim
        )
        self.mf_loss = BPRLoss()
        self.reg_loss = EmbLoss()

        # storage variables for full sort evaluation acceleration
        self.restore_user_e = None
        self.restore_item_e = None

        # generate intermediate data
        self.norm_adj_matrix = self.get_norm_adj_mat().to(self.device)

        # parameters initialization
        self.apply(xavier_uniform_initialization)
        self.other_parameter_name = ["restore_user_e", "restore_item_e"]
        # semantic-embeddings
        self.usrprf_embeds = torch.tensor(usrprf_embeds).float().cuda()
        self.mlp = nn.Sequential(
            nn.Linear(self.usrprf_embeds.shape[1], (self.usrprf_embeds.shape[1] + self.latent_dim) // 2),
            nn.LeakyReLU(),
            nn.Linear((self.usrprf_embeds.shape[1] + self.latent_dim) // 2, self.latent_dim)
        )
        self.itmprf_embeds = torch.tensor(itemprf_embeds).float().cuda()
        self.mlp_i = nn.Sequential(
            nn.Linear(self.itmprf_embeds.shape[1], (self.itmprf_embeds.shape[1] + self.latent_dim) // 2),
            nn.LeakyReLU(),
            nn.Linear((self.itmprf_embeds.shape[1] + self.latent_dim) // 2, self.latent_dim)
        )




    #构造一个多层感知机网络 它有多个连接层，激活函数和Dropout组成
    #
    def mlp_layers(self, layer_dims, activations, dropouts):
        mlp_modules = []
        for i, (d_in, d_out) in enumerate(zip(layer_dims[:-1], layer_dims[1:])):
            mlp_modules.append(nn.Linear(d_in, d_out))
            mlp_modules.append(activation_layer(activations[i]))
            if i != len(layer_dims[:-1]) - 1:
                mlp_modules.append(nn.Dropout(p=dropouts[i]))
        return nn.Sequential(*mlp_modules)

    def get_rating_matrix(self, dataset):
        #通过用户得到对应的项目
        history_item_id, history_item_value, _ = dataset.history_item_matrix()

        # Following lines construct tensor of shape [B,n_items] using the tensor of shape [B,H]
        col_indices = history_item_id.flatten()
        #col_indices = torch.tensor([2, 3, 0, 1, 1, -1])
        row_indices = torch.arange(self.n_users).repeat_interleave(
            history_item_id.shape[1], dim=0
        )
        #row_indices = torch.tensor([0, 0, 1, 1, 2, 2])
        rating_matrix = torch.zeros(1).repeat(self.n_users, self.n_items)
        #rating_matrix 是大小为 [n_users, n_items] 的零矩阵，存储所有用户对项目的交互评分
        rating_matrix.index_put_(
            (row_indices, col_indices), history_item_value.flatten()
        )
        #index_put_ 使用 row_indices 和 col_indices 将交互评分 history_item_value.flatten() 放入矩阵相应位置。
        return rating_matrix.to(self.device)

    def get_all_weights(self):
        h_encode = self.encoder(self.rating_matrix)
        return h_encode

    def weight_loss(self, interaction):
        # Stage I: two-sided fairness aware weight generation
        #{
    #'user_id': torch.tensor([1, 2, 3, 4]),
    #'item_id': torch.tensor([101, 102, 103, 104]),
    #'rating': torch.tensor([5, 4, 3, 2]),
   # 'timestamp': torch.tensor([1625097600, 1625097660, 1625097720, 1625097780])
#}
        user = interaction[self.USER_ID]
        #初始是NOne
        provider_fairness, user_fairness = self.fairness_weight
        rating_matrix = self.rating_matrix[user]
        #hu=Tanh(W1xu+b1) wu=sigma(W2hu+b2)
        h_encode = self.encoder(rating_matrix)
        h_encode = h_encode * rating_matrix
        #这里是解码器的作用
        h_encode_pfair = self.decoder_pfair(h_encode)
        h_encode_ufair = self.decoder_ufair(h_encode)

        # loss for provider-side fairness
        # 提供商的权重 乘以交互矩阵 放到这个权重训练矩阵中进行训练
        target_pfair = self.decoder_pfair(
            (
                (provider_fairness.unsqueeze(dim=0).repeat(user.size(0), 1))
                * rating_matrix
            ).float()
        )
        loss_pfair = self.loss_func(h_encode_pfair, target_pfair)

        # loss for customer-side fairness
        target_ufair = self.decoder_ufair(
            (
                (
                    user_fairness[user]
                    .unsqueeze(dim=1)
                    .repeat(1, provider_fairness.size(0))
                )
                * rating_matrix
            ).float()
        )
        loss_ufair = self.loss_func(h_encode_ufair, target_ufair)

        return loss_pfair * (1 - self.alpha), loss_ufair * self.alpha

    def get_norm_adj_mat(self):
        r"""Get the normalized interaction matrix of users and items.

        Construct the square matrix from the training data and normalize it
        using the laplace matrix.

        .. math::
            A_{hat} = D^{-0.5} \times A \times D^{-0.5}

        Returns:
            Sparse tensor of the normalized interaction matrix.
        """
        # build adj matrix
        A = sp.dok_matrix(
            (self.n_users + self.n_items, self.n_users + self.n_items), dtype=np.float32
        )
        inter_M = self.interaction_matrix
        inter_M_t = self.interaction_matrix.transpose()
        data_dict = dict(
            zip(zip(inter_M.row, inter_M.col + self.n_users), [1] * inter_M.nnz)
        )
        data_dict.update(
            dict(
                zip(
                    zip(inter_M_t.row + self.n_users, inter_M_t.col),
                    [1] * inter_M_t.nnz,
                )
            )
        )
        A._update(data_dict)
        # norm adj matrix
        sumArr = (A > 0).sum(axis=1)
        # add epsilon to avoid divide by zero Warning
        diag = np.array(sumArr.flatten())[0] + 1e-7
        diag = np.power(diag, -0.5)
        D = sp.diags(diag)
        L = D * A * D
        # covert norm_adj matrix to tensor
        L = sp.coo_matrix(L)
        row = L.row
        col = L.col
        i = torch.LongTensor(np.array([row, col]))
        data = torch.FloatTensor(L.data)
        SparseL = torch.sparse.FloatTensor(i, data, torch.Size(L.shape))
        return SparseL

    def get_ego_embeddings(self):
        r"""Get the embedding of users and items and combine to an embedding matrix.

        Returns:
            Tensor of the embedding matrix. Shape of [n_items+n_users, embedding_dim]
        """
        user_embeddings = self.user_embedding.weight
        item_embeddings = self.item_embedding.weight
        ego_embeddings = torch.cat([user_embeddings, item_embeddings], dim=0)
        return ego_embeddings

    def cal_infonce_loss(self,embeds1, embeds2, all_embeds2, temp=1.0):
        normed_embeds1 = embeds1 / (torch.sqrt(1e-8 + embeds1.square().sum(-1, keepdim=True)))
        normed_embeds2 = embeds2 / (torch.sqrt(1e-8 + embeds2.square().sum(-1, keepdim=True)))
        normed_all_embeds2 = all_embeds2 / torch.sqrt(1e-8 + all_embeds2.square().sum(-1, keepdim=True))
        nume_term = -(normed_embeds1 * normed_embeds2 / temp).sum(-1)
        deno_term = torch.log(torch.sum(torch.exp(normed_embeds1 @ normed_all_embeds2.T / temp), dim=-1))
        cl_loss = (nume_term + deno_term).sum()
        return cl_loss

    def forward(self):
        all_embeddings = self.get_ego_embeddings()
        embeddings_list = [all_embeddings]

        for layer_idx in range(self.n_layers):
            all_embeddings = torch.sparse.mm(self.norm_adj_matrix, all_embeddings)
            embeddings_list.append(all_embeddings)
        lightgcn_all_embeddings = torch.stack(embeddings_list, dim=1)
        lightgcn_all_embeddings = torch.mean(lightgcn_all_embeddings, dim=1)

        user_all_embeddings, item_all_embeddings = torch.split(
            lightgcn_all_embeddings, [self.n_users, self.n_items]
        )
        return user_all_embeddings, item_all_embeddings

    def calculate_loss(self, interaction):
        # clear the storage variable when training
        if self.restore_user_e is not None or self.restore_item_e is not None:
            self.restore_user_e, self.restore_item_e = None, None
        if self.fairness_weight is not None:
            user = interaction[self.USER_ID]
            pos_item = interaction[self.ITEM_ID]
            neg_item = interaction[self.NEG_ITEM_ID]
            user_all_embeddings, item_all_embeddings = self.forward()
            u_embeddings = user_all_embeddings[user]
            pos_embeddings = item_all_embeddings[pos_item]
            neg_embeddings = item_all_embeddings[neg_item]

            # calculate BPR Loss
            pos_scores = torch.mul(u_embeddings, pos_embeddings).sum(dim=1)
            neg_scores = torch.mul(u_embeddings, neg_embeddings).sum(dim=1)

            # weighted preference learning
            self.fairness_weight.to(self.device)
            ipw = (self.fairness_weight[user.cpu(), pos_item.cpu()]).to(self.device)
            mf_loss = self.mf_loss(pos_scores, neg_scores, ipw)

            # calculate BPR Loss
            u_ego_embeddings = self.user_embedding(user)
            pos_ego_embeddings = self.item_embedding(pos_item)
            neg_ego_embeddings = self.item_embedding(neg_item)

            reg_loss = self.reg_loss(
                u_ego_embeddings,
                pos_ego_embeddings,
                neg_ego_embeddings,
                require_pow=self.require_pow,
            )

            loss = mf_loss + self.reg_weight * reg_loss
            return loss
        else:
            user = interaction[self.USER_ID]
            pos_item = interaction[self.ITEM_ID]
            neg_item = interaction[self.NEG_ITEM_ID]
            user_all_embeddings, item_all_embeddings = self.forward()
            u_embeddings = user_all_embeddings[user]
            pos_embeddings = item_all_embeddings[pos_item]
            neg_embeddings = item_all_embeddings[neg_item]

            usrprf_embeds = self.mlp(self.usrprf_embeds)
            itmprf_embeds = self.mlp_i(self.itmprf_embeds)
            ancprf_embeds=usrprf_embeds[user]
            posprf_embeds=itmprf_embeds[pos_item]
            negprf_embeds=itmprf_embeds[neg_item]
            kd_loss =self.cal_infonce_loss(u_embeddings,ancprf_embeds, usrprf_embeds, self.kd_temperature)+ \
                     self.cal_infonce_loss(pos_embeddings, posprf_embeds, posprf_embeds, self.kd_temperature) + \
                     self.cal_infonce_loss(neg_embeddings, negprf_embeds, negprf_embeds, self.kd_temperature)
            kd_loss /= u_embeddings.shape[0]
            kd_loss *= self.kd_weight
            # calculate BPR Loss
            pos_scores = torch.mul(u_embeddings, pos_embeddings).sum(dim=1)
            neg_scores = torch.mul(u_embeddings, neg_embeddings).sum(dim=1)
            mf_loss = self.mf_loss(pos_scores, neg_scores)

            # calculate BPR Loss
            u_ego_embeddings = self.user_embedding(user)
            pos_ego_embeddings = self.item_embedding(pos_item)
            neg_ego_embeddings = self.item_embedding(neg_item)

            reg_loss = self.reg_loss(
                u_ego_embeddings,
                pos_ego_embeddings,
                neg_ego_embeddings,
                require_pow=self.require_pow,
            )

            loss = mf_loss + self.reg_weight * reg_loss+ kd_loss
            return loss
    #在这加反事实推断
    def predict(self, interaction):
        user = interaction[self.USER_ID]
        item = interaction[self.ITEM_ID]

        user_all_embeddings, item_all_embeddings = self.forward()

        u_embeddings = user_all_embeddings[user]
        i_embeddings = item_all_embeddings[item]
        scores = torch.mul(u_embeddings, i_embeddings).sum(dim=1)
        return scores

    def full_sort_predict(self, interaction):
        user = interaction[self.USER_ID]
        #item = interaction[self.ITEM_ID]
        if self.restore_user_e is None or self.restore_item_e is None:
            #如果为空，获得用户和项目嵌入 存储起来
            self.restore_user_e, self.restore_item_e = self.forward()
        # get user embedding from storage variable
        u_embeddings = self.restore_user_e[user]
        # dot with all item embedding to accelerate
        scores = torch.matmul(u_embeddings, self.restore_item_e.transpose(0, 1))
        #scores = self._mask_predict(scores,item )
        return scores.view(-1)
