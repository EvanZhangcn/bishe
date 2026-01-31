import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
from collections import Counter
import torch.nn.functional as F
from utils import *
from .loss import BPRLoss
from recbole.model.abstract_recommender import GeneralRecommender
from recbole.model.init import xavier_uniform_initialization
from recbole.model.layers import activation_layer
from recbole.model.loss import EmbLoss
from recbole.utils import InputType
#| LightGCN | 16       | -8      | 64       | -512    | 32       | -128    |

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

    def __init__(self, config, dataset,sim_users=None,gamma=2,beta =-1*0.3,a=1,b=1,c=1,d=1,datasetname='book'):
        super(LightGCN, self).__init__(config, dataset)
        #ppac的参数
        self.gamma = gamma
        self.beta = beta
        #流行度损失函数的权重
        self.a = a
        self.b = b
        self.c = c
        self.d = d
        self.data_name = datasetname
        #self.ablation = config['ablation']
        self.congfig=config
        self.num_items = len(dataset.item_counter)
        #提供商反事实预测
        # load dataset info
        self.interaction_matrix = dataset.inter_matrix(form="coo").astype(np.float32)
        item_provider =  pd.Series(dataset.item_feat.interaction['publisher'].numpy())
        self.user_provider_matrix=user_provider_interaction(self.interaction_matrix , item_provider)
        #计算提供商流行度
        self.global_nov,self.global_pop_provider= compute_novelty_popularity(self.user_provider_matrix)
        self.local_nov,self.local_pop_provider= compute_local_nov_pop(self.data_name ,sim_users,self.interaction_matrix)
        #计算项目流行度
        self.global_item_nov,self.global_item_pop = compute_novelty_popularity(self.interaction_matrix)
        #归一化操作
        #对每个提供商的流行度在全体提供商中进行标准化
        self.global_pop = F.normalize(self.global_pop_provider.float(), dim=0)
        #对每个项目的流行度在全体项目中进行标准化
        self.global_item_pop = F.normalize(self.global_item_pop.float(), dim=0)
        #沿着维度1进行归一化，对每个用户
        self.local_pop = F.normalize(self.local_pop_provider.float(), dim=1)
        self.reg_coe = 0.0001
        self.f = nn.Sigmoid()
        self.reg_loss_fn = nn.MSELoss()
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

        self.local_pred = nn.Sequential(
            nn.Linear(self.latent_dim, self.latent_dim * 2),
            nn.ReLU(),
            nn.Linear(self.latent_dim * 2, self.latent_dim)
        )
        self.global_pred = nn.Sequential(
            nn.Linear(self.latent_dim, self.latent_dim * 2),
            nn.ReLU(),
            nn.Linear(self.latent_dim * 2, 1),
            nn.Sigmoid(),
            nn.Flatten(start_dim=0)

        )
        self.global_item_pred = nn.Sequential(
            nn.Linear(self.latent_dim, self.latent_dim * 2),
            nn.ReLU(),
            nn.Linear(self.latent_dim * 2, 1),
            nn.Sigmoid(),
            nn.Flatten(start_dim=0)
        )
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
            #从forward中获得用户和项目embeding
            user_all_embeddings, item_all_embeddings = self.forward()
            u_embeddings = user_all_embeddings[user]
            pos_embeddings = item_all_embeddings[pos_item]
            neg_embeddings = item_all_embeddings[neg_item]

            # calculate BPR Loss
            pos_scores = torch.mul(u_embeddings, pos_embeddings).sum(dim=1)
            neg_scores = torch.mul(u_embeddings, neg_embeddings).sum(dim=1)

            #流行度表示学习
            usr_ci_emb = self.local_pred(u_embeddings)
            pos_ci_emb = self.local_pred(pos_embeddings)
            neg_ci_emb = self.local_pred(neg_embeddings)

            pos_ci_local = self.f(torch.mul(usr_ci_emb, pos_ci_emb).sum(1))
            neg_ci_local = self.f(torch.mul(usr_ci_emb, neg_ci_emb).sum(1))
            pos_ci_global = self.global_pred(pos_embeddings)
            neg_ci_global = self.global_pred(neg_embeddings)

            pos_ci_item_global = self.global_item_pred(pos_embeddings)
            neg_ci_item_global = self.global_item_pred(neg_embeddings)

            pos_scores = pos_scores * (pos_ci_local * pos_ci_global* pos_ci_item_global)
            neg_scores = neg_scores * (neg_ci_local * neg_ci_global* neg_ci_item_global)
            # weighted preference learning
            self.fairness_weight.to(self.device)
            ipw = (self.fairness_weight[user.cpu(), pos_item.cpu()]).to(self.device)
            mf_loss = self.mf_loss(pos_scores, neg_scores, ipw)
            #流行度损失
            local_reg_loss = (self.reg_loss_fn(pos_ci_local, self.local_pop[user.cpu(), pos_item.cpu()].to(self.device)) +
                              self.reg_loss_fn(neg_ci_local, self.local_pop[user.cpu(), neg_item.cpu()].to(self.device))) / 2
            global_reg_loss = (self.reg_loss_fn(pos_ci_global, self.global_pop[pos_item.cpu()].to(self.device)) +
                           self.reg_loss_fn(neg_ci_global, self.global_pop[neg_item.cpu()].to(self.device))) / 2
            global_item_reg_loss=(self.reg_loss_fn(pos_ci_item_global, self.global_item_pop[pos_item.cpu()].to(self.device)) +
                                  self.reg_loss_fn(neg_ci_item_global, self.global_item_pop[neg_item.cpu()].to(self.device))) / 2
            #感觉这里应该价格权重吧
            linreg_loss = self.a*local_reg_loss + self.b*global_reg_loss+ self.c*global_item_reg_loss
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

            loss = mf_loss + self.reg_weight * reg_loss+linreg_loss * self.reg_coe
            return loss
        else:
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
            #流行度表示学习
            usr_ci_emb = self.local_pred(u_embeddings)
            pos_ci_emb = self.local_pred(pos_embeddings)
            neg_ci_emb = self.local_pred(neg_embeddings)
            pos_ci_local = self.f(torch.mul(usr_ci_emb, pos_ci_emb).sum(1))
            neg_ci_local = self.f(torch.mul(usr_ci_emb, neg_ci_emb).sum(1))
            pos_ci_global = self.global_pred(pos_embeddings)
            neg_ci_global = self.global_pred(neg_embeddings)
            pos_ci_item_global = self.global_item_pred(pos_embeddings)
            neg_ci_item_global = self.global_item_pred(neg_embeddings)

            pos_scores = pos_scores * (pos_ci_local * pos_ci_global* pos_ci_item_global)
            neg_scores = neg_scores * (neg_ci_local * neg_ci_global* neg_ci_item_global)

            mf_loss = self.mf_loss(pos_scores, neg_scores)

            local_reg_loss = (self.reg_loss_fn(pos_ci_local, self.local_pop[user.cpu(), pos_item.cpu()].to(self.device)) +
                              self.reg_loss_fn(neg_ci_local, self.local_pop[user.cpu(), neg_item.cpu()].to(self.device))) / 2
            global_reg_loss = (self.reg_loss_fn(pos_ci_global, self.global_pop[pos_item.cpu()].to(self.device)) +
                               self.reg_loss_fn(neg_ci_global, self.global_pop[neg_item.cpu()].to(self.device))) / 2
            global_item_reg_loss=(self.reg_loss_fn(pos_ci_item_global, self.global_item_pop[pos_item.cpu()].to(self.device)) +
                                  self.reg_loss_fn(neg_ci_item_global, self.global_item_pop[neg_item.cpu()].to(self.device))) / 2
            #感觉这里应该价格权重吧
            linreg_loss = self.a*local_reg_loss + self.b*global_reg_loss+ self.c*global_item_reg_loss
            #linreg_loss = local_reg_loss + global_reg_loss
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

            #loss = mf_loss+self.reg_weight * reg_loss
            loss = mf_loss + self.reg_weight * reg_loss+linreg_loss * self.reg_coe
            print('loss'+str(loss))
            print('mf_loss'+str(mf_loss))
            print('reg_loss'+str(self.reg_weight * reg_loss))
            print('linreg_loss'+str(linreg_loss))
            #loss = mf_loss + self.reg_weight * reg_loss
            #print('mf损失',mf_loss)
            #print('mf+正则化损失',mf_loss + self.reg_weight * reg_loss)
            #print('流行度回归损失',linreg_loss * self.reg_coe)
            # 在损失计算后释放GPU内存
            #torch.cuda.empty_cache()
            return loss
    #在这加反事实推断
    def predict(self, interaction):
        user = interaction[self.USER_ID]
        item = interaction[self.ITEM_ID]

        user_all_embeddings, item_all_embeddings = self.forward()

        u_embeddings = user_all_embeddings[user]
        i_embeddings = item_all_embeddings[item]
        scores = torch.mul(u_embeddings, i_embeddings).sum(dim=1)
        #加上反事实推断
        user_ci_emb = self.local_pred(u_embeddings)
        item_ci_emb = self.local_pred(i_embeddings)

        pred_local = self.f(torch.matmul(user_ci_emb, item_ci_emb.T))
        pred_global = self.global_pred(i_embeddings).expand(scores.shape)
        pred_item_global= self.global_item_pred(i_embeddings).expand(scores.shape)
        #scores = scores * (pair_local * pair_global) - self.gamma * (pair_local + pair_global)

        real_local = self.local_pop[user.cpu()].to(self.device)
        real_global = self.global_pop.expand(scores.shape).to(self.device)
        real_item_global= self.global_item_pop.expand(scores.shape).to(self.device)
        #这里需要修改
        scores = scores* (pred_local*pred_global*pred_item_global)-(self.gamma * real_local * self.beta * real_global*self.d*real_item_global)
        #scores = scores* (pred_local+pred_global+pred_item_global)-(self.gamma * (real_local + real_global+
        #scores = (scores* (pred_local+pred_global+pred_item_global)-(self.gamma * real_local )+scores*(pred_local+pred_global+pred_item_global)+scores* (pred_local+pred_global+pred_item_global)-self.d-real_item_global)/3
        return scores

    # def full_sort_predict(self, interaction):
    #     user = interaction[self.USER_ID]
    #     if self.restore_user_e is None or self.restore_item_e is None:
    #         #如果为空，获得用户和项目嵌入 存储起来
    #         self.restore_user_e, self.restore_item_e = self.forward()
    #     # get user embedding from storage variable
    #     u_embeddings = self.restore_user_e[user]
    #
    #     # dot with all item embedding to accelerate
    #     scores = torch.matmul(u_embeddings, self.restore_item_e.transpose(0, 1))
    #
    #     return scores.view(-1)
    def full_sort_predict(self, interaction):
        user = interaction[self.USER_ID]
        #item = interaction[self.ITEM_ID]
        if self.restore_user_e is None or self.restore_item_e is None:
            #如果为空，获得用户和项目嵌入 存储起来
            self.restore_user_e, self.restore_item_e = self.forward()
        # get user embedding from storage variable
        u_embeddings = self.restore_user_e[user]
        i_embeddings = self.restore_item_e
        # dot with all item embedding to accelerate
        scores = torch.matmul(u_embeddings, self.restore_item_e.transpose(0, 1))
        #加上反事实推断
        user_ci_emb = self.local_pred(u_embeddings)
        item_ci_emb = self.local_pred(i_embeddings)

        pred_local = self.f(torch.matmul(user_ci_emb, item_ci_emb.T))
        pred_global = self.global_pred(i_embeddings).expand(scores.shape)
        pred_item_global= self.global_item_pred(i_embeddings).expand(scores.shape)
        #scores = scores * (pair_local * pair_global) - self.gamma * (pair_local + pair_global)

        real_local = self.local_pop[user.cpu()].to(self.device)
        real_global = self.global_pop.expand(scores.shape).to(self.device)
        real_item_global= self.global_item_pop.expand(scores.shape).to(self.device)
        #这里需要修改
        scores = scores* (pred_local*pred_global*pred_item_global)-(self.gamma * real_local *self.beta * real_global*self.d*real_item_global)

        return scores.view(-1)