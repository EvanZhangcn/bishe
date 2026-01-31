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
import json
import pickle
import os
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

#这里注意 之后用LLM生成sensitive之后要注意修改这个文件！！！！！
with open('dataset/dataset_info.json', 'r', encoding='utf-8') as file:
    dataset_info = json.load(file)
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

    def __init__(self, config, dataset,sim_users,usrprf_embeds,itemprf_embeds,sensitive,datasetname='book',dataset_index=1,sensitive_name='age'):
        super(LightGCN, self).__init__(config, dataset)
        #ppac的参数
        self.gamma = -0.2#0.05 0.1 0.2 0.3 0.4 0.5
        self.beta2= 1#-0.03 -0.3 -0.1 -0.5 -0.6 -0.8 0.5 0.8 1
        self.d = 0
        #流行度损失函数的权重
        self.a = 0.5
        self.b = 1
        self.c = 0
        self.data_name = datasetname
        #DP模块-yuyi-超参数
        self.kd_temperature = 0.2
        self.kd_weight=1.0e-1
        #DP模块Lrev
        self.reverse_weight=0.25
        #provider_total_weight
        self.reg_coe = 1
        #反事实解耦的forward beat权重
        self.beta_weight=0.5
        #敏感属性eo_weight
        self.eo_weight=0.5
        self.ud_eo_loss=0.5
        #获取敏感属性值
        self.dataset_index = dataset_index
        self.sensitive_name = sensitive_name
        #self.sensitive=dataset.user_feat.age
        self.sensitive=torch.tensor(sensitive)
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
        if self.sensitive_name == 'escs':
            self.mlp_sensitive_reverse = nn.Sequential(
                nn.Linear(64, self.hidden_size),
                nn.BatchNorm1d(self.hidden_size),
                nn.ReLU(),
                nn.Linear(self.hidden_size, self.hidden_size//2),
                nn.BatchNorm1d(self.hidden_size//2),
                nn.ReLU(),
                nn.Linear(self.hidden_size//2, 64),
                nn.BatchNorm1d(64)
        )
        else:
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
        self.congfig=config
        self.num_items = len(dataset.item_counter)
        # load dataset info
        self.interaction_matrix = dataset.inter_matrix(form="coo").astype(np.float32)
        item_provider =  pd.Series(dataset.item_feat.interaction['publisher'].numpy())
        self.user_provider_matrix=user_provider_interaction(self.interaction_matrix , item_provider)
        #计算提供商流行度
        self.global_nov,self.global_pop_provider= compute_novelty_popularity(self.user_provider_matrix)
        self.local_nov,self.local_pop_provider= compute_local_nov_pop(self.data_name,sim_users,self.interaction_matrix)
        #计算项目流行度
        self.global_item_nov,self.global_item_pop = compute_novelty_popularity(self.interaction_matrix)
        #归一化操作
        #对每个提供商的流行度在全体提供商中进行标准化
        self.global_pop = F.normalize(self.global_pop_provider.float(), dim=0)
        #对每个项目的流行度在全体项目中进行标准化
        self.global_item_pop = F.normalize(self.global_item_pop.float(), dim=0)
        #沿着维度1进行归一化，对每个用户
        self.local_pop = F.normalize(self.local_pop_provider.float(), dim=1)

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
        )#品牌效应预测器
        self.global_pred = nn.Sequential(
            nn.Linear(self.latent_dim, self.latent_dim * 2),
            nn.ReLU(),
            nn.Linear(self.latent_dim * 2, 1),
            nn.Sigmoid(),
            nn.Flatten(start_dim=0)

        )#提供商流行度预测器
        self.global_item_pred = nn.Sequential(
            nn.Linear(self.latent_dim, self.latent_dim * 2),
            nn.ReLU(),
            nn.Linear(self.latent_dim * 2, 1),
            nn.Sigmoid(),
            nn.Flatten(start_dim=0)
        )#项目流行度预测器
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
        #1.这是基于id的嵌入，这个和敏感特征 可以作为mlp_combine输入，这里的user_embeding相当于self.theta = nn.Embedding(self.user_num, 1)
        self.user_embedding = torch.nn.Embedding(
            num_embeddings=self.n_users, embedding_dim=self.latent_dim
        )
        self.item_embedding = torch.nn.Embedding(
            num_embeddings=self.n_items, embedding_dim=self.latent_dim
        )
        self.alpha = torch.nn.Embedding(
            num_embeddings=self.n_users, embedding_dim=self.latent_dim
        )
        self.beta = torch.nn.Embedding(
            num_embeddings=self.n_users, embedding_dim=self.latent_dim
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
    def calc_eo1(self,sensitive, pred):
        indices = torch.argsort(sensitive)#根据esec排序
        #print('index:', indices)

        n = len(indices)
        q1_index = int(n / 4)
        q3_index = int(3 * n / 4)

        # Extract indices for three groups
        disadv_indices = indices[:q1_index]
        mid_indices = indices[q1_index:q3_index]
        adv_indices = indices[q3_index:]
        #print(disadv_indices, mid_indices, adv_indices)

        # Use indices to get corresponding pred values
        tpr_disadv = torch.mean(pred[disadv_indices])
        tpr_mid = torch.mean(pred[mid_indices])
        tpr_adv = torch.mean(pred[adv_indices])

        #tpr_disadv, tpr_mid, tpr_adv = torch.tensor(tpr_disadv), torch.tensor(tpr_mid), torch.tensor(tpr_adv)
        #tpr_disadv, tpr_mid, tpr_adv = tpr_disadv.requires_grad_(), tpr_mid.requires_grad_(), tpr_adv.requires_grad_()
        ##print(pred[disadv_indices], pred[mid_indices], pred[adv_indices])
        EO = torch.std(torch.stack([tpr_disadv, tpr_mid, tpr_adv]))
        return EO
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
        if self.sensitive_name == 'escs':
            sensitive_feature = torch.unsqueeze(self.sensitive, 1).to('cuda:0')
        else:
            sensitive_feature = self.fisced(self.sensitive).to('cuda:0')
        #对敏感特征进行编码，准确的说是对敏感特征进行特征组合提取
        sensitive_feature = sensitive_feature.expand(-1, 64)
        sensitive_feature = self.mlp_sensitive(sensitive_feature).to('cuda:0')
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
        # 确保 sensitive_feature 的形状与 user_all_embeddings 匹配
        sensitive_feature = sensitive_feature.expand_as(user_all_embeddings)
        #用户公平特征就是用户ID和敏感特征的嵌入
        Uf_features = self.mlp_combine(torch.cat([user_all_embeddings, sensitive_feature ], dim=-1))
        #敏感特征的直接影响就是敏感特征输入
        #使得 ud_feature捕捉更多更复杂的信息
        Ud_features = self.mlp_sensitive_dense(sensitive_feature).to('cuda:0')
        #𝑼𝑑 可以学习到与敏感属性相关的信息。这使得 𝑼𝑑 能够更好地编码与 敏感属性 相关的特征。
        Uf_reverse_sensitive = self.mlp_sensitive_reverse(Uf_features).to('cuda:0')
        #We first send 𝑼𝑑 to an MLP to predict sensitive attributes, so that 𝑼𝑑 can be better learned to represent sensitive attributes.we send 𝑼𝑓 to the same MLP to predict the counterfactual sensitive attributes.
        Ud_reverse_sensitive = self.mlp_sensitive_reverse(Ud_features).to('cuda:0')
        if self.sensitive_name == 'escs':
            sensitive_mean = torch.tensor([dataset_info[self.dataset_index]['escs_mean']]).to('cuda:0')
        #将平均值扩展到与sensitive相同的批次大小，这样每个样本都有一个其对应的敏感特征的平均值，-1表示不改变其他维度的大小
            con_sensitive = sensitive_mean.expand(self.sensitive.size(0), -1)
            con_sensitive_expanded = con_sensitive.expand(-1, 64)
        #均方误差损失函数，用于计算预测和平均敏感损失之间的误差
            criterion = nn.MSELoss()
        #让Uf预测反事实敏感特征
            loss_Uf_reverse = criterion(Uf_reverse_sensitive,  con_sensitive_expanded )
            sensitive = torch.unsqueeze(self.sensitive, dim=-1).to('cuda:0')
            sensitive_expanded = sensitive.expand(-1, 64)
            loss_Ud_reverse = criterion(Ud_reverse_sensitive, sensitive_expanded)
        else:
            criterion = nn.CrossEntropyLoss()
            loss_Uf_reverse = -torch.mean(torch.sum(Uf_reverse_sensitive * torch.log(Uf_reverse_sensitive + 1e-8), dim=1))
            loss_Ud_reverse = criterion(Ud_reverse_sensitive, self.sensitive)

       #Lrev = L (SMLP(𝑼𝑑 ), 𝐴) + L (SMLP(𝑼𝑓 ), 𝐴∗)
        reverse_loss = loss_Uf_reverse + loss_Ud_reverse
        sensitive = torch.squeeze(self.sensitive, dim=-1)
       # sensitive = torch.squeeze(self.sensitive, dim=-1).to('cuda:0')
       # sensitive_expanded = sensitive.expand(-1, 64)
       #如果 Uf_features 的形状是 (batch_size, 1)，使用 squeeze 后，它的形状将变为 (batch_size,)。这通常是在去除不必要的维度时使用的操作
        Uf = torch.squeeze(Uf_features, dim=-1).to('cuda:0')
        Ud = torch.squeeze(Ud_features, dim=-1).to('cuda:0')
        Uf = torch.sigmoid(Uf)
        Ud = torch.sigmoid(Ud)
        indices = torch.arange(self.n_users, dtype=torch.long).to('cuda:0')  # 确保索引是 Tensor
        alpha = torch.squeeze(torch.sigmoid(self.alpha(indices)), -1)       # 查询所有用户嵌入
        #这个theta才是最终用户特征的theta
        user_all_embeddings = (1-alpha) * Uf + alpha * Ud
        #user_all_embeddings = (1-alpha) * Uf * alpha * Ud
        #将所有用户的嵌入向量进行平均
        con_theta = torch.mean(self.user_embedding.weight.data, dim=0)
        con_theta = con_theta.expand(sensitive.size(0), -1)
        if self.sensitive_name == 'escs':
            sensitive_mean = torch.tensor([dataset_info[self.dataset_index]['escs_mean']]).to('cuda:0')
            con_sensitive = sensitive_mean.expand(sensitive.size(0), -1)
        else:
            con_sensitive = torch.mean(self.fisced.weight.data, dim=0)
        con_sensitive = con_sensitive.expand(self.sensitive.size(0), -1)
        con_sensitive_expanded = con_sensitive.expand(-1, 64)
        #对敏感特征的平均值进行编码
        con_sensitive = self.mlp_sensitive(con_sensitive_expanded)
        #we use the mean representation of all student representations to realize 𝒖∗, and use the mean representation of corresponding sensitive attributes to calculate 𝑼 ∗ 𝑑
        con_Uf = torch.squeeze(self.mlp_combine(torch.cat([con_theta, con_sensitive], dim=-1)), dim=-1)
        con_Uf = torch.sigmoid(con_Uf)
        #con_theta = torch.sigmoid((1-alpha) * con_Uf + alpha * Ud)
        con_theta = (1-alpha) * con_Uf +alpha * Ud
        #con_theta = (1-alpha) * con_Uf *alpha * Ud
        #这部分 我先不设计
        # binary_outputs = [torch.squeeze(classifier(Uf_features)) for classifier in self.binary_classifiers]
        # binary_outputs = [torch.squeeze(classifier(Uf_features)) for classifier in self.binary_classifiers]
        # cls_losses = [nn.BCEWithLogitsLoss()(output, cls_label.float()) for output, cls_label in zip(binary_outputs, cls_labels)]
        # cls_loss = sum(cls_losses) / len(cls_losses)
        #最后得到的𝜽 𝑑 is used to realize the fairness-aware CD modeling.
        beta = torch.squeeze(torch.sigmoid(self.beta(indices)), -1)
        #print('beta'+beta)
        #print('alpha'+alpha)
        #debias_theta = torch.sigmoid(user_all_embeddings - beta * con_theta)
        debias_theta = user_all_embeddings-self.beta_weight*beta * con_theta
        return debias_theta, item_all_embeddings,Uf,Ud,sensitive,reverse_loss

    def calculate_loss(self, interaction):
        # clear the storage variable when training
        if self.restore_user_e is not None or self.restore_item_e is not None:
            self.restore_user_e, self.restore_item_e = None, None
        if self.fairness_weight is not None:
            user = interaction[self.USER_ID]
            pos_item = interaction[self.ITEM_ID]
            neg_item = interaction[self.NEG_ITEM_ID]
            user_all_embeddings, item_all_embeddings,Uf_user_embeding,Ud_user_embeding,sensitive,reverse_loss = self.forward()
            u_embeddings = user_all_embeddings[user]
            pos_embeddings = item_all_embeddings[pos_item]
            neg_embeddings = item_all_embeddings[neg_item]
            #语义增强模块-loss
            usrprf_embeds = self.mlp(self.usrprf_embeds)
            itmprf_embeds = self.mlp_i(self.itmprf_embeds)
            ancprf_embeds=usrprf_embeds[user]
            posprf_embeds=itmprf_embeds[pos_item]
            negprf_embeds=itmprf_embeds[neg_item]
            kd_loss =self.cal_infonce_loss(u_embeddings,ancprf_embeds, usrprf_embeds, self.kd_temperature)+ \
                     self.cal_infonce_loss(pos_embeddings, posprf_embeds, posprf_embeds, self.kd_temperature) + \
                     self.cal_infonce_loss(neg_embeddings, negprf_embeds, negprf_embeds, self.kd_temperature)
            #kd_loss =self.cal_infonce_loss(Uf_user_embeding,ancprf_embeds, usrprf_embeds, self.kd_temperature)
            kd_loss /= Uf_user_embeding.shape[0]
            kd_loss *= self.kd_weight
            # calculate BPR Loss
            pos_scores = torch.mul(u_embeddings, pos_embeddings).sum(dim=1)
            neg_scores = torch.mul(u_embeddings, neg_embeddings).sum(dim=1)
            Uf_pos_score_loss=torch.mul(Uf_user_embeding, pos_embeddings).sum(dim=1)
            Uf_neg_score_loss=torch.mul(Uf_user_embeding, neg_embeddings).sum(dim=1)
            Ud_pos_score_loss=torch.mul(Ud_user_embeding, pos_embeddings).sum(dim=1)
            Ud_neg_score_loss=torch.mul(Ud_user_embeding, neg_embeddings).sum(dim=1)

            # weighted preference learning
            self.fairness_weight.to(self.device)
            ipw = (self.fairness_weight[user.cpu(), pos_item.cpu()]).to(self.device)
            mf_loss = self.mf_loss(pos_scores, neg_scores, ipw)
            mf_loss_UF=self.mf_loss(Uf_pos_score_loss, Uf_neg_score_loss,ipw)
            mf_loss_UD=self.mf_loss(Ud_pos_score_loss, Ud_neg_score_loss,ipw)
            mf_loss=mf_loss + mf_loss_UF + mf_loss_UD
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
            theta_eo_loss = self.calc_eo1(sensitive, self.full_sort_predict(interaction))
            Ud_eo_loss = self.calc_eo1(sensitive, self.full_sort_predict(interaction))
            loss = mf_loss + self.reg_weight * reg_loss+0.1*theta_eo_loss+0.1*Ud_eo_loss+0.1*reverse_loss
            return loss
        else:
            user = interaction[self.USER_ID]
            pos_item = interaction[self.ITEM_ID]
            neg_item = interaction[self.NEG_ITEM_ID]
            user_all_embeddings, item_all_embeddings,Uf_user_embeding,Ud_user_embeding,sensitive,reverse_loss = self.forward()
            u_embeddings = user_all_embeddings[user]
            Uf_user_embeding=Uf_user_embeding[user]
            Ud_user_embeding=Ud_user_embeding[user]
            pos_embeddings = item_all_embeddings[pos_item]
            neg_embeddings = item_all_embeddings[neg_item]
            #语义增强模块-loss
            usrprf_embeds = self.mlp(self.usrprf_embeds)
            itmprf_embeds = self.mlp_i(self.itmprf_embeds)
            ancprf_embeds=usrprf_embeds[user]
            posprf_embeds=itmprf_embeds[pos_item]
            negprf_embeds=itmprf_embeds[neg_item]
            kd_loss =self.cal_infonce_loss(u_embeddings,ancprf_embeds, usrprf_embeds, self.kd_temperature)+ \
                     self.cal_infonce_loss(pos_embeddings, posprf_embeds, posprf_embeds, self.kd_temperature) + \
                     self.cal_infonce_loss(neg_embeddings, negprf_embeds, negprf_embeds, self.kd_temperature)
            # ancprf_embeds=usrprf_embeds[user]
            # kd_loss =self.cal_infonce_loss(Uf_user_embeding,ancprf_embeds, usrprf_embeds, self.kd_temperature)
            kd_loss /= Uf_user_embeding.shape[0]
            kd_loss *= self.kd_weight
            Uf_pos_score_loss=torch.mul(Uf_user_embeding, pos_embeddings).sum(dim=1)
            Uf_neg_score_loss=torch.mul(Uf_user_embeding, neg_embeddings).sum(dim=1)
            Ud_pos_score_loss=torch.mul(Ud_user_embeding, pos_embeddings).sum(dim=1)
            Ud_neg_score_loss=torch.mul(Ud_user_embeding, neg_embeddings).sum(dim=1)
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
            mf_loss_UF=self.mf_loss(Uf_pos_score_loss, Uf_neg_score_loss)
            mf_loss_UD=self.mf_loss(Ud_pos_score_loss, Ud_neg_score_loss)
            mf_loss=mf_loss + mf_loss_UF + mf_loss_UD
            #mf_loss=mf_loss + mf_loss_UF

            local_reg_loss = (self.reg_loss_fn(pos_ci_local, self.local_pop[user.cpu(), pos_item.cpu()].to(self.device)) +
                              self.reg_loss_fn(neg_ci_local, self.local_pop[user.cpu(), neg_item.cpu()].to(self.device))) / 2
            global_reg_loss = (self.reg_loss_fn(pos_ci_global, self.global_pop[pos_item.cpu()].to(self.device)) +
                               self.reg_loss_fn(neg_ci_global, self.global_pop[neg_item.cpu()].to(self.device))) / 2
            #global_item_reg_loss=(self.reg_loss_fn(pos_ci_item_global, self.global_item_pop[pos_item.cpu()].to(self.device)) +
            #                      self.reg_loss_fn(neg_ci_item_global, self.global_item_pop[neg_item.cpu()].to(self.device))) / 2
            #linreg_loss = self.a*local_reg_loss + self.b*global_reg_loss+ self.c*global_item_reg_loss
            linreg_loss = self.a*local_reg_loss + self.b*global_reg_loss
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
            pred_f,pred_d=self.full_sort_predict_2(interaction)
            sensitive=interaction.interaction['age']
            if self.sensitive_name == 'escs':
                theta_eo_loss = self.calc_eo1(sensitive, pred_f)
                Ud_eo_loss = self.calc_eo1(sensitive, pred_d)
            else:
                theta_eo_loss = self.calc_eo2(sensitive, pred_f)
                Ud_eo_loss = self.calc_eo2(sensitive, pred_d)
            #loss = mf_loss + self.reg_weight * reg_loss
            loss = mf_loss + self.reg_weight * reg_loss+self.eo_weight*theta_eo_loss+self.ud_eo_loss*Ud_eo_loss+self.reverse_weight*reverse_loss+linreg_loss * self.reg_coe+kd_loss
            print('mfloss'+str(mf_loss),'reg_loss'+str(self.reg_weight * reg_loss)+'theta_eo_loss'+str(theta_eo_loss))
            print('Ud_eo_loss'+str(Ud_eo_loss)+'reverse_loss'+str(reverse_loss)+"linreg_loss"+str(linreg_loss))
            print('kdloss'+str(kd_loss))
            print('loss'+str(loss))
            return loss
    #在这加反事实推断
    @classmethod
    def predict(self, interaction):
        user = interaction[self.USER_ID]
        item = interaction[self.ITEM_ID]

        user_all_embeddings, item_all_embeddings,Uf,Ud,sensitive,reverse_loss= self.forward()

        u_embeddings = user_all_embeddings[user]
        i_embeddings = item_all_embeddings[item]
        scores = torch.mul(u_embeddings, i_embeddings).sum(dim=1)
        #加上反事实推断
        user_ci_emb = self.local_pred(u_embeddings)
        item_ci_emb = self.local_pred(i_embeddings)

        pred_local = self.f(torch.matmul(user_ci_emb, item_ci_emb.T))
        pred_global = self.global_pred(i_embeddings).expand(scores.shape)
        pred_item_global= self.global_item_pred(i_embeddings).expand(scores.shape)
        real_local = self.local_pop[user.cpu()].to(self.device)
        real_global = self.global_pop.expand(scores.shape).to(self.device)
        real_item_global= self.global_item_pop.expand(scores.shape).to(self.device)
        scores = scores* (pred_local*pred_global*pred_item_global)-(self.gamma * real_local + self.beta2 * real_global+self.d*real_item_global)
        scores = scores* (pred_local*pred_global)-(self.gamma * real_local + self.beta2 * real_global)
        return scores

    def full_sort_predict(self, interaction):
        user = interaction[self.USER_ID]
        if self.restore_user_e is None or self.restore_item_e is None:
            #如果为空，获得用户和项目嵌入 存储起来
            self.restore_user_e, self.restore_item_e,self.restore_Uf,self.restore_Ud,self.restore_sensitive,self.restore_reverse_loss = self.forward()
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
        real_local = self.local_pop[user.cpu()].to(self.device)
        real_global = self.global_pop.expand(scores.shape).to(self.device)
        real_item_global= self.global_item_pop.expand(scores.shape).to(self.device)
        #scores = scores* (pred_local*pred_global*pred_item_global)-(self.gamma * real_local *self.beta2* real_global*self.d*real_item_global)
        #scores = scores* (pred_local*pred_global*pred_item_global)-(self.gamma * real_local + self.beta2* real_global+self.d*real_item_global)
        scores = scores* (pred_local*pred_global)-(self.gamma * real_local *self.beta2* real_global)
        return scores
        #return scores.view(-1)
    def full_sort_predict_2(self, interaction):
        user = interaction[self.USER_ID]
        if self.restore_user_e is None or self.restore_item_e is None:
        #如果为空，获得用户和项目嵌入 存储起来
            self.restore_user_e, self.restore_item_e,self.restore_Uf,self.restore_Ud,self.restore_sensitive,self.restore_reverse_loss = self.forward()
         # get user embedding from storage variable
            u_embeddings = self.restore_user_e[user]
            u_embeddings_d = self.restore_Ud[user]
        i_embeddings = self.restore_item_e
    # dot with all item embedding to accelerate
        scores_f = torch.matmul(u_embeddings, self.restore_item_e.transpose(0, 1))
        scores_d = torch.matmul(u_embeddings_d, self.restore_item_e.transpose(0, 1))

        #加上反事实推断
        user_ci_emb = self.local_pred(u_embeddings)
        item_ci_emb = self.local_pred(i_embeddings)
        pred_local = self.f(torch.matmul(user_ci_emb, item_ci_emb.T))
        pred_global_f = self.global_pred(i_embeddings).expand(scores_f.shape)
        pred_item_global_f= self.global_item_pred(i_embeddings).expand(scores_f.shape)
        real_local = self.local_pop[user.cpu()].to(self.device)
        real_global_f = self.global_pop.expand(scores_f.shape).to(self.device)
        real_item_global_f= self.global_item_pop.expand(scores_f.shape).to(self.device)
        scores_f= scores_f* (pred_local*pred_global_f)-(self.gamma * real_local *self.beta2* real_global_f)
        #scores_f= scores_f* (pred_local*pred_global_f*pred_item_global_f)-(self.gamma * real_local *self.beta2* real_global_f*self.d*real_item_global_f)
        #scores_f= scores_f* (pred_local*pred_global_f*pred_item_global_f)-(self.gamma * real_local + self.beta2* real_global_f+self.d*real_item_global_f)
        #加上反事实推断
        user_ci_emb = self.local_pred(u_embeddings)
        item_ci_emb = self.local_pred(i_embeddings)
        pred_local = self.f(torch.matmul(user_ci_emb, item_ci_emb.T))
        pred_global_d = self.global_pred(i_embeddings).expand(scores_d.shape)
        pred_item_global_d= self.global_item_pred(i_embeddings).expand(scores_d.shape)
        real_local = self.local_pop[user.cpu()].to(self.device)
        real_global_d= self.global_pop.expand(scores_d.shape).to(self.device)
        real_item_global_d= self.global_item_pop.expand(scores_d.shape).to(self.device)
        scores_d= scores_d* (pred_local*pred_global_d)-(self.gamma * real_local * self.beta2* real_global_d)
        #scores_d= scores_d* (pred_local*pred_global_d*pred_item_global_d)-(self.gamma * real_local * self.beta2* real_global_d*self.d*real_item_global_d)
        #scores_d= scores_d* (pred_local*pred_global_d*pred_item_global_d)-(self.gamma * real_local + self.beta2* real_global_d+self.d*real_item_global_d)

        return scores_f,scores_d
    #return scores.view(-1)