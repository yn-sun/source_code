import numpy as np

def mean_square_error(y_true, y_pred):
    square_error = (y_true - y_pred)**2
    return np.mean(square_error)


def Cal_BCE(y_true, y_pred):
    ce_loss = y_true*(np.log(y_pred)) + (1-y_true)*(np.log(1-y_pred))
    total_ce = np.sum(ce_loss)
    bce_loss = -total_ce / y_true.shape[0]
    return bce_loss

def CAL_MCE(y_true,y_pred):
    ce_loss = y_true*(np.log(y_pred))
    total_ce = np.sum(ce_loss)
    mce_loss = -total_ce / y_true.shape[0]
    return mce_loss

import torch
import torch.nn.functional as F

def info_nce_loss(anchor_features, positive_features, temperature):
    batch_size, feature_dim = anchor_features.shape

    # l2归一化
    anchor_normalized = F.normalize(anchor_features, dim=1)
    positive_normalized = F.normalize(positive_features, dim=1)

    # 计算锚点和正样本相似度，余弦相似度
    positive_logits = torch.einsum('nc,nc->n', [anchor_normalized, positive_normalized]).unsqueeze(1) / temperature
    # 计算锚点和负样本相似度，余弦相似度
    negative_logits = torch.einsum('nc,nc->n', [anchor_normalized, positive_normalized]) / temperature

    logits = torch.cat([positive_logits, negative_logits], dim=1)

    labels = torch.zeros(batch_size).to(dtype=torch.long).to(anchor_features.device)

    loss = F.cross_entropy(logits, labels)

    return loss


from math import sqrt
import torch
import torch.nn as nn

class SelfAttention(nn.Module):
    def __init__(self, dim_in, dim_k, dim_v):
        super(SelfAttention, self).__init__()
        self.dim_in = dim_in
        self.dim_k = dim_k
        self.dim_v = dim_v
        self.linear_q = nn.Linear(dim_in, dim_k, bias=False)
        self.linear_k = nn.Linear(dim_in, dim_k, bias=False)
        self.linear_v = nn.Linear(dim_in, dim_v, bias=False)
        self._norm_fact = 1 / sqrt(dim_k)

    def forward(self, x):
        batch, n, dim_in = x.shape

        q = self.linear_q(x)
        k = self.linear_k(x)
        v = self.linear_v(x)

        dist = torch.bmm(q, k.transpose(1,2)) * self._norm_fact
        dist = torch.softmax(dist, dim=-1)

        att = torch.bmm(dist,v)
        return att


import torch
import torch.nn as nn
import torch.nn.functional as F

class MulitiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super(MulitiHeadAttention, self).__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = self.embed_dim // self.num_heads

        self.q = nn.Linear(embed_dim, embed_dim)
        self.k = nn.Linear(embed_dim, embed_dim)
        self.v = nn.Linear(embed_dim, embed_dim)
        self.out = nn.Linear(embed_dim, embed_dim)


    def forward(self, x):
        batch_size, seq_len, embed_dim = x.size()

        q = self.q(x)
        k = self.k(x)
        v = self.v(x)

        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1,2)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1,2)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1,2)

        scores = torch.matmul(q, k.transpose(-2,-1)) / (self.head_dim ** 0.5)
        attn_weights = F.softmax(scores, dim=-1)
        att_out = torch.matmul(attn_weights,v)

        att_out = att_out.transpose(1,2).contiguous().view(batch_size, seq_len, embed_dim)
        out = self.out(att_out)
        return out



class ScaledDotProductAttention(nn.Module):
    def __init__(self, scale):
        super(ScaledDotProductAttention, self).__init__()
        self.scale = scale
        self.softmax = nn.Softmax(dim=2)

    def forward(self, q, k, v, mask=None):
        score = torch.bmm(q, k.transpose(1,2))
        score = score / self.scale

        if mask is not None:
            score = score.masked_fill(mask, -np.inf)

        attn = self.softmax(score)
        output = torch.bmm(attn, v)
        return output

import torch
import torch.nn as nn

class CrossAttention(nn.Module):
    def __init__(self, input_dim_a, input_dim_b, hidden_dim):
        super(CrossAttention, self).__init__()

        self.linear_a = nn.Linear(input_dim_a, hidden_dim)
        self.linear_b = nn.Linear(input_dim_b, hidden_dim)

    def forward(self, input_a, input_b):
        mapped_a = self.linear_a(input_a)
        mapped_b = self.linear_b(input_b)
        y = mapped_b.transpose(1,2)

        scores = torch.matmul(mapped_a, mapped_b.transpose(1,2))
        attention_a = torch.softmax(scores,dim=-1)
        attention_b = torch.softmax(scores.transpose(1,2),dim=-1)

        output_a = torch.matmul(attention_b,input_b)
        output_b = torch.matmul(attention_a.transpose(1,2),input_a)

        return output_a,output_b




class Layernormalization(nn.Module):
    def __init__(self, hidden_dim, eps=1e-6):
        super(Layernormalization, self).__init__()

        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(hidden_dim))
        self.beta = nn.Parameter(torch.zeros(hidden_dim))

    def forward(self,x):
        Batch_size, seq_len, C = x.shape

        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True)

        out = (x-mean) / (std+self.eps)
        out = out*self.gamma +self.beta
        return out
