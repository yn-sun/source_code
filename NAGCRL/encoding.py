import dgl
import torch
import torch.nn as nn
import torch.nn.functional as F
import itertools
import numpy as np
import scipy.sparse as sp
# from dgl.nn import SAGEConv
from torch.nn import init

import dgl.function as fn
from dgl.nn import GATConv, SAGEConv, GraphConv


class GAT(nn.Module):
    def __init__(self,
                 g,
                 num_layers,
                 in_dim,
                 num_hidden,
                 num_classes,
                 heads,
                 activation=F.elu,
                 feat_drop=0,
                 attn_drop=0.5,
                 negative_slope=0.2,
                 residual=False):
        super(GAT, self).__init__()
        residual = False
        self.g = g
        self.num_layers = num_layers
        self.gat_layers = nn.ModuleList()
        self.activation = activation
        self.gat_layers.append(GATConv(
            in_dim, num_hidden, heads[0],
            feat_drop, attn_drop, negative_slope, False, self.activation))
        for l in range(1, num_layers):
            self.gat_layers.append(GATConv(
                num_hidden * heads[l-1], num_hidden, heads[l],
                feat_drop, attn_drop, negative_slope, residual, self.activation))
        self.gat_layers.append(GATConv(
            num_hidden * heads[-2], num_classes, heads[-1],
            feat_drop, attn_drop, negative_slope, residual, None))

        self.W1 = nn.Linear(5, num_hidden)
    def forward(self, g, inputs):
        h = inputs
        out = [self.W1(inputs)]
        for l in range(self.num_layers):
            h = self.gat_layers[l](g, h).flatten(1)
            out.append(h)
        logits = self.gat_layers[-1](g, h).mean(1)
        out.append(logits)
        x_out = 0
        for item in out:
            x_out += item
        return x_out



g =[[0, 1, 1, 1, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 1],
            [0, 0, 0, 0, 0, 0, 1],
            [0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 0, 1],
            [0, 0, 0, 0, 0, 0, 1],
            [0, 0, 0, 0, 0, 0, 0]]
input = [[1, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 1, 0, 0]]

g = torch.tensor(g)
input = torch.tensor(input)

gat = GAT(g,num_layers=3,in_dim=7,num_hidden=3,num_classes=5,heads=([1] * 3) + [1])

encoder = gat(g,input)
print(encoder)