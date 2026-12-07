import sys

data = sys.stdin.read().split()

T = int(data[0])
index = 1


def Mex(nums):
    mex = 0
    sorted_nums = sorted(nums)

    for i in range(len(nums)):
        if mex < sorted_nums[i]:
            mex = mex
        else:
            mex += 1
    return mex


for i in range(T):
    ans = 0
    n, k, x = map(int, data[1:1 + 3])

    nums = list(map(int, data[4:4 + n]))

    mex = Mex(nums)
    minchage = mex * k

    for i in range(len(nums)):
        nums = nums[1:]
        temp_mex = k * Mex(nums)
        minchage = min(minchage, x + temp_mex)

    print(minchage)





import sys

data = sys.stdin.read().split()
num = int(data[0])
query = int(data[1])
nums = list(map(int,data[2:2+num]))
output = []
index = num+2
for i in range(query):
    x = int(data[index+i*3])
    op = data[index+1+i*3]
    k = int(data[index+2+i*3])

    if op == 'L':
        new_index = x - k - 1
    else:
        new_index = x + k - 1

    new_index = new_index % num

    output.append(str(nums[new_index]))



sys.stdout.write("\n".join(output) + "\n")




import sys
data = sys.stdin.read().split()

n = int(data[0])

matrix = []

for i in range(n):
    temp = list(map(int, data[1:1+n]))
    matrix.append(temp)



output = 0
sys.stdout.write("\n".join(output) + "\n")

for step in range(2,n+1):
    num = 0
    for i in range(len(matrix)):
        for j in range(len(matrix[0])):
            total = 0
            for add in range(step):
                total += matrix[i][j]
                total += matrix[i+add][j]
                total += matrix[i][j+add]
                total += matrix[i+add][j + add]
            if total == step / 2:
                num += 1
    sys.stdout.write("\n".join(num) + "\n")



import sys
data = sys.stdin.read().split()
import heapq

n = int(data[0])

nums = list(map(int, data[1:1+n]))

heapq.heapify(nums)
total_cost = 0

while len(nums) > 1:
    a = heapq.heappop(nums)
    b = heapq.heappop(nums)
    cost = max(a,b)
    total_cost += cost
    heapq.heappush(nums, max(a,b))

print(total_cost)



import sys
data = sys.stdin.read().split()
import math

T = int(data[0])

for t in range(T):
    a = int(data[1+t*2])
    b = int(data[2+t*2])

    total_area = a + b*4
    root = int(math.sqrt(total_area))

    if root * root != total_area:
        print("NO")
        continue

    max_blocks = (root // 2) ** 2
    if b <= max_blocks:
        print("YES")
    else:
        print("NO")



nums = list(map(int, data[1:1+n]))


import sys
data = sys.stdin.read().split()
from collections import Counter

n = int(data[0])
str_in = data[1]
ans = 0

for i in range(1,n):
    cntr1 = str_in[0:i].count('r')
    cnte1 = str_in[0:i].count('e')
    cntd1 = str_in[0:i].count('d')

    cntr2 = str_in[i+1,n].count('r')
    cnte2 = str_in[i+1,n].count('e')
    cntd2 = str_in[i+1,n].count('d')

    if cntr1 > cnte1 > cntd1 and cntr2 > cnte2 > cntd2:
        ans += 1

print(ans)







import sys
data = sys.stdin.read().split()
from functools import cache


n = int(data[0])
nums = list(map(int, list(data[1])))
ans = 0

@cache
def dfs(i:int,preval:int)->int:
    if i == 0:
        return 0

    min_ops = float('inf')
    for step in range(3):
        new_val = (nums[i] + step) % 3
        if new_val != preval:
            ops = step + dfs(i+1, new_val)
            min_ops = min(min_ops,ops)
    return min_ops


ans = dfs(0,-1)
print(ans)


import torch
import torch.nn.functional as F

def info_ncs_loss(anchor_features, positive_features, temperature):
    batch_size, feature_dim = anchor_features.shape

    anchor_normalization = F.normalize(anchor_features, dim=1)
    positive_normalization = F.normalize(positive_features, dim=1)

    positive_logits = torch.einsum('nc,nc->n',[anchor_normalization,positive_normalization]).unsqueeze(1) / temperature
    negative_logits = torch.einsum('nc,nc->n', [anchor_normalization,positive_normalization]) / temperature

    logits = torch.concat([positive_logits,negative_logits],dim=1)
    labels = torch.zeros(batch_size).to(dtype=torch.long).to(anchor_features.device)

    loss = F.cross_entropy(logits,labels)
    return loss

import sys

data = sys.stdin.read().split()

N = int(data[0])
M = int(data[1])
K = int(data[2])

if N == 0 or M == 0 or K < N or K <= 0:
    print(0)
else:
    for maxx in range(M,0,-1):
        total = maxx
        for i in range(1,K):
            total += max(maxx-i,0)
        for i in range(1,N-K+1):
            total += max(maxx -i,0)
        if total <= M:
            print(maxx)
            break

import sys
str = sys.stdin.read().split()

n = len(str)
if len(str) == set(str):
    print('false')

doubled = str + str
trimmed = doubled[1:2*n-1]
pos = trimmed.find(str)
if pos != -1 and pos < n:
    print(str[:pos+1])
print('false')



import sys
n = int(sys.stdin.read())
m = 2 * n
ans = []
path = [''] * m

def dfs(i,open):
    if i == m:
        ans.append(''.join(path))
        return ans

    if open < n:
        path[i] = '('
        dfs(i+1, open + 1)
    if i-open < open:
        path[i] = ')'
        dfs(i+1, open)

dfs(0,0)
ans.sort()
ans = ','.join(ans)
print(ans)

import sys
data = sys.stdin.read().split()
n = int(data[0])
m = int(data[1])
relate = []
for i in range(m):
    relate.append([int(data[2+2*i]),int(data[3+2*i])])

res = []
find = []
for j in range(m):
    find.append(relate[j][0])

find = sorted(find)

for i in range(n):
    if i == find[i]:
        continue
    else:
        res.append(i)

if res:
    print(' '.join(ans))
else:
    print('None')


import sys
data = sys.stdin.read().split()
p = list(map(int, data[:-1]))
hour = int(data[-1])

p_max = max(p)
length = len(p)
ans = float('inf')

def can_finish(piles, H, k):
    hours = 0
    for pile in piles:
        hours += math.ceil(pile/k)
    return hours <= H

left = 1
right = p_max
ans = right
while left <= right:
    mid = (left+right) // 2
    if can_finish(p,hour,mid):
        ans = mid
        right = mid - 1
    else:
        left = mid + 1

print(ans)

import sys
data = sys.stdin.read()
from collections import deque

t = int(data)
t = abs(t)

queue = deque()
queue.append((0,0))
visited = set()

while queue:
    pos, step = queue.popleft()
    if pos == t:
        print(step)
        break

    next_step = step + 1
    for next_pos in [pos + next_step, pos - next_step]:
        if (next_pos, next_step) not in visited:
            visited.add((next_pos,next_step))
            queue.append((next_pos,next_step))
else:
    print(-1)


def delete(s):
    res = ""
    seen = set()
    for char in s:
        if char not in seen:
            res += char
            seen.add(char)
    return res

t = int(input())
while t > 0:
    t -= 1
    s1 = input()
    s2 = input()
    s1 = delete(s1)
    s2 = delete(s2)
    if s1 == s2:
        print("YES")
    else:
        print("NO")


import sys
t = int(sys.stdin.readline())

class Task:
    def __int__(self, ability, profit):
        self.ability = ability
        self.profit = profit

for _ in range(t):
    n, m = map(int, sys.stdin.readline().split())
    abilities = list(map(int, sys.stdin.readline().split()))
    profits = list(map(int, sys.stdin.readline().split()))
    task = [Task(abilities[i], profits[i]) for i in range(n)]
    workers = list(map(int, sys.stdin.readline().split()))

    tasks = sorted(tasks, key=lambda x: x.ability())
    workers = sorted(workers)


t = int(input())

while t > 0:
    t -= 1
    n,m = map(int, sys.stdin.readline().split())
    nums = [i+1 for i in range(n)]
    for i in range(len(nums)):
        total = 0
        for j in range(i,m+i):
            total += nums[j]
        if total == n:
            print("YES")
    print("NO")

def mergesort(lists):
    if len(lists) <= 1:
        return lists
    num = int(len(lists) / 2)
    left = merge(lists[:num])
    right = merge(lists[num:])
    return merge(left, right)

def merge(left, right):
    l, r = 0,0
    res = []
    if left[l] <= right[r]:
        res.append(left[l])
        l += 1

import torch
import torch.nn as nn

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-8):
        super(RMSNorm, self).__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        rms = torch.sqrt(torch.mean(x**2, dim=-1, keepdim=True)+self.eps)
        return x / rms * self.scale

x = torch.randn(2,5)
norm_laryer = RMSNorm(dim=5)
output = norm_laryer(x)
print(output)

import torch
import torch.nn as nn

class TransformerFFN(nn.Module):
    def __init__(self, d_model, hidden_dim):
        super(TransformerFFN, self).__init__()
        self.fc1 = nn.Linear(d_model, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, d_model)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))

x = torch.randn(2, 5)
ffn = TransformerFFN(d_model=5, hidden_dim=20)
output = ffn(x)
print(output)

import torch
import torch.nn as nn

class SwiGLUFFN(nn.Module):
    def __init__(self, d_model, hidden_dim):
        super(SwiGLUFFN, self).__init__()
        self.fc1 = nn.Linear(d_model, hidden_dim)
        self.fc2 = nn.Linear(d_model, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, d_model)

    def swish(self, x):
        return x * torch.sigmoid(x)

    def forward(self, x):
        gate = self.fc1(x) * self.swish(self.fc2(x))
        return self.fc3(gate)


import torch
import torch.nn as nn
import torch.nn.functional as F

class loralinear(nn.Module):
    def __init__(self, base_layer, r, alpha):
        super(loralinear, self).__init__()
        self.base_layer = base_layer
        self.r = r
        self.alpha = alpha

        self.lora_A = nn.Parameter(torch.empty((r, base_layer.in_features), dtype=base_layer.weight.dtype))
        self.lora_B = nn.Parameter(torch.empty((base_layer.out_features, r), dtype=base_layer.weight.dtype))

        nn.init.normal_(self.lora_A, mean=0.0, std=1.0)
        nn.init.zeros(self.lora_B)

        for param in self.base_layer.parameters():
            param.requires_grad = False

    def forward(self, x):
        scaling = self.alpha / self.r
        adj = F.linear(x, self.lora_A)
        adj = F.linear(adj, self.lora_B)
        return self.base_layer(x) + adj * scaling


import torch
from torch import nn

class MultiQueryAttention(torch.nn.Module):
    def __init__(self, hidden_size, num_heads):
        super(MultiQueryAttention, self).__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads

        self.q_linear = nn.Linear(hidden_size, hidden_size)
        self.k_linear = nn.Linear(hidden_size, self.head_dim)
        self.v_linear = nn.Linear(hidden_size, self.head_dim)

        self.o_linear = nn.Linear(hidden_size, hidden_size)

    def split_head(self, x, head_num=None):
        batch_size = x.size()[0]

        if head_num == None:
            return x.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1,2)
        else:
            return x.view(batch_size, -1, head_num, self.head_dim).transpose(1, 2)


    def forward(self, hidden_state, attention_mask=None):
        batch_size, seq_len, embed_dim = hidden_state.size()

        query = self.q_linear(hidden_state)
        key = self.k_linear(hidden_state)
        value = self.v_linear(hidden_state)

        query = self.split_head(query)
        key = self.split_head(key, 1)
        value = self.split_head(value, 1)

        attention_score = torch.matmul(query, key.transpose(-1,-2)) / torch.sqrt(torch.tensor(self.hidden_dim))
        attention_probs = torch.softmax(attention_score, dim=-1)
        output = torch.matmul(attention_probs, value)

        output = output.transpose(-1,-2).contiguous().view(batch_size, -1, self.head_dim*self.num_heads)
        output = self.o_linear(output)
        return output


import torch
from torch import nn


class GroupQueryAttention(torch.nn.Module):
    def __init__(self, hidden_size, num_heads, group_num):
        super(GroupQueryAttention, self).__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.group_num = group_num

        self.q_linear = nn.Linear(hidden_size, hidden_size)
        self.k_linear = nn.Linear(hidden_size, self.head_dim * self.group_num)
        self.v_linear = nn.Linear(hidden_size, self.head_dim * self.group_num)

        self.o_linear = nn.Linear(hidden_size, hidden_size)

    def split_head(self, x, group_num=None):
        batch_size, seq_len = x.size()[:2]

        if group_num == None:
            return x.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        else:
            x = x.view(batch_size, -1, group_num, self.head_dim).transpose(1, 2)
            x = x[:, :, None, :, :].expand(batch_size, group_num, self.num_heads // group_num, seq_len, self.head_dim).reshape(batch_size, self.num_heads // group_num * group_num, seq_len, self.head_dim)
            return x

    def forward(self, hidden_state, attention_mask=None):
        batch_size, seq_len, embed_dim = hidden_state.size()

        query = self.q_linear(hidden_state)
        key = self.k_linear(hidden_state)
        value = self.v_linear(hidden_state)

        query = self.split_head(query)
        key = self.split_head(key, 1)
        value = self.split_head(value, 1)

        attention_score = torch.matmul(query, key.transpose(-1, -2)) / torch.sqrt(torch.tensor(self.hidden_dim))
        attention_probs = torch.softmax(attention_score, dim=-1)
        output = torch.matmul(attention_probs, value)

        output = output.transpose(-1, -2).contiguous().view(batch_size, -1, self.head_dim * self.num_heads)
        output = self.o_linear(output)
        return output


import torch

def rope(x):
    batch_size, seq_len, head_dim = x.shape
    device = x.device

    theta = 10000 ** (-torch.arange(0, head_dim, 2, device) / head_dim)

    pos = torch.arange(seq_len, device).unsqueeze(1)

    angles = pos * theta

    cos = torch.cos(angles)
    sin = torch.sin(angles)

    x1, x2 = x[...,0::2], x[...,1::2]

    rotate_x1 = x1 * cos - x2 * sin
    rotate_x2 = x1 * sin + x2 * cos

    return torch.stack([rotate_x1, rotate_x2], dim=-1).flatten(-2)


import random

def reservoir_sampling(stream, k):
    reservoir = []
    count = 0

    for element in stream:
        count += 1
        if len(reservoir) < k:
            reservoir.append(element)
        else:
            j = random.randint(0, count-1)
            if j<k:
                reservoir[j] = element
    return reservoir

