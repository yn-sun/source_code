import torch
from torch import nn
import pickle
import random

class InfoNCELoss(nn.Module):
    def __init__(self, temperature=0.1):
        super(InfoNCELoss, self).__init__()
        self.temperature = temperature
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, anchor, positive, negatives):
        pos_sim = (anchor * positive).sum(dim=-1) / self.temperature

        neg_sims = (anchor.unsqueeze(1) * negatives).sum(dim=-1) / self.temperature
        logits = torch.cat([pos_sim.unsqueeze(1), neg_sims], dim=0)
        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
        print(logits,labels)
        loss = self.criterion(logits / self.temperature, labels) # common
        return loss


class Contrast(torch.nn.Module):
    def __init__(self, pkl_files, input_dim, hidden_dim, device, temperature=0.1):
        super(Contrast, self).__init__()
        self.device = torch.device(device)
        self.to(device)
        self.pkl_files = pkl_files
        self.data = [self.load_data(pkl) for pkl in pkl_files]
        self.loss_fn = InfoNCELoss(temperature=temperature)
        self.linear_layer = nn.Linear(input_dim, hidden_dim).to(device)
        self.linear_layer2 = nn.Linear(hidden_dim, hidden_dim).to(device)


    def load_data(self, pkl_file):
        with open(pkl_file, 'rb') as f:
            data = pickle.load(f)
        assert isinstance(data, list) and all(isinstance(item, torch.Tensor) for item in data)

        data = [item.to(self.device) for item in data]
        return data

    def sample_positive_negative(self):
        pkl_index = random.randint(0, len(self.data) - 1)
        pkl_data = self.data[pkl_index]


        indices = random.sample(range(len(pkl_data)), 2)
        anchor, positive = pkl_data[indices[0]], pkl_data[indices[1]]


        negative_indices = list(range(len(self.data)))
        negatives = []
        for i in negative_indices:
            for _ in range(1):
                negatives.append(random.choice(self.data[i]))

        return anchor, positive, torch.stack(negatives)

    def forward(self):
        anchor, positive, negatives = self.sample_positive_negative()
        anchor_temp = self.linear_layer(anchor)
        anchor = self.linear_layer2(anchor_temp)
        positive_temp = self.linear_layer(positive)
        positive = self.linear_layer2(positive_temp)
        negatives_temp = self.linear_layer(negatives)
        negatives = self.linear_layer2(negatives_temp)
        '''update'''
        new_anchor.append(anchor)
        new_positive.append(positive)
        '''divide'''

        new_negatives.append(negatives)

        loss = self.loss_fn(anchor, positive, negatives)

        return loss




pkl_files = ['.pkl', '.pkl', '.pkl', '.pkl', '.pkl']
input_dim = 50
hidden_dim = 64
devices = torch.device("cuda:"+ "0")

contrast_model = Contrast(pkl_files, input_dim, hidden_dim, temperature=0.1, device=devices)

optimizer = torch.optim.Adam(contrast_model.parameters(), lr=0.1)

num_epochs = 100

new_anchor = []
new_positive = []
new_negatives = []

for epoch in range(num_epochs):
    loss = contrast_model()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    print(f'Epoch {epoch + 1}, Loss: {loss.item()}')


all_2d_tensors = []
for tensor in  new_negatives:
    for i in range(tensor.size(1)):
        two_d_tensor = tensor[0, i, :].unsqueeze(0)
        all_2d_tensors.append(two_d_tensor)

new_embeddings = new_anchor + new_positive + all_2d_tensors

with open('.pkl', 'wb') as file:
    pickle.dump(new_embeddings,file)