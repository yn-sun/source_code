import torch
import json
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader


class jsondataset(Dataset):
    def __init__(self, json_path, input_keys, output_keys, transform=None):
        with open(json_path, 'r') as f:
            data = json.load(f)

        self.inputs = []
        self.outputs = []
        for entry in data:
            inp = [entry['input'][k] for k in input_keys]
            out = [entry['output'][k] for k in output_keys]

            self.inputs.append(inp)
            self.outputs.append(out)

        self.inputs = torch.tensor(self.inputs,dtype=torch.float32)
        self.outputs = torch.tensor(self.outputs, dtype=torch.float32)
        self.transform = transform

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        x = self.inputs[idx]
        y = self.outputs[idx]
        if self.transform:
            x, y = self.transform(x, y)
        return x, y


class MLP(nn.Module):
    def __init__(self, input_size, hidden_size1, hidden_size2, output_size):
        super(MLP, self).__init__()

        self.fc1 = nn.Linear(input_size, hidden_size1)
        self.fc2 = nn.Linear(hidden_size1, hidden_size2)
        self.output = nn.Linear(hidden_size2, output_size)

        self.relu = nn.ReLU()



    def forward(self, x):
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out)
        out = self.relu(out)
        out = self.output(out)
        return out



def train(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    for x_batch, y_batch in dataloader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)
        optimizer.zero_grad()
        preds = model(x_batch)
        loss = criterion(preds,y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x_batch.size(0)
    return total_loss / len(dataloader.dataset)

def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for x_batch, y_batch in dataloader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            preds = model(x_batch)
            loss = criterion(preds, y_batch)
            total_loss += loss.item() * x_batch.size(0)
    return total_loss / len(dataloader.dataset)


def main():
    json_path = '/home/xiejr/dataset/init_611_data.json'
    input_keys = [
        'Angle of attack(α)',
        'Normal force coefficient(CN)',
        'Axial force coefficient(CA)',
        'Pitching moment coefficient(Cm)',
        'Ma',
        'β'
    ]
    output_keys = ['Lift coefficient(CL)', 'Drag coefficient(CD)']


    input_size = len(input_keys)
    hidden_size1 = 64
    hidden_size2 = 32
    output_size = len(output_keys)
    learning_rate = 1e-3
    batch_size = 16
    epochs = 100


    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


    dataset = jsondataset(json_path, input_keys, output_keys)

    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)


    model = MLP(input_size, hidden_size1, hidden_size2, output_size).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)


    for epoch in range(1, epochs + 1):
        train_loss = train(model, train_loader, criterion, optimizer, device)
        if epoch % 10 == 0 or epoch == 1:
            print(f'Epoch {epoch:3d}/{epochs} - Training Loss: {train_loss:.6f}')


    final_loss = evaluate(model, train_loader, criterion, device)
    print(f'Final MSE Loss: {final_loss:.6f}')


    torch.save(model.state_dict(), 'mlp_regression.pth')

if __name__ == '__main__':
    main()