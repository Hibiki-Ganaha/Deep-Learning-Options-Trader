import torch
from tqdm import tqdm
from models.sharpe_loss import sharpe_loss

def train_model(model, optimizer, data_loader, epochs=30, device='cpu'):
    model.to(device)
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for X, y in tqdm(data_loader):
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            preds = model(X)
            returns = preds.squeeze() * y.squeeze()
            loss = sharpe_loss(returns)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}: Loss = {total_loss/len(data_loader):.4f}")