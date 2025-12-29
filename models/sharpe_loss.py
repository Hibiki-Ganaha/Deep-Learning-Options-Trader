import torch

def sharpe_loss(returns):
    mean = torch.mean(returns)
    std = torch.std(returns) + 1e-6
    sharpe = mean / std
    return -sharpe  # negative because we minimize