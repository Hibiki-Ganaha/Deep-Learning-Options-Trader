import numpy as np
import pandas as pd
import empyrical as ep

def evaluate_strategy(returns):
    sharpe = ep.sharpe_ratio(returns)
    sortino = ep.sortino_ratio(returns)
    max_dd = ep.max_drawdown(returns)
    return {'Sharpe': sharpe, 'Sortino': sortino, 'Max Drawdown': max_dd}

def run_backtest(model, features, returns):
    preds = model(torch.tensor(features, dtype=torch.float)).detach().numpy().flatten()
    daily_returns = preds * returns
    return evaluate_strategy(daily_returns)