import pandas as pd
import numpy as np
import ta

def compute_features(df):
    """
    Input: df with ['Date','Underlying','Call_Price','Put_Price','Strike','Days_to_Expiry']
    Output: df with added feature columns
    """
    df['Straddle_Price'] = df['Call_Price'] + df['Put_Price']
    df['Return'] = df.groupby('Underlying')['Straddle_Price'].pct_change()
    df['Volatility_20d'] = df.groupby('Underlying')['Return'].transform(lambda x: x.ewm(span=20).std())

    # Normalized returns
    for k in [1,5,10,15,20]:
        df[f'Ret_{k}'] = df.groupby('Underlying')['Return'].transform(lambda x: x.rolling(k).sum()) / (df['Volatility_20d'] * np.sqrt(k))

    # MACD indicator
    df['MACD'] = df.groupby('Underlying')['Straddle_Price'].transform(lambda x: ta.trend.macd_diff(x))

    # Core features
    df['Log_Moneyness'] = np.log(df['Underlying_Price'] / df['Strike'])
    df['DTE'] = df['Days_to_Expiry']

    df = df.dropna()
    feature_cols = [c for c in df.columns if c.startswith('Ret_')] + ['MACD', 'Log_Moneyness', 'DTE']
    return df, feature_cols