import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

class Autoencoder(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, max(4, d//2)), nn.ReLU(), nn.Linear(max(4, d//2), max(2, d//4)))
        self.dec = nn.Sequential(nn.Linear(max(2, d//4), max(4, d//2)), nn.ReLU(), nn.Linear(max(4, d//2), d))
    def forward(self, x): return self.dec(self.enc(x))

def detect_anomalies(df, cols, c=0.05):
    res = df.copy()
    X = StandardScaler().fit_transform(res[cols].fillna(0).values)
    res['iso_anomaly'] = (IsolationForest(contamination=c, random_state=42).fit_predict(X) == -1).astype(int)
    t = torch.tensor(X, dtype=torch.float32)
    m = Autoencoder(X.shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=0.01)
    for _ in range(50):
        opt.zero_grad(); loss = nn.MSELoss()(m(t), t); loss.backward(); opt.step()
    with torch.no_grad(): err = torch.mean((t - m(t))**2, dim=1).numpy()
    res['ae_error'] = np.round(err, 4)
    res['ae_anomaly'] = (err > np.percentile(err, 100*(1-c))).astype(int)
    res['final_flag'] = ((res['iso_anomaly'] + res['ae_anomaly']) >= 1).astype(int)
    return res
