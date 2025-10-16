# lnn_fake_news.py
"""
Fake news detection using a Liquid Time-Constant (LTC) recurrent layer (ncps) + PyTorch.
Assumes you have Fake.csv and True.csv with a 'text' column (similar to your original).
"""

import os
import re
import string
import joblib
import random
from tqdm import tqdm

import pandas as pd
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# ncps LTC layer
from ncps.torch import LTC   # LTC: Liquid Time Constant RNN cell. (pip install ncps). :contentReference[oaicite:4]{index=4}

# -------------------------
# 1) preprocessing helpers
# -------------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'\w*\d\w*', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def build_vocab(texts, min_freq=2):
    freq = {}
    for t in texts:
        for token in t.split():
            freq[token] = freq.get(token, 0) + 1
    # special tokens
    itos = ['<pad>', '<unk>']
    for w,c in sorted(freq.items(), key=lambda x:-x[1]):
        if c >= min_freq:
            itos.append(w)
    stoi = {w:i for i,w in enumerate(itos)}
    return stoi, itos

def text_to_indices(text, stoi, max_len):
    tokens = text.split()
    ids = [stoi.get(tok, stoi['<unk>']) for tok in tokens][:max_len]
    # pad
    if len(ids) < max_len:
        ids = ids + [stoi['<pad>']] * (max_len - len(ids))
    return ids

# -------------------------
# 2) Dataset class
# -------------------------
class NewsDataset(Dataset):
    def __init__(self, texts, labels, stoi, max_len=128):
        self.texts = texts
        self.labels = labels
        self.stoi = stoi
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        x = text_to_indices(self.texts[idx], self.stoi, self.max_len)
        y = int(self.labels[idx])
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)

# -------------------------
# 3) Model using LTC
# -------------------------
class LNNClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, hidden_units=64, out_classes=2, dropout=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        # LTC expects input shape (batch, time, features). We'll feed embedding sequence.
        self.ltc = LTC(input_size=embed_dim, units=hidden_units)
        self.pool = nn.AdaptiveAvgPool1d(1)  # pool over time
        self.classifier = nn.Sequential(
            nn.Linear(hidden_units, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, out_classes)
        )

    def forward(self, x):
        # x: (batch, time)
        emb = self.embedding(x)                 # (batch, time, embed_dim)
        out, h = self.ltc(emb, None)            # out: (batch, time, hidden_units)
        # transpose for pooling: (batch, hidden_units, time)
        out_t = out.transpose(1, 2)
        pooled = self.pool(out_t).squeeze(-1)   # (batch, hidden_units)
        logits = self.classifier(pooled)        # (batch, out_classes)
        return logits

# -------------------------
# 4) Training utilities
# -------------------------
def train_epoch(model, loader, optim, criterion, device):
    model.train()
    total_loss = 0.0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optim.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optim.step()
        total_loss += loss.item() * xb.size(0)
    return total_loss / len(loader.dataset)

def eval_model(model, loader, device):
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            logits = model(xb)
            p = logits.argmax(dim=1).cpu().numpy()
            preds.extend(p.tolist())
            trues.extend(yb.numpy().tolist())
    return preds, trues

# -------------------------
# 5) Main: load data, preprocess, train
# -------------------------
def main():
    # config
    max_len = 128
    embed_dim = 64
    hidden_units = 64
    batch_size = 64
    epochs = 6
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # load CSVs (same format as your original)
    fake = pd.read_csv('Fake.csv')
    true = pd.read_csv('True.csv')
    fake['class'] = 0
    true['class'] = 1
    data = pd.concat([fake, true], axis=0).reset_index(drop=True)

    # drop unused columns like before
    for col in ['title','subject','date']:
        if col in data.columns:
            data.drop(col, axis=1, inplace=True)
    # clean
    data['text'] = data['text'].apply(clean_text)

    X = data['text'].tolist()
    y = data['class'].tolist()

    # train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    # build vocab from training set
    stoi, itos = build_vocab(X_train, min_freq=2)
    vocab_size = len(itos)
    print("Vocab size:", vocab_size)

    # save tokenizer (vocab)
    joblib.dump({'stoi': stoi, 'itos': itos}, 'lnn_tokenizer.jb')

    # datasets & loaders
    train_ds = NewsDataset(X_train, y_train, stoi, max_len=max_len)
    test_ds = NewsDataset(X_test, y_test, stoi, max_len=max_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # model
    model = LNNClassifier(vocab_size=vocab_size, embed_dim=embed_dim, hidden_units=hidden_units, out_classes=2)
    model.to(device)

    # optimizer & loss
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    # training loop
    for epoch in range(1, epochs+1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        preds, trues = eval_model(model, test_loader, device)
        print(f"Epoch {epoch}  Train loss: {train_loss:.4f}")
        print(classification_report(trues, preds, digits=4))

    # save model
    torch.save(model.state_dict(), 'lnn_ltc_model.pt')
    print("Saved model -> lnn_ltc_model.pt and tokenizer -> lnn_tokenizer.jb")

if __name__ == "__main__":
    main()
