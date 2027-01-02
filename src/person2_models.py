"""Load Person 2's models. Each function returns predict_proba(texts) -> [P(fake), P(real)], ready for LIME and ELI5.

Run from the project folder, with "src" in sys.path.
"""
import re
import numpy as np
import torch
from torch import nn

CLASSES = ["fake", "real"]                     # column order of predict_proba
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def tokenize(text):
    """Same cleaning as notebook 02a."""
    text = text.lower().replace("\u2019", "'").replace("n't", " n't").replace("'s", " 's")
    return re.findall(r"n't|'s|\d+(?:[.,]\d+)*|[^\W\d_]+", text)


class BiLSTM(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 100, padding_idx=0)
        self.lstm = nn.LSTM(100, 64, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.5)
        self.sortie = nn.Linear(128, 1)

    def forward(self, x):
        h, _ = self.lstm(self.dropout(self.embedding(x)))
        h = h.masked_fill((x == 0).unsqueeze(-1), -1e4).max(dim=1).values
        return self.sortie(self.dropout(h)).squeeze(-1)


def load_bilstm(path="models/bilstm_liar.pt"):
    saved = torch.load(path, map_location=DEVICE)
    vocab, max_len = saved["vocab"], saved["max_len"]
    model = BiLSTM(len(vocab)).to(DEVICE).eval()
    model.load_state_dict(saved["poids"])

    def predict_proba(texts):
        x = np.zeros((len(texts), max_len), dtype="int64")
        for i, text in enumerate(texts):
            ids = [vocab.get(w, 1) for w in tokenize(text)][:max_len]
            x[i, :len(ids)] = ids
        with torch.no_grad():
            p = torch.cat([torch.sigmoid(model(b.to(DEVICE))).cpu() for b in torch.tensor(x).split(256)]).double().numpy()
        return np.column_stack([1 - p, p])
    return predict_proba


def load_distilbert(path="models/distilbert_liar", max_len=64):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).to(DEVICE).eval()

    def predict_proba(texts):
        texts, out = [str(t) for t in texts], []
        with torch.no_grad():
            for i in range(0, len(texts), 64):
                b = tokenizer(texts[i:i + 64], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
                logits = model(input_ids=b["input_ids"].to(DEVICE), attention_mask=b["attention_mask"].to(DEVICE)).logits
                out.append(torch.softmax(logits.double(), dim=1).cpu())
        return torch.cat(out).numpy()
    return predict_proba
