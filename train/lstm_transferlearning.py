import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score
import os
import pandas as pd
from sklearn.model_selection import StratifiedKFold


class ProteinDataset(Dataset):
    def __init__(self, sequences, labels):
        self.sequences = torch.tensor(sequences, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx]


class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_classes, dropout_rate=0.2, max_seq_length=51):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.embedding = nn.Embedding(vocab_size, input_size)
        self.position_embedding = nn.Embedding(max_seq_length, input_size)
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout_rate)
        self.fc1 = nn.Linear(hidden_size, 64)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):
        x = x.long()
        seq_length = x.size(1)
        position_ids = torch.arange(seq_length, dtype=torch.long, device=x.device).unsqueeze(0).repeat(x.size(0), 1)
        word_embeddings = self.embedding(x)
        position_embeddings = self.position_embedding(position_ids)
        embeddings = word_embeddings + position_embeddings
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(embeddings, (h0, c0))
        out = out[:, -1, :]
        out = self.fc1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        return out


def seq2num(seqlist):
    out = []
    transdic = {'A': 8, 'C': 1, 'D': 2, 'E': 3, 'F': 4, 'G': 5, 'H': 6, 'I': 7, 'K': 0, 'L': 9, 'M': 10,
                'N': 11, 'P': 12, 'Q': 13, 'R': 14, 'S': 15, 'T': 16, 'V': 17, 'W': 18, 'Y': 19, '*': 20, 'B': 21}
    for seq in seqlist:
        seq = seq.replace('U', '*').replace('X', '*')
        vec = [transdic[i] for i in seq]
        out.append(vec)
    out = np.array(out)
    return out


def load_dataset(file_path):
    df = pd.read_excel(file_path)
    sequences = df['Sequence'].tolist()
    labels = df['Label'].tolist()
    sequences = seq2num(sequences)
    sequences = np.array([np.array(seq) for seq in sequences])
    labels = np.array(labels)

    return sequences, labels


file_path = './train_data_2.xlsx'
sequences_sum, labels_sum = load_dataset(file_path)
vocab_size = 22
num_sf = 5
kf = StratifiedKFold(n_splits=num_sf, shuffle=True, random_state=42)
fold = 1
all_best_pred_scores = []
all_true_labels = []

for train_index, test_index in kf.split(sequences_sum, labels_sum):

    X_train, X_test = sequences_sum[train_index], sequences_sum[test_index]
    y_train, y_test = labels_sum[train_index], labels_sum[test_index]
    pos_indices = np.where(y_train == 1)[0]
    neg_indices = np.where(y_train == 0)[0]
    target_pos_count = len(neg_indices) // 3

    if target_pos_count > len(pos_indices):
        oversample_count = target_pos_count - len(pos_indices)
        oversample_indices = np.random.choice(pos_indices, oversample_count, replace=True)
        X_train = np.concatenate([X_train, X_train[oversample_indices]], axis=0)
        y_train = np.concatenate([y_train, y_train[oversample_indices]], axis=0)


    train_dataset = ProteinDataset(X_train, y_train)
    test_dataset = ProteinDataset(X_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    input_size = 128
    hidden_size = 256
    num_layers = 6
    num_classes = 2
    dropout_rate = 0.3
    model = LSTMModel(input_size, hidden_size, num_layers, num_classes, dropout_rate)
    # Load pre-trained model weights
    model_path = f'./trained_models/LSTM/fold_4_{num_sf}_lstm.pth'
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path))
        print(f'Loaded pre-trained weights from {model_path}')
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0001)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    best_auc = 0
    best_pred_scores = None
    num_epochs = 30

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for sequences, labels in train_loader:
            sequences = sequences.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            outputs = model(sequences)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        model.eval()
        predictions = []
        true_labels = []
        with torch.no_grad():
            for sequences, labels in test_loader:
                sequences = sequences.to(device)
                labels = labels.to(device)
                outputs = model(sequences)
                probs = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
                predictions.extend(probs)
                true_labels.extend(labels.cpu().numpy())
        auc = roc_auc_score(true_labels, predictions)
        print(f'Fold {fold}, Epoch {epoch + 1}/{num_epochs}, Loss: {running_loss / len(train_loader)}, AUC:{auc}')

        if auc > best_auc:
            best_auc = auc
            best_pred_scores = predictions
            torch.save(model.state_dict(), f'./trained_models/LSTM/b_retrained_fold_{fold}_{num_sf}_lstm.pth')

    all_best_pred_scores.extend(best_pred_scores)
    all_true_labels.extend(y_test)
    fold += 1

result_df = pd.DataFrame({
    'score': all_best_pred_scores,
    'label': all_true_labels
})
print(roc_auc_score(all_true_labels, all_best_pred_scores))
result_df.to_csv(f"./scores/LSTM_b_retrained_y_label&score{num_sf}.csv", index=False)