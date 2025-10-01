import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score
from sklearn.metrics import roc_curve, auc
from sklearn.metrics import precision_recall_curve
import matplotlib.pyplot as plt
import matplotlib.pylab as pylab
from sklearn.model_selection import StratifiedKFold
from itertools import chain
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def roc(labels_dict, scores_dict):
    font = {'family': 'arial',
            'size': 12}
    params = {
        'axes.labelsize': 14,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'lines.linewidth': 1.5
    }
    pylab.rcParams.update(params)
    pylab.rcParams['font.family'] = 'sans-serif'
    pylab.rcParams['font.sans-serif'] = ['Arial']
    pylab.rcParams['font.weight'] = 'bold'

    plt.figure(figsize=(5, 5), dpi=300)
    plt.plot([0, 1], [0, 1], linewidth=1, color='grey', linestyle='--')

    colors = plt.cm.get_cmap('tab10', len(labels_dict))

    for i, (feature_name, y_true) in enumerate(labels_dict.items()):
        y_score = scores_dict[feature_name]
        auc = roc_auc_score(y_true, y_score)
        fpr, tpr, _ = roc_curve(y_true, y_score)
        plt.plot(fpr, tpr,
                 color=colors(i),
                 linewidth=1,
                 label=f'{feature_name} (AUC={auc:.4f})')

    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.yticks(np.linspace(0, 1, 6))
    plt.xticks(np.linspace(0, 1, 6))

    plt.legend(
        prop={'size': 12},
        loc='lower right',
        frameon=False
    )
    plt.show()


def auc_11(fileplace, fold):
    feature_lable = {}
    feature_pscores = {}
    models = ['DNN']
    features = ['ESM2', 'LSTM', 'ACF', 'AAINDEX', 'CKSAAP', 'GPS', 'OBC', 'PSEAAC']
    scorelist = []
    for mod in models:
        for feature in features:
            df = pd.read_csv(fileplace + r'/'+ feature + f'_y_label&score{fold}.csv')
            label = df['label'].values
            scorelist.append(df['score'].values)
            feature_pscores[feature] = df['score'].values
            feature_lable[feature] = df['label'].values
            print(len(df['score'].values))
    df = pd.read_csv(f'./scores/GPS_y_label&score{fold}.csv')
    name = df['pepname'].values
    return np.array(scorelist).T, feature_pscores, feature_lable, label, name


class DNN(nn.Module):
    def __init__(self, size):
        super(DNN, self).__init__()
        self.fc1 = nn.Linear(size, 128)
        nn.init.ones_(self.fc1.bias)
        self.fc2 = nn.Linear(128, 64)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(0.1)
        self.fc3 = nn.Linear(64, 32)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(0.1)
        self.fc4 = nn.Linear(32, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu1(self.fc2(x))
        x = self.dropout1(x)
        x = self.relu2(self.fc3(x))
        x = self.dropout2(x)
        x = self.sigmoid(self.fc4(x))
        return x


class CustomDataset(Dataset):
    def __init__(self, x, y):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


def training_DNN(pepID, x, y, feature_pscores, feature_lable, fold):

    feature_size = x.shape[1]

    skf = StratifiedKFold(n_splits=fold, shuffle=False)
    count = 1
    y_label = []
    y_score = []
    peplist = []

    for train_index, test_index in skf.split(x, y):
        x_train, x_test = x[train_index], x[test_index]
        y_train, y_test = y[train_index], y[test_index]

        train_dataset = CustomDataset(x_train, y_train)
        train_loader = DataLoader(train_dataset, batch_size=2048, shuffle=True)

        model = DNN(feature_size).to(device)
        criterion = nn.BCELoss()
        optimizer = optim.Adam(model.parameters())

        best_auc_fold = 0
        best_pred_fold = None

        for epoch in range(50):
            model.train()
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                x_test_tensor = torch.tensor(x_test, dtype=torch.float32).to(device)
                y_test_score = model(x_test_tensor).cpu().numpy()
            auc = roc_auc_score(y_test, y_test_score)
            print(f'Epoch {epoch + 1} - Validation AUC: {auc}')
            if auc > best_auc_fold:
                best_auc_fold = auc
                best_pred_fold = y_test_score

        y_label.append(list(y_test))
        y_score.append(list(best_pred_fold))
        peplist.append(list(pepID[test_index]))

        model_path = f'./trained_models/' + f'meta_model_{count}_{fold}' + r'.pth'
        torch.save(model.state_dict(), model_path)
        count += 1

    df_y = pd.concat([pd.DataFrame(list(chain.from_iterable(peplist)), columns=['pepname']),
                      pd.DataFrame(list(chain.from_iterable(y_label)), columns=['label']),
                      pd.DataFrame(list(chain.from_iterable(y_score)), columns=['score'])], axis=1)
    df_y.to_csv(r'./scores/' + f'meta_model_y_label&score{fold}.csv', index=False)

    AUC_score = roc_auc_score(list(chain.from_iterable(y_label)), list(chain.from_iterable(y_score)))
    feature_lable['TransKla'] = list(chain.from_iterable(y_label))
    feature_pscores['TransKla'] = list(chain.from_iterable(y_score))

    print('———————————— final AUC：', AUC_score, ' ————————————')
    return AUC_score, feature_pscores, feature_lable

fold = 5
dataset, feature_pscores, feature_lable, labels, peplist = auc_11('./scores', fold)
DNN_score, feature_pscores, feature_lable = training_DNN(peplist, dataset, labels, feature_pscores, feature_lable, fold)
roc(feature_lable, feature_pscores)
