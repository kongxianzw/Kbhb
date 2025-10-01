import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import pylab
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def roc(labels_dict, scores_dict):
    font = {'family': 'arial',
            'weight': 'bold',
            'size': 20}
    params = {
        'axes.labelsize': 20,
        'xtick.labelsize': 20,
        'ytick.labelsize': 20,
        'lines.linewidth': 4
    }
    pylab.rcParams.update(params)
    pylab.rcParams['font.family'] = 'sans-serif'
    pylab.rcParams['font.sans-serif'] = ['Arial']
    pylab.rcParams['font.weight'] = 'bold'

    plt.figure(figsize=(7, 7), dpi=300)

    plt.plot([0, 1], [0, 1], linewidth=1, color='grey', linestyle='--', label='Random')

    colors = plt.cm.get_cmap('tab10', len(labels_dict))

    for i, (feature_name, y_true) in enumerate(labels_dict.items()):
        y_score = scores_dict[feature_name]
        auc = roc_auc_score(y_true, y_score)
        fpr, tpr, _ = roc_curve(y_true, y_score)
        plt.plot(fpr, tpr,
                 color=colors(i),
                 linewidth=3,
                 label=f'{feature_name} (AUC={auc:.3f})')

    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.yticks(np.linspace(0, 1, 6))
    plt.xticks(np.linspace(0, 1, 6))

    plt.legend(
        prop={'size': 12},
        loc='lower right',
        frameon=False
    )
    plt.subplots_adjust(left=0.2, right=0.95, top=0.95, bottom=0.2)
    plt.show()


def get_col(fn):
    dist = {
        'ACF': 510,
        'AAINDEX': 510,
        'CKSAAP': 441,
        'GPS': 300,
        'OBC': 1122,
        'PSEAAC': 20
    }
    i = 1
    columns = []
    while i <= dist[fn]:
        columns.append(str(i))
        i += 1
    return columns, dist[fn]


def prep_dataset(feature_name):
    global dataset
    col, size = get_col(feature_name)
    x = dataset[col]
    y = dataset['Label']
    ID = dataset['UniProt_ID']
    return x, y, ID, size


hidden_config = {
    'ACF': {'hidden': [1024, 512], 'dropout': 0.3, 'bn': True},
    'AAINDEX': {'hidden': [512, 256], 'dropout': 0.4, 'bn': True},
    'OBC': {'hidden': [2048, 512], 'dropout': 0.5, 'bn': True},
    'GPS': {'hidden': [512, 128], 'dropout': 0.3, 'bn': False},
    'CKSAAP': {'hidden': [768, 256], 'dropout': 0.4, 'bn': True},
    'PSEAAC': {'hidden': [64, 32], 'dropout': 0.2, 'bn': False}
}


class DNN(nn.Module):
    def __init__(self, size, hidden_sizes, dropout_rate, use_bn):
        super(DNN, self).__init__()
        layers = []
        input_size = size
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(input_size, hidden_size))
            if use_bn:
                layers.append(nn.BatchNorm1d(hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            input_size = hidden_size
        layers.append(nn.Linear(input_size, 1))
        layers.append(nn.Sigmoid())
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class CustomDataset(Dataset):
    def __init__(self, x, y):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


def training_DNN(feature_name, fold):
    print('\n')
    print('————————————' + feature_name + '————————————')

    x, y, pepID, feature_size = prep_dataset(feature_name)
    x = x.values
    y = y.values
    pepID = pepID.values

    skf = StratifiedKFold(n_splits=fold, shuffle=True, random_state=42)
    count = 1
    y_label = []
    y_score = []
    peplist = []

    for train_index, test_index in skf.split(x, y):
        x_train, x_test = x[train_index], x[test_index]
        y_train, y_test = y[train_index], y[test_index]
        from collections import Counter
        train_label_counts = Counter(y_train)
        positive_indices = np.where(y_train == 1)[0]
        negative_indices = np.where(y_train == 0)[0]

        n_positive = len(positive_indices)
        n_negative = len(negative_indices)
        if n_positive < n_negative:
            np.random.seed(42 + count)
            oversampled_positive_indices = np.random.choice(positive_indices, n_negative, replace=True)
            final_positive_indices = oversampled_positive_indices
            final_negative_indices = negative_indices
        else:
            final_positive_indices = positive_indices
            final_negative_indices = negative_indices

        final_indices = np.concatenate([final_positive_indices, final_negative_indices])
        x_train = x_train[final_indices]
        y_train = y_train[final_indices]
        final_train_counts = Counter(y_train)
        positive_ratio = final_train_counts[1] / (final_train_counts[1] + final_train_counts[0])

        train_dataset = CustomDataset(x_train, y_train)
        train_loader = DataLoader(train_dataset, batch_size=2048, shuffle=True)
        config = hidden_config.get(feature_name)
        hidden_sizes = config['hidden']
        dropout_rate = config['dropout']
        use_bn = config['bn']
        model = DNN(feature_size, hidden_sizes, dropout_rate, use_bn).to(device)
        model_path = f'./trained_models/{feature_name}/{feature_name}4_{fold}_DNN_.pth'
        try:
            model.load_state_dict(torch.load(model_path, map_location=device))
        except FileNotFoundError:
            print("model not found, start training...")

        pos_weight = 1.0
        criterion = nn.BCELoss(reduction='none')
        optimizer = optim.Adam(model.parameters())
        best_auc = 0
        best_prediction = None
        best_model_state = None
        for epoch in range(100):
            model.train()
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(inputs)
                loss_unreduced = criterion(outputs, labels)
                weights = labels * (pos_weight - 1.0) + 1.0
                loss = (loss_unreduced * weights).mean()

                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                x_test_tensor = torch.tensor(x_test, dtype=torch.float32).to(device)
                y_test_score = model(x_test_tensor).cpu().numpy()
            auc_score = roc_auc_score(y_test, y_test_score)
            print(f' Fold {count} {feature_name} , {epoch + 1}  AUC :{auc_score}')

            if auc_score > best_auc:
                best_auc = auc_score
                best_prediction = y_test_score
                best_model_state = model.state_dict()

        y_label.append(list(y_test))
        y_score.append(list(best_prediction))
        peplist.append(list(pepID[test_index]))

        if best_model_state is not None:
            torch.save(best_model_state,
                       r'./trained_models/' + feature_name + r'/' + feature_name + f'_bb_retrained_{count}_{fold}_DNN_' + r'.pth')

        count += 1

    from itertools import chain
    df_y = pd.concat([pd.DataFrame(list(chain.from_iterable(peplist)), columns=['pepname']),
                      pd.DataFrame(list(chain.from_iterable(y_label)), columns=['label']),
                      pd.DataFrame(list(chain.from_iterable(y_score)), columns=['score'])], axis=1)
    df_y.to_csv(f'./scores/' + feature_name + f'_bb_retrained_y_label&score{fold}.csv', index=False)

    AUC_score = roc_auc_score(list(chain.from_iterable(y_label)), list(chain.from_iterable(y_score)))
    print('————————————', feature_name, 'final AUC:', AUC_score, '————————————')
    return AUC_score, list(chain.from_iterable(y_label)), list(chain.from_iterable(y_score))


features = ['ACF', 'AAINDEX', 'CKSAAP', 'GPS', 'OBC', 'PSEAAC']
feature_scores = []
feature_lable = {}
feature_pscores = {}
for feature in features:
    fold = 5
    dataset = pd.read_excel(r'./six_features/' + feature + r'_retrained.xlsx')
    score, y_label, y_score = training_DNN(feature, fold)
    feature_scores.append(score)
    feature_lable[feature] = y_label
    feature_pscores[feature] = y_score

roc(feature_lable, feature_pscores)
