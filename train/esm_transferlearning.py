import pandas as pd

file_path = './train_data_2.xlsx'
df = pd.read_excel(file_path)
sequences = list(df['Sequence'])
labels = list(df['Label'])
print(len(sequences))
from transformers import AutoTokenizer

model_checkpoint = './facebook/esm2_t30_150M_UR50D/'
tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)
from sklearn.model_selection import train_test_split, StratifiedKFold
import pandas as pd
from datasets import Dataset
from transformers import AutoModelForSequenceClassification, TrainingArguments, Trainer, AutoConfig, EsmModel
from safetensors.torch import load_file
from torch import nn
import torch
import numpy as np
from sklearn.metrics import roc_auc_score
from transformers import EarlyStoppingCallback
from datetime import datetime
from imblearn.over_sampling import SMOTE, RandomOverSampler


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.exp(logits) / np.sum(np.exp(logits), axis=-1, keepdims=True)
    predictions = predictions[:, 1]
    auc = roc_auc_score(labels, predictions)
    return {"auc": auc}


class CustomClassificationHead(nn.Module):
    def __init__(self, hidden_size, num_labels):
        super(CustomClassificationHead, self).__init__()
        self.dense1 = nn.Linear(hidden_size, 512)
        self.ln = nn.LayerNorm(512)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.dense2 = nn.Linear(512, num_labels)

    def forward(self, features):
        x = self.dense1(features)
        x = self.ln(x)
        x = torch.mean(x, dim=1)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.dense2(x)
        return x


num_sf = 5
skf = StratifiedKFold(n_splits=num_sf, shuffle=True, random_state=42)

all_predictions = []
all_labels = []

for fold, (train_index, test_index) in enumerate(skf.split(sequences, labels)):
    train_sequences = [sequences[i] for i in train_index]
    test_sequences = [sequences[i] for i in test_index]
    train_labels = [labels[i] for i in train_index]
    test_labels = [labels[i] for i in test_index]

    neg_count = len(train_labels) - sum(train_labels)
    pos_count = sum(train_labels)

    target_pos_count = neg_count // 3
    sampling_strategy = {1: target_pos_count}

    ros = RandomOverSampler(random_state=42, sampling_strategy=sampling_strategy)
    temp_features = np.array([[len(seq)] for seq in train_sequences])
    temp_features_resampled, train_labels_resampled = ros.fit_resample(temp_features, train_labels)
    train_sequences_resampled = []
    for i, (original_len, label) in enumerate(zip(temp_features_resampled.flatten(), train_labels_resampled)):
        matching_indices = [j for j, seq in enumerate(train_sequences) if
                            len(seq) == original_len and train_labels[j] == label]
        if matching_indices:
            selected_idx = np.random.choice(matching_indices)
            train_sequences_resampled.append(train_sequences[selected_idx])
        else:
            same_label_indices = [j for j, l in enumerate(train_labels) if l == label]
            if same_label_indices:
                selected_idx = np.random.choice(same_label_indices)
                train_sequences_resampled.append(train_sequences[selected_idx])

    pos_count_resampled = sum(train_labels_resampled)
    neg_count_resampled = len(train_labels_resampled) - pos_count_resampled
    actual_ratio = neg_count_resampled / pos_count_resampled

    train_tokenized = tokenizer(train_sequences_resampled)
    test_tokenized = tokenizer(test_sequences)

    train_dataset = Dataset.from_dict(train_tokenized)
    test_dataset = Dataset.from_dict(test_tokenized)

    train_dataset = train_dataset.add_column("labels", train_labels_resampled)
    test_dataset = test_dataset.add_column("labels", test_labels)

    num_labels = 2
    model_name = model_checkpoint.split("/")[-1]
    batch_size = 32
    learn_rate = 5e-5
    epochs = 40

    trained_model_path = f"./trained_models/ESM2/fold_3_5"

    import os

    if os.path.exists(trained_model_path):
        model = AutoModelForSequenceClassification.from_pretrained(model_checkpoint, num_labels=num_labels,
                                                                   hidden_dropout_prob=0.3, classifier_dropout=0.4)
        hidden_size = model.config.hidden_size
        model.classifier = CustomClassificationHead(hidden_size, num_labels)

        safetensors_path = f"{trained_model_path}/model.safetensors"
        if os.path.exists(safetensors_path):
            weights = load_file(safetensors_path)
            model.load_state_dict(weights)
        else:
            model = AutoModelForSequenceClassification.from_pretrained(trained_model_path)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(model_checkpoint, num_labels=num_labels,
                                                                   hidden_dropout_prob=0.3, classifier_dropout=0.4)
        hidden_size = model.config.hidden_size
        model.classifier = CustomClassificationHead(hidden_size, num_labels)
    model = model.to("cuda:0")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    args = TrainingArguments(
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=learn_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        weight_decay=0.05,
        load_best_model_at_end=True,
        metric_for_best_model="auc",
        greater_is_better=True,
        lr_scheduler_type="cosine",
        warmup_steps=150,
        run_name=f"fold_{fold}_{num_sf}_lr{learn_rate}_bs{batch_size}_epochs{epochs}",
        report_to="none"
    )

    trainer = Trainer(
        model,
        args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(
            early_stopping_patience=6,
            early_stopping_threshold=0.0001
        )]
    )

    trainer.train()

    predictions = trainer.predict(test_dataset)
    logits = predictions.predictions
    fold_predictions = np.exp(logits) / np.sum(np.exp(logits), axis=-1, keepdims=True)
    fold_predictions = fold_predictions[:, 1]

    all_predictions.extend(fold_predictions)
    all_labels.extend(test_labels)
    eval_results = trainer.evaluate(eval_dataset=test_dataset)
    final_auc = eval_results["eval_auc"]
    trainer.save_model(
        f"./trained_models/ESM2/b_retrained_fold_{fold}_{num_sf}")
    del model, trainer
    torch.cuda.empty_cache()
results_df = pd.DataFrame({
    "label": all_labels,
    "score": all_predictions
})
results_df.to_csv(f"./scores/ESM2_b_retrained_y_label&score{num_sf}.csv",
                  index=False)