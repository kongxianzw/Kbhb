## 🔧 Key Components
### Prediction Module (`predict/`)
- **predict.py**: Main script for batch processing protein sequences
- **models/**: Contains trained models for prediction
  - **ESM2/**: Fine-tuned protein language model files
  - **LSTM.pth**: Sequence pattern recognition model
  - **Meta_model.pth**: Final hybrid prediction model
  - **Feature-specific models**: ACF.pth, AAINDEX.pth, OBC.pth, GPS.pth, CKSAAP.pth, PSEAAC.pth

### Training Module (`train/`)
- **ESM2.py**: ESM2 language model fine-tuning script
- **LSTM.py**: LSTM model training implementation
- **Six_feature_train.py**: Training script for six feature-specific models
- **Encoding_sixfeatures.py**: Feature encoding implementation
- **Meta_model.py**: Meta-model training for final prediction

### 🔄 Transfer Learning Scripts
> ⚠️ Usage: First train the **pre-trained model**, then use the corresponding transfer learning script.  

- **esm_transferlearning.py**: Transfer learning based on the pre-trained **ESM2** model  
- **lstm_transferlearning.py**: Transfer learning based on the pre-trained **LSTM** model  
- **Six_feature_transferlearning.py**: Transfer learning for the six feature-specific models  
- **Meta_model_transferlearning.py**: Transfer learning for the **meta-model**, integrating pre-trained features  


## 🚀 Installation

### Using Conda (Recommended)

```bash
conda create -n hybridkla python=3.8
conda activate hybridkla
pip install -r requirements.txt
```

### Using Pip Only

```bash
pip install -r requirements.txt
```