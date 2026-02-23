# Pima Indians Diabetes - Neural Network Classifier

## Problem

Predict whether a patient has diabetes based on diagnostic measurements from the **Pima Indians Diabetes Dataset** (UCI / Kaggle). This is a binary classification problem:

- **0** → No Diabetes
- **1** → Diabetes

### Dataset
- **Source**: [Kaggle - UCI Pima Indians Diabetes Database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)
- **Samples**: 768 patients
- **Features**: 8 clinical measurements

| Feature | Description |
|---|---|
| Pregnancies | Number of pregnancies |
| Glucose | Plasma glucose concentration (mg/dL) |
| BloodPressure | Diastolic blood pressure (mm Hg) |
| SkinThickness | Triceps skin fold thickness (mm) |
| Insulin | 2-Hour serum insulin (µU/mL) |
| BMI | Body mass index (kg/m²) |
| DiabetesPedigreeFunction | Diabetes hereditary likelihood score |
| Age | Age in years |

**Class Distribution**: ~65% No Diabetes / ~35% Diabetes (imbalanced)

---

## Approach

### Pipeline
```
Load Data → Explore → Preprocess → Build Model → Train → Evaluate
```

### 1. Data Preprocessing
- **Train/Test Split**: 80% training (614 samples), 20% testing (154 samples)
- **Stratified split**: preserves class distribution in both sets
- **Feature Scaling**: `StandardScaler` (mean=0, std=1) — fit only on training data to prevent data leakage

### 2. Model Architecture
```
Input(8) → Dense(32, ReLU) → Dense(16, ReLU) → Output(1, Sigmoid)
```
- **Total Parameters**: 833
- **Optimizer**: Adam (lr=0.001)
- **Loss**: Binary Crossentropy
- **Metric**: Binary Accuracy

### 3. Training
- **Max Epochs**: 100
- **Batch Size**: 32
- **Validation Split**: 20% of training data
- **Early Stopping**: patience=5, monitors `val_loss`, restores best weights

---

## Results

### Test Set Performance

| Metric | Value |
|---|---|
| **Accuracy** | 74.68% |
| **Precision** | 0.6596  |
| **Recall** | 0.5741  |
| **F1-Score** | 0.6139 |

### Confusion Matrix

|  | Predicted: No Diabetes | Predicted: Diabetes |
|---|---|---|
| **Actual: No Diabetes** | 84 (TN) | 16 (FP) |
| **Actual: Diabetes** | 23 (FN) | 31 (TP) |

### Medical Interpretation
- **False Negatives: 23** — diabetic patients predicted as healthy ⚠️ (most critical error)
- **False Positives: 16** — healthy patients predicted as diabetic
- Malignant (No Diabetes) Recall: **84%** — correctly identifies 84% of non-diabetic cases
- Diabetic Recall: **57.41%** — catches only ~57% of actual diabetic cases; room for improvement

> In a medical context, **minimizing False Negatives** is the priority — missing a diabetic diagnosis is more dangerous than a false alarm.

---

## Visualizations

### Training Curves
![Training Curves](results/training_curves.png)

- Training accuracy stabilizes around **78–80%**, validation accuracy reaches **80–84%**
- No severe overfitting observed (curves track closely)
- Early stopping triggered before epoch 100

### Confusion Matrix
![Confusion Matrix](results/confusion_matrix.png)

---

## How to Run

### Prerequisites
```bash
pip install tensorflow scikit-learn pandas numpy matplotlib seaborn kaggle
```

### Setup Kaggle API
Create a `.env` file or set environment variables:
```
KAGGLE_USERNAME=your_username
KAGGLE_KEY=your_api_key
```

### Run
Open and execute all cells in `pima_diabetes_nn.ipynb` sequentially.

---

## Findings & Conclusions

1. The neural network achieved **74.68% accuracy**.
2. The model is better at identifying **non-diabetic** cases (84% recall) than diabetic ones (57% recall).
3. Early stopping (triggered around epoch 59) effectively prevented overfitting on this relatively small dataset.
4. Future improvements could include: handling class imbalance (SMOTE / class weights), dropout regularization, or hyperparameter tuning.

---

## Project Structure

```
neural-network-diabetes/
├── pima_diabetes_nn.ipynb      
├── README.md                   
└── results/
    ├── training_curves.png
    ├── confusion_matrix.png
    └── metrics_summary.txt
```