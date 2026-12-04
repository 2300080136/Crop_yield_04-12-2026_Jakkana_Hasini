# Crop Yield Prediction Using Artificial Neural Networks (ANN)

An end-to-end Artificial Neural Network project built in Python and TensorFlow/Keras to predict crop yield (`Yield_t_ha`) across regression, binary classification, and multiclass yield-tier tasks using `Agricultural_Intelligence_ANN.csv`.

---

## Project Overview

Accurately estimating crop yield supports better irrigation planning, fertilizer allocation, and harvest forecasting. This project implements a Multi-Layer Perceptron (MLP) workflow covering data preprocessing, forward and backward propagation, gradient-based optimization, regularization, and model persistence.

### Neural Network Concepts Demonstrated
- **Perceptron & MLP Architecture:** Stacked `Dense` layers computing weighted sums plus bias (\(z = \sum w_i x_i + b\)) across 56 scaled and encoded agricultural features.
- **Activation Functions:** `ReLU` in hidden layers to model non-linear agronomic relationships without vanishing gradients, paired with `Linear` (regression), `Sigmoid` (binary classification), and `Softmax` (multiclass tier classification) output neurons.
- **Loss Functions & Backpropagation:** Applied `MSE`, `Binary Crossentropy`, and `Sparse Categorical Crossentropy` losses using chain-rule gradient computation (\(\frac{\partial L}{\partial w}\)) and backward weight updates via the Adam optimizer.
- **Optimization & Regularization:** Compared learning rates (`0.01`, `0.001`, `0.0001`) and reduced late-epoch overfitting using `Dropout` and `EarlyStopping`.

---

## Submission & Folder Structure

```text
StudentName_Crop_Yield_ANN/
├── Agricultural_Intelligence_ANN.csv   # Raw agricultural dataset (6,600 records)
├── Crop_yield.ipynb                    # Executed Jupyter Notebook with code, plots & analysis
├── experiment_tracker.csv              # Summary table of model experiments & test metrics
├── preprocessor.pkl                    # Saved StandardScaler + OneHotEncoder pipeline
├── crop_yield_regression.keras         # Saved regularized regression ANN model
├── crop_yield_binary.keras             # Saved binary yield classifier (High vs. Low)
├── crop_yield_multiclass.keras         # Saved 3-tier yield classifier (Low/Medium/High)
└── README.md                           # Project overview & execution instructions
```

---

## Workflow & Methodology

1. **Data Cleaning & Preprocessing**
   - Removed 504 incomplete rows containing missing (`NaN`) values, retaining 6,096 clean records.
   - Excluded non-predictive identifier columns (`Record_ID`, `Farm_ID`).
   - Standardized 22 numerical features with `StandardScaler` and one-hot encoded 6 categorical features (`Region`, `Crop_Type`, `Season`, `Soil_Type`, etc.), producing 56 input features.
   - Split records into **80% training (4,876 samples)** and **20% testing (1,220 samples)**.

2. **Model Architectures**
   - **Regression ANN:** `Input(56) -> Dense(64, ReLU) -> Dense(32, ReLU) -> Dense(1, Linear)` (plus a regularized variant with `Dropout` and `EarlyStopping`).
   - **Binary Classifier (High vs. Low Yield):** `Input(56) -> Dense(64, ReLU) -> Dense(32, ReLU) -> Dense(1, Sigmoid)`.
   - **Multiclass Classifier (Low / Medium / High Yield Tiers):** `Input(56) -> Dense(64, ReLU) -> Dense(32, ReLU) -> Dense(3, Softmax)`.

3. **Key Findings & Agricultural Interpretation**
   - A moderate learning rate (`0.001`) achieved the best balance between convergence speed and validation stability compared to `0.01` (early oscillation/overfitting) and `0.0001` (slow convergence).
   - Unregularized regression reached optimal validation performance around Epoch 12–21 before drifting upward, which `Dropout` and `EarlyStopping` effectively controlled.
   - All model metrics, diagnostic plots, and sample yield comparisons (`t/ha`) are logged in `Crop_yield.ipynb` and `experiment_tracker.csv`.

---

## How to Run

1. **Install required dependencies:**
   ```bash
   pip install numpy pandas scikit-learn tensorflow matplotlib joblib ipykernel
   ```
2. **Open `Crop_yield.ipynb` in VS Code**, select your Python kernel, and click **Restart → Run All** to reproduce all outputs, plots, saved `.keras` models, and `experiment_tracker.csv`.
