# Crop Yield Prediction Using Artificial Neural Networks (ANN)

A regression-based Artificial Neural Network (Multi-Layer Perceptron) built in Python and TensorFlow/Keras to predict crop yield (`Yield_t_ha`) from agronomic, soil, and climate variables.

---

## Project Overview

Accurately estimating crop yield helps guide resource allocation, irrigation planning, and harvest forecasting. This project implements a feedforward neural network from data preprocessing through hyperparameter evaluation using `Agricultural_Intelligence_ANN.csv`.

### Core Neural Network Concepts Covered
- **Perceptron Architecture:** Stacked `Dense` layers computing weighted sums plus bias (\(z = \sum w_i x_i + b\)) across 56 preprocessed input features.
- **Activation Functions:** `ReLU` activation in hidden layers to introduce non-linearity without vanishing gradients, paired with a `Linear` output neuron for continuous regression.
- **Loss Function:** Mean Squared Error (`MSE`) to quantify prediction residuals and penalize large yield errors.
- **Forward & Backward Propagation:** Forward passes compute yield estimates while backpropagation applies the chain rule to calculate weight gradients (\(\frac{\partial L}{\partial w}\)) and update weights from output to input.
- **Learning Rate Optimization:** Evaluated multiple learning rates (`0.01`, `0.001`, `0.0001`) using the Adam optimizer to analyze convergence speed and validation stability.

---

## Project Structure

```text
Crop Yield/
├── Agricultural_Intelligence_ANN.csv   # Raw agricultural dataset (6,600 records)
├── Crop_yield.ipynb                    # Main Jupyter Notebook with code, plots & analysis
└── README.md                           # Project documentation
```

---

## Workflow & Methodology

1. **Data Cleaning & Preprocessing**
   - Removed 504 incomplete rows containing missing (`NaN`) values, leaving 6,096 clean records.
   - Dropped non-predictive identifier columns (`Record_ID`, `Farm_ID`).
   - Applied `StandardScaler` to numerical features and `OneHotEncoder` to categorical columns (`Region`, `Crop_Type`, `Season`, `Soil_Type`), yielding 56 model inputs.
   - Split data into **80% training (4,876 samples)** and **20% testing (1,220 samples)**.

2. **Model Architecture**
   - **Input Layer:** 56 features
   - **Hidden Layer 1:** 64 perceptrons (`ReLU`)
   - **Hidden Layer 2:** 32 perceptrons (`ReLU`)
   - **Output Layer:** 1 perceptron (`Linear`)

3. **Training & Evaluation**
   - Compiled with `Adam(learning_rate=0.001)` and `MSE` loss.
   - Tracked training vs. validation loss across 80 epochs, identifying optimal generalization around **Epoch 12** (`val_loss ≈ 0.68`, `val_mae ≈ 0.65 t/ha`).
   - Verified generalization on unseen test data using MSE, MAE (`t/ha`), and Actual vs. Predicted scatter diagnostics.

---

## How to Run

1. **Clone or open the project folder** in VS Code.
2. **Install required dependencies:**
   ```bash
   pip install numpy pandas scikit-learn tensorflow matplotlib ipykernel
   ```
3. **Open `Crop_yield.ipynb`**, select your Python kernel, and click **Run All**.
