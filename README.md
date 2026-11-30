# Perceptron from Scratch: Classification and Regression

**CS601T: Deep Learning | Programming Assignment I | Group 29 | Autumn 2026**

A single-neuron perceptron implemented entirely from scratch (NumPy only) and trained with batch gradient descent. It is applied to:

- **Classification** on a linearly separable (LS) and a non-linearly separable (NLS) 3-class dataset, using **logistic** and **tanh** activations with the **one-against-one (OvO)** strategy.
- **Regression** on a univariate and a bivariate dataset, using a **linear** activation.

No perceptron, neural network, or gradient descent libraries are used. NumPy handles array arithmetic, Pandas loads the data, and Matplotlib draws the plots.

## Team

| Name | Roll Number |
|------|-------------|
| Deepthimanth | MC23BT008 |
| Sujith | CS23BT023 |
| Dayakar | CS23BT047 |

## Repository Structure

```
.
├── Group29_Assignment1_code/
│   ├── perceptron.py              # Perceptron + batch gradient descent (logistic / tanh / linear)
│   ├── ovo.py                     # One-against-one multi-class wrapper (majority voting)
│   ├── metrics.py                 # Confusion matrix, precision, recall, F-measure, RMSE, %RMSE
│   ├── plotting.py                # Error curves, decision regions, regression fit and scatter plots
│   ├── utils.py                   # Per-class 70/30 split (classification), 70/30 split (regression)
│   ├── load_data.py               # Dataset loaders
│   ├── run_classification_ls.py   # LS classification experiment
│   ├── run_classification_nls.py  # NLS classification experiment
│   └── run_regression.py          # Univariate + bivariate regression experiments
├── Group29/
│   └── Group29/
│       ├── Classification/
│       │   ├── LS_Group29/        # Class1.txt, Class2.txt, Class3.txt (500 points each)
│       │   └── NLS_Group29.txt    # 500 + 500 + 700 points
│       └── Regression/
│           ├── UnivariateData/29.csv
│           └── BivariateData/29.csv
├── outputs/                       # Generated plots (created when scripts run)
├── Group29_Assignment1_report.pdf
└── README.md
```

## Requirements

- Python 3.8+
- NumPy
- Pandas
- Matplotlib

```bash
pip install numpy pandas matplotlib
```

## How to Run

The scripts read the data from `Group29/Group29/...` and write plots to `outputs/`, both relative to the directory you run from. Put the code files and the `Group29/` data folder together (or edit the `DATA_PATH` / `UNIVARIATE_PATH` / `BIVARIATE_PATH` constants at the top of each `run_*.py` script), then run:

```bash
# Classification: LS dataset (logistic and tanh)
python run_classification_ls.py

# Classification: NLS dataset (logistic and tanh)
python run_classification_nls.py

# Regression: univariate and bivariate datasets
python run_regression.py
```

Each script prints training progress and test metrics to the console and saves all plots to `outputs/`.

## Experimental Setup

| Setting | Classification | Regression |
|---------|---------------|------------|
| Activation | Logistic, tanh | Linear |
| Learning rate (η) | 0.05 | 0.01 |
| Epochs | 300 | 300 |
| Training method | Batch gradient descent on MSE | Batch gradient descent on MSE |
| Train/test split | 70% / 30% per class | 70% / 30% |
| Multi-class strategy | One-against-one (3 pairwise perceptrons, majority vote) | n/a |
| Split seed | 29 | 29 |

Update rule: with error `E = (1/2N) Σ (tᵢ − oᵢ)²`, `δᵢ = (tᵢ − oᵢ) f′(netᵢ)`, `ΔW = (η/N) Σ δᵢ xᵢ`, and `Δb = (η/N) Σ δᵢ`.

## Results

### Classification (test data)

| Dataset | Activation | Accuracy | Mean Precision | Mean Recall | Mean F-measure |
|---------|-----------|----------|----------------|-------------|----------------|
| LS (1050 train / 450 test) | Logistic | 99.56% | 0.9956 | 0.9956 | 0.9956 |
| LS | Tanh | 100.00% | 1.0000 | 1.0000 | 1.0000 |
| NLS (1190 train / 510 test) | Logistic | 34.31% | 0.1228 | 0.2778 | 0.1703 |
| NLS | Tanh | 41.18% | 0.1373 | 0.3333 | 0.1944 |

### Regression

| Dataset | Train RMSE | Train %RMSE | Test RMSE | Test %RMSE |
|---------|-----------|-------------|-----------|------------|
| Univariate | 0.5207 | 40.27% | 0.5858 | 53.30% |
| Bivariate | 1.9477 | 23.94% | 1.9511 | 24.17% |

Full confusion matrices, per-class precision/recall/F-measure, and all plots (error vs. epochs, pairwise and combined decision regions, model vs. target, target vs. model scatter) are in the [report](Group29_Assignment1_report.pdf).

## Key Observations

- **LS data:** a linear perceptron separates the classes almost perfectly (99.56% logistic, 100% tanh). Error curves converge smoothly and the decision boundaries are clean.
- **Tanh vs. logistic:** tanh was equal or slightly better on both classification datasets, likely due to its symmetric output range and steeper gradients near the boundary.
- **NLS data:** accuracy collapses to 34.3% (logistic) and 41.2% (tanh), close to the chance baseline. The classes are concentric and cannot be split by straight lines, and most samples of classes 0 and 1 are predicted as class 2. This shows the limitation of a single-layer perceptron: non-linear data needs feature transformation or a multi-layer network.
- **Univariate regression:** a linear fit captures only the general trend of a non-linear target, so test %RMSE (53.30%) is higher than train (40.27%).
- **Bivariate regression:** train and test %RMSE are nearly identical (23.94% vs. 24.17%), indicating good generalization with no overfitting.

## Acknowledgements

Course: CS601T Deep Learning, Autumn 2026 (Programming Assignment I).
