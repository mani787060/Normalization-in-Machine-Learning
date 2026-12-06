# Feature Scaling in Machine Learning: Min-Max Normalization

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-MinMaxScaler-orange)
![Machine Learning](https://img.shields.io/badge/Domain-Machine%20Learning-green)
![Feature Engineering](https://img.shields.io/badge/Topic-Feature%20Scaling-purple)
![Dataset](https://img.shields.io/badge/Dataset-Wine%20Dataset-yellow)

A practical demonstration of **Min-Max Normalization** using Python and Scikit-learn. This project explores how feature scaling transforms numerical attributes into a common range and why it is an important preprocessing step in machine learning.

---

## Project Overview

Machine learning datasets often contain numerical features with significantly different ranges. For example, one feature may contain values between 0 and 10, while another may contain values in the hundreds.

When these features are used directly by scale-sensitive algorithms, features with larger numerical magnitudes can have a disproportionate influence on distance calculations or optimization.

This project demonstrates **Min-Max Normalization** using Scikit-learn's `MinMaxScaler` on the Wine dataset.

The objective is to understand how normalization rescales numerical features into a predefined range, typically `[0, 1]`, while preserving their relative ordering.

## Project Objectives

- Understand the importance of feature scaling in machine learning.
- Learn how Min-Max Normalization works mathematically.
- Apply Scikit-learn's `MinMaxScaler` to numerical features.
- Compare feature values before and after normalization.
- Understand the difference between normalization and standardization.
- Use visualizations to examine the effect of scaling on feature distributions.

## Dataset

**Dataset:** Wine Dataset

The project uses the `Wine dataset.csv` file available in this repository.

The Wine dataset contains chemical measurements associated with wine samples. Examples of numerical attributes discussed in this project include:

- Alcohol
- Malic Acid
- Magnesium

These features can have different numerical ranges, making the dataset suitable for demonstrating feature scaling.

**Dataset file:** `Wine dataset.csv`

## Understanding Min-Max Normalization

Min-Max Normalization is a feature-scaling technique that transforms numerical values into a specified range.

The most commonly used range is `[0, 1]`.

### Mathematical Formula

For an individual feature, the transformation is:

\[
X_{scaled} = \frac{X-X_{min}}{X_{max}-X_{min}}
\]

Where:

- \(X\) = Original feature value.
- \(X_{min}\) = Minimum value of that feature.
- \(X_{max}\) = Maximum value of that feature.
- \(X_{scaled}\) = Normalized feature value.

After transformation:

- The minimum value becomes 0.
- The maximum value becomes 1.
- Other values are mapped proportionally between 0 and 1.

### Example

Suppose a numerical feature contains the following values:

```python
[10, 20, 30, 40, 50]
```

Its minimum is 10 and maximum is 50.

After Min-Max Normalization:

```python
[0.00, 0.25, 0.50, 0.75, 1.00]
```

This demonstrates how values with different numerical magnitudes can be represented on a common scale.

## Normalization vs. Standardization

Normalization and standardization are two commonly used feature-scaling techniques.

| Aspect | Min-Max Normalization | Standardization |
|---|---|---|
| Scikit-learn class | `MinMaxScaler` | `StandardScaler` |
| Transformation | Uses minimum and maximum | Uses mean and standard deviation |
| Typical result | Values between 0 and 1 | Mean 0, standard deviation 1 |
| Output range | Bounded | Not bounded |
| Outlier sensitivity | Sensitive | Can also be influenced by outliers |
| Common applications | Neural networks and bounded inputs | Many linear models and distance-based algorithms |

### Min-Max Normalization

Min-Max scaling is useful when a model benefits from numerical inputs within a fixed range.

However, it is sensitive to outliers because extreme minimum or maximum values can compress the remaining observations into a smaller interval.

### Standardization

Standardization transforms features to have approximately zero mean and unit variance.

It does not restrict values to a fixed interval and should not be considered completely resistant to outliers.

The appropriate technique depends on the dataset and the requirements of the machine learning algorithm.

## Visualization and Distribution Analysis

Visual inspection helps understand how feature scaling changes numerical values.

The project uses Matplotlib and Seaborn for distribution analysis.

### 1. Histograms with KDE

Histograms and Kernel Density Estimation (KDE) curves help examine:

- Feature distributions before scaling.
- Feature distributions after scaling.
- Changes in numerical ranges.
- Whether the overall distribution shape is preserved.

Min-Max scaling is a linear transformation, so it preserves the relative ordering and overall distribution shape, although the numerical axis changes.

### 2. Boxplots

Boxplots help inspect:

- Minimum and maximum values.
- Median and quartiles.
- Spread of numerical features.
- Potential outliers.

They also help visually verify the resulting numerical boundaries when the scaler is fitted on the same data being examined.

## Workflow

The project focuses on the following feature-scaling workflow:

1. Load the Wine dataset using Pandas.
2. Inspect the numerical features.
3. Identify differences in feature ranges.
4. Apply Min-Max Normalization using `MinMaxScaler`.
5. Examine the transformed feature values.
6. Compare original and normalized distributions.
7. Visualize feature distributions using Matplotlib and Seaborn.
8. Understand the importance of scaling during machine learning preprocessing.

## Implementation Preview

Scikit-learn provides a convenient implementation of Min-Max Normalization.

```python
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# Load the dataset
df = pd.read_csv("Wine dataset.csv")

# Select numerical features
X = df.select_dtypes(include=["number"])

# Initialize the scaler
scaler = MinMaxScaler()

# Apply normalization
X_scaled = scaler.fit_transform(X)

# Convert the result into a DataFrame
normalized_df = pd.DataFrame(
    X_scaled,
    columns=X.columns
)

print(normalized_df.head())
```

*Note: This is a minimal illustrative example. For a predictive machine learning workflow, split the data first, fit the scaler only on the training features, and use `transform()` on the test features to prevent data leakage.*

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Dataset loading and manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Feature scaling with `MinMaxScaler` |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Jupyter Notebook | Interactive implementation |

## Repository Structure

```text
Normalization-in-Machine-Learning/
│
├── Normalisation.ipynb
├── Wine dataset.csv
└── README.md
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/mani787060/Normalization-in-Machine-Learning.git
```

### 2. Navigate to the project directory

```bash
cd Normalization-in-Machine-Learning
```

### 3. Install dependencies

```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
```

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open `Normalisation.ipynb` and execute the notebook cells to explore the implementation.

## Key Learnings

Through this project, the following concepts are explored:

- Why feature scaling matters in machine learning.
- How Min-Max Normalization works mathematically.
- How to implement `MinMaxScaler` using Scikit-learn.
- How normalization changes numerical feature ranges.
- How to compare original and transformed distributions.
- How normalization differs from standardization.
- Why preprocessing decisions depend on the machine learning algorithm.

## Possible Improvements

Some useful extensions for this project include:

- Compare Min-Max Normalization with Standardization.
- Experiment with `RobustScaler`.
- Compare model performance before and after scaling.
- Visualize feature distributions using additional plots.
- Build a complete preprocessing pipeline using Scikit-learn.
- Investigate the effect of outliers on different scaling techniques.

## Final Takeaway

Feature scaling is an important part of machine learning preprocessing, particularly for algorithms that depend on distances or gradient-based optimization.

Min-Max Normalization provides a simple way to transform numerical features into a common range. Understanding when and how to apply it helps build more reliable machine learning workflows.

---

**Author:** Mani Ratan

**GitHub:** [mani787060](https://github.com/mani787060)

**Repository:** [Normalization-in-Machine-Learning](https://github.com/mani787060/Normalization-in-Machine-Learning)
