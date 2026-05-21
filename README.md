# Feature Scaling: Min-Max Normalization Pipelines
[![Machine Learning](https://img.shields.io/badge/Domain-Feature%20Engineering-blue)](https://scikit-learn.org/)
[![Mathematics](https://img.shields.io/badge/Math-Min--Max%20Scaling%20%5B0%2C1%5D-orange)](https://en.wikipedia.org/wiki/Feature_scaling#Rescaling_(min-max_normalization))
[![Dataset](https://img.shields.io/badge/Dataset-Wine%20Chemical%20Analysis-green)](./Wine%20dataset.csv)

## 🏗️ Project Overview
When training distance-based algorithms (such as K-Nearest Neighbors, Support Vector Machines) or optimization-heavy frameworks (like Artificial Neural Networks), the numeric scale of raw features can inadvertently bias the model. If a feature spanning values in the hundreds is processed alongside a feature spanning single digits, the larger feature will dominate the model's cost function.

This repository demonstrates the technical application of **Min-Max Normalization** utilizing Scikit-Learn's `MinMaxScaler`. Using the multi-class **Wine Dataset**, this project walks through the systematic rescaling of diverse continuous attributes—such as *Alcohol*, *Malic Acid*, and *Magnesium*—into a tightly bound, uniform interval of **0 to 1**, ensuring equitable feature contribution during model optimization.

---

## 🛠️ Technical Concepts & Mechanics

### 1. The Mathematical Transformation
Normalization maps every continuous coordinate to a relative position within a fixed bounding window (typically $[0, 1]$). Each raw value $x$ within a feature column is transformed according to the formula:

$$x_{scaled} = \frac{x - x_{min}}{x_{max} - x_{min}}$$

Where:
*   $x_{min}$ = The minimum value observed in the feature column.
*   $x_{max}$ = The maximum value observed in the feature column.
*   **Result:** The entire column's landscape is compressed such that the lowest value becomes exactly **0** and the highest value becomes exactly **1**.

### 2. Normalization vs. Standardization
While both techniques resolve scale disparities, they serve distinct architectural boundaries:
*   **Standardization (`StandardScaler`):** Centers data around a mean of 0 with a standard deviation of 1. It does not cap the range and is highly robust to extreme outliers.
*   **Normalization (`MinMaxScaler`):** Compresses data into a strict, predefined range. It is highly effective when the data distribution does not follow a normal (Gaussian) curve, making it ideal for neural networks and algorithms that expect bounded input spaces.

### 3. Pipeline Distribution Auditing
Using **Matplotlib** and **Seaborn**, the workflow validates the data boundaries before and after scaling:
*   **Histograms with KDE:** Confirming that the relative frequency, skewness, and original shape of the distribution remain entirely unchanged—only the axis limits shift.
*   **Boxplots:** Monitoring boundary walls to verify that no data point escapes the strict $[0, 1]$ threshold.

---

## 💻 Tech Stack
*   **Language:** Python 3.9+
*   **Data Architecture:** Pandas, NumPy
*   **Machine Learning Toolset:** Scikit-Learn (`MinMaxScaler`)
*   **Visualization Suite:** Matplotlib, Seaborn
*   **Environment:** Jupyter Notebook

---

## 🚀 Getting Started

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/your-username/feature-scaling-normalization-ml.git](https://github.com/your-username/feature-scaling-normalization-ml.git)

2. **Install Dependencies:**
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn

3. **Run the Implementation:**
   Open `Normalization-in-Machine-Learning.ipynb` to step through the data scaling arrays and visual distribution profiles.
   
