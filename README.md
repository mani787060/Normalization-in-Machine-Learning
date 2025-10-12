## Normalization in Machine Learning

# Overview:-
-> This project explores the concept of **Normalization**, a feature scaling technique that rescales numerical features into a fixed range, typically between 0 and 1.  
-> Normalization ensures that all variables contribute equally to the model and prevents features with large ranges from dominating others.

# Objectives:-
-> Understand the concept and importance of normalization.  
-> Learn how to use `MinMaxScaler` from `sklearn.preprocessing`.  
-> Compare the distribution of features before and after normalization.  
-> Visualize how normalization affects data values and patterns.


# Techniques / Concepts Used:-
-> "MinMaxScaler" from `sklearn.preprocessing`  
-> Data visualization using **Matplotlib** and **Seaborn**  
-> Comparison between **Standardization** and **Normalization**  
-> Real dataset demonstration using a CSV file  


# Dataset:-
-> A sample dataset containing numerical columns was used to demonstrate normalization effects.  
-> Each column’s values were scaled between 0 and 1 using `MinMaxScaler`.


# Implementation Steps:-
1. Import required libraries (`numpy`, `pandas`, `matplotlib`, `sklearn`)  
2. Load the dataset  
3. Apply `MinMaxScaler` for feature scaling  
4. Compare data before and after normalization  
5. Visualize feature distributions using boxplots and histograms  


# Key Observations:-
-> Normalization compresses values into a 0–1 range.  
-> It’s best suited for algorithms sensitive to scale (like KNN, SVM, Neural Networks).  
-> Unlike standardization, normalization depends on the data’s **min** and **max** values.  


# Conclusion:-
-> Normalization ensures consistent feature scaling across datasets, which improves model performance and stability, especially for distance-based algorithms.


# Technologies Used:-
-> Python   
-> NumPy  
-> Pandas  
-> Scikit-learn  
-> Matplotlib  
-> Seaborn  
**Mani Ratan**  
Learning Machine Learning through hands-on, topic-based projects 🚀  
