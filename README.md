# Asteroid PHA Classification using Machine Learning

## Overview

This project applies machine learning to classify whether an asteroid is a **Potentially Hazardous Asteroid (PHA)** using NASA asteroid data.

The notebook follows a full supervised learning workflow, including data exploration, preprocessing, feature selection, model training, evaluation, and interpretation. Three different classification models were compared:

- Logistic Regression
- Random Forest
- Multi-Layer Perceptron (Neural Network)

The aim was to identify which model performed best for hazardous asteroid classification and which asteroid features contributed most strongly to the predictions.

---

## Key Results

- **Random Forest** achieved the strongest overall performance
- **Logistic Regression** performed well as a simpler baseline model
- The **Neural Network** also performed strongly, but did not outperform Random Forest
- The most important predictive feature was **Minimum Orbit Intersection**
- Other highly important features included **Absolute Magnitude** and **Estimated Diameter**

---

## Dataset

The dataset contains asteroid observations and orbital / physical characteristics, alongside a target variable indicating whether the asteroid is hazardous.

The target variable:

- `Hazardous = 1` → Potentially Hazardous Asteroid
- `Hazardous = 0` → Not hazardous

During preprocessing, identifier and non-predictive columns were removed, missing values were checked, and the target was encoded for binary classification.

---

## Project Workflow

### 1. Data Exploration
The dataset was inspected to understand:

- column structure
- feature types
- missing values
- target distribution

### 2. Data Preprocessing
Preprocessing steps included:

- removing identifier or irrelevant columns
- encoding the `Hazardous` target as `0` and `1`
- splitting the data into training and testing sets using stratification
- applying feature scaling where appropriate

### 3. Model Training
Three machine learning models were trained and evaluated:

- Logistic Regression
- Random Forest Classifier
- Multi-Layer Perceptron (MLP)

### 4. Model Evaluation
Each model was assessed using:

- precision
- recall
- F1-score
- confusion matrix

### 5. Model Interpretation
The Random Forest model was further analysed using feature importance scores to identify which asteroid characteristics were most useful for classification.

The MLP model was also analysed using its training loss curve.

---

## Model Performance

### Logistic Regression
- **Precision:** 0.855
- **Recall:** 0.861
- **F1-score:** 0.858

### Random Forest
- **Precision:** 0.993
- **Recall:** 0.993
- **F1-score:** 0.993

### Neural Network (MLP)
- **Precision:** 0.964
- **Recall:** 0.881
- **F1-score:** 0.920

---

## Performance Summary

The **Random Forest model performed best by a large margin**, achieving near-perfect classification metrics across precision, recall, and F1-score.

The **Neural Network** also performed strongly, but did not match the consistency of Random Forest.

**Logistic Regression** provided a useful baseline and still achieved solid performance, showing that the dataset has strong predictive structure even with a simpler linear model.

---

## Feature Importance

The Random Forest feature importance analysis showed that the most influential features for hazardous asteroid classification were:

1. **Minimum Orbit Intersection**
2. **Absolute Magnitude**
3. **Estimated Diameter in KM (max)**
4. **Estimated Diameter in KM (min)**
5. **Perihelion Distance**

This suggests that orbital proximity and asteroid size were the most important factors in determining whether an asteroid was classified as potentially hazardous.

### Random Forest Feature Importance
![Random Forest Feature Importance](outputs/rf_feature_importance.png)

---

## Confusion Matrices

### Logistic Regression
![Logistic Regression Confusion Matrix](outputs/cm_logistic_regression.png)

### Random Forest
![Random Forest Confusion Matrix](outputs/cm_random_forest.png)

### Neural Network
![Neural Network Confusion Matrix](outputs/cm_neural_network.png)

---

## Neural Network Training Curve

The MLP training loss curve provides a visual indication of how the neural network learned over time.

![MLP Loss Curve](outputs/mlp_loss_curve.png)

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Jupyter Notebook

---

## How to Run

### 1. Clone the repository

```
git clone https://github.com/benjmoh/asteroid-pha-classification.git
cd asteroid-pha-classification
```

### 2. Install dependencies

```
pip install -r requirements.txt
```

### 3. Launch Jupyter Notebook

```
jupyter notebook
```

### 4. Open the notebook

Open the file:

```
asteroid-pha-classification.ipynb
```

Run the notebook cells from top to bottom to reproduce the full machine learning workflow, including:

- data exploration  
- preprocessing and feature selection  
- train/test splitting  
- model training (Logistic Regression, Random Forest, Neural Network)  
- model evaluation using confusion matrices  
- feature importance analysis  
- neural network training loss visualisation