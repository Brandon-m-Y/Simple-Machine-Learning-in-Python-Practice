# Python Machine Learning Practice

A collection of machine learning algorithms and data analysis exercises covering classification, regression, clustering, and exploratory data analysis (EDA). This project demonstrates practical implementations of common ML techniques using real-world datasets.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Datasets](#datasets)
- [Usage](#usage)
- [Files Description](#files-description)

## 🎯 Overview

This project serves as a practice repository for implementing various machine learning algorithms and performing data analysis. It includes:

- **Supervised Learning**: Classification (SVM, KNN) and Regression (Linear Regression)
- **Unsupervised Learning**: Clustering (K-Means)
- **Data Analysis**: Exploratory Data Analysis and Visualizations

## ✨ Features

- Support Vector Machine (SVM) classification
- K-Nearest Neighbors (KNN) classification
- K-Means clustering
- Linear regression for prediction
- Comprehensive data visualizations
- Exploratory data analysis (EDA)

## 📁 Project Structure

```
Python Machine Learning/
├── (SVM)SupportVectorMachine.py    # SVM classification on breast cancer dataset
├── K-NearestNeighbors.py           # KNN classification on car evaluation dataset
├── KMeansClustering.py             # K-Means clustering on handwritten digits
├── LinearRegression.py             # Linear regression for student grade prediction
├── StudentDataVisualizations.py    # EDA and visualizations of student data
├── StudentGradeModel.pickle        # Saved trained linear regression model
├── car.data                        # Car evaluation dataset
└── student-mat.csv                 # Student math performance dataset
```

## 📦 Requirements

Install the required packages using pip:

```bash
pip install scikit-learn pandas numpy matplotlib seaborn plotly
```

### Dependencies

- **scikit-learn** - Machine learning algorithms and utilities
- **pandas** - Data manipulation and analysis
- **numpy** - Numerical computing
- **matplotlib** - Static plotting
- **seaborn** - Statistical data visualization
- **plotly** - Interactive visualizations

## 📊 Datasets

### 1. Breast Cancer Dataset (Built-in)
- **Source**: scikit-learn's built-in dataset
- **Purpose**: Binary classification (malignant vs benign)
- **Features**: 30 numerical features
- **Used in**: `(SVM)SupportVectorMachine.py`

### 2. Car Evaluation Dataset (`car.data`)
- **Source**: UCI Machine Learning Repository
- **Purpose**: Multi-class classification (car acceptability)
- **Features**: Buying price, maintenance, doors, persons, lug boot, safety
- **Classes**: unacc (unacceptable), acc (acceptable), good, vgood (very good)
- **Used in**: `K-NearestNeighbors.py`

### 3. Handwritten Digits Dataset (Built-in)
- **Source**: scikit-learn's built-in dataset
- **Purpose**: Clustering demonstration
- **Features**: 64 features (8x8 pixel images)
- **Classes**: 10 clusters (digits 0-9)
- **Used in**: `KMeansClustering.py`

### 4. Student Math Performance Dataset (`student-mat.csv`)
- **Source**: UCI Machine Learning Repository
- **Purpose**: Regression (grade prediction) and EDA
- **Features**: Student demographics, academic performance, lifestyle factors
- **Target**: G3 (final grade, 0-20 scale)
- **Used in**: `LinearRegression.py`, `StudentDataVisualizations.py`

## 🚀 Usage

### 1. Support Vector Machine Classification

Classifies breast cancer tumors as malignant or benign using SVM and compares performance with KNN:

```bash
python "(SVM)SupportVectorMachine.py"
```

**Output**: 
- SVM accuracy score
- KNN accuracy score for comparison

**Key Features**:
- Linear kernel with soft margin (C=2)
- 80/20 train-test split
- Comparative analysis with KNN classifier

### 2. K-Nearest Neighbors Classification

Predicts car acceptability based on various car attributes:

```bash
python K-NearestNeighbors.py
```

**Output**: 
- Model accuracy
- Detailed predictions with actual vs predicted values
- K-nearest neighbors analysis for each test sample

**Key Features**:
- Label encoding for categorical features
- K=9 neighbors
- Predictions with class name mappings

### 3. K-Means Clustering

Performs unsupervised clustering on handwritten digit images:

```bash
python KMeansClustering.py
```

**Output**: 
- Clustering evaluation metrics including:
  - Inertia (within-cluster sum of squares)
  - Homogeneity score
  - Completeness score
  - V-measure score
  - Adjusted Rand Index
  - Adjusted Mutual Information
  - Silhouette score

**Key Features**:
- Automatic cluster number detection (10 clusters for digits 0-9)
- Feature scaling for optimal performance
- Comprehensive clustering metrics

### 4. Linear Regression

Predicts student final grades (G3) based on academic and personal factors:

```bash
python LinearRegression.py
```

**Output**: 
- Model coefficients and intercept
- Predicted vs actual values for test samples
- Scatter plot visualization (G1 vs G3 correlation)

**Key Features**:
- Uses saved model from `StudentGradeModel.pickle` (if available)
- Includes model training loop (commented out) to save best model
- Features: G1, G2, studytime, failures, absences, freetime, health, traveltime

### 5. Student Data Visualizations

Performs comprehensive exploratory data analysis on student performance:

```bash
python StudentDataVisualizations.py
```

**Output**: Multiple visualizations including:
- Dataset shape and head preview
- Distribution histogram of final grades (G3)
- Pair plot showing G1, G2, G3 relationships
- Box plots: Grade by gender, study time, parental education
- Alcohol consumption vs grades analysis
- Correlation heatmap of all numeric variables
- Interactive scatter plot dashboard (Plotly)

**Key Features**:
- Statistical distribution analysis
- Relationship exploration between variables
- Correlation analysis
- Interactive visualizations

## 📝 Files Description

### `(SVM)SupportVectorMachine.py`
Implements Support Vector Machine classifier for binary classification. Uses the breast cancer dataset to classify tumors as malignant or benign. Includes a comparison with K-Nearest Neighbors classifier.

### `K-NearestNeighbors.py`
Implements KNN classifier for multi-class classification on car evaluation data. Preprocesses categorical data using label encoding and provides detailed prediction analysis.

### `KMeansClustering.py`
Demonstrates unsupervised learning using K-Means clustering on handwritten digit images. Evaluates clustering performance using multiple metrics.

### `LinearRegression.py`
Predicts student final grades using linear regression. Trains on student academic and behavioral features to predict G3 (final grade). Includes model persistence using pickle and visualization capabilities.

### `StudentGradeModel.pickle`
Saved trained linear regression model that predicts student final grades (G3). This file is loaded by `LinearRegression.py` to make predictions without retraining. The model was saved after training on multiple iterations to capture the best performing model.

### `StudentDataVisualizations.py`
Comprehensive exploratory data analysis script that creates various visualizations to understand student performance patterns, relationships between variables, and correlations.

## 🔍 Key Concepts Demonstrated

- **Train-Test Split**: Proper data splitting for model evaluation
- **Data Preprocessing**: Label encoding for categorical variables
- **Feature Scaling**: Normalization for clustering algorithms
- **Model Evaluation**: Accuracy scores, clustering metrics
- **Model Persistence**: Saving and loading trained models
- **Data Visualization**: Static and interactive plots
- **Exploratory Data Analysis**: Understanding data distributions and relationships

## 📚 Learning Outcomes

This project demonstrates:
- Implementation of various ML algorithms from scratch using scikit-learn
- Proper data preprocessing and feature engineering
- Model evaluation and comparison
- Data visualization techniques
- Best practices in machine learning workflows

## 🤝 Notes

- Some scripts include commented code sections (e.g., model training loops) that can be uncommented if you want to retrain models
- The linear regression script expects a saved model file (`StudentGradeModel.pickle`); uncomment the training section if the file doesn't exist
- All scripts use random train-test splits; results may vary between runs
- Visualization scripts will open interactive windows; ensure you have appropriate display settings

---

**Note**: This is an educational project for practicing machine learning concepts. For production use, additional considerations such as cross-validation, hyperparameter tuning, and model validation should be implemented.

