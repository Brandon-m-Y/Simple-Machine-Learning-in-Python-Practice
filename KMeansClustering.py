import numpy as np
from sklearn.preprocessing import scale
from sklearn.datasets import load_digits
from sklearn.cluster import KMeans
from sklearn import metrics

# Load the built-in handwritten digits dataset
digits = load_digits()

# Scale the features to zero mean and unit variance (important for KMeans)
data = scale(digits.data)

# True labels (0-9) for each image - useful for evaluation, not for training the clusterer
y = digits.target

# Set number of clusters dynamically
k = len(np.unique(y))

# Get instances and features
samples, features = data.shape

# Measure accuracy of K Means
def bench_k_means(estimator, name, data):
    estimator.fit(data)
    print('%-9s\t%i\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f'
          % (name, estimator.inertia_,
             metrics.homogeneity_score(y, estimator.labels_),
             metrics.completeness_score(y, estimator.labels_),
             metrics.v_measure_score(y, estimator.labels_),
             metrics.adjusted_rand_score(y, estimator.labels_),
             metrics.adjusted_mutual_info_score(y,  estimator.labels_),
             metrics.silhouette_score(data, estimator.labels_,
                                      metric='euclidean')))


# Define the classifier
classifier = KMeans(n_clusters=k, init="random", n_init=10)

# Pass the classifier to the accuracy function
bench_k_means(classifier, "1", data=data)


