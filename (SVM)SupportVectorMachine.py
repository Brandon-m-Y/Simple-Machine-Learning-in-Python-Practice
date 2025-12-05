import sklearn
from sklearn import datasets
from sklearn import svm
from sklearn import metrics
from sklearn.neighbors import KNeighborsClassifier

# Load the breast cancer dataset from sklearn
cancer = datasets.load_breast_cancer()

# Prints the column names
# print(cancer.feature_names)

# Print classes to be predicted
# print(cancer.target_names)


# Define x values from the dataset
x = cancer.data

# Define y values from the dataset
y = cancer.target


# Define the train and test spilt
x_train, x_test, y_train, y_test = sklearn.model_selection.train_test_split(
        x, y, test_size=0.2, random_state=None)

# Define classes data points will be classified into
classes = ["malignant", "benign"]

# Define the actual classifier params add 3-dimension and soft margin
SVMclassifier = svm.SVC(kernel='linear', C=2)


# Train the classifier on the training data
SVMclassifier.fit(x_train, y_train)

# Use the classifier to predict values based on the test data
y_pred = SVMclassifier.predict(x_test)

# Define variable for accuracy score
accuracy = metrics.accuracy_score(y_test, y_pred)

print("SVM Accuracy: ", accuracy)

#############################################


# Define KNN Classifier for comparison
KNNclassifier = KNeighborsClassifier(n_neighbors=9)

# Train the classifier on the training data
KNNclassifier.fit(x_train, y_train)

# Use the classifier to predict values based on the test data
y_predict = KNNclassifier.predict(x_test)

# Define variable for accuracy score
KNNaccuracy = metrics.accuracy_score(y_test, y_predict)

print("KNN Accuracy: ", KNNaccuracy)
