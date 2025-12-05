import pandas as pd
import numpy as np
import sklearn
from sklearn.utils import shuffle
from sklearn.neighbors import KNeighborsClassifier
from sklearn import linear_model, preprocessing

# Read in data, put into dataframe, see top five rows
data = pd.read_csv("car.data")
data = pd.DataFrame(data)
print(data.head())

# Defining the label encoder for preprocessing
le = preprocessing.LabelEncoder()

# Changing the "buying" column into values
buying = le.fit_transform(list(data["buying"]))

# Changing the "maint" column into values
maint = le.fit_transform(list(data["maint"]))

# Changing the "door" column into values
door = le.fit_transform(list(data["door"]))

# Changing the "persons" column into values
persons = le.fit_transform(list(data["persons"]))

# Changing the "lug_boot" column into values
lug_boot = le.fit_transform(list(data["lug_boot"]))

# Changing the "safety" column into values
safety = le.fit_transform(list(data["safety"]))

# Changing the "class" column into values
clss = le.fit_transform(list(data["class"]))
print(buying)

# Define the values to be predicted
predict = "class"

# Define x and y values, zip() converts multiple columns into a single lsit
x = list(zip(buying, maint, door, persons, lug_boot, safety))
y = list(clss)


# Define the train and test spilt
x_train, x_test, y_train, y_test = sklearn.model_selection.train_test_split(
        x, y, test_size=0.2, random_state=None)

# Define the KNN Classifier model, add neighbors as parameter
model = KNeighborsClassifier(n_neighbors=9)

# Train the KNN Model with the training data
model.fit(x_train, y_train)

# Test and print Model accuracy with the test data
accuracy = model.score(x_test, y_test)
print(accuracy)

# Define variable for model predictions
predicted = model.predict(x_test)

# Loop through test data and print out predictions and actual to compare
names = ['unacc', 'acc', 'good', 'vgood']
for i in range(len(predicted)):
        print("Predicted: ", names[predicted[i]],
              "Data: ", x_test[i],
              "Actual: ", names[y_test[i]],
               )
        n = model.kneighbors([x_test[i]], 7, True)
        print("N: ", n)




