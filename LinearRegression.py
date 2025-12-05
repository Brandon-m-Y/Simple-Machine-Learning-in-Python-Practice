import sklearn.model_selection
import pandas as pd
import numpy as np
from sklearn import linear_model
from sklearn.utils import shuffle
import matplotlib.pyplot as pyplot
import pickle
from matplotlib import style
import seaborn as sns

# Open and save file to a variable
data = pd.read_csv(
    "student-mat.csv",
    sep=";")

# Choose the columns that we will be using (Change to fine tune accuracy)
data = data[["G1", "G2", "G3", "studytime", "failures", "absences", "freetime", "health", "traveltime"]]

# Choose the variable that we will be trying to predict
predict = "G3"

# Save all but the predict variable into an array for x-axis values
x = np.array(data.drop([predict], 1))

# Save only the predict variable into an array  for y-axis values
y = np.array(data[predict])

# Define the train and test spilt
x_train, x_test, y_train, y_test = sklearn.model_selection.train_test_split(
        x, y, test_size=0.2, random_state=None)

# Comment out training after use, best model already saved
'''
best_score = 0
for _ in range(30):
    # Define the train and test spilt: train 30 times, keep best model
    x_train, x_test, y_train, y_test = sklearn.model_selection.train_test_split(
        x, y, test_size=0.2, random_state=None)  # random_state=None for true randomness
    # Comment out training and model saving process after saving initial model
    # Define the linear model
    linear = linear_model.LinearRegression()

    # Train the linear model
    linear.fit(x_train, y_train)

    # Measure and print accuracy of the linear model
    accuracy = linear.score(x_test, y_test)
    print(accuracy)

    # Only saves if current iteration is better than last iteration
    if accuracy > best_score:
        best_score = accuracy

        # Save the model; so we don't have to constantly retrain to use
        with open("StudentGradeModel.pickle", "wb") as f:
            pickle.dump(linear, f)
'''

# Load the saved model
pickle_in = open("StudentGradeModel.pickle", "rb")
linear = pickle.load(pickle_in)

# Print the coefficients and intercepts
print("Coefficients: ", linear.coef_)
print("Intercept: ", linear.intercept_)

# Finally define variable to store the model predictions
predictions = linear.predict(x_test)


# Print the predicted values and actual values for each student to compare
for i in range(len(predictions)):
    print("Predicted Value: ", predictions[i],  x_test[i], "Actual Value: ", y_test[i])


# Plot linear results in scatter plot G3 (Y) - G1 (X) correlation
p = 'G1'
style.use("ggplot")
pyplot.scatter(data[p], data["G3"])
pyplot.xlabel(p)
pyplot.ylabel("Final Grade")
pyplot.title("Grade 1 Vs Final Grade Correlation")
pyplot.show()


