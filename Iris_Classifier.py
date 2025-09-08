# Import the necessary libraries
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# Step 1: Load the dataset
# Iris dataset is a classic for machine learning.
# It contains 150 samples of iris flowers, with 4 features and 3 classes.
iris = load_iris()
X = iris.data  # The features (sepal length, sepal width, etc.)
y = iris.target  # The target classes (species of iris flower)

# Step 2: Split the data into training and testing sets
# We use 80% of the data for training the model and 20% for testing its performance.
# This ensures that we evaluate the model on unseen data.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 3: Train the model
# We will use the K-Nearest Neighbors (KNN) algorithm, a simple yet effective classifier.
# n_neighbors=3 means the model will consider the 3 closest data points to make a prediction.
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)

# Step 4: Evaluate the model
# Now we use the trained model to predict the class of the test data.
# The accuracy_score function compares our model's predictions with the actual values.
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

# Step 5: Print the result
# The final output will show the accuracy of your classification model.
print("---") # Just for formatting in the output
print("Project: Iris Flower Classifier")
print(f"Model trained using: K-Nearest Neighbors")
print(f"Number of training samples: {len(X_train)}")
print(f"Number of testing samples: {len(X_test)}")
print("---")
print(f"Model Accuracy: {accuracy * 100:.2f}%")
print("---")

