from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib

#Load the Iris dataset
iris = load_iris()

X = iris.data
y = iris.target

print("Number of samples:", X.shape[0])
print("Number of features:", X.shape[1])
print("Feature names:", iris.feature_names)
print("Target/class names:", iris.target_names)

#Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

print("Number of training samples:", X_train.shape[0])
print("Number of test samples:", X_test.shape[0])

#Train a classifier
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

#Make predictions on test dataset
y_pred = model.predict(X_test)
print("Actual values:")
print(y_test)

print("\nPredicted values:")
print(y_pred)

#Accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {accuracy:.4f}")

#Confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

correct_predictions = (y_test == y_pred).sum()
incorrect_predictions = (y_test != y_pred).sum()

print("\nCorrect predictions:", correct_predictions)
print("Incorrect predictions:", incorrect_predictions)

print("\nClass order in confusion matrix:")
print(iris.target_names)

#Save the trained model
joblib.dump(model, "model.joblib")

#Load the model
loaded_model = joblib.load("model.joblib")

#Use the loaded model
y_pred_loaded = loaded_model.predict(X_test)
loaded_accuracy = accuracy_score(y_test, y_pred_loaded)

print("Predictions from loaded model:")
print(y_pred_loaded)

print(f"\nOriginal model accuracy: {accuracy:.4f}")
print(f"Loaded model accuracy: {loaded_accuracy:.4f}")
