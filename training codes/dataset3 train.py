import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, ConfusionMatrixDisplay
from sklearn.svm import SVC
from tensorflow import keras
from tensorflow.keras import layers

# Step 1: Load the data with correct separator
dataset = pd.read_csv('cardio_train.csv', sep=';')

# Step 2: Select features and target
columns = ["age", "gender", "height", "weight", "ap_hi", "ap_lo",
           "cholesterol", "gluc", "smoke", "alco", "active"]
X = dataset[columns].values
Y = dataset['cardio'].values  # Already 0/1

# Step 3: Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=1)

# Step 4: Standardize features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ----------------------------
# Artificial Neural Network (ANN)
# ----------------------------
# Step 5: Create the ANN model
ann_model = keras.Sequential([
    layers.Dense(10, activation='relu', input_shape=(X_train.shape[1],)),
    layers.Dense(10, activation='relu'),
    layers.Dense(1, activation='sigmoid')  # Output for binary classification
])

# Step 6: Compile the model
ann_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Step 7: Train the model
ann_model.fit(X_train, y_train, epochs=100, batch_size=10, validation_split=0.2)

# Step 8: Evaluate the model
loss, accuracy = ann_model.evaluate(X_test, y_test)
print(f'\nANN Test Accuracy: {accuracy:.2f}')

# Step 9: Make predictions
ann_pred = ann_model.predict(X_test)
ann_pred_classes = (ann_pred > 0.5).astype(int)

# Step 10: Classification report
print("\nANN Classification Report:")
print(classification_report(y_test, ann_pred_classes))

# Step 11: Confusion matrix
cm_ann = confusion_matrix(y_test, ann_pred_classes)
disp_ann = ConfusionMatrixDisplay(confusion_matrix=cm_ann, display_labels=[0, 1])
disp_ann.plot(cmap=plt.cm.Blues)
plt.title('ANN Confusion Matrix')
plt.show()

# ----------------------------
# Support Vector Machine (SVM)
# ----------------------------
# Step 12: Create the SVM model
svm_model = SVC(kernel='linear')

# Step 13: Train the model
svm_model.fit(X_train, y_train)

# Step 14: Make predictions
svm_pred = svm_model.predict(X_test)

# Step 15: Classification report
print("\nSVM Classification Report:")
print(classification_report(y_test, svm_pred))

# Step 16: Confusion matrix
cm_svm = confusion_matrix(y_test, svm_pred)
disp_svm = ConfusionMatrixDisplay(confusion_matrix=cm_svm, display_labels=[0, 1])
disp_svm.plot(cmap=plt.cm.Blues)
plt.title('SVM Confusion Matrix')
plt.show()

