import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
from sklearn.svm import SVC
from tensorflow import keras
from tensorflow.keras import layers

# --- Load and prepare the data ---
dataset = pd.read_csv("disease_diagnosis.csv")

# Clean gender column
dataset['Gender'] = dataset['Gender'].str.strip().str.lower().replace({'female': 0, 'male': 1})

# Features and target
X = dataset[["Age", "Gender", "Heart_Rate_bpm", "Body_Temperature_C", "Blood_Pressure_mmHg", "Oxygen_Saturation_%"]].values
Y = dataset["Diagnosis"].values

# Encode target labels
l_encode = LabelEncoder()
Y = l_encode.fit_transform(Y)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=1)

# Scale the features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# --- ANN Model ---
ann_model = keras.Sequential([
    layers.Dense(10, activation='relu', input_shape=(X_train.shape[1],)),
    layers.Dense(10, activation='relu'),
    layers.Dense(len(np.unique(Y)), activation='softmax')  # multi-class output
])

ann_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# Train ANN
ann_model.fit(X_train, y_train, epochs=10, batch_size=10, validation_split=0.2)

# Evaluate ANN
loss, accuracy = ann_model.evaluate(X_test, y_test)
print(f"ANN Test Accuracy: {accuracy:.2f}")

# Predict
pred = ann_model.predict(X_test)
ann_predictions = np.argmax(pred, axis=1)

# Classification Report - ANN
print("\nANN Classification Report:\n", classification_report(y_test, ann_predictions, target_names=l_encode.classes_))

# Confusion Matrix - ANN
cm_ann = confusion_matrix(y_test, ann_predictions)
disp = ConfusionMatrixDisplay(confusion_matrix=cm_ann, display_labels=l_encode.classes_)
disp.plot(cmap=plt.cm.Blues)
plt.title('ANN Confusion Matrix')
plt.show()

# Save ANN Model
ann_model.save("neural_network_model.h5")
print("ANN model saved to neural_network_model.h5")

# --- SVM Model ---
print("\nStart training Support Vector Machine ... please wait")

svm_model = SVC(kernel='linear')
svm_model.fit(X_train, y_train)
svm_predictions = svm_model.predict(X_test)

# Classification Report - SVM
print("\nSVM Classification Report:\n", classification_report(y_test, svm_predictions, target_names=l_encode.classes_))

# Confusion Matrix - SVM
cm_svm = confusion_matrix(y_test, svm_predictions)
disp = ConfusionMatrixDisplay(confusion_matrix=cm_svm, display_labels=l_encode.classes_)
disp.plot(cmap=plt.cm.Blues)
plt.title('SVM Confusion Matrix')
plt.show()

