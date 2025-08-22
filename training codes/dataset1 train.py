import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
from sklearn.svm import SVC
from tensorflow import keras
from tensorflow.keras import layers

# Load dataset
file_path = r"C:\Users\aisha\عايشة\project\human_vital_signs_dataset_2024.csv"
df = pd.read_csv(file_path)

# Clean gender
df['Gender'] = df['Gender'].str.strip().str.lower().replace({'female': 0, 'male': 1})

# Define features and target
features = [
    "Heart Rate", "Respiratory Rate", "Body Temperature",
    "Oxygen Saturation", "Systolic Blood Pressure", "Diastolic Blood Pressure",
    "Age", "Gender", "Weight (kg)", "Height (m)",
    "Derived_HRV", "Derived_Pulse_Pressure", "Derived_BMI", "Derived_MAP"
]
X = df[features].values
Y = df['Risk Category'].values

# Encode target labels
label_encoder = LabelEncoder()
Y = label_encoder.fit_transform(Y)

# Split and scale
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=1)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ----------- ANN -----------
ann_model = keras.Sequential([
    layers.Dense(32, activation='relu', input_shape=(X_train.shape[1],)),
    layers.Dense(16, activation='relu'),
    layers.Dense(len(np.unique(Y)), activation='softmax')
])
ann_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
ann_model.fit(X_train, y_train, epochs=20, batch_size=16, validation_split=0.2)

# Evaluate ANN
ann_loss, ann_accuracy = ann_model.evaluate(X_test, y_test)
print(f"\nANN Test Accuracy: {ann_accuracy:.2f}")
ann_pred = ann_model.predict(X_test)
ann_pred_class = np.argmax(ann_pred, axis=1)

print("\nANN Classification Report:")
print(classification_report(y_test, ann_pred_class, target_names=label_encoder.classes_))

cm_ann = confusion_matrix(y_test, ann_pred_class)
disp = ConfusionMatrixDisplay(confusion_matrix=cm_ann, display_labels=label_encoder.classes_)
disp.plot(cmap=plt.cm.Blues)
plt.title('ANN Confusion Matrix')
plt.show()

# ----------- SVM -----------
print("\nTraining SVM ...")
svm_model = SVC(kernel='linear')
svm_model.fit(X_train, y_train)

svm_pred = svm_model.predict(X_test)
print("\nSVM Classification Report:")
print(classification_report(y_test, svm_pred, target_names=label_encoder.classes_))

cm_svm = confusion_matrix(y_test, svm_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm_svm, display_labels=label_encoder.classes_)
disp.plot(cmap=plt.cm.Blues)
plt.title('SVM Confusion Matrix')
plt.show()
