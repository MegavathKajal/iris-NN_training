import numpy as np
import tensorflow as tf
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import joblib
import pickle

iris = datasets.load_iris()
X = iris.data # petal length, petal width
y = iris.target.reshape(-1, 1) 
encoder = OneHotEncoder(sparse_output=False)
y_encoded = encoder.fit_transform(y)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=42
)

model = tf.keras.Sequential([
    tf.keras.layers.Dense(10, activation='relu', input_shape=(X_train.shape[1],)),
    tf.keras.layers.Dense(8, activation='relu'),
    tf.keras.layers.Dense(3, activation='softmax')
])
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy'])

history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=5,
    validation_split=0.1,
    verbose=1
)

loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"Test Accuracy: {accuracy * 100:.2f}%")
sample = np.array([[5.1, 3.5, 1.4, 0.2]]) 
sample_scaled = scaler.transform(sample)
prediction = model.predict(sample_scaled)
predicted_class = encoder.inverse_transform(prediction)
print(f"Predicted class: {iris.target_names[int(predicted_class[0][0])]}")
import os

# --- After training and evaluation are complete ---

# Make sure the folder exists
os.makedirs("model", exist_ok=True)

# Save the entire Keras model (architecture + weights + optimizer state)
model.save("model/my_model.keras")

# Save another copy in HDF5 format
model.save("model/iris.NN.h5")
with open("model/scaler.pkl","wb") as f:
    pickle.dump(scaler,f)

print("✅ Models saved in 'model/my_model.keras' and 'model/iris.NN.h5'")


