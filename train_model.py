import tensorflow as tf
import numpy as np
X = np.load('data/X.npy')  # shape: (num_samples, 48, 48)
y = np.load('data/y.npy')  # shape: (num_samples,)

# Reshape for CNN input
X = X.reshape(-1, 48, 48, 1) / 255.0
y = tf.keras.utils.to_categorical(y, num_classes=7)

model = tf.keras.Sequential([
    tf.keras.layers.Conv2D(32, (3,3), activation='relu', input_shape=(48,48,1)),
    tf.keras.layers.MaxPooling2D((2,2)),
    tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D((2,2)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(7, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(X, y, epochs=10, batch_size=64, validation_split=0.1)
model.save('model/emotion_model.h5')
