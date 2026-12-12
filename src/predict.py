import os
import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

model = tf.keras.models.load_model('model/handwritten.keras')

mnist = tf.keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()

xtrain = tf.keras.utils.normalize(x_train, axis=1)
xtest = tf.keras.utils.normalize(x_test, axis=1)

imagenumber = 1
while os.path.isfile(f"digits/digit{imagenumber}.png"):
    try:
        img = cv2.imread(f"digits/digit{imagenumber}.png")[:, :, 0]
        img = np.invert(np.array([img]))
        img_input = img.astype('float32') / 255.0
        img_input = img.reshape(1, 28, 28, 1)
        prediction = model.predict(img_input, verbose=0)
        print(f"This digit is probably a {np.argmax(prediction)}")
        plt.imshow(img[0], cmap=plt.cm.binary)
        plt.show()
    except:
        print("Error loading image")   
    finally:
        imagenumber += 1