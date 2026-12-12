# Handwritten Digit Recognizer

My first dive into deep learning and computer vision—building a neural network from scratch to read my own handwritten numbers.

## What I Built
I started with a basic dense neural network, noticed it struggled on my own mouse-drawn digits, and upgraded it to a **Convolutional Neural Network (CNN)** with TensorFlow and OpenCV. 

To get my custom drawings to actually work well, I had to figure out how to clean them up so they matched the MNIST training data—inverting the colors, thickening the thin strokes, and centering the digits properly. After those tweaks, the model hit **99%+ accuracy** on test data and reliably reads my own handwriting.

## Tech Stack
* **Python** & **TensorFlow / Keras** (CNN architecture)
* **OpenCV** & **NumPy** (image cleanup and preprocessing)
* **Matplotlib** (visualizing predictions)

## Next Up
* [ ] Build an interactive drawing canvas window so I can draw digits live with my mouse and get instant predictions instead of loading PNG files.

