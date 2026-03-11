# ✍️ Handwritten Digit Recognizer

A web application that uses a deep learning model to recognize handwritten digits (0-9) from uploaded images. The application gives the predicted digit and the confidence score.

The model is built using **TensorFlow/Keras** with a Convolutional Neural Network (CNN) architecture and trained on the standard MNIST dataset. The web interface is built with **Streamlit**.

## Features

- **Upload Hand-drawn Images**: Upload `.png`, `.jpg`, or `.jpeg` images of handwritten digits.
- **Image Preprocessing**: Automatically resizes, converts, and normalizes the uploaded image to match the requirements of the MNIST-trained CNN model.
- **Predictive Confidence**: Shows not only the predicted digit but also the confidence percentage of the model's top prediction.

## Project Structure

- `app.py`: The main Streamlit web application.
- `train.py`: Script to train the CNN model on the MNIST dataset and save it.
- `requirements.txt`: Project dependencies list.
- `model/`: Directory storing the trained model parameters (`mnist_cnn.h5`).
- `utils/`: Directory containing external image preprocessing utilities.

## Requirements

Ensure you have Python installed. Install the following libraries:

```bash
pip install -r requirements.txt
```

This installs dependencies such as `tensorflow`, `streamlit`, `numpy`, and `Pillow`.

## Usage

### 1. Train the Model (Optional)

If the `model/` directory does not contain the trained `mnist_cnn.h5` model (or you wish to train it manually):

```bash
python train.py
```

This will:
- Download the MNIST handwritten digits dataset automatically.
- Train the CNN built with Keras for 5 epochs.
- Evaluate the test accuracy.
- Save the resulting model to `model/mnist_cnn.h5`.

### 2. Run the Web Application

To start the local Streamlit application server:

```bash
streamlit run app.py
```

It will typically open in your browser automatically at `http://localhost:8501`. Upload any image of a handwritten digit from 0 to 9, and the app will process it and output its prediction.

## License

This project is free to use and open-source.
