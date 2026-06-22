# Handwritten Character Recognition

## Objective

Identify handwritten digits or characters using image processing and deep learning.

## Approach

`P2.py` trains a Convolutional Neural Network (CNN) for handwritten recognition. It supports:

- MNIST digits through TensorFlow/Keras
- EMNIST characters when `tensorflow-datasets` is installed
- Custom image folders arranged by class name

## Algorithms and Model

The model is a CNN with:

- Convolution layers for feature extraction
- Max pooling layers for spatial downsampling
- Dense layers for classification
- Dropout to reduce overfitting
- Softmax output for multi-class prediction

## Installation

```bash
pip install -r requirements.txt
```

For EMNIST support, also install:

```bash
pip install tensorflow-datasets
```

## Run MNIST

```bash
python P2.py --dataset mnist --epochs 5
```

## Run EMNIST

```bash
python P2.py --dataset emnist --emnist-config letters --epochs 5
```

Other EMNIST configs include `digits`, `balanced`, `byclass`, and `bymerge`.

## Run Custom Images

Create a folder like this:

```text
dataset/
  A/
    image1.png
  B/
    image2.png
  C/
    image3.png
```

Then run:

```bash
python P2.py --dataset custom --data-dir dataset --epochs 10
```

## Output

The script prints:

- CNN model summary
- Training accuracy and validation accuracy
- Test loss and test accuracy

It saves:

- Trained model: `models/handwritten_cnn.keras`
- Training accuracy plot: `outputs/training_accuracy.png`

## Extension

This CNN can be extended to full word or sentence recognition by combining it with sequence models such as CRNN, RNN, LSTM, or CTC decoding.
