import numpy as np
from PIL import Image

def preprocess_image(image):

    image = image.convert("L")  # convert to grayscale

    image = image.resize((28,28))

    image = np.array(image)

    # Invert colors
    image = 255 - image

    image = image / 255.0

    image = image.reshape(1,28,28,1)

    return image