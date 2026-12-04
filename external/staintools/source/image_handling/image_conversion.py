import numpy as np
from source.image_handling.input_validation import is_uint8_image, is_unary_image


def convert_RGB_to_OD(I):
    """
    Convert from RGB to optical density (OD_RGB) space.

    RGB = 255 * exp(-1*OD_RGB).

    :param I: Image RGB uint8.
    :return: Optical denisty RGB image.
    """
    mask = I == 0
    I[mask] = 1
    return np.maximum(-1 * np.log(I / 255), 1e-6)


def convert_OD_to_RGB(OD):
    """
    Convert from optical density (OD_RGB) to RGB.

    RGB = 255 * exp(-1*OD_RGB)

    :param OD: Optical denisty RGB image.
    :return: Image RGB uint8.
    """
    assert OD.min() >= 0, "Negative optical density."
    OD = np.maximum(OD, 1e-6)
    return (255 * np.exp(-1 * OD)).astype(np.uint8)


def convert_uint8_to_unary(I):

    if not is_uint8_image(I):
        raise Exception("Image needs to be HxWx3 np.array with dtype=np.uint8")

    return I / 255


def convert_unary_to_uint8(I):
    if not is_unary_image(I):
        raise Exception(
            "Image needs to be HxWx3 np.array with dtype=np.float, elements in [0,1]"
        )

    return (255 * I).astype(np.uint8)
