import spams
from source.image_handling.image_conversion import convert_RGB_to_OD


def get_concentrations(
    I, stain_basis, regularizer=0.01, pos=True, num_threads=-1, reshape_input=True
):
    """
    Estimate concentration matrix given an image and stain basis.

    :param I:
    :param stain_basis:
    :param regularizer:
    :return:
    """
    OD = convert_RGB_to_OD(I)
    if reshape_input:
        OD = OD.reshape((-1, 3))
    return (
        spams.lasso(
            X=OD.T,
            D=stain_basis.T,
            mode=2,
            lambda1=regularizer,
            pos=pos,
            numThreads=num_threads,
        )
        .toarray()
        .clip(min=0)
        .T
    )
