import numpy as np
import spams
from source.stain_processing.abc_stain_extractor import ABCStainExtractor
from source.misc import (
    normalize_matrix_rows,
    order_stains,
)
from source.image_handling.image_conversion import convert_RGB_to_OD
from source.tissue_masking.luminosity_threshold_tissue_locator import (
    LuminosityThresholdTissueLocator,
)
from source.image_handling.input_validation import is_uint8_image


# from sklearn.decomposition import DictionaryLearning


class VahadaneStainExtractor(ABCStainExtractor):
    @staticmethod
    def get_stain_basis(I, luminosity_threshold=0.9, regularizer=0.1, num_threads=-1):
        """
        Stain basis estimation via method of:
        A. Vahadane et al. 'Structure-Preserving Color Normalization and Sparse Stain Separation for Histological Images'

        :param I: Image RGB uint8.
        :param luminosity_threshold:
        :param regularizer:
        :return:
        """
        assert is_uint8_image(I), "Image should be RGB uint8."
        # convert to OD and ignore background
        tissue_mask = LuminosityThresholdTissueLocator.get_tissue_mask(
            I, luminosity_threshold=luminosity_threshold
        ).reshape((-1,))
        OD = convert_RGB_to_OD(I).reshape((-1, 3))
        OD_tissue = OD[tissue_mask]
        # I_tissue = I.reshape((-1, 3))[tissue_mask]
        # tic = perf_counter()
        iterr = 100
        params = dict(
            K=2,
            lambda1=regularizer,
            lambda2=0,
            mode=2,
            modeD=0,
            posAlpha=True,
            posD=True,
            verbose=False,
            numThreads=num_threads,
            iter=iterr,
            return_model=True,
            tol=0
        )

        dictionary, model = spams.trainDL(
            X=OD_tissue.T, model=None, D=None, **params
        )

        assert np.all(np.isfinite(dictionary))
        return normalize_matrix_rows(order_stains(dictionary.T))
