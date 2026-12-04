import numpy as np

from source.stain_processing.abc_stain_extractor import ABCStainExtractor
from source.misc import normalize_matrix_rows
from source.image_handling.image_conversion import convert_RGB_to_OD
from source.tissue_masking.luminosity_threshold_tissue_locator import (
    LuminosityThresholdTissueLocator,
)
from source.image_handling.input_validation import is_uint8_image


class MacenkoStainExtractor(ABCStainExtractor):
    @staticmethod
    def get_stain_basis(I, luminosity_threshold=0.9, angular_percentile=99, use_centering=False):
        """
        Stain basis estimation via method of:
        M. Macenko et al. 'A method for normalizing histology slides for quantitative analysis'

        :param I: Image RGB uint8.
        :param luminosity_threshold:
        :param angular_percentile:
        :param use_centering: Whether or not to center the data before SVD
        :return:
        """
        assert is_uint8_image(I), "Image should be RGB uint8."
        # Convert to OD and ignore background
        tissue_mask = LuminosityThresholdTissueLocator.get_tissue_mask(
            I, luminosity_threshold=luminosity_threshold
        ).reshape((-1,))
        OD = convert_RGB_to_OD(I).reshape((-1, 3))
        OD = OD[tissue_mask]

        if use_centering:
            # This would be the same as SVD on de-meaned OD
            # Eigenvectors of cov in OD space (orthogonal as cov symmetric)
            _, V = np.linalg.eigh(np.cov(OD, rowvar=False))

            # The two principle eigenvectors
            V = V[:, [2, 1]]

        else:
            # True to Macenko's paper
            _,_, VT = np.linalg.svd(OD, full_matrices=False)
            V = VT[0:2, :].T

        # Make sure vectors are pointing the right way
        if V[0, 0] < 0:
            V[:, 0] *= -1
        if V[0, 1] < 0:
            V[:, 1] *= -1

        # Project on this basis.
        That = np.dot(OD, V)

        # Angular coordinates with repect to the prinicple, orthogonal eigenvectors
        phi = np.arctan2(That[:, 1], That[:, 0])

        # Min and max angles
        minPhi = np.percentile(phi, 100 - angular_percentile)
        maxPhi = np.percentile(phi, angular_percentile)

        # the two principle colors
        v1 = np.dot(V, np.array([np.cos(minPhi), np.sin(minPhi)]))
        v2 = np.dot(V, np.array([np.cos(maxPhi), np.sin(maxPhi)]))

        # Order of H and E.
        # H first row.
        # A bit more sophisticated heuristic to sort H and E than just looking at e.g. blue channel,
        # see https://github.com/MEDAL-IITB/Fast_WSI_Color_Norm/blob/master/Estimate_W.py line 162
        if v1[0] - v1[2] > v2[0] - v2[2]:
            HE = np.array([v1, v2])
        else:
            HE = np.array([v2, v1])

        assert np.all(np.isfinite(HE))
        return normalize_matrix_rows(HE)
