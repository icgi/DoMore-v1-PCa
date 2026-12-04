from abc import ABC, abstractmethod


class ABCStainExtractor(ABC):
    @staticmethod
    @abstractmethod
    def get_stain_basis(I):
        """
        Estimate the stain basis given an image.

        :param I:
        :return:
        """
