"""
Exceptions
"""


class EmptyStainDataException(Exception):
    """
    Raised if a case folder has no stain data (e.g. due to no tiles)
    """
    def __init__(self, msg=None):
        super(EmptyStainDataException, self).__init__(msg)


class EmptyFilteredStainDataException(Exception):
    """
    Raised no tiles in a case folder managed to succefully have their stains extracted
    """
    def __init__(self, msg=None):
        super(EmptyFilteredStainDataException, self).__init__(msg)


class TissueMaskException(Exception):
    """
    Raised if there is an error using or computing a tissue mask.
    """

    def __init__(self, msg):
        super(TissueMaskException, self).__init__(msg)


class EmptyGlobException(Exception):
    """
    Raised if no file is found when during globbing.
    """

    def __init__(self, msg):
        super(EmptyGlobException, self).__init__(msg)
