from functools import partial
from source.stain_processing.get_concentrations import get_concentrations


def get_concentration_extractors(methods, num_threads):
    concentration_extractors_lookup = {"macenko": partial(get_concentrations, num_threads=num_threads,
                                                          pos=False, regularizer=0.0),
                                       "vahadane": partial(get_concentrations, num_threads=num_threads)}
    concentration_extractors = {method: concentration_extractors_lookup[method] for method in methods}
    return concentration_extractors
