import json
import numpy as np


def write_stain_basis_json(method_name, stain_basis, max_concentrations, wout_path):
    """
    Write extracted stain data to JSON. The written JSON should be read-able by "read_stain_basis_json(...)"
    :param stain_basis: 3-by-2 numpy array, with first and second column corresponding to estimated H and E stains,
    respectively.
    :param max_concentrations: The max saturation of the estimated H and E stains in the target images from which the stains were
    extracted
    :param method_name: Name of the method used, e.g. "macenko" or "vahadane"
    :param wout_path: The Path to write the json file to.
    """
    stain_data = {
        "method": method_name,
        "stain_basis": stain_basis.tolist(),
        "max_concentrations": max_concentrations.tolist(),
    }

    with wout_path.open("w") as f:
        json.dump(stain_data, f, sort_keys=True, indent=4)


def read_stain_basis_json(json_path, dtype=None):
    """
    Read stain data to from JSON. The JSONs read-able are created by "write_stain_basis_json(...)"
    :param json_path:
    :return: method_name: Name of the method used, e.g. "macenko" or "vahadane"
    :return: stain_basis: stain_basis: 3-by-2 numpy array, with first and second column corresponding to estimated
    H and E stains, respectively.
    :return: max_concentrations: The max saturation of the estimated H and E stains in the target images from which the stains were
    extracted
    """
    with json_path.open("r") as f:
        data = json.load(f)

    method_name = data["method"]
    if dtype is None:
        # Implicit dtype
        stain_basis = np.asarray(data["stain_basis"])
        max_concentrations = np.asarray(data["max_concentrations"])
    else:
        # Explicit dtype
        stain_basis = np.asarray(data["stain_basis"], dtype=dtype)
        max_concentrations = np.asarray(data["max_concentrations"], dtype=dtype)

    return method_name, stain_basis, max_concentrations


def write_stain_basis_list_json(
    method_name, stain_basis_list, wout_path, sorted_tags=None
):
    wout_data = {}
    wout_data["method"] = method_name

    wout_data["stain_bases"] = [el.tolist() for el in stain_basis_list]
    if sorted_tags is not None:
        wout_data["tags"] = sorted_tags

    with wout_path.open("w") as f:
        json.dump(wout_data, f, sort_keys=True, indent=4)


def read_stain_basis_list_json(json_path):
    with json_path.open("r") as f:
        data = json.load(f)

    method_name = data["method"]
    stain_bases = [
        np.asarray(el) if not el == "" else None for el in data["stain_bases"]
    ]
    sorted_tags = data["tags"]

    return method_name, stain_bases, sorted_tags
