#!/usr/bin/env python3
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from source.stain_processing.macenko_stain_extractor import MacenkoStainExtractor
from source.stain_processing.vahadane_stain_extractor import VahadaneStainExtractor
from source.stain_processing.get_concentration_extractors import get_concentration_extractors
from source.text_io.config_parse import process_config, print_processed_config
from source.directory_io.directory_structure_factory_edited import create_directory_io_maps
from source.image_handling.read_image import read_image
from source.stain_processing.estimate_max_concentrations import estimate_max_concentrations
from pathlib import Path
from functools import partial
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import cpu_count
from tqdm import tqdm

import numpy as np
import json
import argparse

STAIN_BASIS_KEY = 'stain_basis'

def calc_case_tile_stains(method, stain_extractor, tile_input_dir, output_dir):
    stain_data = {name: {} for name in [el.name for el in tile_input_dir.iterdir()]}
    for tile_input_path in tile_input_dir.iterdir():
        name = tile_input_path.name
        try:
            im = read_image(str(tile_input_path))
            stain_basis = stain_extractor(im)
            stain_data[name][STAIN_BASIS_KEY] = stain_basis.tolist()
        except (Exception, AssertionError):
            stain_data[name] = None
            pass
    
    output_stain_path = output_dir / 'stain_data_{}.json'.format(method)
    try:
        with output_stain_path.open("w") as f:
            json.dump(stain_data, f, sort_keys=True, indent=4)
    except:
        print("WARNING: Could not write JSON for {}".format(output_dir))
    return


if __name__ == '__main__':
    parser = argparse.ArgumentParser(str(Path(__file__).name))
    parser.add_argument('--config', help='Path to JSON configuration file', required=True, type=Path)
    parser.add_argument('--skip_confirmation', '-y', help='Force run without confirmation', action='store_true')
    args = parser.parse_args()
    data_key = "data"
    settings_to_extract = {
        "base_tile_dir": "READ",
        "base_stain_dir": "WRITE",

        "resolution_name": "PARAM",
        "parallel": "PARAM",
        "methods": "PARAM",

        "structure": "PARAM",
        "outcomes": "PATH_SPEC",
        "datasets": "PATH_SPEC",
        "scanners": "PATH_SPEC",
    }
    config = process_config(args.config, settings_to_extract)

    base_tile_input_dir = Path(config["base_tile_dir"][data_key])
    base_stain_output_dir = Path(config["base_stain_dir"][data_key])

    assert Path(base_tile_input_dir).is_dir()

    num_threads = config["num_threads"][data_key]
    parallel = config["parallel"][data_key]
    
    methods = config["methods"][data_key]
    stain_extractors_lookup = {"macenko": MacenkoStainExtractor.get_stain_basis,
                               "vahadane": partial(VahadaneStainExtractor.get_stain_basis, num_threads=num_threads)}
    stain_extractors = {method: stain_extractors_lookup[method] for method in methods}

    print_processed_config(config, process_name="tile case stain calculations",
                           skip_confirmation=args.skip_confirmation)

    input_dirs, output_dirs = create_directory_io_maps(base_tile_input_dir, base_stain_output_dir, config)
    [output_dir.mkdir(exist_ok=False, parents=True) for scanner_output_dirs in output_dirs.values() for output_dir in scanner_output_dirs.values()]
        
    # Process tiles on a directory-level
    for method, stain_extractor in stain_extractors.items():
        unit_func = partial(calc_case_tile_stains, method, stain_extractor)
        args_list = [[case_input_dir, output_dirs[scanner][case_id]]
                for scanner, scanner_input_dirs in input_dirs.items()
                for case_id, case_input_dir in scanner_input_dirs.items()]
        tqdm_desc = "({}) Extracting stains, this may take a while...".format(method)
        if parallel:
            pbar = tqdm(total=len(args_list), desc=tqdm_desc)
            with ProcessPoolExecutor(max_workers=cpu_count()-1) as executor:
                futures = [executor.submit(unit_func, *args) for args in args_list]
                for future in as_completed(futures):
                    pbar.update(1)
        else:
            for args in tqdm(args_list, desc=tqdm_desc):
                unit_func(*args)
    tqdm.write("Case tile stains written to {}".format(base_stain_output_dir))

