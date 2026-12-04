#!/usr/bin/env python3
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from pathlib import Path
from source.text_io.json_io import read_stain_basis_json
from source.directory_io.directory_structure_factory_edited import create_directory_io_maps
from source.image_handling.read_image import read_image
from functools import partial
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import cpu_count
from tqdm import tqdm
from source.stain_processing.get_concentration_extractors import get_concentration_extractors
from source.text_io.config_parse import process_config, print_processed_config
import numpy as np
import cv2 as cv
import json
import argparse
from source.stain_processing.estimate_max_concentrations import estimate_max_concentrations
STAIN_BASIS_KEY = 'stain_basis'
MAX_CONCENTRATIONS_KEY = 'max_concentrations'


def normalize_tiles_by_case(method, stain_basis_target, target_max_concentrations, concentration_extractor,
                            tile_input_dir, tile_dir_stain_data_json_path, normalized_tile_output_dir):
    # Load individual tiles stain basis and max concentrations
    try:
        with open(str(tile_dir_stain_data_json_path), 'r') as f:
            stain_data = json.load(f)
        if not stain_data:
            # Probably no tiles in tile dir
            raise Exception()
    except Exception:
        return
    
    # Calculate scripts stain basis and max concentrations on case-level
    stain_basis_list = []
    for tile_name, tile_stain_data in stain_data.items():
        if tile_stain_data is None:
            continue
        elif not np.all(np.isfinite(tile_stain_data[STAIN_BASIS_KEY])):
            continue

        stain_basis_list.append(np.asarray(tile_stain_data[STAIN_BASIS_KEY]))
    stain_basis_source = np.median(np.stack(stain_basis_list, axis=2), axis=2)
    
    max_concentrations_list = []
    for tile_name in tqdm(stain_data.keys(), disable=True):
        input_tile_path = Path(tile_input_dir, tile_name)
        try:
            im = read_image(str(input_tile_path))
            tile_max_concentrations = estimate_max_concentrations(concentration_extractor(im, stain_basis_source),
                                                                  99, use_majority_filter=(method == 'macenko'))
            max_concentrations_list.append(tile_max_concentrations)
        except:
            print("WARNING: Failed to extract concentrations for {}".format(input_tile_path))

    source_max_concentrations = np.median(np.stack(max_concentrations_list, axis=2), axis=2)
    
    # Normalize each tile using provided target stain/maxC and tile-median scripts stain/maxC
    try:
        with np.errstate(divide="raise"):
            concentrations_correction_factors = target_max_concentrations / source_max_concentrations
    except FloatingPointError:
        print("WARNING: failed concentration corrections for case {} (method {}), CASE NOT PROCESSED!".format(Path(tile_input_dir).name, method))
        return
    
    for tile_name in tqdm(stain_data.keys(), disable=True):
        input_tile_path = Path(tile_input_dir, tile_name)
        try:
            im = read_image(str(input_tile_path))
            tile_concentrations = concentrations_correction_factors*concentration_extractor(im, stain_basis_source)
            normalized_im = (255 * np.exp(-1 * np.dot(tile_concentrations, stain_basis_target))).reshape(im.shape).astype(np.uint8)
            cv.imwrite(str(normalized_tile_output_dir / input_tile_path.name), cv.cvtColor(normalized_im, cv.COLOR_RGB2BGR))
        except:
            print("WARNING: Something went wrong while processing {}".format(input_tile_path))


def load_target_stain_jsons(jsons_dir, methods, resolution_name):
    target = {}
    for method in methods:
        target[method] = {}
        target_stain_json_path = Path(jsons_dir, resolution_name, 'stain_{}_elementwise.json'.format(method))
        _, stain_basis_target, target_max_concentrations = read_stain_basis_json(target_stain_json_path)
        target[method][STAIN_BASIS_KEY] = stain_basis_target
        target[method][MAX_CONCENTRATIONS_KEY] = target_max_concentrations
    return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(str(Path(__file__).name))
    parser.add_argument('--config', help='Path to JSON configuration file', required=True, type=Path)
    parser.add_argument('--skip_confirmation', '-y', help='Force run without confirmation', action='store_true')
    args = parser.parse_args()
    data_key = "data"
    settings_to_extract = {"base_tile_dir": "READ",
                           "base_target_dir": "READ",
                           "base_stain_dir": "READ",
                           "base_normalized_tile_dir": "WRITE",
                           
                           "structure": "PARAM",
                           "outcomes": "PATH_SPEC",
                           "datasets": "PATH_SPEC",
                           "scanners": "PATH_SPEC",
                           
                           "resolution_name": "PARAM",
                           "parallel": "PARAM",
                           "methods": "PARAM"}
    config = process_config(args.config, settings_to_extract)
    
    base_tile_input_dir = Path(config["base_tile_dir"][data_key])
    target_input_dir = Path(config["base_target_dir"][data_key])
    base_stain_input_dir = Path(config["base_stain_dir"][data_key])
    base_normalized_tile_output_dir = Path(config["base_normalized_tile_dir"][data_key])
    
    assert Path(base_tile_input_dir).is_dir()
    assert Path(target_input_dir).is_dir()
    assert Path(base_stain_input_dir).is_dir()
    
    num_threads = config["num_threads"][data_key]
    parallel = config["parallel"][data_key]
    methods = config["methods"][data_key]
    scanners = config["scanners"][data_key]
    resolution_name = config["resolution_name"][data_key]
    concentration_extractors = get_concentration_extractors(methods, num_threads)
    
    print_processed_config(config, process_name="tile normalization by case",
                           skip_confirmation=args.skip_confirmation)

    tile_input_dirs, _ = create_directory_io_maps(base_tile_input_dir, None, config)

    stain_data_input_files = {}
    output_dirs = {}
    for method in methods:
        stain_data_input_files[method], output_dirs[method] = create_directory_io_maps(base_stain_input_dir,
                                                                             base_normalized_tile_output_dir / method,
                                                                                       config)
        for scanner, scanner_stain_data_input_files in stain_data_input_files[method].items():
            for case_id, case_dir in scanner_stain_data_input_files.items():
                stain_data_input_files[method][scanner][case_id] = case_dir / 'stain_data_{}.json'.format(method)

    # Precreate the output directories to avoid race condition if processing in parallell
    [output_dir.mkdir(exist_ok=False, parents=True) for method in methods for scanner in scanners for output_dir in output_dirs[method][scanner].values()]

    # Load target stain/maxC
    target = load_target_stain_jsons(target_input_dir, methods, resolution_name)
    print(target)

    # Process tiles on a directory-level
    for method in methods:
        unit_func = partial(normalize_tiles_by_case, method,
                            target[method][STAIN_BASIS_KEY],
                            target[method][MAX_CONCENTRATIONS_KEY],
                            concentration_extractors[method])
        
        args_list = [[case_tile_input_dir, stain_data_input_files[method][scanner][case_id], output_dirs[method][scanner][case_id]]
                      for scanner, scanner_tile_input_dirs in tile_input_dirs.items()
                      for case_id, case_tile_input_dir in scanner_tile_input_dirs.items()]
        tqdm_desc = "({}) Normalizing tiles, this may take a while".format(method)
        if parallel:
            pbar = tqdm(total=len(args_list), desc=tqdm_desc)
            with ProcessPoolExecutor(cpu_count()-1) as executor:
                futures = [executor.submit(unit_func, *args) for args in args_list]
                for future in as_completed(futures):
                    pbar.update(1)
        else:
            for args in tqdm(args_list, desc=tqdm_desc):
                unit_func(*args)
    tqdm.write("Normalized tiles written to {}".format(base_normalized_tile_output_dir))

