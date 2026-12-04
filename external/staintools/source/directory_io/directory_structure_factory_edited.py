from pathlib import Path
from tqdm import tqdm


def create_directory_io_maps(base_input_dir, base_output_dir, config):
    data_key = "data"
    structure = config["structure"][data_key]
    datasets = config["datasets"][data_key]
    scanners = config["scanners"][data_key]
    resolution_name = config["resolution_name"][data_key]
    if structure == "tile_datasets":
        outcomes = config["outcomes"][data_key]
        input_dirs, output_dirs = create_tile_datasets_structure(base_input_dir, base_output_dir,
                                                                 datasets, scanners, resolution_name, outcomes)
    elif structure == "tile_files":
        input_dirs, output_dirs = create_tile_files_structure(base_input_dir, base_output_dir,
                                                              datasets, scanners, resolution_name)
    else:
        raise NotImplementedError("The structure {} is not yet supported".format(structure))
    return input_dirs, output_dirs


def create_tile_datasets_structure(base_input_dir, base_output_dir,
                                   datasets, scanners, resolution_name, purpose_to_outcomes_map):
    tail_format_string = 'by_project/{}/{}/{}/{}/{}'
    output_dirs = {scanner: {} for scanner in scanners}
    input_dirs = {scanner: {} for scanner in scanners}
    for purpose, outcomes in purpose_to_outcomes_map.items():
        for outcome in outcomes:
            for dataset in datasets:
                for scanner in scanners:
                    formatted_tail = tail_format_string.format(purpose, resolution_name, outcome, dataset, scanner)
                    input_dir = Path(base_input_dir, formatted_tail)
                    if input_dir.is_dir():
                        case_dirs = [case_dir for case_dir in input_dir.iterdir() if case_dir.is_dir()]
                        for case_dir in case_dirs:
                            if case_dir.name in input_dirs[scanner]:
                                raise ValueError(
                                        "The case {} was encountered twice while setting up I/O paths!".format(case_dir.name))
                            input_dirs[scanner][case_dir.name] = case_dir
                            if base_output_dir is not None:
                                output_dirs[scanner][case_dir.name] = base_output_dir / formatted_tail / case_dir.name
                    #else:
    return input_dirs, output_dirs


def create_tile_files_structure(base_input_dir, base_output_dir, datasets, scanners, resolution_name):
    tail_format_string = '{}/{}'
    output_dirs = {scanner: {} for scanner in scanners}
    input_dirs = {scanner: {} for scanner in scanners}
    for dataset in datasets:
        for scanner in scanners:
            formatted_tail = tail_format_string.format(dataset, scanner)
            input_dir = Path(base_input_dir, formatted_tail)
            case_dirs = [case_dir for case_dir in input_dir.iterdir() if case_dir.is_dir()]
            for case_dir in case_dirs:
                if case_dir.name in input_dirs[scanner]:
                    raise ValueError(
                        "The case {} was encountered twice while setting up I/O paths!".format(case_dir.name))
                input_dirs[scanner][case_dir.name] = case_dir / resolution_name
                if base_output_dir is not None:
                    output_dirs[scanner][case_dir.name] = base_output_dir / formatted_tail / case_dir.name / resolution_name
    return input_dirs, output_dirs
