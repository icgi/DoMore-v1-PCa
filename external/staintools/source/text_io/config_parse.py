from pathlib import Path
from typing import Dict
import json

TAG_KEY = "tag"
DATA_KEY = "data"


def process_config(config_json: Path, settings_to_extract: dict) -> Dict:
    if not config_json.is_file():
        raise FileNotFoundError("The config file {} does not exist".format(config_json))
    try:
        with config_json.open('r') as f:
            raw_config = json.load(f)
    except Exception:
        raise Exception("Something went wrong while loading config file {}".format(config_json))
    config = {}
    
    for name, tag in settings_to_extract.items():
        try:
            # if name == "tail_format_string":
                # config[name] = {TAG_KEY: tag, DATA_KEY: raw_config.get(name, 'by_project/{}/{}/{}/{}/{}')}
            # elif name == "parallel":
            if name == "parallel":
                valid_values = ["True", "False"]
                if raw_config[name] not in valid_values:
                    raise ValueError("Valid values for {} are {}".format(name, valid_values))
                config[name] = {TAG_KEY: tag, DATA_KEY: True if raw_config[name] == "True" else False}
            elif name == "structure":
                valid_values = ["tile_datasets", "tile_files"]
                if raw_config[name] not in valid_values:
                    raise ValueError("Valid values for {} are {}".format(name, valid_values))
                config[name] = {TAG_KEY: tag, DATA_KEY: raw_config[name]}
            else:
                config[name] = {TAG_KEY: tag, DATA_KEY: raw_config[name]}
        
        except KeyError:
            raise ValueError("The setting {} was missing in the config file {}".format(name, config_json))
        except ValueError:
            raise ValueError("The value {} for setting {} was not valid".format(raw_config[name], name))

    if "parallel" in config:
        config["num_threads"] = {TAG_KEY: "PARAM", DATA_KEY: 1 if config["parallel"][DATA_KEY] is True else -1}

    if config.get("outcomes", None) is not None and config.get("structure", None) is not None:
        structure = config["structure"][DATA_KEY]
        if structure not in ["tile_datasets"]:
            config.pop("outcomes")

    return config


def print_processed_config(processed_config: Dict, process_name: str, skip_confirmation=True) -> None:
    print("Running {} with the following settings:".format(process_name))
    for name, tag_data_pair in processed_config.items():
        print("[{:9s}] {:20s} \t\t: {}".format(tag_data_pair[TAG_KEY], name, tag_data_pair[DATA_KEY]))
    if not skip_confirmation:
        while True:
            proceed = input("\nDoes this look OK? [y/n]: ")
            if proceed.lower() in ['yes', 'y']:
                print("Proceeding...")
                return
            if proceed.lower() in ['n', 'no']:
                print("Exiting...")
                exit(0)
