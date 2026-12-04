"""Run the frozen DoMore-v1-PCa ensemble on normalized patient tiles."""

import argparse
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
from platform import python_version
import re


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
MODEL_CONFIGS = (CONFIG_DIR / "inference_lowres.json", CONFIG_DIR / "inference_highres.json")
MODEL_IDS = tuple(f"model{index}" for index in range(5))


def load_model(model_path):
    if model_path.suffix != ".pb":
        raise ValueError(f"Expected a frozen .pb model: {model_path}")
    graph_bytes = model_path.read_bytes()
    digest = hashlib.sha256(graph_bytes).hexdigest()
    for config in MODEL_CONFIGS:
        info = json.loads(config.read_text())
        if digest == info["sha256"]:
            return info, graph_bytes
    raise ValueError(f"Model SHA-256 does not match a pinned 10x or 40x ensemble: {model_path}")


def load_patients(manifest, resolution):
    entries = json.loads(manifest.read_text())
    if not isinstance(entries, list) or not entries:
        raise ValueError("The manifest must be a nonempty JSON list of patients.")

    patients = {}
    owners = {}
    for entry in entries:
        key = entry.get("UnitKey") if isinstance(entry, dict) else None
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", key):
            raise ValueError("Each patient needs a filename-safe UnitKey.")
        paths = entry.get("ScanPaths")
        if not isinstance(paths, list) or not paths:
            raise ValueError(f"{key}: ScanPaths must be a nonempty list of tile directories.")
        for value in paths:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{key}: ScanPaths must contain directory paths.")
            folder = (manifest.parent / value).resolve()
            if folder.name != resolution or not folder.is_dir():
                raise ValueError(f"{key}: expected a {resolution} tile directory: {folder}")
            if folder in owners:
                if owners[folder] != key:
                    raise ValueError(f"Tile directory is assigned to more than one patient: {folder}")
                continue
            files = sorted(path for path in folder.glob("*.png") if path.is_file())
            if not files:
                raise ValueError(f"{key}: no PNG tiles in {folder}")
            owners[folder] = key
            patients.setdefault(key, []).extend(files)

    return dict(sorted(patients.items()))


def standardize_png(tf, filename):
    image = tf.image.decode_image(tf.io.read_file(filename))
    shape = tf.shape(image)
    check = tf.Assert(tf.reduce_all(tf.equal(shape, [512, 512, 3])), [filename, shape])
    with tf.control_dependencies([check]):
        image = tf.cast(image, tf.float32)
    return tf.image.per_image_standardization(tf.divide(image, 255.0))


class FrozenEnsemble:
    def __init__(self, tf, graph_bytes, info, batch_size):
        self.tf = tf
        self.graph = tf.Graph()
        with self.graph.as_default():
            with tf.device("/CPU:0"):
                self.paths = tf.placeholder(tf.string, shape=[None], name="tile_paths")
                dataset = tf.data.Dataset.from_tensor_slices(self.paths)
                dataset = dataset.map(lambda path: standardize_png(tf, path), num_parallel_calls=4)
                iterator = dataset.batch(batch_size).prefetch(1).make_initializable_iterator()
                self.initialize = iterator.initializer
                images = iterator.get_next()

            definition = tf.GraphDef()
            definition.ParseFromString(graph_bytes)
            with tf.device("/GPU:0"):
                tf.import_graph_def(definition, input_map={"input_placeholder:0": images}, name="ensemble")

            tensor = self.graph.get_tensor_by_name
            self.features = [tensor(f"ensemble/{name}") for name in info["output_tensors"]]
            self.heads = [tensor(f"ensemble/{name}/Placeholder:0") for name in MODEL_IDS]
            self.softmax = [tensor(f"ensemble/{name}") for name in info["final_softmaxs"]]
            if any(head.shape.ndims != 2 for head in self.heads):
                raise ValueError("The ensemble classifier inputs must have rank two.")

    def batches(self, session, tiles):
        import numpy as np

        session.run(self.initialize, feed_dict={self.paths: [str(path) for path in tiles]})
        while True:
            try:
                features = session.run(self.features)
            except self.tf.errors.OutOfRangeError:
                return
            yield np.stack([values.reshape(values.shape[0], -1) for values in features], axis=1)

    def classify(self, session, features):
        import numpy as np

        inputs = {head: features[:, index, :] for index, head in enumerate(self.heads)}
        outputs = session.run(self.softmax, feed_dict=inputs)
        scores = np.stack([values.reshape(features.shape[0], -1) for values in outputs], axis=1)
        if scores.shape != (features.shape[0], len(MODEL_IDS), 2) or not np.isfinite(scores).all():
            raise ValueError("The ensemble returned invalid class probabilities.")
        return scores


def predict_patient(model, session, tiles):
    import numpy as np

    feature_batches = []
    tile_scores = []
    for features in model.batches(session, tiles):
        feature_batches.append(features)
        tile_scores.append(model.classify(session, features))
    if not feature_batches or sum(len(batch) for batch in feature_batches) != len(tiles):
        raise RuntimeError("The graph did not produce features for every patient tile.")

    pooled = np.concatenate(feature_batches, axis=0).mean(axis=0, keepdims=True)
    patient_scores = model.classify(session, pooled)[0, :, 1]
    return np.concatenate(tile_scores, axis=0), patient_scores


def write_csv(path, header, rows):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def run_inference(info, graph_bytes, patients, output, batch_size, gpu):
    os.environ["TF_ENABLE_AUTO_MIXED_PRECISION_GRAPH_REWRITE"] = "0"
    try:
        import numpy as np
        import tensorflow as tf
    except ImportError as error:
        raise RuntimeError("Run inference in the documented TensorFlow 1 GPU environment.") from error
    if not tf.__version__.startswith("1."):
        raise RuntimeError(f"TensorFlow 1 is required; found {tf.__version__}.")

    model = FrozenEnsemble(tf, graph_bytes, info, batch_size)
    config = tf.ConfigProto(allow_soft_placement=True)
    config.gpu_options.visible_device_list = str(gpu)
    config.gpu_options.allow_growth = True

    tile_header = ["filename"] + [f"{name}_{label}" for name in MODEL_IDS for label in (0, 1)]
    results = []
    with tf.Session(graph=model.graph, config=config) as session:
        if not any(device.device_type == "GPU" for device in session.list_devices()):
            raise RuntimeError("No TensorFlow GPU is visible. Check Docker GPU access and -g.")
        output.mkdir(parents=True, exist_ok=False)
        file_lists = output / "file_lists"
        file_lists.mkdir()
        for key, tiles in patients.items():
            start = datetime.now()
            tile_scores, patient_scores = predict_patient(model, session, tiles)
            scores = [float(score) for score in patient_scores]
            result = {"UnitKey": key, "NumTiles": len(tiles), **dict(zip(MODEL_IDS, scores)),
                      "ensemble": sum(scores) / len(scores), "ElapsedTime": str(datetime.now() - start)}
            write_csv(file_lists / f"{key}.txt", tile_header,
                      ([str(path), *row.ravel()] for path, row in zip(tiles, tile_scores)))
            (output / f"{key}_results.json").write_text(json.dumps(result, indent=4) + "\n")
            results.append(result)

    provenance = {"resolution": info["resolution"], "model_sha256": info["sha256"],
                  "python": python_version(), "tensorflow": tf.__version__, "numpy": np.__version__,
                  "cuda": os.environ.get("CUDA_VERSION"), "cudnn": os.environ.get("CUDNN_VERSION"),
                  "TF_CUDNN_USE_AUTOTUNE": os.environ.get("TF_CUDNN_USE_AUTOTUNE"),
                  "batch_size": batch_size, "gpu": gpu}
    (output / "run_metadata.json").write_text(json.dumps(provenance, indent=4) + "\n")
    write_csv(output / "inference_results.csv", results[0], (result.values() for result in results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-i", "--input", type=Path, required=True, help="Patient JSON manifest")
    parser.add_argument("-t", "--model", type=Path, required=True, help="Pinned 10x or 40x frozen .pb ensemble")
    parser.add_argument("-g", "--gpu", type=int, required=True, help="GPU index visible to the runtime")
    parser.add_argument("-o", "--output", type=Path, required=True, help="New output directory")
    parser.add_argument("-b", "--batch-size", type=int, default=50)
    parser.add_argument("--check-inputs", action="store_true", help="Check the manifest and model hash without TensorFlow")
    args = parser.parse_args()
    if args.batch_size < 1 or args.gpu < 0:
        parser.error("Batch size must be positive and GPU index must be non-negative.")
    if args.output.exists() or args.output.is_symlink():
        parser.error(f"Use a new output directory: {args.output}")

    try:
        info, graph_bytes = load_model(args.model)
        patients = load_patients(args.input, info["resolution"])
        print(f"{info['resolution']}: {len(patients)} patient groups, "
              f"{sum(len(tiles) for tiles in patients.values())} tiles", flush=True)
        if not args.check_inputs:
            run_inference(info, graph_bytes, patients, args.output, args.batch_size, args.gpu)
            print(f"Inference results: {args.output / 'inference_results.csv'}", flush=True)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Inference error: {error}\n")


if __name__ == "__main__":
    main()