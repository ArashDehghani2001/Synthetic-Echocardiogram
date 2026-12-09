"""Evaluate the exported EchoNet pools using the existing StyleGAN-V metrics.

FID uses every frame (3125 clips x 16); FVD uses the first 2048 sorted clips,
matching the repository's fvd2048_16f sampler. No input images are modified.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--real", type=Path)
    parser.add_argument("--fake", type=Path)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--reuse-real-stats", type=Path,
                        help="Reuse verified reference statistics from a previous run")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    repo = here / "external" / "stylegan-v"
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)

    class Tee:
        def __init__(self, *streams):
            self.streams = streams

        def write(self, text):
            for stream in self.streams:
                stream.write(text)
                stream.flush()

        def flush(self):
            for stream in self.streams:
                stream.flush()

    log = (args.output / "run.log").open("w", encoding="utf-8")
    sys.stdout = Tee(sys.stdout, log)
    sys.stderr = Tee(sys.stderr, log)
    sys.path[:0] = [str(repo), str(repo / "src")]

    import numpy as np
    import scipy
    import torch
    from PIL import Image
    from omegaconf import OmegaConf
    from src import dnnlib
    from metrics import metric_main, metric_utils
    from src.torch_utils import training_stats

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available(), "CUDA is required for this evaluation"
    training_stats.init_multiprocessing(rank=0, sync_device=None)

    pools = {
        "real": (args.real or here / "data" / "reference" / "dynamic_16").resolve(),
        "fake": (args.fake or here / "data" / "generated" / "echo_16").resolve(),
    }
    metadata = {
        "python": sys.version,
        "torch": torch.__version__,
        "scipy": scipy.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "seed": 0,
        "resolution": 112,
        "horizontal_flip": False,
        "tf32": False,
        "statistics_cache": False,
        "data_loader_workers": args.workers,
        "reuse_real_stats": str(args.reuse_real_stats.resolve()) if args.reuse_real_stats else None,
        "fid_protocol": "All 50000 frames per pool, Inception features, fid50k_full",
        "fvd_protocol": "First 2048 sorted clips per pool, all 16 frames, fvd2048_16f",
        "source_sha256": {},
        "pools": {},
    }
    for name in ("metric_main.py", "metric_utils.py", "frechet_video_distance.py",
                 "frechet_inception_distance.py"):
        metadata["source_sha256"][name] = hashlib.sha256(
            (repo / "src" / "metrics" / name).read_bytes()).hexdigest()

    for tag, root in pools.items():
        clips = sorted(p for p in root.iterdir() if p.is_dir())
        assert len(clips) == 3125, (tag, len(clips))
        all_frames = []
        for clip in clips:
            frames = sorted(p for p in clip.iterdir()
                            if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
            assert len(frames) == 16, (clip, len(frames))
            with Image.open(frames[0]) as image:
                assert image.size == (112, 112), (frames[0], image.size)
            all_frames.extend(str(p.relative_to(root)) for p in frames)
        assert len(all_frames) == 50000
        metadata["pools"][tag] = {"path": str(root), "clips": len(clips),
                                   "frames": len(all_frames)}
        (args.output / f"{tag}_fid_frames.txt").write_text(
            "\n".join(all_frames) + "\n", encoding="utf-8")
        (args.output / f"{tag}_fvd_clips.txt").write_text(
            "\n".join(p.name for p in clips[:2048]) + "\n", encoding="utf-8")
        print(f"Validated {tag}: {len(clips)} clips, {len(all_frames)} frames at 112x112",
              flush=True)

    if args.reuse_real_stats:
        previous = json.loads((args.reuse_real_stats / "settings.json").read_text(encoding="utf-8"))
        for key in ("source_sha256", "resolution", "horizontal_flip", "tf32",
                    "fid_protocol", "fvd_protocol"):
            assert previous[key] == metadata[key], f"Reference protocol changed: {key}"
        assert previous["pools"]["real"] == metadata["pools"]["real"]
        for name in ("real_fid_frames.txt", "real_fvd_clips.txt"):
            assert (args.reuse_real_stats / name).read_bytes() == (args.output / name).read_bytes()

    (args.output / "settings.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    dataset_kwargs = lambda path: dnnlib.EasyDict(
        class_name="training.dataset.VideoFramesFolderDataset", path=str(path),
        cfg=OmegaConf.create({"max_num_frames": 10000}),
        xflip=False, resolution=112, use_labels=False)

    # Keep the original feature extractor and metric math; allow loader workers
    # when Windows process permissions support them.
    original_extract = metric_utils.compute_feature_stats_for_dataset
    observed = []

    def extract(*positional, **kwargs):
        opts = kwargs["opts"]
        tag = "real" if Path(opts.dataset_kwargs.path) == pools["real"] else "fake"
        kind = "fvd" if kwargs.get("temporal_detector") else "fid"
        expected = 2048 if kind == "fvd" else 50000
        if tag == "real" and args.reuse_real_stats:
            with np.load(args.reuse_real_stats / f"real_{kind}_stats.npz") as saved:
                assert int(saved["num_items"]) == expected
                mean, cov = saved["mean"], saved["covariance"]
                assert np.isfinite(mean).all() and np.isfinite(cov).all()
                stats = metric_utils.FeatureStats(capture_mean_cov=True, max_items=expected)
                stats.set_num_features(len(mean))
                stats.num_items = expected
                stats.raw_mean = mean * expected
                stats.raw_cov = (cov + np.outer(mean, mean)) * expected
            print(f"Reused verified real {kind} statistics: {expected} samples", flush=True)
        else:
            kwargs["data_loader_kwargs"] = dict(pin_memory=True, num_workers=args.workers)
            stats = original_extract(*positional, **kwargs)
        assert stats.num_items == expected, (kind, tag, stats.num_items)
        mean, cov = stats.get_mean_cov()
        np.savez(args.output / f"{tag}_{kind}_stats.npz", mean=mean, covariance=cov,
                 num_items=stats.num_items)
        observed.append(dict(pool=tag, metric=kind, count=stats.num_items,
                             feature_dimensions=stats.num_features))
        print(f"Saved {tag} {kind} statistics: {stats.num_items} samples", flush=True)
        return stats

    metric_utils.compute_feature_stats_for_dataset = extract
    results = dict(settings=metadata, metrics={}, observed_counts=observed)
    for metric in ("fvd2048_16f", "fid50k_full"):
        print(f"Starting {metric}", flush=True)
        result = metric_main.calc_metric(
            metric=metric, dataset_kwargs=dataset_kwargs(pools["real"]),
            gen_dataset_kwargs=dataset_kwargs(pools["fake"]),
            generator_as_dataset=True, num_gpus=1, rank=0,
            device=torch.device("cuda", 0),
            progress=metric_utils.ProgressMonitor(verbose=True), cache=False)
        metric_main.report_metric(result)
        results["metrics"][metric] = dict(result)
        results["completed_at_unix"] = time.time()
        (args.output / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Completed. Results: {args.output / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
