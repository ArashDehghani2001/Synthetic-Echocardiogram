"""Repeated TRAIN/TEST/generated frame authenticity with case-level sampling.

Real clips follow prep_reference_dataset.py exactly: 16 frames at 32 fps,
channel-mean grayscale, RGB replication, JPEG quality 100, 112x112.
Feature spaces: DINOv2 ViT-B/14 and the exact Inception detector used for FID.
Nearest reference neighbors for real-to-real radii exclude the entire same clip.
"""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
import warnings

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OPENCV_VIDEOIO_PRIORITY_GSTREAMER", "0")

import cv2
import imageio.v2 as imageio
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
NFR = 16
INCEPTION_URL = ("https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan3/"
                 "versions/1/files/metrics/inception-2015-12-05.pkl")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temp.replace(path)


def decoded_real_clip(row, root):
    from prep_reference_dataset import resample_take
    cv2.setNumThreads(0)
    fps = float(row.get("FPS", 0) or 50.0)
    idx = resample_take(int(row["NumberOfFrames"]), fps, 32, NFR)
    if idx is None:
        raise ValueError(f"Video too short for the specified protocol: {row['FileName']}")
    capture = cv2.VideoCapture(str(root / "Videos" / (row["FileName"] + ".avi")))
    frames = []
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open {row['FileName']}")
        while len(frames) <= int(idx.max()):
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        capture.release()
    if len(frames) <= int(idx.max()):
        raise ValueError(f"Video shorter than CSV metadata: {row['FileName']}")
    gray = np.stack([frames[i][:, :, :3].astype(np.float64).mean(-1) for i in idx])
    if gray.shape[1:] != (112, 112):
        gray = np.stack([cv2.resize(x, (112, 112), interpolation=cv2.INTER_AREA) for x in gray])
    rgb = np.repeat(gray.clip(0, 255).astype(np.uint8)[..., None], 3, axis=-1)
    # Match the JPEG encode/decode that FID/FVD see, without writing 16 files per AVI.
    result = []
    for frame in rgb:
        encoded = imageio.imwrite("<bytes>", frame, format="JPEG", quality=100)
        result.append(np.asarray(Image.open(io.BytesIO(encoded)).convert("RGB")).copy())
    return np.stack(result)


def folder_clip(folder):
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    assert len(files) == NFR, (folder, len(files))
    images = []
    for path in files:
        with Image.open(path) as image:
            assert image.size == (112, 112), (path, image.size)
            images.append(np.asarray(image.convert("RGB")).copy())
    return np.stack(images)


class Clips(torch.utils.data.Dataset):
    def __init__(self, records, root, start=0):
        self.records, self.root, self.start = records, root, start

    def __len__(self):
        return len(self.records) - self.start

    def __getitem__(self, offset):
        index = self.start + offset
        record = self.records[index]
        clip = folder_clip(Path(record["folder"])) if record["folder"] else decoded_real_clip(record, self.root)
        return torch.from_numpy(clip).permute(0, 3, 1, 2).contiguous(), index


def make_records(root, generated):
    with (root / "FileList.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len({r["FileName"] for r in rows}) == len(rows)
    records, counts = [], {}
    cached = {"TRAIN": [HERE / "data/reference/dynamic_16"],
              "TEST": [HERE / "data/reference/dynamic_16_test", HERE / "data/reference/dynamic_16"]}
    for split in ("TRAIN", "TEST"):
        selected = sorted((r for r in rows if r["Split"] == split), key=lambda r: r["FileName"])
        counts[split] = len(selected)
        for row in selected:
            row = dict(row)
            row["FileName"] = row["FileName"].removesuffix(".avi")
            row["folder"] = ""
            for parent in cached[split]:
                folder = parent / row["FileName"]
                if folder.is_dir():
                    frames = sorted(folder.glob("*.jpg"))
                    if len(frames) == NFR:
                        row["folder"] = str(folder)
                        break
            records.append(row)
    folders = sorted(p for p in generated.iterdir() if p.is_dir())
    assert len(folders) == 3125
    for folder in folders:
        assert len(list(folder.glob("*.jpg"))) == NFR, folder
        records.append(dict(FileName=folder.name, Split="GENERATED", folder=str(folder)))
    assert counts == {"TRAIN": 7465, "TEST": 1277}, counts
    assert counts["TRAIN"] > 2 * counts["TEST"]
    return records, counts


def check_protocol(records, root):
    # Compare raw-AVI conversion with existing metric JPEGs, including both splits.
    for split in ("TRAIN", "TEST"):
        choices = [r for r in records if r["Split"] == split and r["folder"]]
        for row in [choices[0], choices[len(choices) // 2], choices[-1]]:
            raw = decoded_real_clip(row, root)
            cached = folder_clip(Path(row["folder"]))
            assert np.array_equal(raw, cached), (
                row["FileName"], int(np.max(np.abs(raw.astype(int) - cached.astype(int)))))
    print("Protocol check passed: raw AVI conversion exactly matches existing FID/FVD JPEG pixels (6 cases).", flush=True)


def make_plans(out, records, counts, repeats, seed):
    n_train, n_test = counts["TRAIN"], counts["TEST"]
    n_generated = len(records) - n_train - n_test
    rng = np.random.default_rng(seed)
    reference, train_query, generated_query = [], [], []
    for _ in range(repeats):
        perm = rng.permutation(n_train)
        train_query.append(perm[:n_test])
        reference.append(np.sort(perm[n_test:]))
        generated_query.append(rng.choice(n_generated, n_test, replace=False))
    plan = dict(reference=np.array(reference, dtype=np.int32),
                train_query=np.array(train_query, dtype=np.int32),
                generated_query=np.array(generated_query, dtype=np.int32),
                train_names=np.array([r["FileName"] for r in records[:n_train]]),
                test_names=np.array([r["FileName"] for r in records[n_train:n_train + n_test]]),
                generated_names=np.array([r["FileName"] for r in records[n_train + n_test:]]))
    for rep in range(repeats):
        assert not np.intersect1d(plan["reference"][rep], plan["train_query"][rep]).size
        assert len(np.unique(plan["generated_query"][rep])) == n_test
        assert len(np.union1d(plan["reference"][rep], plan["train_query"][rep])) == n_train
    np.savez(out / "sampling_plans.npz", **plan)
    return plan


@torch.inference_mode()
def extract_features(args, records):
    state_path = args.out / "feature_state.json"
    nclips, nframes = len(records), len(records) * NFR
    state = json.loads(state_path.read_text()) if state_path.exists() else {"completed_clips": 0}
    start = state["completed_clips"]
    if start == nclips:
        print("All frame features already extracted.", flush=True)
        return
    mode = "r+" if start else "w+"
    arrays = {name: np.lib.format.open_memmap(args.out / f"features_{name}.npy", mode=mode,
                                            dtype=np.float32, shape=(nframes, dims))
              for name, dims in (("dinov2", 768), ("inception", 2048))}
    hub = Path(torch.hub.get_dir())
    weights = hub / "checkpoints/dinov2_vitb14_pretrain.pth"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dino = torch.hub.load(str(hub / "facebookresearch_dinov2_main"), "dinov2_vitb14",
                              source="local", pretrained=False)
    dino.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    dino = dino.eval().requires_grad_(False).to(args.device)
    repo = HERE / "external/stylegan-v"
    sys.path[:0] = [str(repo), str(repo / "src")]
    from metrics.metric_utils import get_feature_detector
    inception = get_feature_detector(INCEPTION_URL, device=torch.device(args.device), verbose=True)
    dataset = Clips(records, args.root, start)
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.clip_batch, num_workers=args.workers,
                                         pin_memory=True, persistent_workers=args.workers > 0)
    mean = torch.tensor([0.485, 0.456, 0.406], device=args.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=args.device).view(1, 3, 1, 1)
    t0, checkpoint = time.time(), start
    print(f"Extracting {nframes:,} frames from {nclips:,} clips; start={start}. Float32, TF32 off.", flush=True)
    for clips, indices in loader:
        x = clips.flatten(0, 1).to(args.device, non_blocking=True)
        features_d, features_i = [], []
        for frame_batch in x.split(args.frame_batch):
            xd = F.interpolate(frame_batch.float() / 255, size=(224, 224), mode="bilinear",
                               antialias=True, align_corners=False)
            features_d.append(dino((xd - mean) / std).cpu().numpy())
            features_i.append(inception(frame_batch, return_features=True).cpu().numpy())
        first, last = int(indices[0]) * NFR, (int(indices[-1]) + 1) * NFR
        arrays["dinov2"][first:last] = np.concatenate(features_d)
        arrays["inception"][first:last] = np.concatenate(features_i)
        completed = last // NFR
        if completed - checkpoint >= 128 or completed == nclips:
            for value in arrays.values():
                value.flush()
            write_json(state_path, {"completed_clips": completed})
            print(f"Features {completed:,}/{nclips:,} clips ({last:,} frames), {time.time() - t0:.0f}s", flush=True)
            checkpoint = completed
    del dino, inception, loader, arrays
    torch.cuda.empty_cache()


@torch.inference_mode()
def build_neighbors(args, space, counts, nframes):
    """Exact nearest 32 distinct training clips for every frame.

    Reducing all 16 reference-frame distances per clip and retaining the nearest K
    clips is sufficient whenever at least one retained clip belongs to a repetition's
    reference. Every frame/repetition is checked for this coverage before scoring.
    """
    dist_path = args.out / f"neighbors_{space}_squared_distances.npy"
    index_path = args.out / f"neighbors_{space}_frame_indices.npy"
    state_path = args.out / f"neighbors_{space}_state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"completed_frames": 0}
    start = state["completed_frames"]
    if start == nframes:
        return np.load(dist_path, mmap_mode="r"), np.load(index_path, mmap_mode="r")
    features = np.load(args.out / f"features_{space}.npy", mmap_mode="r")
    assert np.isfinite(features).all(), space
    ntrain = counts["TRAIN"]
    ref = torch.tensor(np.array(features[:ntrain * NFR]), device=args.device, dtype=torch.float64)
    center = ref.mean(0)
    ref -= center
    refnorm = ref.square().sum(1)
    mode = "r+" if start else "w+"
    distances = np.lib.format.open_memmap(dist_path, mode=mode, dtype=np.float64,
                                          shape=(nframes, args.neighbors))
    indices = np.lib.format.open_memmap(index_path, mode=mode, dtype=np.int32,
                                        shape=(nframes, args.neighbors))
    t0, checkpoint = time.time(), start
    print(f"[{space}] Building exact float64 nearest-case cache for {nframes:,} frames", flush=True)
    for a in range(start, nframes, args.distance_batch):
        b = min(a + args.distance_batch, nframes)
        q = torch.tensor(np.array(features[a:b]), device=args.device, dtype=torch.float64) - center
        d = (q.square().sum(1, keepdim=True) + refnorm[None, :] - 2 * (q @ ref.T)).clamp_min_(0)
        minima, offsets = d.view(b - a, ntrain, NFR).min(2)
        if a < ntrain * NFR:
            rows = torch.arange(min(b, ntrain * NFR) - a, device=args.device)
            own = torch.arange(a, min(b, ntrain * NFR), device=args.device) // NFR
            minima[rows, own] = float("inf")
        # topk is fast; resolve ties by lowest training-case index, including ties
        # that straddle the retained-candidate boundary.
        vals, cols = minima.topk(args.neighbors + 1, dim=1, largest=False, sorted=True)
        by_case = cols.argsort(dim=1, stable=True)
        cols, vals = cols.gather(1, by_case), vals.gather(1, by_case)
        by_distance = vals.argsort(dim=1, stable=True)
        cols, vals = cols.gather(1, by_distance), vals.gather(1, by_distance)
        tied = vals[:, args.neighbors - 1] == vals[:, args.neighbors]
        if tied.any():
            cols[tied] = minima[tied].argsort(dim=1, stable=True)[:, :args.neighbors + 1]
            vals[tied] = minima[tied].gather(1, cols[tied])
        cols, vals = cols[:, :args.neighbors], vals[:, :args.neighbors]
        frame_ids = cols * NFR + offsets.gather(1, cols)
        # Direct differences give exact zero for duplicate embeddings and avoid
        # subtraction cancellation in the distances used by the strict A test.
        vals = (q[:, None, :] - ref[frame_ids]).square().sum(2)
        order = cols.argsort(dim=1, stable=True)
        cols, vals, frame_ids = cols.gather(1, order), vals.gather(1, order), frame_ids.gather(1, order)
        order = vals.argsort(dim=1, stable=True)
        vals, frame_ids = vals.gather(1, order), frame_ids.gather(1, order)
        distances[a:b] = vals.cpu().numpy()
        indices[a:b] = frame_ids.cpu().numpy().astype(np.int32)
        if b - checkpoint >= 8192 or b == nframes:
            distances.flush()
            indices.flush()
            write_json(state_path, {"completed_frames": b})
            print(f"[{space}] Neighbors {b:,}/{nframes:,} frames, {time.time() - t0:.0f}s", flush=True)
            checkpoint = b
    del ref, q, d, minima, offsets, features
    torch.cuda.empty_cache()
    return distances, indices


def frame_rows(cases, offset=0):
    return (np.asarray(cases)[:, None] * NFR + np.arange(NFR)[None, :] + offset).reshape(-1)


def score_repetitions(args, space, distances, indices, counts, plan):
    ntrainframes, ntestframes = counts["TRAIN"] * NFR, counts["TEST"] * NFR
    rows = []
    all_frame_ids = np.arange(len(indices))
    for rep in range(args.repeats):
        membership = np.zeros(counts["TRAIN"], dtype=bool)
        membership[plan["reference"][rep]] = True
        allowed = membership[indices // NFR]
        covered = allowed.any(1)
        assert covered.all(), (space, rep, "Increase --neighbors: a reference had no retained candidate", (~covered).sum())
        first = allowed.argmax(1)
        d_query = np.asarray(distances)[all_frame_ids, first]
        nearest = np.asarray(indices)[all_frame_ids, first]
        assert membership[nearest // NFR].all()
        assert not np.any(nearest[:ntrainframes] // NFR == np.arange(ntrainframes) // NFR)
        threshold = d_query[nearest]
        authentic = d_query > threshold
        ratio = np.sqrt(d_query / np.maximum(threshold, 1e-24))
        queries = {
            "TRAIN": frame_rows(plan["train_query"][rep]),
            "TEST": np.arange(ntrainframes, ntrainframes + ntestframes),
            "GENERATED": frame_rows(plan["generated_query"][rep], ntrainframes + ntestframes),
        }
        for name, selected in queries.items():
            assert len(selected) == ntestframes
            rows.append(dict(space=space, repetition=rep + 1, query=name,
                             n_query_cases=counts["TEST"], n_query_frames=len(selected),
                             n_reference_cases=len(plan["reference"][rep]),
                             n_reference_frames=len(plan["reference"][rep]) * NFR,
                             A=float(authentic[selected].mean()),
                             authentic_frames=int(authentic[selected].sum()),
                             ratio_median=float(np.median(ratio[selected]))))
        if rep == 0:
            # Save a full auditable example, including true nearest frame IDs.
            np.savez(args.out / f"first_repetition_{space}.npz", nearest_reference_frame=nearest,
                     query_squared_distance=d_query, reference_squared_radius=threshold,
                     authentic=authentic)
        print(f"[{space}] Repeat {rep + 1:02d}/{args.repeats}: " + "  ".join(
            f"{r['query']}={r['A']:.6f}" for r in rows[-3:]), flush=True)
    return rows


def self_check(args):
    # Check the accelerated grouped-neighbor rule against brute force on random
    # multi-frame data, including duplicate samples and ties.
    rng = np.random.default_rng(733)
    data = rng.normal(size=(12, 4, 7))
    data[1] = data[0]
    flat = data.reshape(-1, 7)
    d = np.square(flat[:, None] - flat[None]).sum(-1)
    grouped = d.reshape(48, 12, 4).min(2)
    offsets = d.reshape(48, 12, 4).argmin(2)
    grouped[np.arange(48), np.arange(48) // 4] = np.inf
    refs = np.array([0, 2, 3, 5, 7, 9, 11])
    chosen = refs[grouped[:, refs].argmin(1)]
    near = chosen * 4 + offsets[np.arange(48), chosen]
    dg = d[np.arange(48), near]
    brute = d.copy()
    brute[:, ~np.isin(np.arange(48) // 4, refs)] = np.inf
    brute[np.arange(48)[:, None] // 4 == np.arange(48)[None] // 4] = np.inf
    assert np.array_equal(near, brute.argmin(1))
    dr = brute.min(1)
    assert np.array_equal(dg > dg[near], brute.min(1) > dr[brute.argmin(1)])
    print("Grouped exact-neighbor and same-clip exclusion checks passed.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(r"H:\EchoNet\EchoNet-Dynamic"))
    parser.add_argument("--generated", type=Path, default=HERE / "data/generated/synthetic_full_ckpt10000")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--clip-batch", type=int, default=4)
    parser.add_argument("--frame-batch", type=int, default=64)
    parser.add_argument("--distance-batch", type=int, default=256)
    parser.add_argument("--neighbors", type=int, default=32)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--score-only", action="store_true",
                        help="Score completed features; record a separate scoring code revision")
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed)
    assert args.repeats >= 2
    # Tee output to a persistent log without altering worker-process stdout.
    class Tee:
        def __init__(self, stream, log):
            self.stream, self.log = stream, log
        def write(self, value):
            self.stream.write(value)
            self.log.write(value)
            self.flush()
        def flush(self):
            self.stream.flush()
            self.log.flush()
    log = (args.out / "run.log").open("a", encoding="utf-8")
    sys.stdout, sys.stderr = Tee(sys.stdout, log), Tee(sys.stderr, log)
    records, counts = make_records(args.root, args.generated)
    self_check(args)
    check_protocol(records, args.root)
    if args.check_only:
        return
    metadata = dict(
        root=str(args.root), generated=str(args.generated.resolve()), repeats=args.repeats,
        seed=args.seed, unit="individual frame", counts=counts,
        reference_cases=counts["TRAIN"] - counts["TEST"], query_cases_per_group=counts["TEST"],
        generated_pool_cases=3125, frames_per_clip=NFR, target_fps=32, resolution=112,
        same_clip_reference_neighbors_excluded=True,
        video_protocol="prep_reference_dataset.py; first 16 at 32fps, floor/linspace/round indices, channel-mean grayscale, RGB, JPEG quality=100",
        dinov2="ViT-B/14 LVD142M; resize 224 bilinear antialias, ImageNet mean/std; raw 768 features",
        inception="Exact StyleGAN-V FID detector; uint8 RGB, internal resize/normalization; raw 2048 features",
        feature_precision="float32; no autocast; TF32 disabled", distance_precision="float64 squared L2",
        authenticity="fraction[d(query,r*) > min(distance(r*,other reference frames from different clips))]",
        sd_definition="sample standard deviation across repetitions (ddof=1)",
        paper="https://proceedings.mlr.press/v162/alaa22a/alaa22a.pdf",
        filelist_sha256=sha256(args.root / "FileList.csv"),
        protocol_sha256=sha256(HERE / "prep_reference_dataset.py"),
        script_sha256=sha256(Path(__file__)),
        dinov2_weights_sha256=sha256(Path(torch.hub.get_dir()) / "checkpoints/dinov2_vitb14_pretrain.pth"),
        device=torch.cuda.get_device_name(torch.device(args.device)), torch=torch.__version__,
        neighbors_retained_per_frame=args.neighbors,
        nearest_neighbor_method="Exact distance to every TRAIN frame; retain nearest distinct clips; verify reference coverage for every frame and repetition",
    )
    settings_path = args.out / "settings.json"
    if settings_path.exists():
        previous = json.loads(settings_path.read_text())
        for key in metadata:
            if key != "script_sha256":
                assert previous[key] == metadata[key], f"Settings changed: {key}"
        if previous["script_sha256"] != metadata["script_sha256"]:
            assert args.score_only, "Code revision changed; use completed features with --score-only"
            metadata["feature_script_sha256"] = previous.get("feature_script_sha256", previous["script_sha256"])
            print("Feature extraction and scoring source revisions recorded separately.", flush=True)
        elif "feature_script_sha256" in previous:
            metadata["feature_script_sha256"] = previous["feature_script_sha256"]
    if args.score_only:
        state = json.loads((args.out / "feature_state.json").read_text())
        assert state["completed_clips"] == len(records), "Feature extraction is incomplete"
    write_json(settings_path, metadata)
    write_json(args.out / "cases.json", records)
    plan = make_plans(args.out, records, counts, args.repeats, args.seed)
    print(f"TRAIN {counts['TRAIN']}, TEST {counts['TEST']}, reference {metadata['reference_cases']}, GENERATED 3125; {args.repeats} repeats.", flush=True)
    print(f"Cached metric clips: {sum(bool(r['folder']) for r in records if r['Split'] != 'GENERATED')}; raw real AVIs: {sum(not bool(r['folder']) for r in records)}", flush=True)
    if not args.score_only:
        extract_features(args, records)
    all_rows, summaries = [], []
    for space in ("dinov2", "inception"):
        distances, indices = build_neighbors(args, space, counts, len(records) * NFR)
        rows = score_repetitions(args, space, distances, indices, counts, plan)
        all_rows.extend(rows)
        with (args.out / "per_repetition.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
            writer.writeheader()
            writer.writerows(all_rows)
        for query in ("TRAIN", "TEST", "GENERATED"):
            values = np.array([r["A"] for r in rows if r["query"] == query])
            summaries.append(dict(space=space, query=query, A_mean=float(values.mean()),
                                  A_sd=float(values.std(ddof=1)), A_min=float(values.min()),
                                  A_max=float(values.max()), repetitions=len(values)))
        write_json(args.out / "results.json", dict(settings=metadata, summary=summaries))
    with (args.out / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    print("FINAL RESULTS (mean +/- sample SD, 50 repetitions)", flush=True)
    for row in summaries:
        print(f"{row['space']:10s} {row['query']:10s}: {row['A_mean']:.6f} +/- {row['A_sd']:.6f}", flush=True)
    print(f"Results saved to {args.out}", flush=True)


if __name__ == "__main__":
    main()
