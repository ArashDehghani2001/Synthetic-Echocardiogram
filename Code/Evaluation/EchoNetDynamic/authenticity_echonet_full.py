"""One-shot full TEST/generated frame authenticity against the entire TRAIN set.

Reuse the validated frame features and full-TRAIN nearest-neighbor caches from
authenticity_echonet_repeated.py. With every TRAIN case in the reference, the first
cached candidate is the exact nearest reference frame. Reference-to-reference
neighbors exclude the entire same clip, as in the preceding experiment.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cache, out = args.cache.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    settings = json.loads((cache / "settings.json").read_text())
    validation = json.loads((cache / "validation.json").read_text())
    cases = json.loads((cache / "cases.json").read_text())
    assert validation["status"] == "passed"
    assert settings["unit"] == "individual frame"
    assert settings["same_clip_reference_neighbors_excluded"]
    assert settings["counts"] == {"TRAIN": 7465, "TEST": 1277}
    assert settings["generated_pool_cases"] == 3125
    assert settings["frames_per_clip"] == 16
    assert json.loads((cache / "feature_state.json").read_text())["completed_clips"] == len(cases) == 11867
    ntrain, ntest, ngen, frames = 7465, 1277, 3125, 16
    nref, ntestframes, ngenframes = ntrain * frames, ntest * frames, ngen * frames
    assert [r["Split"] for r in cases] == ["TRAIN"] * ntrain + ["TEST"] * ntest + ["GENERATED"] * ngen
    assert not ({r["FileName"] for r in cases[:ntrain]} & {r["FileName"] for r in cases[ntrain:ntrain + ntest]})
    metadata = dict(reference="entire official TRAIN split", reference_cases=ntrain,
                    reference_frames=nref, query_cases={"TEST": ntest, "GENERATED": ngen},
                    query_frames={"TEST": ntestframes, "GENERATED": ngenframes},
                    repetitions=1, random_sampling=False, unit="individual frame",
                    generated_pool=settings["generated"], same_clip_reference_neighbors_excluded=True,
                    video_protocol=settings["video_protocol"], dinov2=settings["dinov2"],
                    inception=settings["inception"], distance_precision=settings["distance_precision"],
                    authenticity=settings["authenticity"], reused_validated_cache=str(cache),
                    cache_settings_sha256=hashlib.sha256((cache / "settings.json").read_bytes()).hexdigest())
    rows = []
    for space in ("dinov2", "inception"):
        assert json.loads((cache / f"neighbors_{space}_state.json").read_text())["completed_frames"] == len(cases) * frames
        distances = np.load(cache / f"neighbors_{space}_squared_distances.npy", mmap_mode="r")
        indices = np.load(cache / f"neighbors_{space}_frame_indices.npy", mmap_mode="r")
        assert distances.shape == indices.shape == (len(cases) * frames, 32)
        assert np.isfinite(distances).all() and (distances >= 0).all()
        assert (np.diff(distances, axis=1) >= 0).all()
        nearest = np.asarray(indices[:, 0])
        d_query = np.asarray(distances[:, 0])
        assert ((nearest >= 0) & (nearest < nref)).all()
        assert (nearest[:nref] // frames != np.arange(nref) // frames).all()
        radius = d_query[nearest]
        authentic = d_query > radius
        ratio = np.sqrt(d_query / np.maximum(radius, 1e-24))
        groups = dict(TEST=(nref, nref + ntestframes, ntest),
                      GENERATED=(nref + ntestframes, len(cases) * frames, ngen))
        # Independently check cached query distances and their reference radii
        # from the saved raw feature vectors on a small deterministic sample.
        features = np.load(cache / f"features_{space}.npy", mmap_mode="r")
        probes = np.array([nref, nref + ntestframes // 2, nref + ntestframes - 1,
                           nref + ntestframes, len(cases) * frames - 1])
        targets = nearest[probes]
        other = nearest[targets]
        raw = lambda ids: np.asarray(features[ids], dtype=np.float64)
        assert np.allclose(np.square(raw(probes) - raw(targets)).sum(1), d_query[probes], rtol=1e-10, atol=1e-10)
        assert np.allclose(np.square(raw(targets) - raw(other)).sum(1), radius[probes], rtol=1e-10, atol=1e-10)
        with (out / f"per_frame_{space}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["query", "case", "frame", "nearest_train_case", "nearest_train_frame",
                             "query_distance", "reference_cross_clip_radius", "ratio", "authentic"])
            for query, (start, stop, count) in groups.items():
                selected = slice(start, stop)
                assert stop - start == count * frames
                passed = int(authentic[selected].sum())
                row = dict(space=space, query=query, n_reference_cases=ntrain, n_reference_frames=nref,
                           n_query_cases=count, n_query_frames=stop - start, authentic_frames=passed,
                           flagged_frames=stop - start - passed, A=passed / (stop - start),
                           ratio_median=float(np.median(ratio[selected])))
                rows.append(row)
                for i in range(start, stop):
                    j = int(nearest[i])
                    writer.writerow([query, cases[i // frames]["FileName"], i % frames,
                                     cases[j // frames]["FileName"], j % frames,
                                     float(np.sqrt(d_query[i])), float(np.sqrt(radius[i])),
                                     float(ratio[i]), int(authentic[i])])
                print(f"{space:10s} {query:10s} A={row['A']:.9f} ({passed}/{stop-start} frames)", flush=True)
        del features, distances, indices
    with (out / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = dict(settings=metadata, scores=rows, validation="passed; full-cache invariants and direct feature-distance checks")
    (out / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    table = ["| Query | DINOv2 authenticity | Inception authenticity |", "|---|---:|---:|"]
    for query, label in (("TEST", "Whole TEST vs whole TRAIN"), ("GENERATED", "Whole generated pool vs whole TRAIN")):
        vals = [next(r["A"] for r in rows if r["query"] == query and r["space"] == space)
                for space in ("dinov2", "inception")]
        table.append(f"| {label} | {vals[0]:.6f} | {vals[1]:.6f} |")
    report = "\n".join(["# Full-pool EchoNet authenticity", "", *table, "",
        "One evaluation with all 7,465 official TRAIN cases (119,440 frames) as reference.",
        "TEST uses all 1,277 cases (20,432 frames). Generated uses all 3,125 checkpoint-10000 clips (50,000 frames). No subsampling; VAL is excluded.", "",
        "Each clip uses the same 16-frame, 32-fps, 112x112 grayscale JPEG protocol as FID/FVD and the earlier repeated experiment. The original validated per-frame features and exact full-TRAIN nearest-neighbor cache are reused.", "",
        "A is the fraction of query frames farther from their nearest TRAIN frame than that TRAIN frame is from its nearest TRAIN frame in a different clip. Distances are float64 L2. DINOv2 is ViT-B/14; Inception is the FID detector.", "",
        "These are single full-pool scores; no across-repetition SD applies. The reference size differs from the earlier 6,188-case repeated experiment.", "",
        "Summary: summary.csv. All frame-level decisions and nearest reference identities: per_frame_dinov2.csv and per_frame_inception.csv.", ""])
    (out / "report.md").write_text(report, encoding="utf-8")
    print(f"Verified full-pool scores saved to {out}", flush=True)


if __name__ == "__main__":
    main()
