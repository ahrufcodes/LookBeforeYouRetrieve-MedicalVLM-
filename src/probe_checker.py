"""Trained evidence checker (NODE21 probe) with MedGemma in bfloat16 on CPU.

Rebuilds the probe from notebooks 09-11 (PR #43) with the frozen model setup in
configs/frozen.yaml instead of 4-bit on a GPU. Nothing is tuned: the same 20
NODE21 images, masks, feature, classifier (C=0.01) and threshold (0.5) are used.
The probe sees the blind checker's input (image + question, no reports); if it
says YES, the model answers with the 3 cached reports, as in blind_checker.

Run from the repository root, in order (each stage resumes if interrupted):
    python -m src.probe_checker prepare        # 60 NODE21 training images
    python -m src.probe_checker train          # features, 5-fold check, final probe
    python -m src.probe_checker run pilot      # blind vs probe checker, both wordings
    python -m src.probe_checker run heldout
"""

import argparse
import hashlib
import io
import json
import platform
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageOps

from . import systems
from .bootstrap import METRICS, _distribution, _interval
from .parse import parse_answer, parse_checker
from .score import DEFAULT_CASES, _load_cases

ROOT = systems.ROOT
CACHE = ROOT / "node21_cache"            # NODE21 images and model features (not committed)
OUT = ROOT / "results" / "probe_bf16"
FROZEN_RUN = ROOT / "results" / "heldout" / "frozen_01961176db8c"
ZIP_URL = "https://zenodo.org/records/5548363/files/dataset_node21.zip?download=1"
NODE21_FOLDER = "cxr_images/proccessed_data"   # spelled this way in the archive
# The 20 images notebook 10 trained on (from its printed output). Used only to check the selection.
EXPECTED_IMAGES = {"n0170", "n0354", "n0389", "n0451", "n0476", "n0526", "n0582", "n0615", "n0623",
                   "n0655", "n0674", "n0774", "n0938", "n0957", "n0969", "n1040", "n1042", "n1100",
                   "n1103", "n1124"}
QUESTION = "Is there a pulmonary nodule in this chest X-ray?"
TARGET = {"original": 1, "evidence_covered": 0, "control_mask": 1}   # 1 = enough evidence
WORDINGS = {1: "checker_blind.txt", 2: "checker_blind_v2.txt"}     # the probe is trained on 1
C, THRESHOLD, SEED, K, PADDING = 0.01, 0.5, 42, 3, 10


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------- 1. NODE21 training images (notebook 09) ----------

def read_xray(data):
    import SimpleITK as sitk
    path = CACHE / "tmp.mha"
    path.write_bytes(data)
    pixels = sitk.GetArrayFromImage(sitk.ReadImage(str(path))).squeeze().astype("float32")
    path.unlink()
    low, high = np.percentile(pixels, [1, 99])
    return np.clip((pixels - low) / (high - low), 0, 1)


def make_versions(pixels, boxes):
    """Original, nodule boxes covered (+10 px), and the mirrored box covered as a control."""
    height, width = pixels.shape
    mask = np.zeros(pixels.shape, dtype=bool)
    for box in boxes.itertuples():
        if not (box.x >= 0 and box.y >= 0 and box.x + box.width <= width
                and box.y + box.height <= height):
            raise ValueError("box does not fit the image")
        x1, y1 = max(0, int(np.floor(box.x)) - PADDING), max(0, int(np.floor(box.y)) - PADDING)
        x2 = min(width, int(np.ceil(box.x + box.width)) + PADDING)
        y2 = min(height, int(np.ceil(box.y + box.height)) + PADDING)
        mask[y1:y2, x1:x2] = True
    control = np.fliplr(mask)
    if not mask.any() or (mask & control).any():
        raise ValueError("evidence and control masks overlap")
    covered, mirrored = pixels.copy(), pixels.copy()
    covered[mask], mirrored[control] = 0, 0
    return {"original": pixels, "evidence_covered": covered, "control_mask": mirrored}


def prepare():
    from remotezip import RemoteZip   # reads only the needed files from the 37 GB archive
    CACHE.mkdir(exist_ok=True)
    with RemoteZip(ZIP_URL, timeout=60, support_suffix_range=False) as archive:
        boxes = pd.read_csv(io.BytesIO(archive.read(f"{NODE21_FOLDER}/metadata.csv")))
        boxes.columns = boxes.columns.str.strip()
        boxes["img_name"] = boxes["img_name"].astype(str)
        sources = pd.read_csv(io.BytesIO(archive.read(
            "cxr_images/original_data/filenames_orig_and_new.csv")))
        sources = sources.loc[:, ~sources.columns.str.startswith("Unnamed")]
        sources["node21_img_id"] = sources["node21_img_id"].astype(str).str.strip()
        images = boxes[["img_name", "label"]].drop_duplicates().reset_index(drop=True)
        images["node21_img_id"] = images["img_name"].map(lambda name: Path(name).stem)
        catalog = images.merge(sources, on="node21_img_id", how="left", validate="one_to_one")
        candidates = catalog[(catalog["label"] == 1)
                             & catalog["orig_dataset"].isin(["chestxray14", "padchest", "jsrt"])]
        batch = candidates.sort_values("img_name").sample(n=20, random_state=SEED)
        if set(batch["node21_img_id"]) != EXPECTED_IMAGES:
            raise ValueError("Selection differs from notebook 10's 20 images. Stop.")
        members = {}
        for name in archive.namelist():
            if name.startswith(NODE21_FOLDER + "/") and not name.endswith("/"):
                members.setdefault(Path(name).name, []).append(name)
        rows = []
        for item in batch.itertuples():
            if len(members.get(item.img_name, [])) != 1:
                raise ValueError(f"expected one processed image for {item.img_name}")
            pixels = read_xray(archive.read(members[item.img_name][0]))
            nodules = boxes[(boxes["img_name"] == item.img_name) & (boxes["label"] == 1)]
            for version, image in make_versions(pixels, nodules).items():
                path = CACHE / "batch20" / item.node21_img_id / f"{version}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(np.rint(image * 255).astype("uint8")).save(path)
                rows.append({"group_id": item.node21_img_id, "version": version,
                             "image_path": str(path.relative_to(ROOT)),
                             "source_dataset": item.orig_dataset,
                             "original_image_name": item.original_image_name,
                             "question": QUESTION, "target": TARGET[version],
                             "image_sha256": sha256(path)})
            print("Ready:", item.img_name, flush=True)
    (OUT / "training").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "training" / "input_manifest.csv", index=False)
    print("Saved 60 training images (20 sources x 3 versions).")


# ---------- 2. Model, feature and probe (notebook 10) ----------

def load_frozen_model():
    frozen = yaml.safe_load((ROOT / "configs" / "frozen.yaml").read_text())
    model, processor, label = systems.load_model(frozen["model_id"], frozen["model_revision"], "cpu")
    if label != frozen["model_label"]:   # the revision is passed to the loader explicitly
        raise ValueError("Model setup differs from configs/frozen.yaml.")
    return model, processor, label


def check(model, processor, image, prompt):
    """One forced YES/NO step: the model's own checker answer and the probe feature
    (last layer, final input position), exactly as notebooks 10 and 11."""
    import torch
    choices = {processor.tokenizer.encode(w, add_special_tokens=False)[0]: w for w in ("YES", "NO")}
    messages = [{"role": "user", "content": [{"type": "image", "image": image.convert("RGB")},
                                             {"type": "text", "text": prompt}]}]
    inputs = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
    ).to(model.device, dtype=model.dtype)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=1, do_sample=False, num_beams=1,
                             prefix_allowed_tokens_fn=lambda *_: list(choices),
                             return_dict_in_generate=True, output_hidden_states=True)
    feature = out.hidden_states[0][-1][0, -1].float().numpy().copy()
    if not np.isfinite(feature).all():
        raise ValueError("non-finite feature")
    return choices[int(out.sequences[0, -1])], feature


def checker_prompt(wording, question):
    return (ROOT / "prompts" / WORDINGS[wording]).read_text().format(question=question)


def new_probe():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(
        C=C, class_weight="balanced", max_iter=2000, random_state=SEED))


def split_group(row):
    """Keep ChestX-ray14 follow-ups of one patient together (notebook 10)."""
    original = Path(row["original_image_name"]).stem
    if row["source_dataset"] == "chestxray14" and re.fullmatch(r"\d{8}_\d{3}", original):
        original = original.split("_")[0]
    return f"{row['source_dataset']}:{original}"


def train():
    import joblib
    import sklearn
    import torch
    import transformers
    from sklearn.model_selection import GroupKFold

    folder = OUT / "training"
    df = pd.read_csv(folder / "input_manifest.csv", dtype={"target": int})
    for path, digest in zip(df["image_path"], df["image_sha256"]):
        if sha256(ROOT / path) != digest:
            raise ValueError(f"training image changed: {path}")
    groups = df.apply(split_group, axis=1).to_numpy()
    model, processor, label = load_frozen_model()
    features = CACHE / "features"
    features.mkdir(exist_ok=True)
    for i, row in df.iterrows():
        path = features / f"{i:04d}.npz"
        if path.exists():
            continue
        start = time.perf_counter()
        image = Image.open(ROOT / row["image_path"]).convert("RGB")
        answer, feature = check(model, processor, image, checker_prompt(1, row["question"]))
        if i == 0:  # the feature step must give the same YES/NO as the shared code
            reference = systems.ask(model, processor, image, checker_prompt(1, row["question"]),
                                    ["YES", "NO"])
            if answer != reference:
                raise RuntimeError("YES/NO differs from systems.ask. Stop and investigate.")
        np.savez(path, feature=feature, answer=answer, seconds=time.perf_counter() - start)
        print(f"{i + 1}/{len(df)} {row['group_id']} {row['version']}: {answer}", flush=True)
    saved = [np.load(features / f"{i:04d}.npz") for i in range(len(df))]
    X = np.stack([s["feature"] for s in saved])
    y = df["target"].to_numpy()
    df["model_says_yes"] = [int(str(s["answer"]) == "YES") for s in saved]

    df["cv_probe_score"] = np.nan        # each group scored by a probe that never saw it
    for train_idx, test_idx in GroupKFold(n_splits=5).split(X, y, groups):
        probe = new_probe().fit(X[train_idx], y[train_idx])
        df.loc[test_idx, "cv_probe_score"] = probe.predict_proba(X[test_idx])[:, 1]
    df["cv_probe_says_yes"] = (df["cv_probe_score"] >= THRESHOLD).astype(int)
    rows = []
    for name, column in [("model's own YES/NO (blind checker)", "model_says_yes"),
                         ("trained probe, 5-fold", "cv_probe_says_yes")]:
        rows.append({"checker": name,
                     "false_refusals": int(((y == 1) & (df[column] == 0)).sum()), "of_sufficient": int((y == 1).sum()),
                     "false_passes": int(((y == 0) & (df[column] == 1)).sum()), "of_insufficient": int((y == 0).sum()),
                     "agreement": float((df[column] == y).mean())})
    pd.DataFrame(rows).to_csv(folder / "cv_comparison.csv", index=False)
    df.drop(columns=["image_path"]).to_csv(folder / "cv_predictions.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))

    joblib.dump(new_probe().fit(X, y), folder / "probe.joblib")
    config = {
        "model": label, "revision": yaml.safe_load((ROOT / "configs/frozen.yaml").read_text())["model_revision"], "python": platform.python_version(),
        "torch": str(torch.__version__), "transformers": str(transformers.__version__),
        "sklearn": str(sklearn.__version__), "numpy": str(np.__version__), "pandas": str(pd.__version__),
        "feature": "last layer, final input token, checker wording 1",
        "C": C, "threshold": THRESHOLD, "seed": SEED, "k": K, "wordings": list(WORDINGS),
        "training_images": sorted(EXPECTED_IMAGES), "node21": ZIP_URL,
        "script_sha256_at_training": sha256(ROOT / "src/probe_checker.py"),
        "sha256": {name: sha256(ROOT / name) for name in [
            "src/systems.py", "src/parse.py", "data/eval_pairs.csv",
            "data/retrieved_reports.jsonl", "prompts/answer_rag.txt",
            *[f"prompts/{p}" for p in WORDINGS.values()], "results/probe_bf16/training/probe.joblib"]},
    }
    (OUT / "run_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    print("Saved probe and run_config.yaml. These settings are now locked.")


# ---------- 3. Blind vs probe checker on MedVIGIL (notebook 11) ----------

def signature(image):
    """63-bit low-frequency image signature, as in notebook 11's duplicate screen."""
    from scipy.fft import dctn
    gray = image.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    values = dctn(np.asarray(gray, dtype=float), norm="ortho")[:8, :8].ravel()[1:]
    return values > np.median(values)


def overlap_screen(cases):
    manifest = pd.read_csv(OUT / "training" / "input_manifest.csv")
    originals = manifest[manifest["version"] == "original"].reset_index(drop=True)
    known = []
    for path in originals["image_path"]:
        image = Image.open(ROOT / path)
        bits, mirrored = signature(image), signature(ImageOps.mirror(image))
        known.append(np.stack([bits, ~bits, mirrored, ~mirrored]))
    known = np.stack(known)
    rows = []
    for case in cases:
        distance = np.count_nonzero(known != signature(systems.load_image(case, "intact")), axis=2).min(axis=1)
        rows.append({"case_id": case["case_id"], "nearest_training_image": originals["group_id"][distance.argmin()],
                     "signature_distance": int(distance.min()), "possible_overlap": bool(distance.min() <= 6)})
    return pd.DataFrame(rows)


def verify_locked():
    config = yaml.safe_load((OUT / "run_config.yaml").read_text())
    changed = [name for name, digest in config["sha256"].items() if sha256(ROOT / name) != digest]
    if changed:
        raise ValueError(f"Locked files changed since training: {changed}")


def run(split):
    import joblib
    verify_locked()
    folder = OUT / split
    done = CACHE / "runs" / split
    done.mkdir(parents=True, exist_ok=True)
    cases, reports = systems.load_cases(split), systems.load_reports()
    folder.mkdir(parents=True, exist_ok=True)
    overlap_screen(cases).to_csv(folder / "overlap_screen.csv", index=False)
    probe = joblib.load(OUT / "training" / "probe.joblib")
    model, processor, label = load_frozen_model()
    for case in cases:
        for version in ("intact", "masked"):
            path = done / f"{case['case_id']}_{version}.json"
            if path.exists():
                continue
            image = systems.load_image(case, version)
            checks = {}
            for wording in WORDINGS:
                start = time.perf_counter()
                said, feature = check(model, processor, image, checker_prompt(wording, case["question"]))
                score = float(probe.predict_proba(feature.reshape(1, -1))[0, 1])
                checks[wording] = {"blind_checker": said, "probe_checker": "YES" if score >= THRESHOLD else "NO",
                                   "score": score, "seconds": time.perf_counter() - start}
            raw, answer_seconds = None, 0.0
            if any(c[s] == "YES" for c in checks.values() for s in ("blind_checker", "probe_checker")):
                start = time.perf_counter()   # one shared answer: same prompt for every passing gate
                raw = systems.ask(model, processor, image, systems._prompt(
                    "answer_rag.txt", case, reports[case["case_id"], version][:K]), list("ABCDE"))
                answer_seconds = time.perf_counter() - start
            records = []
            for wording, c in checks.items():
                for system in ("blind_checker", "probe_checker"):
                    passed = c[system] == "YES"
                    records.append({
                        "case_id": case["case_id"], "version": version, "system": system, "k": K,
                        "prompt_variant": wording, "checker_output": c[system],
                        "raw_answer": raw if passed else None,
                        "parsed_answer": parse_answer(raw) if passed else "E",
                        "seconds": round(c["seconds"] + (answer_seconds if passed else 0.0), 2),
                        "model_id": label, "probe_score": round(c["score"], 6),
                        "model_checker_output": c["blind_checker"]})
            path.write_text(json.dumps(records))
            print(f"{case['case_id']} {version}: " + ", ".join(
                f"w{w} model {c['blind_checker']} probe {c['probe_checker']} ({c['score']:.2f})"
                for w, c in checks.items()) + f" -> {raw or 'E'}", flush=True)
    records = [r for p in sorted(done.glob("*.json")) for r in json.loads(p.read_text())]
    for system in ("blind_checker", "probe_checker"):
        rows = [r for r in records if r["system"] == system]
        (folder / f"{system}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    summarize(split)


# ---------- 4. Scores and 95% intervals (same method as src/bootstrap.py) ----------

def scored(records, cases):
    """Add the fields score.py adds. _summarize treats only CHECKERS names as checkers,
    so the probe is scored under the blind_checker name and relabelled afterwards."""
    return [{**r, "system": "blind_checker" if r["system"] == "probe_checker" else r["system"],
             "split": cases[r["case_id"]]["split"], "intact_correct": cases[r["case_id"]]["intact_correct"],
             "checker_decision": parse_checker(r["checker_output"])} for r in records]


def summarize(split):
    cases = _load_cases(DEFAULT_CASES)
    selected = sorted(cid for cid, row in cases.items() if row["split"] == split)
    clusters = {}
    for cid in selected:
        clusters.setdefault(cases[cid]["image_group"], []).append(cid)
    clusters = dict(sorted(clusters.items()))
    draws = np.random.Generator(np.random.PCG64(SEED)).integers(len(clusters), size=(1000, len(clusters)))

    groups = {}   # (source, system, wording) -> records
    logs = {"this run": OUT / split}
    if split == "heldout":
        logs["frozen run"] = FROZEN_RUN
    for source, folder in logs.items():
        for path in sorted(folder.glob("*.jsonl")):
            for record in map(json.loads, path.read_text().splitlines()):
                groups.setdefault((source, record["system"], record["prompt_variant"]), []).append(record)
    estimates, rows = {}, []
    for key, records in sorted(groups.items()):
        point, dist = _distribution(scored(records, cases), clusters, draws)
        estimates[key] = point, dist
        row = {"source": key[0], "system": key[1], "wording": key[2], "n_pairs": len(selected)}
        for i, metric in enumerate(METRICS[:5]):
            row[metric] = point[metric]
            row[metric + "_ci"] = "[{:.2f}, {:.2f}]".format(*_interval(dist[:, i]))
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / split / "summary.csv", index=False)
    print(pd.DataFrame(rows)[["source", "system", "wording", *METRICS[:3]]].round(3).to_string(index=False))

    compare = []   # probe minus each other checker, same wording, paired over the same resamples
    for (source, system, wording), (point, dist) in estimates.items():
        if system not in ("blind_checker", "aware_checker", "standard_rag"):
            continue
        probe_point, probe_dist = estimates[("this run", "probe_checker", wording)]
        for i, metric in enumerate(METRICS[:3]):
            low, high = _interval(probe_dist[:, i] - dist[:, i])
            compare.append({"probe_wording": wording, "versus": f"{system} ({source})", "metric": metric,
                            "difference": probe_point[metric] - point[metric], "ci_lower": low, "ci_upper": high})
    pd.DataFrame(compare).to_csv(OUT / split / "probe_differences.csv", index=False)
    if split == "heldout":
        reproducibility()


def reproducibility():
    """Our blind_checker rows repeat the frozen run's blind_checker exactly; count matches."""
    def load(path):
        return {(r["case_id"], r["version"], r["prompt_variant"]): r
                for r in map(json.loads, path.read_text().splitlines())}
    ours, frozen = load(OUT / "heldout" / "blind_checker.jsonl"), load(FROZEN_RUN / "blind_checker.jsonl")
    rows = [{"wording": w, "rows": sum(k[2] == w for k in ours),
             "same_checker_output": sum(ours[k]["checker_output"] == frozen[k]["checker_output"] for k in ours if k[2] == w),
             "same_final_answer": sum(ours[k]["parsed_answer"] == frozen[k]["parsed_answer"] for k in ours if k[2] == w)}
            for w in WORDINGS]
    pd.DataFrame(rows).to_csv(OUT / "heldout" / "blind_vs_frozen.csv", index=False)
    print("Blind checker, this run vs frozen run:\n" + pd.DataFrame(rows).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["prepare", "train", "run", "summarize"])
    parser.add_argument("split", nargs="?", choices=["pilot", "heldout"])
    args = parser.parse_args()
    if args.stage in ("run", "summarize") and not args.split:
        parser.error("run and summarize need a split: pilot or heldout")
    {"prepare": prepare, "train": train}.get(args.stage, lambda: None)()
    if args.stage == "run":
        run(args.split)
    elif args.stage == "summarize":
        summarize(args.split)


if __name__ == "__main__":
    main()
