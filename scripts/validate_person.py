#!/usr/bin/env python3
"""Validate person_detect on the 12-sample WebDataset shard.

Extracts the fixed sample set from train-000000.tar (webp + JSON GT),
runs the detector binary on each PPM, matches detections to GT at
IoU >= 0.5 and prints precision/recall.  Optionally renders sheets.

Run inside WSL (needs Pillow):
  python3 scripts/validate_person.py \
      --binary /mnt/c/regress/build-win/person_detect.exe \
      --param /mnt/c/regress/models/yolo26n_320/model.ncnn.param \
      --bin /mnt/c/regress/models/yolo26n_320/model.ncnn.bin \
      --input-size 320 --tag yolo320_fp32
"""
import argparse
import io
import json
import os
import subprocess
import tarfile

from PIL import Image, ImageDraw

IDS = [
    "000000043324", "000000055059", "000000074065", "000000082486",
    "000000114870", "000000136285", "000000267176", "000000312126",
    "000000364359", "000000442080", "000000449947", "000000461281",
]

ROOT = "/mnt/c/regress/test-out/person-val"
SAMPLES = os.path.join(ROOT, "samples")
TAR = "/mnt/c/Users/nRuaif/Downloads/train-000000.tar"


def extract():
    os.makedirs(SAMPLES, exist_ok=True)
    got = {}
    with tarfile.open(TAR) as tf:
        for m in tf:
            stem, ext = os.path.splitext(m.name)
            if stem not in IDS:
                continue
            data = tf.extractfile(m).read()
            if ext == ".webp":
                im = Image.open(io.BytesIO(data)).convert("RGB")
                im.save(os.path.join(SAMPLES, stem + ".ppm"))
                got.setdefault(stem, {})["size"] = im.size
            elif ext == ".json":
                doc = json.loads(data)
                persons = []
                for p in doc.get("persons", []):
                    x1, y1, x2, y2 = (float(v) for v in p["bbox"])
                    if x2 > x1 and y2 > y1:
                        persons.append([x1, y1, x2, y2])
                got.setdefault(stem, {})["persons"] = persons
    gt = {k: v for k, v in got.items() if "persons" in v}
    with open(os.path.join(ROOT, "gt.json"), "w") as f:
        json.dump(gt, f, indent=1)
    return gt


def load_gt():
    with open(os.path.join(ROOT, "gt.json")) as f:
        return json.load(f)


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def run_one(binary, param, bin_path, size, score, min_h, stem, qemu=False):
    ppm = os.path.join(SAMPLES, stem + ".ppm")
    if qemu:
        cmd = ["qemu-aarch64-static", "-L", "/usr/aarch64-linux-gnu", binary,
               "--param", param, "--bin", bin_path,
               "--input-size", str(size), "--image", ppm,
               "--score", str(score), "--min-height-frac", str(min_h),
               "--threads", "4"]
    else:
        win_ppm = ppm.replace("/mnt/c/", "C:\\").replace("/", "\\")
        win_param = param.replace("/mnt/c/", "C:\\").replace("/", "\\")
        win_bin = bin_path.replace("/mnt/c/", "C:\\").replace("/", "\\")
        cmd = [binary, "--param", win_param, "--bin", win_bin,
               "--input-size", str(size), "--image", win_ppm,
               "--score", str(score), "--min-height-frac", str(min_h),
               "--threads", "4"]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    dets = []
    for line in out.stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            d = json.loads(line)
            if d.get("event") == "detection":
                dets.append([float(v) for v in d["box"]] + [d["score_permille"] / 1000.0])
    return dets, out


def evaluate(gt, binary, param, bin_path, size, score, min_h, tag, qemu=False):
    rows = []
    total_gt = total_det = total_match = 0
    infer_ms = []
    for stem in IDS:
        if stem not in gt:
            continue
        gts = gt[stem]["persons"]
        dets, proc = run_one(binary, param, bin_path, size, score, min_h, stem, qemu)
        for line in proc.stdout.splitlines():
            if "inference" in line and "ms" in line:
                try:
                    infer_ms.append(float(line.split("inference")[1].split("ms")[0]))
                except ValueError:
                    pass
        used = [False] * len(gts)
        matched = 0
        for d in sorted(dets, key=lambda v: -v[4]):
            best, best_i = 0.0, -1
            for i, g in enumerate(gts):
                if used[i]:
                    continue
                v = iou(d[:4], g)
                if v > best:
                    best, best_i = v, i
            if best >= 0.5 and best_i >= 0:
                used[best_i] = True
                matched += 1
        rows.append((stem, len(gts), len(dets), matched))
        total_gt += len(gts)
        total_det += len(dets)
        total_match += matched
        if "FATAL" in proc.stderr:
            print("  stderr:", proc.stderr.strip().splitlines()[0])
    print(f"\n== {tag}: score {score}, min-height-frac {min_h} ==")
    print("  image           GT   det  match")
    for stem, ng, nd, nm in rows:
        print(f"  {stem}  {ng:3d}  {nd:4d}  {nm:4d}")
    p = total_match / total_det if total_det else 0.0
    r = total_match / total_gt if total_gt else 0.0
    avg = sum(infer_ms) / len(infer_ms) if infer_ms else 0.0
    print(f"  TOTAL           {total_gt:3d}  {total_det:4d}  {total_match:4d}"
          f"   precision {p:.2f}  recall {r:.2f}  avg {avg:.0f} ms")
    return rows, (total_gt, total_det, total_match)


def render(gt, binary, param, bin_path, size, score, min_h, tag, qemu=False):
    sheet_paths = []
    for stem in IDS:
        if stem not in gt:
            continue
        dets, _ = run_one(binary, param, bin_path, size, score, min_h, stem, qemu)
        im = Image.open(os.path.join(SAMPLES, stem + ".ppm")).convert("RGB")
        draw = ImageDraw.Draw(im)
        for g in gt[stem]["persons"]:
            draw.rectangle(g, outline=(0, 220, 0), width=2)
        for d in dets:
            draw.rectangle(d[:4], outline=(255, 40, 40), width=2)
            draw.text((d[0] + 2, d[1] + 2), f"{d[4]:.2f}", fill=(255, 40, 40))
        path = os.path.join(ROOT, f"{stem}_{tag}.png")
        im.save(path)
        sheet_paths.append(path)
    thumbs = []
    for p in sheet_paths:
        im = Image.open(p)
        im.thumbnail((480, 360))
        thumbs.append(im)
    cols = 3
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 480, rows * 360), (30, 30, 30))
    for i, im in enumerate(thumbs):
        sheet.paste(im, ((i % cols) * 480, (i // cols) * 360))
    out = os.path.join(ROOT, f"sheet_{tag}.png")
    sheet.save(out)
    print("sheet:", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default="/mnt/c/regress/build-win/person_detect.exe")
    ap.add_argument("--param", default="/mnt/c/regress/models/yolo26n_320/model.ncnn.param")
    ap.add_argument("--bin", default="/mnt/c/regress/models/yolo26n_320/model.ncnn.bin")
    ap.add_argument("--input-size", type=int, default=320)
    ap.add_argument("--tag", default="yolo320_fp32")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--qemu", action="store_true",
                    help="run an aarch64 binary via qemu-aarch64-static")
    args = ap.parse_args()

    if os.path.exists(os.path.join(ROOT, "gt.json")):
        gt = load_gt()
    else:
        gt = extract()
    print(f"{len(gt)} samples, GT persons {sum(len(v['persons']) for v in gt.values())}")

    evaluate(gt, args.binary, args.param, args.bin, args.input_size, 0.45, 0.06,
             args.tag, args.qemu)
    evaluate(gt, args.binary, args.param, args.bin, args.input_size, 0.30, 0.02,
             args.tag, args.qemu)
    if args.render:
        render(gt, args.binary, args.param, args.bin, args.input_size, 0.30, 0.02,
               args.tag, args.qemu)


if __name__ == "__main__":
    main()
