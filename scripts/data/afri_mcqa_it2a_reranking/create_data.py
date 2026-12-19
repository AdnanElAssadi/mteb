"""Build AfriMCQAIT2AReranking from Afri-MCQA.

The query is a photograph and the written English question about it. The candidates are
the question's four English answer options as the annotator recorded them, and the
correct option is relevant. Source: the `all_dev` config of Atnafu/Afri-MCQA (the only
split with an answer key) at a pinned revision. See README.md for why each filter exists.

Steps:
1. Keep rows the source marks self-made whose photograph is not in drop_photos.json and
   that have an English question, four distinct English options and all four option
   recordings. The same question about the same photograph is kept once.
2. Photographs: EXIF rotation applied, transparency flattened onto white, longer side at
   most 1024 px, saved as JPEG without metadata.
3. Recordings: decoded to 16 kHz mono, cut to the speech, 20 ms fades, speech normalised
   to -23 dBFS RMS (peak at most -1 dBFS), 0.15 s of digital silence on each side, FLAC
   without tags.
4. Drop items whose correct recording is more than 1.2 times as long as the longest wrong
   one.
5. Write queries, corpus (rows sorted by id), qrels, top_ranked and metadata as parquet.

Needs ffmpeg on PATH.

Usage:
    python scripts/data/afri_mcqa_it2a_reranking/create_data.py OUT_DIR [--push]
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from datasets import Audio, Dataset, Features, Image, Sequence, Value
from huggingface_hub import HfApi, HfFileSystem
from PIL import Image as PILImage
from PIL import ImageOps

SOURCE = "Atnafu/Afri-MCQA"
REVISION = "8b8c53df57b0c2cf9d9798c53515ba1dd14df669"
TARGET = "mteb/AfriMCQAIT2AReranking"
SPLIT = "dev"
OPTIONS = ("correct", "wrong_o1", "wrong_o2", "wrong_o3")
TEXT_COLUMNS = ["ID", "Country", "Language", "Category", "self_made", "eng_question"]
TEXT_COLUMNS += ["correct_en", "wrong_en_o1", "wrong_en_o2", "wrong_en_o3"]
AUDIO_COLUMNS = [f"eng_audio_{o}" for o in OPTIONS]
SR = 16000
MAX_LENGTH_RATIO = 1.2
DROP_PHOTOS = json.loads((Path(__file__).parent / "drop_photos.json").read_text())
NULLISH = {"", "nan", "none", "null", "n/a", "na"}


def clean_text(value: object) -> str:
    text = value.strip() if isinstance(value, str) else ""
    return "" if text.casefold() in NULLISH else text


def process_image(data: bytes) -> bytes:
    im = ImageOps.exif_transpose(PILImage.open(io.BytesIO(data)))
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        background = PILImage.new("RGBA", im.size, (255, 255, 255, 255))
        im = PILImage.alpha_composite(background, im)
    im = im.convert("RGB")
    im.thumbnail((1024, 1024))
    im.info = {}
    out = io.BytesIO()
    im.save(out, "JPEG", quality=90)
    return out.getvalue()


def process_audio(data: bytes) -> bytes | None:
    """Decode, cut to the speech, normalise and pad with digital silence."""
    cmd = ["ffmpeg", "-v", "error", "-i", "pipe:0", "-map", "0:a:0", "-ac", "1"]
    cmd += ["-ar", str(SR), "-f", "f32le", "pipe:1"]
    decoded = subprocess.run(cmd, input=data, capture_output=True)
    a = np.frombuffer(decoded.stdout, np.float32)
    hop = SR // 100
    n = len(a) // hop
    if decoded.returncode != 0 or n == 0:
        return None
    frame_db = 20 * np.log10(
        np.sqrt((a[: n * hop].reshape(n, hop) ** 2).mean(1)) + 1e-6
    )
    speech = np.nonzero(frame_db > frame_db.max() - 35)[0]
    x = a[speech[0] * hop : (speech[-1] + 1) * hop].copy()
    fade = min(int(0.02 * SR), len(x) // 2)
    ramp = np.linspace(0, 1, fade, dtype=np.float32)
    x[:fade] *= ramp
    x[len(x) - fade :] *= ramp[::-1]
    x *= 10 ** (-23 / 20) / (np.sqrt((x**2).mean()) + 1e-9)
    x *= min(1.0, 10 ** (-1 / 20) / (np.abs(x).max() + 1e-9))
    pad = np.zeros(int(0.15 * SR), np.float32)
    out = io.BytesIO()
    sf.write(out, np.concatenate([pad, x, pad]), SR, format="FLAC", subtype="PCM_16")
    return out.getvalue()


def read_source() -> tuple[list[dict], Counter]:
    """Rows that pass step 1, with photographs and recordings still as in the source."""
    fs = HfFileSystem()
    files = sorted(fs.glob(f"datasets/{SOURCE}@{REVISION}/all_dev/*.parquet"))
    rows, seen, counts = [], set(), Counter()
    for path in files:
        with fs.open(path, "rb") as fh:
            parquet = pq.ParquetFile(fh)
            for batch in parquet.iter_batches(
                batch_size=64, columns=TEXT_COLUMNS + ["image"] + AUDIO_COLUMNS
            ):
                for r in batch.to_pylist():
                    counts["source rows"] += 1
                    photo = r["ID"].rsplit("_", 1)[0]
                    question = clean_text(r["eng_question"])
                    options = [clean_text(r[c]) for c in TEXT_COLUMNS[-4:]]
                    audio = [(r[c] or {}).get("bytes") for c in AUDIO_COLUMNS]
                    image = (r["image"] or {}).get("bytes")
                    if r["self_made"] != "Yes":
                        counts["not marked self-made"] += 1
                    elif photo in DROP_PHOTOS:
                        counts["licence or privacy screen"] += 1
                    elif not (image and question and all(options) and all(audio)):
                        counts["missing English question, option or recording"] += 1
                    elif len(set(options)) < 4:
                        counts["options not distinct"] += 1
                    elif (question, hashlib.md5(image).digest()) in seen:
                        counts["duplicate question on the same photo"] += 1
                    else:
                        seen.add((question, hashlib.md5(image).digest()))
                        rows.append(
                            {
                                **r,
                                "question": question,
                                "options": options,
                                "audio": audio,
                            }
                        )
    return rows, counts


def doc_id(query_id: str, option: str) -> str:
    return f"{query_id}-{hashlib.sha1(f'{query_id}|eng|{option}'.encode()).hexdigest()[:10]}"


def write(
    out: Path, name: str, rows: list[dict], features: dict, per_file: int
) -> None:
    (out / name).mkdir(parents=True, exist_ok=True)
    n = max(1, -(-len(rows) // per_file))
    for k in range(n):
        chunk = rows[k * per_file : (k + 1) * per_file]
        data = {c: [r[c] for r in chunk] for c in features}
        Dataset.from_dict(data, features=Features(features)).to_parquet(
            out / name / f"{SPLIT}-{k:05d}-of-{n:05d}.parquet"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--push", action="store_true", help=f"upload to {TARGET}")
    args = parser.parse_args()

    rows, counts = read_source()
    with ProcessPoolExecutor(8) as ex:
        images = list(ex.map(process_image, [r["image"]["bytes"] for r in rows]))
        flat = [a for r in rows for a in r["audio"]]
        audio = list(ex.map(process_audio, flat, chunksize=16))

    queries, corpus, qrels, top_ranked, metadata = [], [], [], [], []
    for i, r in enumerate(rows):
        recordings = audio[4 * i : 4 * i + 4]
        if not all(recordings):
            counts["recording does not decode"] += 1
            continue
        seconds = [sf.info(io.BytesIO(b)).duration for b in recordings]
        if seconds[0] > MAX_LENGTH_RATIO * max(seconds[1:]):
            counts[f"correct recording > {MAX_LENGTH_RATIO}x longest wrong one"] += 1
            continue
        qid = r["ID"]
        ids = [doc_id(qid, o) for o in OPTIONS]
        queries.append(
            {"id": qid, "text": r["question"], "image": {"bytes": images[i]}}
        )
        corpus += [{"id": d, "audio": {"bytes": b}} for d, b in zip(ids, recordings)]
        qrels.append({"query-id": qid, "corpus-id": ids[0], "score": 1})
        top_ranked.append({"query-id": qid, "corpus-ids": sorted(ids)})
        metadata.append(
            {
                "id": qid,
                "language": r["Language"],
                "country": r["Country"],
                "category": r["Category"].replace("\n", "; "),
                "question": r["question"],
                "correct_text": r["options"][0],
                "correct_doc": ids[0],
                "wrong_texts": json.dumps(r["options"][1:], ensure_ascii=False),
                "wrong_docs": json.dumps(ids[1:]),
            }
        )
    corpus.sort(key=lambda d: d["id"])
    counts["kept queries"] = len(queries)
    print(json.dumps(counts, indent=1))

    out = args.out
    string = Value("string")
    write(
        out, "queries", queries, {"id": string, "text": string, "image": Image()}, 200
    )
    write(out, "corpus", corpus, {"id": string, "audio": Audio()}, 1000)
    qrel_features = {"query-id": string, "corpus-id": string, "score": Value("int64")}
    write(out, "qrels", qrels, qrel_features, len(qrels))
    top_features = {"query-id": string, "corpus-ids": Sequence(string)}
    write(out, "top_ranked", top_ranked, top_features, len(top_ranked))
    write(out, "metadata", metadata, {k: string for k in metadata[0]}, len(metadata))
    if not (out / "README.md").exists():
        configs = "".join(
            f"- config_name: {c}\n  data_files:\n  - split: {SPLIT}\n    path: {c}/{SPLIT}-*\n"
            for c in ("corpus", "queries", "qrels", "top_ranked", "metadata")
        )
        (out / "README.md").write_text(
            f"---\nlicense: cc-by-nc-4.0\nconfigs:\n{configs}---\n"
        )
    if args.push:
        HfApi().upload_folder(folder_path=out, repo_id=TARGET, repo_type="dataset")


if __name__ == "__main__":
    main()
