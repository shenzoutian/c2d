"""Assemble the retained and paper-derived panels into a self-contained native ISeg release."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import struct
from tempfile import TemporaryDirectory
from PIL import Image


SPLITS = ("train", "val", "test")
RELEASE = "50k-v1"
QUOTAS = {
    "CRISeg": (4800, 600, 600),
    "public_paper_redraw": (24000, 3000, 3000),
    "Starry-conditioned simulation": (11200, 1400, 1400),
}


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf8") as stream:
        yield from (json.loads(line) for line in stream)


def dump(value):
    return (
        json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        + "\n"
    )


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rgb_sha(path):
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        digest = hashlib.sha256(struct.pack(">II", *rgb.size))
        digest.update(rgb.tobytes())
        return digest.digest()


def retained_inventory(release):
    inventory = release / "provenance/base-inventory/selected-base.jsonl"
    if sha(inventory) != read(inventory.parent / "receipt.json")["manifest_sha256"]:
        raise ValueError("Retained panel selection changed")
    return list(lines(inventory))


def assemble(release):
    retained = retained_inventory(release)
    commands_source = release / "provenance/base-release/parent-commands-v1"
    pilot = release / "provenance/ledger"
    public = release / "public"
    public_receipt = public / "release.json"
    if not public_receipt.is_file():
        raise ValueError(
            "Public renders must finish before publishing the joint release"
        )
    published = read(public_receipt)
    for split in SPLITS:
        name = f"{split}.jsonl"
        if sha(public / name) != published["manifest_sha256"][name]:
            raise ValueError(f"Published public manifest changed: {name}")
    ledger = {r["source_id"]: r for r in lines(pilot / "eligible.jsonl")}
    if (
        sha(pilot / "eligible.jsonl")
        != read(pilot / "summary.json")["output_sha256"]["eligible.jsonl"]
    ):
        raise ValueError("Paper source ledger changed")
    source_rows, ids, pixels, partitions = Counter(), set(), set(), {}
    paper_variants = defaultdict(list)
    decoded = {}
    command_hashes, split_hashes, counts = {}, {}, {}
    capacity = []
    with TemporaryDirectory(dir=release, prefix=".index-") as tmp:
        stage = Path(tmp)
        commands = stage / "parent-commands-v1"
        commands.mkdir()
        shutil.copyfile(
            commands_source / "schema.json", commands / "schema.json"
        )
        for index, split in enumerate(SPLITS):
            rows = []
            by_id = {}
            for part, originals in (
                ("retained", [r for r in retained if r["split"] == split]),
                ("public", list(lines(public / f"{split}.jsonl"))),
            ):
                source_ids = {r["id"] for r in originals}
                if part == "retained":
                    for cmd in lines(commands_source / f"{split}.jsonl.gz"):
                        cid = cmd["id"]
                        if cid in source_ids:
                            if cid in by_id:
                                raise ValueError(f"Duplicate command {cid}")
                            by_id[cid] = cmd
                for old in originals:
                    row = dict(old)
                    sid = row["id"]
                    if sid in ids or row["split"] != split:
                        raise ValueError(f"Duplicate or misassigned image {sid}")
                    ids.add(sid)
                    for field in ("image", "annotation"):
                        rel = Path(row[field])
                        if rel.is_absolute() or ".." in rel.parts:
                            raise ValueError(f"Invalid release member {rel}")
                        row[field] = (Path(part) / rel).as_posix()
                        if sha(release / row[field]) != row[field + "_sha256"]:
                            raise ValueError(f"Release asset mismatch {row[field]}")
                    if row["image_sha256"] in pixels:
                        raise ValueError(f"Repeated image bytes: {sid}")
                    pixels.add(row["image_sha256"])
                    annotation = read(release / row["annotation"])
                    parents = annotation["parents"]
                    members = {p["id"]: p["kind"] for p in parents}
                    if part == "public":
                        by_id[sid] = dict(
                            id=sid,
                            schema="iseg-parent-draw/v1",
                            image_sha256=row["image_sha256"],
                            series=annotation["parent_commands"],
                        )
                    cmd = by_id[sid]
                    if (
                        annotation["id"] != sid
                        or cmd["image_sha256"] != row["image_sha256"]
                        or annotation["image_sha256"] != row["image_sha256"]
                        or len(members) != len(parents)
                        or len(cmd["series"]) != len(parents)
                        or {s["parent_id"] for s in cmd["series"]} != set(members)
                        or any(
                            members.get(c["parent_id"]) != c["kind"]
                            for c in annotation["children"]
                        )
                    ):
                        raise ValueError(f"Broken pixel/child/command identity: {sid}")
                    row["bar_children"] = sum(
                        c["kind"] == "bar" for c in annotation["children"]
                    )
                    if len(parents) > 24:
                        capacity.append(
                            {"id": sid, "split": split, "parents": len(parents)}
                        )
                    if part == "public":
                        src = ledger[row["source_id"]]
                        group = src["pmcid"]
                        if src["split"] != ("holdout" if split == "test" else split):
                            raise ValueError(f"Paper source in wrong split: {sid}")
                        kept = check_paper(annotation, src)
                        removed = sorted(set(range(len(src["series"]))) - set(kept))
                        if (
                            list(kept) != row["retained_series_indices"]
                            or removed != row["removed_series_indices"]
                            or bool(removed) != row["series_variant"]
                            or group != row["paper"]
                        ):
                            raise ValueError(
                                f"Paper provenance disagrees with the rendered series: {sid}"
                            )
                        paper_variants[src["source_id"]].append(kept)
                        row.update(
                            source_dataset="public_paper_redraw",
                            source_group=group,
                            paper=group,
                        )
                    else:
                        group = row["source_group"]
                    source = row["source_dataset"]
                    if partitions.setdefault((source, group), split) != split:
                        raise ValueError(f"Source group crosses splits: {group}")
                    source_rows[source, split] += 1
                    rows.append(row)
            if any(
                source_rows[source, split] != quota[index]
                for source, quota in QUOTAS.items()
            ):
                raise ValueError(f"Quota mismatch in {split}")
            with ThreadPoolExecutor(8) as pool:
                for row, digest in zip(
                    rows,
                    pool.map(rgb_sha, (release / r["image"] for r in rows)),
                    strict=True,
                ):
                    if digest in decoded:
                        raise ValueError(
                            f"Identical RGB pixels in {row['id']} and {decoded[digest]}"
                        )
                    decoded[digest] = row["id"]
            counts[split] = len(rows)
            random.Random("iseg-public-50k-v1:" + split).shuffle(rows)
            path = stage / f"{split}.jsonl"
            command_path = commands / f"{split}.jsonl.gz"
            with (
                path.open("w", encoding="utf8") as manifest,
                command_path.open("wb") as file,
            ):
                with gzip.GzipFile(
                    filename="", fileobj=file, mode="wb", mtime=0
                ) as archive:
                    for row in rows:
                        manifest.write(dump(row))
                        archive.write(dump(by_id[row["id"]]).encode("utf8"))
            split_hashes[split], command_hashes[split] = sha(path), sha(command_path)
        edited = verify_variants(ledger, paper_variants)
        receipt = dict(
            version="ISeg-V2",
            release=RELEASE,
            image_count=len(ids),
            distinct_rgb=len(decoded),
            splits=counts,
            sources={k: sum(v) for k, v in QUOTAS.items()},
            source_split_counts={
                k: {s: source_rows[k, s] for s in SPLITS} for k in QUOTAS
            },
            paper_sources=len(ledger),
            independent_papers=len({r["pmcid"] for r in ledger.values()}),
            unedited_public_views=27208,
            complete_series_deletions=edited,
            table_images=0,
            manifest_sha256=split_hashes,
            commands_sha256=command_hashes,
            input_sha256={
                "public/release.json": sha(public_receipt),
                "eligible.jsonl": sha(pilot / "eligible.jsonl"),
                "selected-base.jsonl": sha(
                    release / "provenance/base-inventory/selected-base.jsonl"
                ),
            },
            over_24_parent_slots=capacity,
            official_regression_images_used=0,
        )
        (commands / "release.json").write_text(
            dump(
                dict(
                    schema="iseg-parent-draw/v1", release=RELEASE, sha256=command_hashes
                )
            )
        )
        (stage / "dataset.json").write_text(
            json.dumps(receipt, ensure_ascii=False, indent=2) + "\n"
        )
        for f in [
            commands,
            *[stage / f"{s}.jsonl" for s in SPLITS],
            stage / "dataset.json",
        ]:
            existing = release / f.name
            if f.is_dir() and existing.is_dir():
                if any(sha(old) != sha(existing / old.name) for old in f.iterdir()):
                    raise ValueError("Existing command release differs")
            else:
                os.replace(f, existing)
    return receipt


def check_paper(annotation, source):
    indices = []
    for p in annotation["parents"]:
        i = p["source_series_index"]
        if type(i) != int or not 0 <= i < len(source["series"]):
            raise ValueError(f"Invalid series index in {annotation['id']}")
        s = source["series"][i]
        if s["name"] != p["name"] or s["points"] != p["points"]:
            raise ValueError(f"Altered published observations in {annotation['id']}")
        indices.append(i)
    if not indices or indices != sorted(set(indices)):
        raise ValueError(f"Invalid paper series inventory: {annotation['id']}")
    return tuple(indices)


def verify_variants(ledger, variants):
    if set(ledger) != set(variants):
        raise ValueError("Missing complete paper sources")
    edited = Counter()
    for sid, rows in variants.items():
        complete = tuple(range(len(ledger[sid]["series"])))
        changed = [r for r in rows if r != complete]
        if (
            rows.count(complete) != 8
            or len(set(changed)) != len(changed)
            or any(len(r) != len(complete) - 1 for r in changed)
        ):
            raise ValueError(
                f"Expected eight complete views and distinct full-series deletions for {sid}"
            )
        edited[ledger[sid]["split"]] += len(changed)
    if edited != {"train": 2368, "val": 216, "holdout": 208}:
        raise ValueError(f"Unexpected edited series allocation: {edited}")
    return dict(edited)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    args = parser.parse_args()
    print(assemble(args.database.resolve(strict=True))["splits"])
