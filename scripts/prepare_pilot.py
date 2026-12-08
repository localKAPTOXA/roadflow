"""Fetch one licensed original and derive a linked H.264 representation, never an extra scene."""

import argparse
import hashlib
import json
from itertools import zip_longest
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
URL = (
    "https://zenodo.org/api/records/10663664/files/"
    "Sc10_Traffic%20roundabout_static%20camera.mp4/content"
)
ORIGINAL_SHA256 = "a5311a16470e42e2124023dfe2a70a7912a39631da11e85a83f9ec760038a2df"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download", action="store_true", help="Download the 150 MB original if absent"
    )
    args = parser.parse_args()
    original = ROOT / "data/raw/zenodo-uhd-sc10.mp4"
    derived = ROOT / "data/derived/zenodo-uhd-sc10-h264.mp4"
    original.parent.mkdir(parents=True, exist_ok=True)
    derived.parent.mkdir(parents=True, exist_ok=True)
    if not original.exists():
        if not args.download:
            parser.error("Original missing; use --download after reading data/README.md")
        temporary = original.with_suffix(".download")
        with urlopen(URL, timeout=60) as response, temporary.open("wb") as file:
            while chunk := response.read(1024 * 1024):
                file.write(chunk)
        if sha256(temporary) != ORIGINAL_SHA256:
            raise RuntimeError("Downloaded original checksum mismatch; file left as .download")
        temporary.replace(original)
    if sha256(original) != ORIGINAL_SHA256:
        raise RuntimeError("Original checksum mismatch")
    import av

    if not derived.exists():
        temporary = derived.with_suffix(".partial.mp4")
        print("Encoding linked H.264 1280x720 copy; source PTS retained", flush=True)
        with av.open(str(original)) as incoming, av.open(str(temporary), "w") as outgoing:
            source = incoming.streams.video[0]
            target = outgoing.add_stream("libx264", rate=source.average_rate)
            target.width, target.height, target.pix_fmt = 1280, 720, "yuv420p"
            target.time_base = target.codec_context.time_base = source.time_base
            target.options = {"preset": "fast", "crf": "20"}
            for frame in incoming.decode(source):
                converted = frame.reformat(width=1280, height=720, format="yuv420p")
                converted.pts, converted.time_base = frame.pts, frame.time_base
                for packet in target.encode(converted):
                    outgoing.mux(packet)
            for packet in target.encode():
                outgoing.mux(packet)
        temporary.replace(derived)
    print("Checking original/derivative timestamp equivalence", flush=True)
    with av.open(str(original)) as incoming, av.open(str(derived)) as outgoing:
        original_pts = (f.pts * f.time_base for f in incoming.decode(video=0))
        derived_pts = (f.pts * f.time_base for f in outgoing.decode(video=0))
        count = 0
        for a, b in zip_longest(original_pts, derived_pts):
            if a is None or b is None or a != b:
                raise RuntimeError("Original/derivative presentation timestamps differ")
            count += 1
    result = {
        "original_sha256": sha256(original),
        "derived_sha256": sha256(derived),
        "frames_compared": count,
        "exact_pts_match": True,
        "pyav_version": av.__version__,
        "recipe": {
            "codec": "libx264",
            "size": [1280, 720],
            "preset": "fast",
            "crf": 20,
            "audio": "omitted",
            "time": "preserve PTS and time_base",
        },
    }
    (derived.parent / "pilot_preparation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(
        "Attribution: Lukas Sevcik, UHD database focus on smart cities and smart transport v1, "
        "https://doi.org/10.5281/zenodo.10663664, CC BY 4.0. "
        "Derivative resized/re-encoded; original unchanged."
    )


if __name__ == "__main__":
    main()
