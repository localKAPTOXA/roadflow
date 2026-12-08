"""Measure repeated sequential reader passes; this is not an end-to-end analytics benchmark."""

import argparse
import json
import platform
import resource
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--passes", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.passes < 1:
        parser.error("--passes must be positive")
    from traffic_vision.config.models import SourceConfig
    from traffic_vision.video.probe import sha256_file
    from traffic_vision.video.reader import PyAVVideoReader

    results = []
    for attempt in range(args.passes):
        reader = PyAVVideoReader(
            SourceConfig(
                path=args.video,
                camera_id="benchmark-camera",
                video_id="benchmark-video",
            )
        )
        for frame in reader:
            # Explicitly do not retain a frame history.
            del frame
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform != "darwin":
            peak *= 1024
        results.append(
            {"pass": attempt + 1, "summary": reader.summary.copy(), "process_peak_rss_bytes": peak}
        )
        print(
            f"Pass {attempt + 1}: {reader.summary['decoded_frames']} frames, peak RSS {peak} bytes"
        )
    report = {
        "method": (
            "Sequential full passes in one process, no frame history; "
            "process peak RSS, not current RSS"
        ),
        "video_sha256": sha256_file(args.video),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "results": results,
        "peak_growth_after_first_bytes": (
            results[-1]["process_peak_rss_bytes"] - results[0]["process_peak_rss_bytes"]
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
