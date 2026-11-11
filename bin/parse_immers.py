#!/usr/bin/env python3
"""
bin/parse_immers.py
Parses PPM 3.0 datapar1 output file into JSON and text thickness deliverables.
"""
import argparse
import json
import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO, format="%(levelname)s: %(message)s", stream=sys.stdout
)


def parse_immers_datapar(datapar_path: Path, out_json: Path, out_txt: Path) -> None:
    """Parses PPM 3.0 datapar1 output into JSON and plain-text thickness deliverables."""
    if not datapar_path.exists():
        raise FileNotFoundError(
            f"FATAL: PPM 3.0 output {datapar_path} not found. Immersion calculation failed without generating output."
        )

    data: dict[str, float] = {}
    with open(datapar_path, "r", encoding="utf-8") as f:
        parts = [p.strip() for p in f.readline().split(";")]
        data["thickness"] = float(parts[1])
        data["tilt"] = float(parts[3])
        data["dg"] = float(parts[5])

    logging.info(
        f"Parsed PPM 3.0: thickness={data['thickness']}, tilt={data['tilt']}, dG={data['dg']}"
    )

    with open(out_json, "w", encoding="utf-8") as f_json:
        json.dump(data, f_json, indent=2)

    with open(out_txt, "w", encoding="utf-8") as f_txt:
        f_txt.write(str(data["thickness"]))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parse PPM 3.0 immersion datapar1 output"
    )
    parser.add_argument("--datapar", default="datapar1", help="Path to datapar1 file")
    parser.add_argument("--out_json", required=True, help="Output JSON path")
    parser.add_argument(
        "--out_txt", required=True, help="Output text path (thickness only)"
    )
    args = parser.parse_args()

    parse_immers_datapar(
        datapar_path=Path(args.datapar),
        out_json=Path(args.out_json),
        out_txt=Path(args.out_txt),
    )


if __name__ == "__main__":
    main()
