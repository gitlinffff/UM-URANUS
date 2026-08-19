#!/usr/bin/env python3

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from netCDF4 import Dataset


DEFAULT_CASE_DIR = Path(
    "/home/linfel/uranus/my-scix-work/workspace/ura_moist_test/ura_mst2"
)
DEFAULT_OUT1 = DEFAULT_CASE_DIR / "ura_CH4_H2S_baseline.out1.00000.nc"
DEFAULT_OUT2 = DEFAULT_CASE_DIR / "ura_CH4_H2S_baseline.out2.00000.nc"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot vertically averaged Uranus moist profiles for T, P, CH4, "
            "RH_CH4, CH4(l), and CH4(l,p) versus height."
        )
    )
    parser.add_argument(
        "--out1",
        type=Path,
        default=DEFAULT_OUT1,
        help=f"path to out1 NetCDF file (default: {DEFAULT_OUT1})",
    )
    parser.add_argument(
        "--out2",
        type=Path,
        default=DEFAULT_OUT2,
        help=f"path to out2 NetCDF file (default: {DEFAULT_OUT2})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="directory for output plots (default: <out1 parent>/plots)",
    )
    parser.add_argument(
        "--time-index",
        type=int,
        default=0,
        help="output file index to plot, e.g. 5 -> *.00005.nc (default: 0)",
    )
    return parser.parse_args()


def resolve_output_path(path: Path, out_kind: str, time_index: int) -> Path:
    suffix = f".out{out_kind}.{time_index:05d}.nc"
    parts = path.name.split(".out", maxsplit=1)
    if len(parts) != 2:
        raise ValueError(
            f"cannot derive output path from {path}; expected '*.out{out_kind}.00000.nc'-style name"
        )
    return path.with_name(f"{parts[0]}{suffix}")


def read_profile(path: Path, variable: str) -> np.ndarray:
    with Dataset(path, "r") as ds:
        data = np.asarray(ds.variables[variable][0], dtype=np.float64)
    return data.mean(axis=(1, 2))


def read_height(path: Path) -> np.ndarray:
    with Dataset(path, "r") as ds:
        return np.asarray(ds.variables["x1"][:], dtype=np.float64)


def ensure_exists(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"missing input file: {path}")


def main() -> None:
    args = parse_args()
    out1_path = resolve_output_path(args.out1, "1", args.time_index)
    out2_path = resolve_output_path(args.out2, "2", args.time_index)
    ensure_exists(out1_path)
    ensure_exists(out2_path)

    output_dir = args.output_dir
    if output_dir is None:
        output_dir = out1_path.resolve().parent / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)

    height_m = read_height(out1_path)
    height_km = (height_m - height_m[0]) / 1.0e3

    temp = read_profile(out1_path, "temp")
    press_bar = read_profile(out1_path, "press") / 1.0e5
    ch4 = read_profile(out1_path, "CH4")
    ch4_l = read_profile(out1_path, "CH4_l_")
    ch4_lp = read_profile(out1_path, "CH4_l_p_")
    rh_ch4 = read_profile(out2_path, "rh_CH4_l_")

    fig, axes = plt.subplots(1, 6, figsize=(18, 8), sharey=True, constrained_layout=True)

    series = [
        (temp, "Temperature [K]", "T"),
        (press_bar, "Pressure [bar]", "P"),
        (ch4, "CH4 [kg/kg]", "CH4"),
        (rh_ch4, "RH_CH4 [-]", "RH_CH4"),
        (ch4_l, "CH4(l) [kg/kg]", "CH4(l)"),
        (ch4_lp, "CH4(l,p) [kg/kg]", "CH4(l,p)"),
    ]

    for ax, (x, xlabel, title) in zip(axes, series):
        ax.plot(x, height_km, lw=2)
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Height above bottom [km]")
    fig.suptitle(
        f"Uranus moist column profiles, output index {args.time_index:05d}"
    )

    output_path = output_dir / f"uranus_moist_profiles_{args.time_index:05d}.png"
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot to {output_path}")


if __name__ == "__main__":
    main()
