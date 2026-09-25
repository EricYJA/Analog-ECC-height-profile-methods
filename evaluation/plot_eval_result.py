"""Plot average method runtimes from eval_all_methods.py's summary.csv.

Requires Matplotlib. Run from the repository root, for example::

    python evaluation/plot_eval_result.py
    python evaluation/plot_eval_result.py --log-y --show
    python evaluation/plot_eval_result.py --input results/summary.csv --output-dir plots

Writes four figures by default: runtime_python.pdf and runtime_cpp.pdf
with linear y-axes, plus runtime_python_log.pdf and runtime_cpp_log.pdf
with logarithmic y-axes (or the requested format). --log-y writes only
the two logarithmic figures. Zero timings are omitted on log axes.
The C++ figure includes cpp, cpp-glpk, and cpp-highs, with separate lines for
each method/solver. Averages are already computed over successful calls by the
benchmark, including partial runs. Missing/nonfinite timings and inapplicable
methods leave gaps; all figures use the same numerically sorted (n, k, m) axis.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import sys


BACKENDS = ("python", "cpp", "cpp-glpk", "cpp-highs")
METHOD_LABELS = {
    "h_m_roth_primal_lp": "Primal LP",
    "h_m_roth_dual_lp": "Dual LP",
    "h_m_roth_primal_combinatorial": "Primal combinatorial",
    "h_m_roth_primal_combinatorial_pruning": "Primal combinatorial (pruning)",
    "h_m_roth_dual_combinatorial_generator": "Dual combinatorial (generator)",
    "h_m_roth_dual_combinatorial_parity": "Dual combinatorial (parity)",
    "h_m_roth_mds_combinatorial": "MDS combinatorial (generator)",
    "h_m_roth_mds_combinatorial_parity": "MDS combinatorial (parity)",
}
MARKERS = ("o", "s", "^", "v", "D", "P", "X", "*")
LINESTYLES = {"python": "-", "cpp": "-", "cpp-glpk": "--", "cpp-highs": ":"}


def read_summary(path):
    """Return all triples and per-method/backend timings without filling gaps."""
    triples = set()
    series = {}
    required = {"n", "k", "m", "method", "backend", "average_seconds"}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing columns: {', '.join(sorted(missing))}")
        for row in reader:
            backend = row["backend"]
            if backend not in BACKENDS:
                continue
            try:
                triple = tuple(int(row[name]) for name in ("n", "k", "m"))
                raw_seconds = row["average_seconds"]
                seconds = float(raw_seconds) if raw_seconds else math.nan
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{reader.line_num}: invalid tuple or runtime") from exc
            if math.isfinite(seconds) and seconds < 0:
                raise ValueError(f"{path}:{reader.line_num}: runtime must be nonnegative")
            if row.get("status") == "not_applicable" or not math.isfinite(seconds):
                seconds = math.nan
            triples.add(triple)
            values = series.setdefault((row["method"], backend), {})
            if triple in values:
                raise ValueError(
                    f"{path}:{reader.line_num}: duplicate {triple}, {row['method']}, {backend}"
                )
            values[triple] = seconds
    if not triples:
        raise ValueError(f"{path}: no Python or C++ benchmark rows found")
    return sorted(triples), series


def plot_backend(triples, series, backend_group, *, log_y=False):
    """Create one figure, aligning every method to the shared tuple positions."""
    import matplotlib.pyplot as plt

    # Keep every tuple label readable, even for a long benchmark sweep.
    figure, ax = plt.subplots(
        figsize=(max(12, 0.27 * len(triples) + 3), 11), layout="constrained"
    )
    positions = range(len(triples))
    methods = list(METHOD_LABELS)
    methods.extend(sorted({method for method, _ in series} - set(methods)))
    colors = plt.get_cmap("tab10")
    backends = ("python",) if backend_group == "python" else BACKENDS[1:]
    for index, method in enumerate(methods):
        for backend in backends:
            values = series.get((method, backend), {})
            runtimes = [values.get(triple, math.nan) for triple in triples]
            if log_y:
                runtimes = [value if value > 0 else math.nan for value in runtimes]
            if not any(math.isfinite(value) for value in runtimes):
                continue
            label = METHOD_LABELS.get(method, method)
            if backend in ("cpp-glpk", "cpp-highs"):
                label += f" ({backend.removeprefix('cpp-').upper()})"
            ax.plot(
                positions, runtimes, label=label,
                color=colors(index % 10), marker=MARKERS[index % len(MARKERS)],
                linestyle=LINESTYLES[backend], linewidth=1.4, markersize=4,
            )

    title = "Python backend" if backend_group == "python" else "C++ backends"
    ax.set_title(title + (" (log scale)" if log_y else ""))
    ax.set_xlabel("(n, k, m)")
    ax.set_ylabel("Average runtime (seconds)")
    ax.set_xticks(
        positions, [str(triple) for triple in triples],
        rotation=-45, ha="left", rotation_mode="anchor", fontsize=8,
    )
    ax.set_xlim(-0.5, len(triples) - 0.5)
    if log_y:
        ax.set_yscale("log")
    else:
        ax.set_ylim(bottom=0)
    ax.grid(axis="y", which="both", alpha=0.25)
    ax.set_axisbelow(True)
    if ax.lines:
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
    else:
        message = "No positive runtime data" if log_y else "No runtime data"
        ax.text(0.5, 0.5, message, transform=ax.transAxes, ha="center", va="center")
    return figure


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--input", type=Path,
        default=Path(__file__).resolve().parent / "results" / "summary.csv",
        help="benchmark summary CSV (default: evaluation/results/summary.csv)",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        help="figure directory (default: figures/ beside the input CSV)",
    )
    parser.add_argument(
        "--format", choices=("pdf", "png", "svg"), default="pdf",
        help="figure format (default: pdf)",
    )
    parser.add_argument(
        "--log-y", action="store_true",
        help="write only the two log-scale figures (default: linear and log); zero timings are omitted",
    )
    parser.add_argument("--show", action="store_true", help="also display the generated figures")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        import matplotlib

        if not args.show:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("Matplotlib is required: python -m pip install matplotlib", file=sys.stderr)
        return 2

    figures = []
    try:
        triples, series = read_summary(args.input)
        output_dir = args.output_dir or args.input.parent / "figures"
        output_dir.mkdir(parents=True, exist_ok=True)
        log_scales = (True,) if args.log_y else (False, True)
        for log_y in log_scales:
            suffix = "_log" if log_y else ""
            for backend in ("python", "cpp"):
                figure = plot_backend(triples, series, backend, log_y=log_y)
                figures.append(figure)
                path = output_dir / f"runtime_{backend}{suffix}.{args.format}"
                figure.savefig(path, dpi=160)
                print(f"Saved {path}")
        if args.show:
            plt.show()
    except (OSError, ValueError) as exc:
        print(f"Plotting failed: {exc}", file=sys.stderr)
        return 2
    finally:
        for figure in figures:
            plt.close(figure)
    return 0


if __name__ == "__main__":
    sys.exit(main())
