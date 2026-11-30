"""Plot average method runtimes from eval_all_methods.py's summary.csv.

Requires Matplotlib. Run from the repository root, for example::

    python evaluation/plot_eval_result.py
    python evaluation/plot_eval_result.py --log-y --show
    python evaluation/plot_eval_result.py --input results/summary.csv --output-dir plots
    python evaluation/plot_eval_result.py --input results/summary.csv --split-ranges --output-dir evaluation/figures

Writes runtime_all.pdf and runtime_all_log.pdf with all measured methods
and backends on shared axes. Color identifies the method, and line style
and marker identify the backend. Use --combined-only to write just these
figures, or --log-y to write just logarithmic figures.
The runtime_cpp figures compare cpp, cpp-glpk, cpp-highs and cuda directly.
The runtime_python figures show the Python methods. Averages are already computed over successful calls by the
benchmark, including partial runs. Missing/nonfinite timings and inapplicable
methods leave gaps; all figures use the same numerically sorted (n, k, m) axis.
LP timings appear only for n < 10, including when reading older summaries.
Python timings at n=16 are excluded, including when reading older summaries.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import sys


BACKENDS = ("python", "cpp", "cpp-glpk", "cpp-highs", "cuda")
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
BACKEND_STYLES = {
    "python": ("-", "o"), "cpp": ("--", "s"), "cpp-glpk": ("-.", "^"),
    "cpp-highs": ((0, (5, 2, 1, 2, 1, 2)), "D"), "cuda": (":", "x"),
}


def include_timing(row, n):
    if n == 16 and row["backend"] == "python":
        return False
    return n < 10 or not row["method"].endswith("_lp")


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
                if not include_timing(row, triple[0]):
                    continue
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
        raise ValueError(f"{path}: no supported benchmark rows found")
    return sorted(triples), series


def write_range_summary(source, destination, first, last):
    """Retain the benchmark's sample counts, agreement and timing columns."""
    if source.resolve() == destination.resolve():
        return
    with source.open(newline="", encoding="utf-8-sig") as src, destination.open(
        "w", newline="", encoding="utf-8"
    ) as dst:
        reader = csv.DictReader(src)
        writer = csv.DictWriter(dst, fieldnames=reader.fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in reader:
            n = int(row["n"])
            if first <= n <= last and include_timing(row, n):
                writer.writerow(row)


def plot_backend(triples, series, backend_group, *, log_y=False):
    """Create one figure, aligning every method to the shared tuple positions."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    # Keep every tuple label readable, even for a long benchmark sweep.
    combined = backend_group in ("all", "cpp")
    width = max(12, 0.27 * len(triples) + 3)
    if combined:
        width = min(width, 22)
        figure, (ax, legend_ax) = plt.subplots(1, 2, figsize=(width, 8), layout="constrained",
                                               gridspec_kw={"width_ratios": [width-3.1, 3.1]})
        legend_ax.set_axis_off()
    else:
        figure, ax = plt.subplots(figsize=(width, 8), layout="constrained")
    positions = range(len(triples))
    methods = list(METHOD_LABELS)
    methods.extend(sorted({method for method, _ in series} - set(methods)))
    colors = plt.get_cmap("tab10")
    if backend_group == "all":
        backends = BACKENDS
    elif backend_group == "cpp":
        backends = ("cpp", "cpp-glpk", "cpp-highs", "cuda")
    else:
        backends = (backend_group,)
    method_keys = {}
    used_backends = set()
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
            style, marker = BACKEND_STYLES[backend] if combined else ("-", MARKERS[index % len(MARKERS)])
            color = colors(index % 10)
            method_keys[method] = color
            used_backends.add(backend)
            ax.plot(
                positions, runtimes, label=label,
                color=color, marker=marker, linestyle=style, linewidth=1.2, markersize=4,
            )

    native_title = "C++ and CUDA backends" if "cuda" in used_backends else "C++ backends"
    title = {"all": "Roth methods across backends", "python": "Python backend",
             "cpp": native_title}[backend_group]
    ax.set_title(title + (" (log scale)" if log_y else ""))
    ax.set_xlabel("(n, k, m)")
    ax.set_ylabel("Average runtime (seconds)")
    ticks = positions
    if combined and len(triples) > 35:
        # Keep the same tuple positions as the CSV, with a readable set of labels.
        stride = math.ceil(len(triples) / 30)
        ticks = sorted(set(range(0, len(triples), stride)) | {len(triples)-1})
    ax.set_xticks(
        ticks, [str(triples[i]) for i in ticks],
        rotation=-45, ha="left", rotation_mode="anchor", fontsize=8,
    )
    ax.set_xlim(-0.5, len(triples) - 0.5)
    if log_y:
        ax.set_yscale("log")
    else:
        ax.set_ylim(bottom=0)
    ax.grid(axis="y", which="both", alpha=0.25)
    ax.set_axisbelow(True)
    if combined and ax.lines:
        handles = [Line2D([], [], color=color, lw=2, label=METHOD_LABELS.get(method, method))
                   for method, color in method_keys.items()]
        legend = legend_ax.legend(handles=handles, title="Method", loc="upper left", fontsize=9)
        legend_ax.add_artist(legend)
        handles = [Line2D([], [], color="black", linestyle=BACKEND_STYLES[b][0],
                          marker=BACKEND_STYLES[b][1], label=b)
                   for b in BACKENDS if b in used_backends]
        legend_ax.legend(handles=handles, title="Backend", loc="upper left",
                         bbox_to_anchor=(0, .54), fontsize=9)
    elif ax.lines:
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
        help="write only log-scale figures (default: linear and log); zero timings are omitted",
    )
    parser.add_argument("--show", action="store_true", help="also display the generated figures")
    parser.add_argument("--combined-only", action="store_true",
                        help="write only the figures comparing all measured backends")
    parser.add_argument("--split-ranges", action="store_true",
                        help="write figures and summary.csv in 5-10/ and 10-16/; n=10 appears in both")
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
        ranges = [(output_dir, triples)]
        if args.split_ranges:
            ranges = []
            for first, last in ((5, 10), (10, 16)):
                selected = [triple for triple in triples if first <= triple[0] <= last]
                if selected:
                    directory = output_dir / f"{first}-{last}"
                    directory.mkdir(parents=True, exist_ok=True)
                    write_range_summary(args.input, directory / "summary.csv", first, last)
                    ranges.append((directory, selected))
            if not ranges:
                raise ValueError("The input contains no tuples in the requested ranges.")
        log_scales = (True,) if args.log_y else (False, True)
        groups = ["all"]
        if not args.combined_only:
            groups.extend(["python", "cpp"])
        for directory, selected in ranges:
            directory.mkdir(parents=True, exist_ok=True)
            for log_y in log_scales:
                suffix = "_log" if log_y else ""
                for backend in groups:
                    figure = plot_backend(selected, series, backend, log_y=log_y)
                    figures.append(figure)
                    path = directory / f"runtime_{backend}{suffix}.{args.format}"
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
