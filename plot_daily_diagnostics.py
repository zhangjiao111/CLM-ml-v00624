import argparse
from pathlib import Path
import tempfile

import pandas as pd
import matplotlib.pyplot as plt


DEFAULT_CSV = r"E:/clm-ml_v0/logs/simulation_results_0508.csv"


def _pick_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _find_layer_cols(df, prefix: str, suffixes: tuple[str, ...]):
    """
    Find columns like:
      Tleaf_L1_sun, Tleaf_L1_sha, ...
    Returns: dict[layer_int][suffix] = column_name
    """
    import re

    pat = re.compile(rf"^{re.escape(prefix)}_L(\d+)_({'|'.join(map(re.escape, suffixes))})$")
    out: dict[int, dict[str, str]] = {}
    for c in df.columns:
        m = pat.match(c)
        if not m:
            continue
        layer = int(m.group(1))
        suf = m.group(2)
        out.setdefault(layer, {})[suf] = c
    return out


def main():
    ap = argparse.ArgumentParser(description="Plot one-day diagnostics from simulation_results_0508.csv")
    ap.add_argument("--csv", default=DEFAULT_CSV, help="Path to simulation_results_0508.csv")
    ap.add_argument("--date", default="2006-07-15", help="Date to plot (YYYY-MM-DD), e.g. 2006-07-15")
    ap.add_argument(
        "--input-tz",
        default="UTC",
        help="Timezone to assume for CSV timestamps (default: UTC). Use 'local' to keep timestamps unchanged.",
    )
    ap.add_argument(
        "--plot-tz",
        default="America/Detroit",
        help="Timezone for plotting / day selection (default: America/Detroit for US-UMB).",
    )
    ap.add_argument(
        "--tz-offset-hours",
        type=float,
        default=None,
        help="Optional fixed offset hours applied after parsing timestamps (overrides --plot-tz). Example: -4 for EDT.",
    )
    ap.add_argument("--out", default=None, help="Output PNG path (default: next to csv)")
    ap.add_argument("--show", action="store_true", help="Show interactive window instead of (or in addition to) saving")
    args = ap.parse_args()

    csv_path = Path(args.csv)
    df = pd.read_csv(csv_path)

    if "timestamp" not in df.columns:
        raise SystemExit("CSV missing required column: timestamp")

    # Parse and (optionally) convert timestamps to a plotting timezone.
    ts = pd.to_datetime(df["timestamp"], errors="coerce")
    if str(args.input_tz).lower() != "local":
        # Treat the CSV timestamps as being in input-tz (default UTC).
        try:
            ts = ts.dt.tz_localize(args.input_tz, ambiguous="infer", nonexistent="shift_forward")
        except Exception:
            # Fallback: localize without DST inference.
            ts = ts.dt.tz_localize(args.input_tz)

        if args.tz_offset_hours is not None:
            ts = ts + pd.Timedelta(hours=float(args.tz_offset_hours))
            ts = ts.dt.tz_localize(None)
        else:
            # Convert to plot timezone and drop tzinfo for simpler matplotlib formatting.
            ts = ts.dt.tz_convert(args.plot_tz).dt.tz_localize(None)

    df["timestamp"] = ts
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp")

    day = pd.to_datetime(args.date).date()
    dfd = df[df["timestamp"].dt.date == day].copy()
    if dfd.empty:
        available = sorted({d.date() for d in df["timestamp"].dt.floor("D").unique()})
        raise SystemExit(f"No rows for date={day}. Available dates include: {available[:5]} ... {available[-5:]}")

    # Choose canonical columns (fallbacks included)
    col_h = _pick_col(dfd, ["H_total", "H_canopy", "FSH"])
    col_le = _pick_col(dfd, ["LE_total", "LE_canopy", "FCEV", "FCTR", "FGEV"])
    col_gpp = _pick_col(dfd, ["GPP_total", "FPSN"])
    col_et = _pick_col(dfd, ["ET_total_mm_s", "ET_total_kg", "ET_total_mol"])
    col_vpd = _pick_col(dfd, ["vpd_mean", "VPD"])
    #col_tleaf = _pick_col(dfd, ["tleaf_mean"])
    col_tveg = _pick_col(dfd, ["Tveg_mean", "TV"])
    col_tg = _pick_col(dfd, ["tg", "TG"])
    col_tref = _pick_col(dfd, ["tref", "T10", "TBOT"])

    x = dfd["timestamp"]

    fig, axes = plt.subplots(3, 2, figsize=(13, 9), sharex=True)
    axes = axes.ravel()

    def _plot(ax, col, title, ylabel):
        if col is None:
            ax.set_title(f"{title} (missing)")
            ax.grid(True, alpha=0.3)
            return
        ax.plot(x, dfd[col], lw=1.8)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)

    _plot(axes[0], col_h, "H", "W m-2")
    _plot(axes[1], col_le, "LE", "W m-2")
    _plot(axes[2], col_gpp, "GPP", "umol m-2 s-1 (model units)")
    _plot(axes[3], col_et, "ET", col_et or "")

    # VPD + temperatures on one panel
    ax = axes[4]
    if col_vpd is not None:
        ax.plot(x, dfd[col_vpd], lw=1.8, label=col_vpd)
        ax.set_ylabel("VPD(Pa)")
    else:
        ax.set_ylabel("VPD ")
    ax.set_title("VPD")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    ax = axes[5]

    # Per-layer leaf temperature (if present) on the same subplot
    tleaf_layers = _find_layer_cols(dfd, prefix="Tleaf", suffixes=("sun", "sha"))
    if tleaf_layers:
        layers = sorted(tleaf_layers.keys())
        cmap = plt.get_cmap("viridis", len(layers))
        for i, layer in enumerate(layers):
            sun_col = tleaf_layers[layer].get("sun")
            sha_col = tleaf_layers[layer].get("sha")
            color = cmap(i)
            # Plot a single "layer mean" line (simple average of sun/shade if both exist)
            if sun_col and sha_col:
                y = 0.5 * (dfd[sun_col].astype(float) + dfd[sha_col].astype(float))
                ax.plot(x, y, lw=1.2, color=color, label=f"Tleaf_L{layer}")
            elif sun_col:
                ax.plot(x, dfd[sun_col], lw=1.2, color=color, label=f"Tleaf_L{layer}_sun")
            elif sha_col:
                ax.plot(x, dfd[sha_col], lw=1.2, color=color, label=f"Tleaf_L{layer}_sha")

    for col, label in [
        (col_tref, col_tref),
       # (col_tleaf, col_tleaf),
        (col_tveg, col_tveg),
        (col_tg, col_tg),
    ]:
        if col is not None:
            ax.plot(x, dfd[col], lw=1.6, label=label)
    ax.set_title("Temperatures")
    ax.set_ylabel("K")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", ncol=2, fontsize=8)

    tz_note = f"{args.plot_tz}" if args.tz_offset_hours is None else f"offset {args.tz_offset_hours:+g}h"
    fig.suptitle(f"Daily diagnostics: {day} ({tz_note})")
    fig.autofmt_xdate()
    fig.tight_layout(rect=(0, 0, 1, 0.96))

    if args.out:
        out_path = Path(args.out)
    else:
        # Some environments may not allow writing into the repo/logs directory.
        # Default to system temp directory.
        out_path = Path(r"E:\clm-ml_v0\logs") / f"daily_diag_{day}.png"

    fig.savefig(out_path, dpi=160)
    print(f"Saved: {out_path}")

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
