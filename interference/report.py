"""
Turn results/runs.csv into a self-contained HTML report.

Charts are hand-rolled inline SVG rather than matplotlib: no extra
dependency, no binary files in git, and the output is a single file you can
mail to someone or publish as-is. Styled for both light and dark.

    uv run scripts/report.py                 # all runs
    uv run scripts/report.py --run-id <id>   # just one sweep
"""
import argparse
import csv
import html
import os
from collections import defaultdict

# Colorblind-safe categorical ramp, distinguishable in both themes.
PALETTE = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#b279a2", "#9d755d"]


def load_rows(path, run_id=None):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if run_id:
        rows = [r for r in rows if r["run_id"] == run_id]
    for r in rows:
        for key in ("batch_size", "n", "unparseable"):
            r[key] = int(r[key]) if r[key] else None
        for key in ("accuracy", "throughput_tok_s", "ttft_p50_ms", "lat_p50_s",
                    "lat_p95_s", "lat_max_s", "wait_p95_s", "gpu_util",
                    "peak_mem_gb", "weights_mem_gb", "arrival_rate"):
            r[key] = float(r[key]) if r[key] else None
    return rows


def line_chart(rows, ykey, title, ylabel, pct_axis=False):
    """One line per model, x = batch size. Returns an SVG string."""
    series = defaultdict(list)
    for r in rows:
        if r.get(ykey) is not None:
            series[r["model"]].append((r["batch_size"], r[ykey]))
    series = {k: sorted(v) for k, v in series.items() if v}
    if not series:
        return f'<div class="empty">No data for {html.escape(title)}</div>'

    W, H = 560, 300
    pad_l, pad_r, pad_t, pad_b = 62, 16, 16, 42
    xs = sorted({x for pts in series.values() for x, _ in pts})
    ys = [y for pts in series.values() for _, y in pts]
    ymax = max(ys) * 1.12 or 1
    ymin = min(0, min(ys))

    def px(x):
        i = xs.index(x)
        return pad_l + (i / max(1, len(xs) - 1)) * (W - pad_l - pad_r)

    def py(y):
        frac = (y - ymin) / (ymax - ymin) if ymax > ymin else 0
        return H - pad_b - frac * (H - pad_t - pad_b)

    parts = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{html.escape(title)}">']

    # Horizontal gridlines + y axis labels.
    for i in range(5):
        y = ymin + (ymax - ymin) * i / 4
        yy = py(y)
        parts.append(f'<line class="grid" x1="{pad_l}" y1="{yy:.1f}" x2="{W - pad_r}" y2="{yy:.1f}"/>')
        label = f"{y:.0%}" if pct_axis else (f"{y:.0f}" if ymax >= 10 else f"{y:.2f}")
        parts.append(f'<text class="tick" x="{pad_l - 8}" y="{yy + 4:.1f}" text-anchor="end">{label}</text>')

    # X axis labels.
    for x in xs:
        parts.append(f'<text class="tick" x="{px(x):.1f}" y="{H - pad_b + 18}" text-anchor="middle">{x}</text>')
    parts.append(f'<text class="axis" x="{(W + pad_l) / 2:.0f}" y="{H - 6}" text-anchor="middle">batch size</text>')
    parts.append(f'<text class="axis" transform="translate(14,{H / 2:.0f}) rotate(-90)" text-anchor="middle">{html.escape(ylabel)}</text>')

    for i, (name, pts) in enumerate(sorted(series.items())):
        color = PALETTE[i % len(PALETTE)]
        d = " ".join(f"{'M' if j == 0 else 'L'}{px(x):.1f},{py(y):.1f}" for j, (x, y) in enumerate(pts))
        parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.5"/>')
        for x, y in pts:
            parts.append(f'<circle cx="{px(x):.1f}" cy="{py(y):.1f}" r="3.5" fill="{color}"><title>{html.escape(name)} bs={x}: {y:.4g}</title></circle>')

    parts.append("</svg>")
    legend = "".join(
        f'<span class="key"><i style="background:{PALETTE[i % len(PALETTE)]}"></i>{html.escape(n)}</span>'
        for i, n in enumerate(sorted(series))
    )
    return (f'<figure><figcaption>{html.escape(title)}</figcaption>'
            f'<div class="chart">{"".join(parts)}</div>'
            f'<div class="legend">{legend}</div></figure>')


def table(rows):
    cols = [("model", "model"), ("quant", "quant"), ("batch_size", "bs"),
            ("throughput_tok_s", "tok/s"), ("accuracy", "acc"),
            ("lat_p50_s", "p50 s"), ("lat_p95_s", "p95 s"), ("lat_max_s", "max s"),
            ("wait_p95_s", "wait p95"), ("ttft_p50_ms", "TTFT ms"),
            ("gpu_util", "GPU util"), ("peak_mem_gb", "peak GB")]
    head = "".join(f"<th>{html.escape(label)}</th>" for _, label in cols)
    body = []
    for r in sorted(rows, key=lambda r: (r["model"], r["batch_size"])):
        cells = []
        for key, _ in cols:
            v = r.get(key)
            if v is None or v == "":
                cells.append("<td>–</td>")
            elif key == "accuracy":
                cells.append(f"<td>{v:.1%}</td>")
            elif key == "gpu_util":
                cells.append(f"<td>{v:.0%}</td>")
            elif isinstance(v, float):
                cells.append(f"<td>{v:g}</td>")
            else:
                cells.append(f"<td>{html.escape(str(v))}</td>")
        body.append(f"<tr>{''.join(cells)}</tr>")
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def findings(rows):
    """Call out the things worth noticing, computed rather than asserted."""
    out = []
    by_model = defaultdict(list)
    for r in rows:
        by_model[r["model"]].append(r)

    for name, rs in sorted(by_model.items()):
        rs = sorted(rs, key=lambda r: r["batch_size"])
        if len(rs) > 1 and rs[0]["throughput_tok_s"]:
            gain = rs[-1]["throughput_tok_s"] / rs[0]["throughput_tok_s"]
            out.append(f"<li><b>{html.escape(name)}</b>: throughput scales "
                       f"<b>{gain:.2f}x</b> from bs={rs[0]['batch_size']} to "
                       f"bs={rs[-1]['batch_size']}.</li>")
        accs = [r["accuracy"] for r in rs if r["accuracy"] is not None]
        if len(accs) > 1:
            spread = max(accs) - min(accs)
            verdict = ("batch-invariant on this sample" if spread == 0 else
                       f"accuracy moved <b>{spread:.1%}</b> across batch sizes — "
                       f"numerics, not logic, since decoding is greedy throughout")
            out.append(f"<li><b>{html.escape(name)}</b>: {verdict}.</li>")

    mems = {r["model"]: r["weights_mem_gb"] for r in rows if r["weights_mem_gb"]}
    if len(mems) > 1:
        lo = min(mems, key=mems.get)
        hi = max(mems, key=mems.get)
        if mems[hi] > 0:
            out.append(f"<li>Weight memory ranges {mems[lo]:.2f} GB "
                       f"(<b>{html.escape(lo)}</b>) to {mems[hi]:.2f} GB "
                       f"(<b>{html.escape(hi)}</b>) — "
                       f"{1 - mems[lo] / mems[hi]:.0%} saved.</li>")
    return "<ul>" + "".join(out) + "</ul>" if out else ""


CSS = """
:root{--bg:#fff;--fg:#1a1a1a;--muted:#666;--line:#e3e3e3;--card:#fafafa;--accent:#4c78a8}
@media (prefers-color-scheme:dark){:root{--bg:#15171a;--fg:#e8e8e8;--muted:#9aa0a6;--line:#2c3036;--card:#1c1f23;--accent:#7aa9d6}}
:root[data-theme="dark"]{--bg:#15171a;--fg:#e8e8e8;--muted:#9aa0a6;--line:#2c3036;--card:#1c1f23;--accent:#7aa9d6}
:root[data-theme="light"]{--bg:#fff;--fg:#1a1a1a;--muted:#666;--line:#e3e3e3;--card:#fafafa;--accent:#4c78a8}
*{box-sizing:border-box}
body{margin:0;padding:2.5rem 1.25rem 4rem;background:var(--bg);color:var(--fg);
 font:15px/1.6 ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif;overflow-x:hidden}
main{max-width:1080px;margin:0 auto}
h1{font-size:1.7rem;margin:0 0 .3rem}
h2{font-size:1.15rem;margin:2.5rem 0 .75rem;padding-bottom:.35rem;border-bottom:1px solid var(--line)}
.sub{color:var(--muted);margin:0 0 1.5rem}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:1.25rem}
figure{margin:0;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:1rem}
figcaption{font-weight:600;font-size:.92rem;margin-bottom:.5rem}
.chart svg{width:100%;height:auto;display:block}
.grid-line,.grid{stroke:var(--line)}
svg .grid{stroke:var(--line);stroke-width:1}
svg .tick{fill:var(--muted);font-size:11px}
svg .axis{fill:var(--muted);font-size:11px}
.legend{display:flex;flex-wrap:wrap;gap:.75rem;margin-top:.6rem;font-size:.82rem;color:var(--muted)}
.key{display:flex;align-items:center;gap:.35rem}
.key i{width:11px;height:11px;border-radius:2px;display:inline-block}
.scroll{overflow-x:auto;border:1px solid var(--line);border-radius:10px}
table{border-collapse:collapse;width:100%;font-size:.86rem;font-variant-numeric:tabular-nums}
th,td{padding:.5rem .7rem;text-align:right;white-space:nowrap;border-bottom:1px solid var(--line)}
th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){text-align:left}
thead th{background:var(--card);font-weight:600;position:sticky;top:0}
tbody tr:last-child td{border-bottom:none}
ul{padding-left:1.2rem}li{margin:.3rem 0}
.note{background:var(--card);border-left:3px solid var(--accent);padding:.8rem 1rem;border-radius:0 8px 8px 0;color:var(--muted);font-size:.9rem}
.empty{color:var(--muted);font-size:.85rem;padding:2rem;text-align:center}
"""


def build_html(rows):
    graded = [r for r in rows if r.get("accuracy") is not None]
    runs = sorted({r["run_id"] for r in rows})
    models_seen = sorted({r["model"] for r in rows})
    workloads_seen = sorted({r["workload"] for r in rows})

    charts = [
        line_chart(rows, "throughput_tok_s", "Throughput vs batch size", "tokens/sec"),
        line_chart(rows, "lat_p95_s", "p95 latency vs batch size", "seconds"),
    ]
    if graded:
        charts.insert(1, line_chart(graded, "accuracy", "Accuracy vs batch size",
                                    "accuracy", pct_axis=True))
    charts.append(line_chart(rows, "peak_mem_gb", "Peak VRAM vs batch size", "GB"))

    invariance = ""
    if graded:
        invariance = (
            '<p class="note"><b>Reading the accuracy chart:</b> decoding is greedy in '
            'every cell, so in exact arithmetic these lines would be flat. Any slope is '
            'floating-point: batch size changes GEMM shapes and reduction order, and '
            'left-padding shifts the numerics, which flips near-tie argmaxes. One flipped '
            'token early in a chain of reasoning changes the final answer. A flat line '
            'means this model was batch-invariant on this sample, not that the effect '
            'cannot happen.</p>')

    return f"""<title>Inference sweep report</title>
<style>{CSS}</style>
<main>
<h1>Inference sweep report</h1>
<p class="sub">{len(rows)} cells across {len(models_seen)} model(s) &middot;
workload: {html.escape(', '.join(workloads_seen))} &middot;
run(s): {html.escape(', '.join(runs))}</p>

<h2>What stands out</h2>
{findings(rows)}
{invariance}

<h2>Charts</h2>
<div class="grid">{''.join(charts)}</div>

<h2>All results</h2>
{table(rows)}

<h2>How to read this</h2>
<ul>
<li><b>tok/s</b> is whole-run throughput: every generated token divided by the makespan,
including time the GPU sat idle waiting for arrivals.</li>
<li><b>Latency</b> is measured from each request's own arrival, so it includes queueing
delay — not just the time its batch took to execute.</li>
<li><b>wait p95</b> isolates that queueing delay. Under burst arrivals with small batches
it dominates; that is head-of-line blocking.</li>
<li><b>GPU util</b> is busy time over makespan. Below 100% means the scheduler ran dry
waiting for requests to arrive.</li>
<li><b>peak GB</b> includes weights plus KV cache plus activations; <b>weights GB</b> in
the table isolates the weights alone.</li>
</ul>
</main>"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="results/runs.csv")
    p.add_argument("--run-id", default=None, help="limit to one sweep")
    p.add_argument("--out", default="results/report.html")
    args = p.parse_args()

    if not os.path.exists(args.csv):
        raise SystemExit(f"{args.csv} not found — run scripts/sweep.py first.")
    rows = load_rows(args.csv, args.run_id)
    if not rows:
        raise SystemExit("No rows to report.")

    with open(args.out, "w") as f:
        f.write(build_html(rows))
    print(f"Wrote {args.out} ({len(rows)} cells, {os.path.getsize(args.out) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
