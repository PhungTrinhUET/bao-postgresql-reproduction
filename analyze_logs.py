import re, sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def parse_log(path: Path) -> pd.DataFrame:
    rows = []
    # Bao/PG run lines: "<chunk> <q_idx> <timestamp> <file.sql> <seconds>"
    r_run = re.compile(r"^\s*(\d+)\s+(\d+)\s+([0-9.]+)\s+(\S+\.sql)\s+([0-9.]+)\s*$")
    # Optional PG-train lines in some logs: "x x <timestamp> <file.sql> <seconds> PG"
    r_pgtrain = re.compile(r"^\s*x\s+x\s+([0-9.]+)\s+(\S+\.sql)\s+([0-9.]+)\s+PG\s*$")

    with path.open() as f:
        for line in f:
            line = line.strip()
            m = r_run.match(line)
            if m:
                chunk, qidx, ts, qfile, sec = m.groups()
                rows.append(dict(kind="run", chunk=int(chunk), qidx=int(qidx),
                                 ts=float(ts), qfile=qfile, sec=float(sec)))
                continue
            m = r_pgtrain.match(line)
            if m:
                ts, qfile, sec = m.groups()
                rows.append(dict(kind="pg_train", chunk=-1, qidx=-1,
                                 ts=float(ts), qfile=qfile, sec=float(sec)))
                continue
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(f"No parsable rows in {path}")
    return df

def percentiles(x):
    ps = [50, 90, 95, 99]
    return {f"p{p}": float(np.percentile(x, p)) for p in ps}

def ecdf_plot(a, b, outpath: Path, label_a="Bao", label_b="PostgreSQL"):
    def ecdf(x):
        x = np.sort(x)
        y = np.arange(1, len(x)+1) / len(x)
        return x, y
    xa, ya = ecdf(a)
    xb, yb = ecdf(b)
    plt.figure()
    plt.step(xa, ya, where="post", label=label_a)
    plt.step(xb, yb, where="post", label=label_b)
    plt.xlabel("Query latency (s)")
    plt.ylabel("ECDF")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()

def main():
    if len(sys.argv) < 3:
        print("Usage: python3 analyze_logs.py results_bao.txt results_pg.txt")
        sys.exit(1)

    bao_path = Path(sys.argv[1])
    pg_path  = Path(sys.argv[2])

    bao = parse_log(bao_path)
    pg  = parse_log(pg_path)

    bao_run = bao[bao["kind"]=="run"].copy()
    pg_run  = pg[pg["kind"]=="run"].copy()

    outdir = Path("report_artifacts/derived")
    outdir.mkdir(parents=True, exist_ok=True)

    # Summary metrics
    summary = []
    for name, df in [("Bao", bao_run), ("PostgreSQL", pg_run)]:
        secs = df["sec"].to_numpy()
        s = dict(system=name,
                 n_queries=int(len(secs)),
                 total_time_s=float(secs.sum()),
                 mean_s=float(secs.mean()),
                 **percentiles(secs))
        summary.append(s)
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(outdir/"summary_metrics.csv", index=False)

    # Per-query median (queries repeat)
    bao_q = bao_run.groupby("qfile")["sec"].median().rename("bao_median_s")
    pg_q  = pg_run.groupby("qfile")["sec"].median().rename("pg_median_s")
    pq = pd.concat([bao_q, pg_q], axis=1).dropna()
    pq["diff_s"] = pq["pg_median_s"] - pq["bao_median_s"]  # positive = Bao faster
    pq["speedup"] = pq["pg_median_s"] / pq["bao_median_s"]
    pq = pq.sort_values("diff_s", ascending=False)
    pq.to_csv(outdir/"per_query_stats.csv")

    pq.head(10).to_csv(outdir/"top10_improvements.csv")
    pq.tail(10).to_csv(outdir/"top10_regressions.csv")

    # Figures
    ecdf_plot(bao_run["sec"].to_numpy(), pg_run["sec"].to_numpy(),
              outdir/"fig_ecdf.pdf", label_a="Bao", label_b="PostgreSQL")

    # Percentile bar chart
    plt.figure()
    xlabels = ["p50","p90","p95","p99"]
    bao_ps = [summary_df[summary_df.system=="Bao"][k].values[0] for k in xlabels]
    pg_ps  = [summary_df[summary_df.system=="PostgreSQL"][k].values[0] for k in xlabels]
    x = np.arange(len(xlabels))
    w = 0.35
    plt.bar(x - w/2, bao_ps, width=w, label="Bao")
    plt.bar(x + w/2, pg_ps,  width=w, label="PostgreSQL")
    plt.xticks(x, xlabels)
    plt.ylabel("Latency (s)")
    plt.legend()
    plt.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(outdir/"fig_percentiles.pdf")
    plt.close()

    # Convergence: queries completed over time
    def conv(df):
        df = df.sort_values("ts").copy()
        t0 = df["ts"].iloc[0]
        df["t_rel"] = df["ts"] - t0
        df["done"] = np.arange(1, len(df)+1)
        return df
    cb = conv(bao_run)
    cp = conv(pg_run)
    plt.figure()
    plt.plot(cb["t_rel"], cb["done"], label="Bao")
    plt.plot(cp["t_rel"], cp["done"], label="PostgreSQL")
    plt.xlabel("Time since start (s)")
    plt.ylabel("Queries completed")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(outdir/"fig_convergence.pdf")
    plt.close()

    print("Wrote to", outdir)

if __name__ == "__main__":
    main()
