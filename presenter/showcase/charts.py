"""Plotly figures. One visual system: recessive grid, text in text inks, colour carries identity only.

Palettes (validated with the dataviz skill's validate_palette.js):
* the four key runs: baseline grey + a single-hue indigo ordinal ramp for the three optimisation steps;
* the six pipeline parts: the reference categorical order (adjacent CVD dE >= 11.8; sub-3:1 slots get labels
  or a table view on every page that uses them).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from . import data

TEXT, TEXT_2, GRID, SURFACE = "#101828", "#5F6B80", "#E9ECF2", "#FFFFFF"
BRAND, BRAND_DEEP, AMBER, NEUTRAL = "#444CE7", "#3538CD", "#F79009", "#8C96AE"
FONT = "Inter, 'Segoe UI', Arial, sans-serif"


def _layout(fig: go.Figure, height: int = 380, legend: bool = True, **kwargs) -> go.Figure:
    fig.update_layout(
        height=height, template="plotly_white", font=dict(family=FONT, size=13, color=TEXT),
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, margin=dict(l=10, r=20, t=40, b=10),
        hoverlabel=dict(bgcolor="#0E1526", font=dict(color="#EEF1F7", family=FONT, size=12), bordercolor="#0E1526"),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(color=TEXT_2)),
        **kwargs,
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=TEXT_2))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=TEXT_2))
    return fig


# --------------------------------------------------------------------------------------------------------------
# The journey
# --------------------------------------------------------------------------------------------------------------


def totals(keys=("base", "step1", "phaseA", "phaseB"), height: int = 300) -> go.Figure:
    base = data.key_run("base")["total_wall_s"]
    names, values, colours, texts = [], [], [], []
    for k in keys:
        r = data.key_run(k)
        wall = r["total_wall_s"]
        names.append(f"{data.KEY[k].short} · {data.KEY[k].date}")
        values.append(wall)
        colours.append(data.KEY[k].colour)
        texts.append(f"{wall:,.0f} s ({data.fh(wall)})" + ("" if k == "base" else f" · {base / wall:.2f}× faster"))
    fig = go.Figure(go.Bar(
        x=values, y=names, orientation="h", marker=dict(color=colours, cornerradius=4), text=texts,
        textposition="outside", textfont=dict(color=TEXT), cliponaxis=False,
        hovertemplate="%{y}<br>%{x:,.0f} s<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="Wall time of the full run (s)", range=[0, base * 1.45])
    return _layout(fig, height=height, legend=False)


def parts_stacked(df: pd.DataFrame, share: bool = False, height: int = 340) -> go.Figure:
    fig = go.Figure()
    runs = list(dict.fromkeys(df["run"]))
    totals_by_run = df.groupby("run")["seconds"].sum()
    for part in data.PARTS:
        sub = df[df["part"] == part].set_index("run").reindex(runs)
        values = sub["seconds"] / totals_by_run.reindex(runs) * 100 if share else sub["seconds"]
        fig.add_bar(
            name=part, y=runs, x=values, orientation="h",
            marker=dict(color=data.PART_COLOURS[part], line=dict(color=SURFACE, width=2)),
            customdata=np.stack([sub["seconds"], sub["seconds"] / totals_by_run.reindex(runs) * 100], axis=-1),
            hovertemplate=f"<b>{part}</b><br>%{{y}}: %{{customdata[0]:,.0f}} s (%{{customdata[1]:.1f}} % of the run)"
                          "<extra></extra>")
    fig.update_layout(barmode="stack")
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="Share of the run (%)" if share else "Seconds")
    return _layout(fig, height=height)


def waterfall(height: int = 520) -> go.Figure:
    """Baseline total -> savings credited to each method (step by step) -> Phase B total."""
    labels, measures, values, texts = ["Python baseline"], ["absolute"], [data.key_run("base")["total_wall_s"]], []
    texts.append(f"{values[0]:,.0f} s")
    for step in ("step1", "phaseA", "phaseB"):
        credits = data.method_credits(step)
        for _, row in credits.iterrows():
            saved = row["Saved (s)"]
            name = row["Method"] if row["Method"] != "unchanged stages (noise)" else f"noise ({data.KEY[step].short})"
            labels.append(f"{data.KEY[step].short}: {name}")
            measures.append("relative")
            values.append(-saved)
            texts.append(f"{-saved:+,.0f} s")
    labels.append("Phase B")
    measures.append("total")
    values.append(0)
    texts.append(f"{data.key_run('phaseB')['total_wall_s']:,.0f} s")
    fig = go.Figure(go.Waterfall(
        orientation="h", y=labels, x=values, measure=measures, text=texts, textposition="outside",
        cliponaxis=False, connector=dict(line=dict(color=GRID, width=1)),
        decreasing=dict(marker=dict(color=BRAND)), increasing=dict(marker=dict(color=AMBER)),
        totals=dict(marker=dict(color=NEUTRAL)), textfont=dict(color=TEXT),
        hovertemplate="%{y}<br>%{text}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="Wall time (s)", range=[0, data.key_run("base")["total_wall_s"] * 1.12])
    return _layout(fig, height=height, legend=False)


def speedup_by_part(against: str = "phaseB", height: int = 330) -> go.Figure:
    base, now = data.key_run("base")["groups"], data.key_run(against)["groups"]
    rows = sorted(((p, base[p] / now[p]) for p in data.PARTS if now.get(p)), key=lambda t: t[1])
    rows.append(("Whole run", data.key_run("base")["total_wall_s"] / data.key_run(against)["total_wall_s"]))
    fig = go.Figure(go.Bar(
        y=[r[0] for r in rows], x=[r[1] for r in rows], orientation="h",
        marker=dict(color=[BRAND if r[0] != "Whole run" else BRAND_DEEP for r in rows], cornerradius=4),
        text=[f"{r[1]:.1f}×" for r in rows], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:.2f}× faster than the baseline<extra></extra>"))
    fig.update_xaxes(type="log", title="Speedup against the Python baseline (log scale)",
                     range=[math.log10(0.8), math.log10(160)])
    return _layout(fig, height=height, legend=False)


def stage_compare(before_key: str, after_key: str, stage_names: list[str], height: int | None = None) -> go.Figure:
    b, a = data.stages(data.KEY[before_key].run_id), data.stages(data.KEY[after_key].run_id)
    b = b[b["stage"].isin(stage_names)].set_index("stage")["wall_s"]
    a = a[a["stage"].isin(stage_names)].set_index("stage")["wall_s"]
    names = [s for s in stage_names if s in b.index or s in a.index]
    fig = go.Figure()
    for key, series in ((before_key, b), (after_key, a)):
        vals = series.reindex(names)
        fig.add_bar(name=data.KEY[key].short, y=names, x=vals, orientation="h",
                    marker=dict(color=data.KEY[key].colour, cornerradius=3, line=dict(color=SURFACE, width=2)),
                    text=[f"{v:,.0f} s" if pd.notna(v) else "–" for v in vals], textposition="outside",
                    cliponaxis=False, hovertemplate=f"{data.KEY[key].short} · %{{y}}: %{{x:,.1f}} s<extra></extra>")
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08)
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="Wall time (s)")
    return _layout(fig, height=height or max(260, 70 + 52 * len(names)))


def parts_bar(groups: dict[str, float], total: float, height: int = 300) -> go.Figure:
    """One run's time per part; bar colour = the part's fixed colour, every bar labelled."""
    parts = sorted((p for p in data.PARTS if groups.get(p)), key=lambda p: -groups[p])
    fig = go.Figure(go.Bar(
        y=parts, x=[groups[p] for p in parts], orientation="h",
        marker=dict(color=[data.PART_COLOURS[p] for p in parts], cornerradius=3),
        text=[f"{groups[p]:,.0f} s · {groups[p] / total * 100:.1f} %" for p in parts], textposition="outside",
        cliponaxis=False, hovertemplate="%{y}: %{x:,.1f} s<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="Seconds", range=[0, max(groups.values()) * 1.4])
    return _layout(fig, height=height, legend=False)


# --------------------------------------------------------------------------------------------------------------
# Runs and stages
# --------------------------------------------------------------------------------------------------------------


def timeline(df: pd.DataFrame, height: int = 380) -> go.Figure:
    fig = go.Figure()
    colours = {"default": "#257de0", "augmented": "#f47230"}
    for dataset in ("default", "augmented"):
        for status, symbol in (("success", "circle"), ("failed", "x")):
            sub = df[(df["Dataset"] == dataset) & (df["Status"] == status)]
            if sub.empty:
                continue
            fig.add_scatter(
                x=sub["Started"], y=sub["Wall (s)"].clip(lower=0.1), mode="markers",
                name=f"{dataset} · {status}",
                marker=dict(color=colours[dataset], size=11, symbol=symbol, line=dict(color=SURFACE, width=2)),
                customdata=np.stack([sub["Command"], sub["Profiler"], sub["Run id"]], axis=-1),
                hovertemplate="%{customdata[0]} · %{customdata[1]}<br>%{x|%d %b %H:%M}<br>%{y:,.1f} s"
                              "<br>%{customdata[2]}<extra></extra>")
    fig.update_yaxes(type="log", title="Wall time (s, log scale)")
    fig.update_xaxes(title=None)
    return _layout(fig, height=height)


def cpu_wall(stages_df: pd.DataFrame, top: int = 14, height: int | None = None) -> go.Figure:
    df = stages_df.sort_values("wall_s", ascending=False).head(top)
    ratio = df["cpu_per_wall"].fillna(0).clip(upper=10)
    fig = go.Figure(go.Bar(
        y=df["stage"], x=df["wall_s"], orientation="h",
        marker=dict(color=ratio, colorscale=[[0, "#cce3fd"], [0.1, "#84b9f3"], [0.5, "#2370cd"], [1, "#0e3d7e"]],
                    cmin=0, cmax=10, cornerradius=3,
                    colorbar=dict(title=dict(text="CPU / wall", side="right"), thickness=12, len=0.8)),
        text=[f"{w:,.0f} s · {c:.1f}×" if pd.notna(c) else f"{w:,.0f} s" for w, c in zip(df["wall_s"],
                                                                                         df["cpu_per_wall"])],
        textposition="outside", cliponaxis=False,
        customdata=[data.reading(c) for c in df["cpu_per_wall"]],
        hovertemplate="%{y}<br>%{x:,.1f} s wall<br>%{customdata}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="Wall time (s)", range=[0, df["wall_s"].max() * 1.35])
    return _layout(fig, height=height or 60 + 30 * len(df), legend=False)


def repeats(height: int = 300) -> go.Figure:
    rows = []
    for label, rid, analysis in data.PHASE_B_REPEATS:
        r = data.run(rid)
        if r:
            rows.append((label, analysis, r["total_wall_s"]))
    median = float(np.median([w for _, _, w in rows])) if rows else 0
    fig = go.Figure(go.Scatter(
        x=[w for *_, w in rows], y=[f"{lbl}<br><span style='font-size:11px;color:{TEXT_2}'>{a}</span>"
                                    for lbl, a, _ in rows],
        mode="markers+text", marker=dict(color=BRAND_DEEP, size=14, line=dict(color=SURFACE, width=2)),
        text=[f"{w:,.0f} s" for *_, w in rows], textposition="middle right",
        hovertemplate="%{y}<br>%{x:,.1f} s<extra></extra>"))
    fig.add_vline(x=median, line=dict(color=AMBER, width=2, dash="dot"),
                  annotation=dict(text=f"median {median:,.0f} s", font=dict(color=TEXT_2)))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="Wall time (s)", range=[1500, 2250])
    return _layout(fig, height=height, legend=False)


def amdahl(p: float, n_effective: float, height: int = 330) -> go.Figure:
    n = np.arange(1, 13)
    s = 1 / ((1 - p) + p / n)
    fig = go.Figure()
    fig.add_scatter(x=n, y=s, mode="lines+markers", name=f"Amdahl, parallel fraction {p:.0%}",
                    line=dict(color=BRAND, width=2), marker=dict(size=8, color=BRAND, line=dict(color=SURFACE, width=2)),
                    hovertemplate="%{x} workers: %{y:.2f}×<extra></extra>")
    fig.add_scatter(x=n, y=n, mode="lines", name="ideal (linear)", line=dict(color=NEUTRAL, width=2, dash="dot"),
                    hoverinfo="skip")
    s_eff = 1 / ((1 - p) + p / n_effective)
    fig.add_hline(y=s_eff, line=dict(color=AMBER, width=2, dash="dash"),
                  annotation=dict(text=f"≈ {n_effective:.1f} P-core equivalents → {s_eff:.2f}×",
                                  font=dict(color=TEXT_2)))
    fig.add_hline(y=1 / (1 - p) if p < 1 else 50, line=dict(color=TEXT_2, width=1),
                  annotation=dict(text=f"ceiling with infinite cores: {1 / (1 - p):.2f}×" if p < 1 else "no ceiling",
                                  font=dict(color=TEXT_2), yanchor="bottom"))
    fig.update_xaxes(title="Workers (logical CPUs)", dtick=1)
    fig.update_yaxes(title="Whole-run speedup", range=[0, min(12.5, (1 / (1 - p) if p < 1 else 12) * 1.15)])
    return _layout(fig, height=height)


def pingpong(df: pd.DataFrame, metric: str, height: int = 320) -> go.Figure:
    names = {"shm": "one node (shared memory)", "tcp": "two nodes (TCP)"}
    colours = {"shm": "#257de0", "tcp": "#f47230"}
    fig = go.Figure()
    for transport in ("shm", "tcp"):
        sub = df[df["transport"] == transport]
        fig.add_scatter(x=sub["bytes"], y=sub[metric], mode="lines+markers+text", name=names[transport],
                        line=dict(color=colours[transport], width=2),
                        marker=dict(size=9, color=colours[transport], line=dict(color=SURFACE, width=2)),
                        text=[""] * (len(sub) - 1) + [names[transport]], textposition="top left",
                        textfont=dict(color=TEXT_2),
                        hovertemplate="%{x:,} bytes: %{y:,.1f}<extra>" + names[transport] + "</extra>")
    fig.update_xaxes(type="log", title="Message size (bytes, log scale)")
    fig.update_yaxes(type="log", title="One-way latency (µs)" if metric == "latency_us" else "Bandwidth (MB/s)")
    return _layout(fig, height=height)


def hbar(labels: list[str], values: list[float], text: list[str] | None = None, colour: str = BRAND,
         title: str = "", height: int | None = None, log: bool = False) -> go.Figure:
    fig = go.Figure(go.Bar(y=labels, x=values, orientation="h", marker=dict(color=colour, cornerradius=3),
                           text=text, textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:,.2f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title=title, type="log" if log else "linear")
    if not log and values:
        fig.update_xaxes(range=[0, max(values) * 1.3])
    return _layout(fig, height=height or 60 + 34 * len(labels), legend=False)


def useful_spin(labels: list[str], useful: list[float], spin: list[float], height: int = 300) -> go.Figure:
    """VTune: useful vs spin-waiting CPU time per profile (two series, legend + direct share labels)."""
    totals_ = [u + s for u, s in zip(useful, spin)]
    fig = go.Figure()
    fig.add_bar(y=labels, x=useful, name="Useful CPU time", orientation="h", marker=dict(color=BRAND),
                hovertemplate="%{y}<br>useful %{x:,.0f} s<extra></extra>")
    fig.add_bar(y=labels, x=spin, name="Spin-waiting", orientation="h",
                marker=dict(color=AMBER, cornerradius=4, line=dict(color=SURFACE, width=2)),
                text=[f"spin {s:,.0f} s · {s / t * 100:.0f} %" for s, t in zip(spin, totals_)],
                textposition="outside", textfont=dict(color=TEXT), cliponaxis=False,
                hovertemplate="%{y}<br>spin %{x:,.0f} s<extra></extra>")
    fig.update_layout(barmode="stack", bargap=0.35)
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="CPU seconds inside the profiled window", range=[0, max(totals_) * 1.3])
    return _layout(fig, height=height)


# --------------------------------------------------------------------------------------------------------------
# MPI on Docker (results/mpi_docker): serial = neutral grey, MPI = brand indigo, as for baseline vs steps
# --------------------------------------------------------------------------------------------------------------

NODE_COLOURS = ("#257de0", "#f47230", "#00b894", "#f2a600")   # first four of the validated categorical order


def mpi_sizes(exps: list[dict], height: int = 300) -> go.Figure:
    """Pipeline wall time, serial vs 4 ranks, one pair of bars per dataset size."""
    labels = [e["label"] for e in exps]
    fig = go.Figure()
    for key, name, colour in (("serial", "Serial, 1 process", NEUTRAL), ("mpi", "MPI, 4 ranks on 4 nodes", BRAND)):
        walls = [e[key]["total_wall_s"] for e in exps]
        texts = [f"{w:,.0f} s" + ("" if key == "serial" else f" · {e['serial']['total_wall_s'] / w:.2f}× faster")
                 for w, e in zip(walls, exps)]
        fig.add_bar(y=labels, x=walls, name=name, orientation="h", text=texts, textposition="outside",
                    textfont=dict(color=TEXT), cliponaxis=False,
                    marker=dict(color=colour, cornerradius=4, line=dict(color=SURFACE, width=2)),
                    hovertemplate="%{y}<br>" + name + ": %{x:,.1f} s<extra></extra>")
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08)
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="Wall time of the pipeline process (s)",
                     range=[0, max(e["serial"]["total_wall_s"] for e in exps) * 1.35])
    return _layout(fig, height=height)


def mpi_ranks(ranks: list[dict], height: int = 260) -> go.Figure:
    """Per rank: seconds loading images vs computing descriptors (the rest of the rank's time is bookkeeping)."""
    labels = [f"rank {r['rank']} · {r['host']}" for r in ranks]
    other = [max(r["seconds"] - r.get("load_wait_s", 0) - r.get("descriptor_s", 0), 0) for r in ranks]
    fig = go.Figure()
    fig.add_bar(y=labels, x=[r.get("descriptor_s", 0) for r in ranks], name="Computing descriptors",
                orientation="h", marker=dict(color=NODE_COLOURS[0], line=dict(color=SURFACE, width=2)),
                hovertemplate="%{y}<br>descriptors %{x:,.1f} s<extra></extra>")
    fig.add_bar(y=labels, x=[r.get("load_wait_s", 0) for r in ranks], name="Loading images",
                orientation="h", marker=dict(color=NODE_COLOURS[1], line=dict(color=SURFACE, width=2)),
                hovertemplate="%{y}<br>loading %{x:,.1f} s<extra></extra>")
    fig.add_bar(y=labels, x=other, name="Other", orientation="h",
                marker=dict(color=GRID, cornerradius=4, line=dict(color=SURFACE, width=2)),
                text=[f"{r['seconds']:,.1f} s · {r['images']} images" for r in ranks], textposition="outside",
                textfont=dict(color=TEXT), cliponaxis=False,
                hovertemplate="%{y}<br>other %{x:,.1f} s<extra></extra>")
    fig.update_layout(barmode="stack", bargap=0.35)
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="Seconds inside the rank", range=[0, max(r["seconds"] for r in ranks) * 1.35])
    return _layout(fig, height=height)


def mpi_cpu(stats: dict, height: int = 280) -> go.Figure:
    """docker stats: CPU % of one core per container, sampled every second."""
    fig = go.Figure()
    for i, node in enumerate(sorted(stats)):
        series = stats[node]["series"]
        fig.add_scatter(x=[s[0] for s in series], y=[s[1] for s in series], mode="lines", name=node,
                        line=dict(color=NODE_COLOURS[i % len(NODE_COLOURS)], width=2),
                        hovertemplate=f"{node}" + " · %{x}<br>%{y:.0f} % of one core<extra></extra>")
    fig.update_xaxes(title="Time (IST)", nticks=6)
    fig.update_yaxes(title="CPU (% of one core)", range=[0, 125])
    return _layout(fig, height=height)


def mpi_scaling(law: dict, height: int = 340) -> go.Figure:
    """Amdahl from the code's serial part, Amdahl from the measured Karp-Flatt e, Gustafson; the measured point."""
    from .mpi_runs import amdahl, gustafson
    n = [1, 2, 4, 8, 16, 32, 64]
    fig = go.Figure()
    fig.add_scatter(x=n, y=n, mode="lines", name="ideal (linear)", line=dict(color=NEUTRAL, width=2, dash="dot"),
                    hoverinfo="skip")
    curves = ((f"Amdahl, code only (f = {law['f']:.1%})", [amdahl(law["f"], k) for k in n], NODE_COLOURS[0]),
              (f"Gustafson, work grows with ranks (s = {law['s']:.1%})", [gustafson(law["s"], k) for k in n],
               NODE_COLOURS[2]),
              (f"Amdahl with measured e = {law['e']:.3f}", [amdahl(law["e"], k) for k in n], NODE_COLOURS[1]))
    for name, y, colour in curves:
        fig.add_scatter(x=n, y=y, mode="lines+markers", name=name, line=dict(color=colour, width=2),
                        marker=dict(size=8, color=colour, line=dict(color=SURFACE, width=2)),
                        hovertemplate="%{x} ranks: %{y:.2f}×<extra>" + name + "</extra>")
    fig.add_scatter(x=[law["p"]], y=[law["S"]], mode="markers+text", name="measured",
                    marker=dict(size=14, color=BRAND_DEEP, symbol="diamond", line=dict(color=SURFACE, width=2)),
                    text=[f"measured {law['S']:.2f}× on {law['p']} ranks"], textposition="middle right",
                    textfont=dict(color=TEXT), hovertemplate="measured: %{y:.2f}× on %{x} ranks<extra></extra>")
    fig.update_xaxes(type="log", title="MPI ranks (log scale)", tickvals=n, ticktext=[str(k) for k in n])
    fig.update_yaxes(type="log", title="Speedup over serial (log scale)", tickvals=[1, 2, 4, 8, 16, 32, 64],
                     ticktext=["1×", "2×", "4×", "8×", "16×", "32×", "64×"])
    return _layout(fig, height=height)
