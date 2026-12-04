"""Plotly figures for the alternate journey (AMD). Same visual system as charts.py; AMD marks are teal.

Colours (checked with the dataviz validator): Intel indigo #444CE7 vs AMD teal #0E9384 pass every categorical check;
the AMD runs are a light -> dark teal ramp (before -> after), labelled on the axis so colour never carries identity
alone.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from . import amd, data
from .charts import AMBER, GRID, NEUTRAL, SURFACE, TEXT, TEXT_2, _layout

TOPDOWN = (("retiring", "Retiring (useful work)", "#257de0"), ("frontend", "Front-end bound", "#f47230"),
           ("bad_spec", "Bad speculation", "#ee7fac"), ("backend_mem", "Back-end: memory", "#00b894"),
           ("backend_cpu", "Back-end: core", "#f2a600"))


def runs_totals(height: int = 300) -> go.Figure:
    """Four full runs on the same 2,282 + 576 images: two machines, before and after the optimisations."""
    rows = []
    for k in ("base", "phaseB"):
        r = data.key_run(k)
        if r:
            rows.append((f"Intel · {data.KEY[k].short}", r["total_wall_s"], data.KEY[k].colour))
    for r in amd.AMD_RUNS:
        t = amd.total(r.workload)
        if t:
            rows.append(({"amd_base": "AMD · Baseline", "amd_phaseB": "AMD · Phase B"}[r.key], t["total_wall_s"],
                         r.colour))
    top = max(w for _, w, _ in rows)
    fig = go.Figure(go.Bar(
        y=[n for n, _, _ in rows], x=[w for _, w, _ in rows], orientation="h",
        marker=dict(color=[c for *_, c in rows], cornerradius=4),
        text=[f"{w:,.0f} s ({data.fh(w)})" for _, w, _ in rows], textposition="outside", cliponaxis=False,
        textfont=dict(color=TEXT), hovertemplate="%{y}<br>%{x:,.0f} s<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="Wall time of the full run (s)", range=[0, top * 1.35])
    return _layout(fig, height=height, legend=False)


def parts_two(df: pd.DataFrame, a_col: str, b_col: str, a_name: str, b_name: str, a_colour: str, b_colour: str,
              height: int = 360) -> go.Figure:
    """Grouped horizontal bars per part: two runs side by side, ratio in the hover and on the longer bar."""
    d = df[df["Part"].isin(data.PARTS) & ((df[a_col] > 0) | (df[b_col] > 0))]
    fig = go.Figure()
    for col, name, colour in ((a_col, a_name, a_colour), (b_col, b_name, b_colour)):
        fig.add_bar(y=d["Part"], x=d[col], name=name, orientation="h",
                    marker=dict(color=colour, cornerradius=3, line=dict(color=SURFACE, width=2)),
                    text=[f"{v:,.0f} s" for v in d[col]], textposition="outside", cliponaxis=False,
                    hovertemplate="%{y}<br>" + name + ": %{x:,.0f} s<extra></extra>")
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="Seconds", range=[0, max(d[a_col].max(), d[b_col].max()) * 1.25])
    return _layout(fig, height=height, barmode="group", bargap=0.25, bargroupgap=0.05)


def roofline(roofs: dict, points: pd.DataFrame, height: int = 460, label: str = "") -> go.Figure:
    """Log-log roofline: bandwidth slopes and compute ceilings from the measured roofs, one point per stage."""
    xs = np.logspace(-2.5, 2, 200)
    fig = go.Figure()
    styles = {"DRAM · 1 thread": ("DRAM", "solid"), "L3 · 1 thread": ("L3", "dash"), "L2 · 1 thread": ("L2", "dot")}
    for key, (name, dash) in styles.items():
        beta = roofs["bandwidth"].get(key)
        if beta:
            fig.add_scatter(x=xs, y=np.minimum(beta * xs, roofs["pi_all"]), mode="lines",
                            name=f"{name} {beta:.0f} GB/s", line=dict(color=NEUTRAL, width=1.5, dash=dash),
                            hoverinfo="skip")
    for name, pi in (("1 thread", roofs["pi_1"]), ("all threads", roofs["pi_all"])):
        fig.add_hline(y=pi, line=dict(color=TEXT_2, width=1))
        # plotly misplaces add_hline annotations on log axes: position by hand (log10 of the value)
        fig.add_annotation(x=0.01, xref="paper", y=np.log10(pi), yref="y", xanchor="left", yanchor="bottom",
                           showarrow=False, text=f"compute roof, {name}: {pi:.0f} GFLOP/s",
                           font=dict(color=TEXT_2, size=11))
    p = points[(points["gflops"] > 0) & (points["intensity_flop_per_byte"] > 0)]
    if not p.empty:
        fig.add_scatter(
            x=p["intensity_flop_per_byte"], y=p["gflops"], mode="markers+text", name=label or "stages",
            marker=dict(color=amd.ALT, size=11, line=dict(color=SURFACE, width=2)), text=p["stage"],
            textposition="top center", textfont=dict(color=TEXT, size=11),
            customdata=np.stack([p["dram_gbs"], p["ipc"], p["wall_s"]], axis=-1),
            hovertemplate="%{text}<br>%{y:.2f} GFLOP/s at %{x:.2f} FLOP/byte<br>DRAM %{customdata[0]:.1f} GB/s · "
                          "IPC %{customdata[1]:.2f}<br>%{customdata[2]:,.0f} s<extra></extra>")
    fig.update_xaxes(type="log", dtick=1, title="Arithmetic intensity (FLOP per DRAM byte, log)")
    fig.update_yaxes(type="log", dtick=1, title="GFLOP/s (log)", range=[-2, np.log10(roofs["pi_all"] * 2.5)])
    return _layout(fig, height=height)


def topdown(counters: pd.DataFrame, height: int | None = None) -> go.Figure:
    """Share of pipeline slots per stage (PCM top-down level 1), stacked to 100 %."""
    df = counters.dropna(subset=["retiring"]).sort_values("wall_s", ascending=False)
    fig = go.Figure()
    for col, name, colour in TOPDOWN:
        fig.add_bar(y=df["stage"], x=df[col], name=name, orientation="h",
                    marker=dict(color=colour, line=dict(color=SURFACE, width=2)),
                    hovertemplate="%{y}<br>" + name + ": %{x:.1f} %<extra></extra>")
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="Share of pipeline slots (%)", range=[0, 100])
    return _layout(fig, height=height or 90 + 30 * len(df), barmode="stack")


def libraries(mods: pd.DataFrame, top: int = 12, height: int | None = None) -> go.Figure:
    """uProf CPU time per library; amber = a warning sign (IPC < 1.5 or > 5 % of branches mispredicted)."""
    df = mods.dropna(subset=["cpu_time_s", "IPC"]).sort_values("cpu_time_s", ascending=False).head(top)
    warn = (df["IPC"] < 1.5) | (df["%RETIRED_BR_INST_MISP"] > 5)
    fig = go.Figure(go.Bar(
        y=df["library"], x=df["cpu_time_s"], orientation="h",
        marker=dict(color=[AMBER if w else amd.ALT for w in warn], cornerradius=3),
        text=[f"{t:.1f} s · IPC {i:.2f}" + (f" · {m:.0f} % mispredicted" if m > 5 else "")
              for t, i, m in zip(df["cpu_time_s"], df["IPC"], df["%RETIRED_BR_INST_MISP"], strict=True)],
        textposition="outside", cliponaxis=False,
        customdata=np.stack([df["module"], df["%L1_DC_MISSES"], df["Bad_Speculation"]], axis=-1),
        hovertemplate="%{y} (%{customdata[0]})<br>%{x:.1f} s CPU<br>L1D misses %{customdata[1]:.1f} %<br>"
                      "bad speculation %{customdata[2]:.0f} % of slots<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="CPU time in the uProf session (s)", range=[0, df["cpu_time_s"].max() * 1.6])
    return _layout(fig, height=height or 60 + 32 * len(df), legend=False)


def strong_scaling(s: dict, height: int = 380) -> go.Figure:
    p = s["p"]
    xs = np.linspace(1, 16, 100)
    fig = go.Figure()
    fig.add_scatter(x=xs, y=xs, mode="lines", name="ideal (linear)", line=dict(color=NEUTRAL, width=1.5, dash="dot"),
                    hoverinfo="skip")
    if not np.isnan(s["serial"]):
        fig.add_scatter(x=xs, y=s["amdahl"](xs, s["serial"]), mode="lines",
                        name=f"Amdahl fit, serial part {s['serial']:.3f}", line=dict(color=AMBER, width=2),
                        hoverinfo="skip")
    if not np.isnan(s["sigma"]):
        fig.add_scatter(x=xs, y=s["usl"](xs, s["sigma"], s["kappa"]), mode="lines",
                        name=f"USL fit, σ = {s['sigma']:.3f}, κ = {s['kappa']:.4f}",
                        line=dict(color=TEXT_2, width=1.5, dash="dash"), hoverinfo="skip")
    fig.add_scatter(x=p, y=s["speedup"], mode="markers+text", name="measured (median)",
                    marker=dict(color=amd.ALT, size=11, line=dict(color=SURFACE, width=2)),
                    text=[f"{v:.2f}×" for v in s["speedup"]], textposition="top left", textfont=dict(color=TEXT),
                    customdata=np.stack([s["seconds"], s["efficiency"]], axis=-1),
                    hovertemplate="%{x} threads: %{y:.2f}×<br>%{customdata[0]:.1f} s · efficiency "
                                  "%{customdata[1]:.2f}<extra></extra>")
    fig.update_xaxes(title="RFE threads (rfe_n_jobs)", dtick=2, range=[0.5, 16])
    fig.update_yaxes(title="Speedup of train.selection", range=[0, max(6.5, s["speedup"].max() * 1.4)])
    return _layout(fig, height=height)


def karp_flatt(s: dict, height: int = 300) -> go.Figure:
    fig = go.Figure(go.Scatter(
        x=s["kf_p"], y=s["karp_flatt"], mode="lines+markers+text", line=dict(color=amd.ALT, width=2),
        marker=dict(size=10, color=amd.ALT, line=dict(color=SURFACE, width=2)),
        text=[f"{v:.3f}" for v in s["karp_flatt"]], textposition="top center", textfont=dict(color=TEXT),
        hovertemplate="%{x} threads: e = %{y:.3f}<extra></extra>"))
    fig.update_xaxes(title="Threads p", dtick=2)
    fig.update_yaxes(title="Karp–Flatt serial fraction e(p)", range=[0, max(0.3, float(np.max(s["karp_flatt"])) * 1.4)])
    return _layout(fig, height=height, legend=False)


def size_scaling(df: pd.DataFrame, slopes: dict[str, float], height: int = 420) -> go.Figure:
    fig = go.Figure()
    for part in data.PARTS:
        sub = df[df["part"] == part].sort_values("images")
        if sub.empty:
            continue
        colour = data.PART_COLOURS[part]
        fig.add_scatter(x=sub["images"], y=sub["seconds"], mode="lines+markers",
                        name=f"{part}: slope {slopes.get(part, float('nan')):.2f}",
                        line=dict(color=colour, width=2), marker=dict(size=9, color=colour,
                                                                       line=dict(color=SURFACE, width=2)),
                        hovertemplate=part + "<br>%{x:,} images: %{y:,.1f} s<extra></extra>")
    fig.update_xaxes(type="log", dtick=1, title="Training images (log)")
    fig.update_yaxes(type="log", dtick=1, title="Wall time of the part (s, log)")
    return _layout(fig, height=height)


def core_heatmap(samples: pd.DataFrame, height: int = 300) -> go.Figure:
    cores = [c for c in samples.columns if c.startswith("core")]
    t = samples["t_s"] / 60
    z = samples[cores].T.to_numpy()
    fig = go.Figure(go.Heatmap(
        x=t, y=[c.replace("core", "CPU ") for c in cores], z=z, zmin=0, zmax=100,
        colorscale=[[0, "#F2F4F7"], [0.25, "#9ED9CF"], [0.6, "#2FA898"], [1, "#0B6E63"]],
        colorbar=dict(title=dict(text="busy %", side="right"), thickness=12),
        hovertemplate="%{y} at %{x:.1f} min: %{z:.0f} %<extra></extra>"))
    fig.update_xaxes(title="Minutes into the run", gridcolor=GRID)
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, height=height, legend=False)


def cores_busy(samples: pd.DataFrame, height: int = 220) -> go.Figure:
    fig = go.Figure(go.Scatter(x=samples["t_s"] / 60, y=samples["tree_cpu_pct"] / 100, mode="lines",
                               line=dict(color=amd.ALT, width=1.5),
                               hovertemplate="%{x:.1f} min: %{y:.1f} CPUs<extra></extra>"))
    fig.add_hline(y=12, line=dict(color=NEUTRAL, width=1, dash="dot"),
                  annotation=dict(text="12 logical CPUs", font=dict(color=TEXT_2)))
    fig.update_xaxes(title="Minutes into the run")
    fig.update_yaxes(title="CPUs busy (process tree)", range=[0, 13])
    return _layout(fig, height=height, legend=False)


def noise(df: pd.DataFrame, height: int = 220) -> go.Figure:
    med = float(df["wall_s"].median())
    fig = go.Figure(go.Scatter(
        x=df["wall_s"], y=[f"repeat {i + 1}" for i in range(len(df))], mode="markers+text",
        marker=dict(color=amd.ALT, size=13, line=dict(color=SURFACE, width=2)),
        text=[f"{w:,.0f} s" for w in df["wall_s"]], textposition="middle right", textfont=dict(color=TEXT),
        hovertemplate="%{y}: %{x:,.1f} s<extra></extra>"))
    fig.add_vline(x=med, line=dict(color=AMBER, width=2, dash="dot"), annotation_position="bottom right",
                  annotation=dict(text=f"median {med:,.0f} s", font=dict(color=TEXT_2)))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="Wall time of W2 (326 + 64 images), s",
                     range=[df["wall_s"].min() * 0.9, df["wall_s"].max() * 1.12])
    return _layout(fig, height=height, legend=False)
