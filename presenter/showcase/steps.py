"""The part every optimisation-step page shares: before → after, method by method, from the run ledger."""

from __future__ import annotations

import streamlit as st

from . import charts, data, ui


def summary(step: str, correctness: str) -> None:
    prev = data.PREVIOUS[step]
    before, after = data.key_run(prev), data.key_run(step)
    base = data.key_run("base")
    ui.kpis([
        (f"{before['total_wall_s'] / after['total_wall_s']:.2f}×",
         f"against {data.KEY[prev].short}: {before['total_wall_s']:,.0f} s → {after['total_wall_s']:,.0f} s", True),
        (f"{base['total_wall_s'] / after['total_wall_s']:.2f}×", "against the Python baseline"),
        (f"{after['f1']:.4f}", f"hold-out F1 ({correctness})"),
        (f"{after['peak_rss_mb'] / 1000:.1f} GB", f"peak memory of the main process (was {before['peak_rss_mb'] / 1000:.1f})"),
    ], columns=4)


def credits(step: str) -> None:
    st.subheader("What each change saved")
    table = data.method_credits(step)
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={"Before (s)": st.column_config.NumberColumn(format="%,.1f"),
                                "After (s)": st.column_config.NumberColumn(format="%,.1f"),
                                "Saved (s)": st.column_config.NumberColumn(format="%,.1f"),
                                "Speedup": st.column_config.NumberColumn(format="%.2f×")})
    stage_names = list(dict.fromkeys(s for _, _, names in data.STEP_METHODS[step] for s in names))
    before = data.stages(data.KEY[data.PREVIOUS[step]].run_id)
    after = data.stages(data.KEY[step].run_id)
    present = set(before["stage"]) | set(after["stage"])
    stage_names = [s for s in stage_names if s in present]
    # Show the stages that matter (>= 5 s in either run) to keep the chart readable.
    big = [s for s in stage_names
           if max(before.loc[before["stage"] == s, "wall_s"].sum(), after.loc[after["stage"] == s, "wall_s"].sum()) >= 5]
    st.markdown(f"**Stages these changes act on** ({data.KEY[data.PREVIOUS[step]].short} → {data.KEY[step].short}; "
                "stages under 5 s omitted)")
    ui.show_chart(charts.stage_compare(data.PREVIOUS[step], step, big), key=f"sc_{step}")
    ui.source("final/run_history.jsonl", f"runs {data.KEY[data.PREVIOUS[step]].run_id} → {data.KEY[step].run_id}")
