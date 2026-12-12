"""
Streamlit UI: ACO vs SMA comparison.  Run with:   streamlit run app.py

Nothing in this file is specific to one algorithm. Everything comes from
algorithms.REGISTRY, so registering a new algorithm adds it to every tab.
"""
import inspect

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from algorithms import REGISTRY
from benchmarks import BENCHMARKS
from experiment import compare, curves_on_grid, run_many, summarize

st.set_page_config(page_title="ACO vs SMA", layout="wide")

# One fixed colour per algorithm, so plots match across tabs and slides.
COLORS = {"ACO": "#E8743B", "SMA": "#2E9E6B", "Random Search": "#8C8C8C"}
FALLBACK = ["#4C72B0", "#C44E52", "#8172B3", "#CCB974"]


def color(name: str) -> str:
    if name not in COLORS:
        COLORS[name] = FALLBACK[len(COLORS) % len(FALLBACK)]
    return COLORS[name]


def floor(v):
    """Log axes cannot show 0; Ackley/Sphere can reach it."""
    return np.maximum(np.asarray(v, dtype=float), 1e-300)


# ---------------------------------------------------------------- cached runs
@st.cache_data(show_spinner=False)
def cached_runs(algo, bench, dim, fes, runs, params_items, seed):
    return run_many(algo, bench, dim, fes, runs, dict(params_items), seed)


@st.cache_data(show_spinner=False)
def cached_single(algo, bench, fes, params_items, seed):
    b = BENCHMARKS[bench]
    return REGISTRY[algo](**dict(params_items)).run(
        b, b.lb, b.ub, 2, fes, seed=seed, record_history=True)


# ---------------------------------------------------------------- sidebar
st.sidebar.title("Settings")
bench_name = st.sidebar.selectbox("Benchmark function", list(BENCHMARKS))
bench = BENCHMARKS[bench_name]
st.sidebar.caption(f"**{bench.kind}**: {bench.note}  \n"
                   f"Range [{bench.lb}, {bench.ub}], global minimum f = 0")
if not bench.shift:
    st.sidebar.warning("Minimum is at the centre. Centre-biased algorithms "
                       "(e.g. SMA) look better than they are: also check the "
                       "Shifted version.", icon="⚠️")

algo_names = st.sidebar.multiselect(
    "Algorithms", list(REGISTRY), default=list(REGISTRY)[:2])
dim = st.sidebar.slider("Dimensions (D)", 2, 50, 10)
max_fes = st.sidebar.number_input(
    "Budget: function evaluations", 1000, 500_000, 1000 * dim * 3, step=1000,
    help="Every algorithm gets exactly this many evaluations, "
         "so the comparison is fair.")
runs = st.sidebar.slider("Independent runs", 2, 50, 30)
seed = st.sidebar.number_input("Base seed", 0, 10_000, 0,
                               help="Run r uses seed + r for every algorithm.")

params = {}
for name in algo_names:
    with st.sidebar.expander(f"{name} parameters"):
        vals = {}
        for p in REGISTRY[name].PARAMS:
            if p.is_int:
                vals[p.name] = st.number_input(
                    p.label, int(p.min), int(p.max), int(p.default),
                    int(p.step), help=p.help, key=f"{name}.{p.name}")
            else:
                vals[p.name] = st.number_input(
                    p.label, float(p.min), float(p.max), float(p.default),
                    float(p.step), help=p.help, key=f"{name}.{p.name}",
                    format="%.3f")
        params[name] = tuple(sorted(vals.items()))

st.title("Slime Mould Algorithm vs Ant Colony Optimization")
if not algo_names:
    st.info("Pick at least one algorithm in the sidebar.")
    st.stop()

tab_live, tab_cmp, tab_all, tab_about = st.tabs(
    ["Live 2-D run", "Compare on one function", "All functions", "Algorithms"])

# ---------------------------------------------------------------- tab 1: live
with tab_live:
    st.caption("Watch each algorithm search a 2-D version of the function. "
               "Dots are the agents (ants / slime mould cells) at each "
               "iteration; the star is the global minimum.")
    live_fes = st.slider("Budget for the animation", 300, 5000, 1500, 100)
    zoom = st.checkbox("Zoom into the centre (shows final convergence better)")

    if zoom:     # a window 1/10 the size of the domain, centred on the optimum
        c, half = bench.optimum(2), (bench.ub - bench.lb) / 20
        lim = (float(c.mean() - half), float(c.mean() + half))
    else:
        lim = (bench.lb, bench.ub)
    g = np.linspace(*lim, 120)
    gx, gy = np.meshgrid(g, g)
    gz = bench(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
    x_star = bench.optimum(2)

    cols = st.columns(len(algo_names))
    live_results = {}
    for col, name in zip(cols, algo_names):
        try:
            res = cached_single(name, bench_name, live_fes, params[name], seed)
        except NotImplementedError as e:
            col.warning(f"{name}: {e}")
            continue
        live_results[name] = res
        hist = res.history
        step = max(1, len(hist) // 60)          # at most ~60 frames
        frames_idx = list(range(0, len(hist), step))
        if frames_idx[-1] != len(hist) - 1:
            frames_idx.append(len(hist) - 1)

        def dots(i):
            P = hist[i]
            return go.Scatter(x=P[:, 0], y=P[:, 1], mode="markers",
                              marker=dict(color=color(name), size=7,
                                          line=dict(color="white", width=1)),
                              name=name)

        contour = go.Contour(x=g, y=g, z=np.log1p(gz), colorscale="Blues",
                             reversescale=True, showscale=False,
                             contours=dict(showlines=False))
        opt = go.Scatter(x=[x_star[0]], y=[x_star[1]],
                         mode="markers", marker=dict(symbol="star", size=14,
                                                     color="gold"),
                         name="Global minimum")
        fig = go.Figure(data=[contour, opt, dots(0)],
                        frames=[go.Frame(data=[contour, opt, dots(i)],
                                         name=str(i)) for i in frames_idx])
        fig.update_layout(
            title=f"{name}: best f = {res.best_f:.3e}",
            height=480, margin=dict(l=10, r=10, t=50, b=10), showlegend=False,
            xaxis=dict(range=lim), yaxis=dict(range=lim, scaleanchor="x"),
            updatemenus=[dict(type="buttons", x=0, y=-0.05, xanchor="left",
                              buttons=[dict(label="▶ Play", method="animate",
                                            args=[None, dict(frame=dict(
                                                duration=120, redraw=True),
                                                fromcurrent=True)])])],
            sliders=[dict(steps=[dict(method="animate", label=str(i),
                                      args=[[str(i)], dict(mode="immediate",
                                                           frame=dict(
                                                               duration=0,
                                                               redraw=True))])
                                 for i in frames_idx],
                          x=0.15, len=0.85, y=-0.02,
                          currentvalue=dict(prefix="Iteration "))])
        col.plotly_chart(fig, width="stretch")

    if live_results:
        fig = go.Figure()
        for name, res in live_results.items():
            fig.add_scatter(x=res.curve_fes, y=floor(res.curve_best),
                            name=name, line=dict(color=color(name), width=2))
        fig.update_layout(title="Convergence of this single 2-D run",
                          xaxis_title="Function evaluations",
                          yaxis_title="Best fitness (log)", yaxis_type="log", yaxis_exponentformat="power",
                          height=350)
        st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- tab 2
with tab_cmp:
    st.caption(f"{runs} independent runs per algorithm on **{bench_name}**, "
               f"D = {dim}, {max_fes:,} evaluations each.")
    current_key = (bench_name, dim, max_fes, runs, seed, tuple(algo_names),
                   tuple(params[a] for a in algo_names))
    if st.button("Run comparison", type="primary"):
        st.session_state["cmp_key"] = current_key

    # Only show results that match the current settings, so moving a slider
    # never silently starts a long batch of runs.
    if st.session_state.get("cmp_key") == current_key:
        all_res = {}
        with st.spinner("Running..."):
            for name in algo_names:
                try:
                    all_res[name] = cached_runs(name, bench_name, dim, max_fes,
                                                runs, params[name], seed)
                except NotImplementedError as e:
                    st.warning(f"{name}: {e}")

        if all_res:
            table = pd.DataFrame([summarize(r) for r in all_res.values()])
            st.subheader("Final best fitness (lower is better)")
            st.dataframe(table.style.format(
                {c: "{:.4e}" for c in ["Best", "Worst", "Mean", "Median", "Std"]}
                | {"Mean time (s)": "{:.3f}"}), hide_index=True)

            names = list(all_res)
            if len(names) >= 2:
                c = compare(all_res[names[0]], all_res[names[1]])
                box = st.success if c["winner"] != "Tie" else st.info
                box(f"**Wilcoxon rank-sum test ({names[0]} vs {names[1]}):** "
                    f"{c['verdict']}")

            left, right = st.columns(2)
            fig = go.Figure()
            for name, res in all_res.items():
                grid, C = curves_on_grid(res, max_fes)
                q1, med, q3 = (floor(np.percentile(C, q, axis=0))
                               for q in (25, 50, 75))
                fig.add_scatter(x=np.r_[grid, grid[::-1]], y=np.r_[q3, q1[::-1]],
                                fill="toself", fillcolor=color(name),
                                opacity=0.18, line=dict(width=0),
                                hoverinfo="skip", showlegend=False)
                fig.add_scatter(x=grid, y=med, name=name,
                                line=dict(color=color(name), width=2.5))
            fig.update_layout(title="Median convergence (band = 25–75%)",
                              xaxis_title="Function evaluations",
                              yaxis_title="Best fitness (log)",
                              yaxis_type="log", yaxis_exponentformat="power", height=420)
            left.plotly_chart(fig, width="stretch")

            fig = go.Figure()
            for name, res in all_res.items():
                fig.add_box(y=floor([r.best_f for r in res]), name=name,
                            marker_color=color(name), boxpoints="all",
                            jitter=0.4, pointpos=0)
            fig.update_layout(title="Final fitness over all runs",
                              yaxis_title="Best fitness (log)",
                              yaxis_type="log", yaxis_exponentformat="power", height=420, showlegend=False)
            right.plotly_chart(fig, width="stretch")

            raw = pd.DataFrame([{"Algorithm": n, "Run": i, "Best": r.best_f,
                                 "Time (s)": r.runtime_s}
                                for n, res in all_res.items()
                                for i, r in enumerate(res)])
            st.download_button("Download raw results (CSV)",
                               raw.to_csv(index=False),
                               f"results_{bench_name}_D{dim}.csv", "text/csv")
    else:
        st.info("Press **Run comparison** to start.")

# ---------------------------------------------------------------- tab 3
with tab_all:
    st.caption("Runs every benchmark with the sidebar settings. This is the "
               "main results table for the report.")
    if len(algo_names) < 2:
        st.info("Select two algorithms to compare across all functions.")
    elif st.button("Run on all functions", type="primary"):
        a, b = algo_names[:2]
        rows, prog = [], st.progress(0.0)
        for i, fname in enumerate(BENCHMARKS):
            try:
                ra = cached_runs(a, fname, dim, max_fes, runs, params[a], seed)
                rb = cached_runs(b, fname, dim, max_fes, runs, params[b], seed)
            except NotImplementedError as e:
                st.warning(str(e))
                break
            sa, sb, c = summarize(ra), summarize(rb), compare(ra, rb)
            rows.append({"Function": fname, "Type": BENCHMARKS[fname].kind,
                         f"{a} mean": sa["Mean"], f"{a} std": sa["Std"],
                         f"{b} mean": sb["Mean"], f"{b} std": sb["Std"],
                         "p-value": c["p_value"], "Winner": c["winner"]})
            prog.progress((i + 1) / len(BENCHMARKS))
        if rows:
            df = pd.DataFrame(rows)
            st.dataframe(df.style.format(
                {c: "{:.3e}" for c in df.columns if "mean" in c or "std" in c}
                | {"p-value": "{:.3g}"}), hide_index=True)
            wins = df["Winner"].value_counts()
            st.markdown(f"**Score (win / tie / loss for {a}):** "
                        f"{wins.get(a, 0)} / {wins.get('Tie', 0)} / "
                        f"{wins.get(b, 0)}")
            st.download_button("Download table (CSV)", df.to_csv(index=False),
                               f"all_functions_D{dim}.csv", "text/csv")

# ---------------------------------------------------------------- tab 4
with tab_about:
    for name in algo_names:
        with st.expander(name, expanded=True):
            st.code(inspect.getmodule(REGISTRY[name]).__doc__ or "", language=None)
