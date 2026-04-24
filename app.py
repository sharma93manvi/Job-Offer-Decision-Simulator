import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import math

st.set_page_config(page_title="Job Offer Decision Simulator", layout="wide")

# ── Title & Description ──────────────────────────────────────────────────────
st.title("💼 Job Offer Decision Simulator")
st.markdown("""
**Scenario:** After graduating from Sauder MBAN at age 25, you receive job offers arriving
on average every 1 month (exponentially distributed). Each offer's annual salary is
normally distributed (μ = \\$80k, σ = \\$20k). You must accept or reject on the spot.

**Strategy:** Accept the first offer above a threshold **D** dollars.

Once accepted, you work until age 65 with yearly raises uniformly distributed between 3%–8%.
Future earnings are discounted at 5% per year. The goal is to find **D** that maximizes
the average NPV of lifetime earnings.
""")

st.divider()

# ── Sidebar: Simulation Parameters ───────────────────────────────────────────
st.sidebar.header("⚙️ Simulation Parameters")

n_simulations = st.sidebar.slider(
    "Number of simulations per D",
    min_value=500, max_value=20000, value=5000, step=500,
    help="More simulations = smoother curve but slower runtime"
)

mean_salary = st.sidebar.number_input("Mean salary ($)", value=80000, step=5000, format="%d")
std_salary = st.sidebar.number_input("Salary std deviation ($)", value=20000, step=5000, format="%d")
mean_offer_months = st.sidebar.number_input("Avg months between offers", value=1.0, min_value=0.1, step=0.5)
start_age = st.sidebar.number_input("Start age", value=25, min_value=18, max_value=60)
retire_age = st.sidebar.number_input("Retirement age", value=65, min_value=30, max_value=80)
discount_rate = st.sidebar.slider("Yearly discount rate (%)", 0.0, 15.0, 5.0, 0.5) / 100.0
raise_low = st.sidebar.slider("Min yearly raise (%)", 0.0, 20.0, 3.0, 0.5) / 100.0
raise_high = st.sidebar.slider("Max yearly raise (%)", 0.0, 20.0, 8.0, 0.5) / 100.0

st.sidebar.header("🔍 Threshold Search Range")
d_min = st.sidebar.number_input("D min ($)", value=40000, step=5000, format="%d")
d_max = st.sidebar.number_input("D max ($)", value=160000, step=5000, format="%d")
d_step = st.sidebar.number_input("D step ($)", value=5000, step=1000, format="%d")

seed = st.sidebar.number_input("Random seed (0 = random)", value=42, min_value=0, format="%d")


# ── Core Simulation Function ─────────────────────────────────────────────────
def simulate_npv(D, n_sims, rng):
    """Run n_sims Monte Carlo trials for a given threshold D."""
    working_years = retire_age - start_age
    npvs = np.zeros(n_sims)

    for i in range(n_sims):
        accepted_salary = None
        elapsed_months = 0.0

        while True:
            wait = rng.exponential(scale=mean_offer_months)
            elapsed_months += wait
            elapsed_years = elapsed_months / 12.0
            if elapsed_years >= working_years:
                break
            salary = rng.normal(mean_salary, std_salary)
            if salary > D:
                accepted_salary = salary
                break

        if accepted_salary is None:
            npvs[i] = 0.0
            continue

        accept_year_frac = elapsed_months / 12.0
        years_left = working_years - accept_year_frac
        full_years = int(years_left)

        current_salary = accepted_salary
        npv = 0.0
        for y in range(full_years):
            t = accept_year_frac + y
            npv += current_salary / ((1 + discount_rate) ** t)
            if y < full_years - 1:
                raise_pct = rng.uniform(raise_low, raise_high)
                current_salary *= (1 + raise_pct)

        npvs[i] = npv

    return npvs


# ── Run Simulation ───────────────────────────────────────────────────────────
if st.button("🚀 Run Simulation", type="primary", use_container_width=True):
    rng = np.random.default_rng(seed if seed != 0 else None)

    d_values = np.arange(d_min, d_max + 1, d_step)
    avg_npvs = []
    std_npvs = []
    median_npvs = []
    pct_5 = []
    pct_95 = []
    pct_accepted = []

    progress = st.progress(0, text="Running simulations...")

    best_npv_all = None

    for idx, D in enumerate(d_values):
        npvs = simulate_npv(D, n_simulations, rng)
        avg_npvs.append(np.mean(npvs))
        std_npvs.append(np.std(npvs))
        median_npvs.append(np.median(npvs))
        pct_5.append(np.percentile(npvs, 5))
        pct_95.append(np.percentile(npvs, 95))
        pct_accepted.append(np.mean(npvs > 0) * 100)

        if len(avg_npvs) == 1 or avg_npvs[-1] >= max(avg_npvs[:-1]):
            best_npv_all = npvs.copy()

        progress.progress((idx + 1) / len(d_values),
                          text=f"Simulating D = ${D:,.0f} ({idx+1}/{len(d_values)})")

    progress.empty()

    best_idx = np.argmax(avg_npvs)
    best_D = d_values[best_idx]
    best_avg = avg_npvs[best_idx]

    # ── Run Kay's simulation (D = 0) ─────────────────────────────────────
    rng_kay = np.random.default_rng(seed if seed != 0 else None)
    kay_npvs = simulate_npv(0, n_simulations, rng_kay)

    kay_avg = np.mean(kay_npvs)
    kay_median = np.median(kay_npvs)
    kay_std = np.std(kay_npvs)
    kay_p5 = np.percentile(kay_npvs, 5)
    kay_p95 = np.percentile(kay_npvs, 95)
    kay_accept = np.mean(kay_npvs > 0) * 100

    npv_diff = best_avg - kay_avg
    pct_improvement = (npv_diff / kay_avg) * 100 if kay_avg > 0 else float('inf')

    # ══════════════════════════════════════════════════════════════════════
    #  TABS: Part (a) and Part (b)
    # ══════════════════════════════════════════════════════════════════════
    tab_a, tab_b = st.tabs([
        "📊 Part (a): Find Optimal D*",
        "🤝 Part (b): Compare D* vs. Kay's Strategy"
    ])

    # ══════════════════════════════════════════════════════════════════════
    #  TAB A — Optimal D*
    # ══════════════════════════════════════════════════════════════════════
    with tab_a:
        st.subheader("Optimal Threshold Results")

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Optimal Threshold D*", f"${best_D:,.0f}")
        col2.metric("Max Avg NPV", f"${best_avg:,.0f}")
        col3.metric("Median NPV at D*", f"${median_npvs[best_idx]:,.0f}")
        col4.metric("Acceptance Rate at D*", f"{pct_accepted[best_idx]:.1f}%")

        # Average NPV vs D chart
        fig1 = make_subplots(specs=[[{"secondary_y": True}]])

        fig1.add_trace(go.Scatter(
            x=list(d_values) + list(d_values[::-1]),
            y=list(pct_5) + list(pct_95[::-1]),
            fill="toself",
            fillcolor="rgba(99,110,250,0.15)",
            line=dict(color="rgba(255,255,255,0)"),
            name="5th–95th Percentile",
        ), secondary_y=False)

        fig1.add_trace(go.Scatter(
            x=d_values, y=avg_npvs,
            mode="lines+markers", name="Average NPV",
            line=dict(color="#636EFA", width=3), marker=dict(size=5),
        ), secondary_y=False)

        fig1.add_trace(go.Scatter(
            x=d_values, y=median_npvs,
            mode="lines", name="Median NPV",
            line=dict(color="#00CC96", width=2, dash="dash"),
        ), secondary_y=False)

        fig1.add_trace(go.Scatter(
            x=d_values, y=pct_accepted,
            mode="lines", name="Acceptance %",
            line=dict(color="#EF553B", width=2, dash="dot"),
        ), secondary_y=True)

        fig1.add_trace(go.Scatter(
            x=[best_D], y=[best_avg],
            mode="markers+text",
            name=f"Optimal D* = ${best_D:,.0f}",
            marker=dict(color="gold", size=14, symbol="star",
                        line=dict(width=2, color="black")),
            text=[f"D*=${best_D:,.0f}"], textposition="top center",
        ), secondary_y=False)

        fig1.update_layout(
            title="Average NPV of Lifetime Earnings vs. Threshold D",
            xaxis_title="Threshold D ($)", height=500,
            template="plotly_white",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        fig1.update_yaxes(title_text="NPV ($)", secondary_y=False)
        fig1.update_yaxes(title_text="Acceptance Rate (%)", secondary_y=True)
        st.plotly_chart(fig1, use_container_width=True)

        # NPV distribution + salary trajectories
        col_left, col_right = st.columns(2)

        with col_left:
            fig2 = go.Figure()
            fig2.add_trace(go.Histogram(
                x=best_npv_all, nbinsx=60,
                marker_color="#636EFA", opacity=0.75, name="NPV Distribution",
            ))
            fig2.add_vline(x=np.mean(best_npv_all), line_dash="dash", line_color="red",
                           annotation_text=f"Mean: ${np.mean(best_npv_all):,.0f}")
            fig2.update_layout(
                title=f"NPV Distribution at D* = ${best_D:,.0f}",
                xaxis_title="NPV ($)", yaxis_title="Frequency",
                height=400, template="plotly_white",
            )
            st.plotly_chart(fig2, use_container_width=True)

        with col_right:
            rng2 = np.random.default_rng(seed if seed != 0 else None)
            working_years = retire_age - start_age
            trajectories = []
            for _ in range(5):
                elapsed = 0.0
                while True:
                    wait = rng2.exponential(scale=mean_offer_months)
                    elapsed += wait
                    if elapsed / 12.0 >= working_years:
                        break
                    sal = rng2.normal(mean_salary, std_salary)
                    if sal > best_D:
                        start_yr = elapsed / 12.0
                        years_left = int(working_years - start_yr)
                        traj = [sal]
                        for y in range(1, years_left):
                            sal *= (1 + rng2.uniform(raise_low, raise_high))
                            traj.append(sal)
                        trajectories.append((start_yr, traj))
                        break

            fig3 = go.Figure()
            for i, (sy, traj) in enumerate(trajectories):
                ages = [start_age + sy + y for y in range(len(traj))]
                fig3.add_trace(go.Scatter(
                    x=ages, y=traj, mode="lines",
                    name=f"Trial {i+1}", opacity=0.8,
                ))
            fig3.update_layout(
                title=f"Sample Salary Trajectories (D* = ${best_D:,.0f})",
                xaxis_title="Age", yaxis_title="Annual Salary ($)",
                height=400, template="plotly_white",
            )
            st.plotly_chart(fig3, use_container_width=True)

        # Full results table
        with st.expander("📋 Full Results Table"):
            results = pd.DataFrame({
                "Threshold D ($)": d_values,
                "Avg NPV ($)": avg_npvs,
                "Std NPV ($)": std_npvs,
                "Median NPV ($)": median_npvs,
                "5th Pctl ($)": pct_5,
                "95th Pctl ($)": pct_95,
                "% Accepted": pct_accepted,
            })
            fmt = results.copy()
            for col in fmt.columns:
                if col != "% Accepted":
                    fmt[col] = fmt[col].apply(
                        lambda x: f"${x:,.0f}" if isinstance(x, (int, float, np.integer, np.floating)) else x)
                else:
                    fmt[col] = fmt[col].apply(lambda x: f"{x:.1f}%")
            st.dataframe(fmt, use_container_width=True, hide_index=True)

        st.markdown(f"""
        **Interpretation:** The optimal threshold **D\\* = ${best_D:,.0f}** maximizes average NPV
        at **${best_avg:,.0f}**. Setting D too low locks in a mediocre salary; too high wastes
        years waiting. D\\* balances salary quality against the opportunity cost of waiting.
        """)

    # ══════════════════════════════════════════════════════════════════════
    #  TAB B — Kay's Strategy Comparison
    # ══════════════════════════════════════════════════════════════════════
    with tab_b:
        st.subheader("Your Optimal Strategy vs. Kay's \"Accept First Offer\" Strategy")
        st.markdown("""
        **Your strategy:** Wait for an offer above D\\* before accepting.
        **Kay's strategy:** Accept the very first offer, regardless of salary (D = \\$0).
        """)

        # ── Headline metrics ─────────────────────────────────────────────
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("Your Avg NPV", f"${best_avg:,.0f}")
        mc2.metric("Kay's Avg NPV", f"${kay_avg:,.0f}")
        mc3.metric("NPV Advantage", f"${npv_diff:,.0f}", delta=f"+{pct_improvement:.1f}%")
        mc4.metric("Risk Reduction (Std Dev)", f"${kay_std - std_npvs[best_idx]:,.0f}",
                    delta="Lower variance", delta_color="normal")

        st.divider()

        # ── Comparison Table ─────────────────────────────────────────────
        st.markdown("#### 📋 Side-by-Side Comparison Table")

        comparison_data = {
            "Metric": [
                "Threshold (D)",
                "Average NPV",
                "Median NPV",
                "Std Dev of NPV",
                "5th Percentile (Worst Case)",
                "95th Percentile (Best Case)",
                "Acceptance Rate",
            ],
            f"Your Strategy (D* = ${best_D:,.0f})": [
                f"${best_D:,.0f}",
                f"${best_avg:,.0f}",
                f"${median_npvs[best_idx]:,.0f}",
                f"${std_npvs[best_idx]:,.0f}",
                f"${pct_5[best_idx]:,.0f}",
                f"${pct_95[best_idx]:,.0f}",
                f"{pct_accepted[best_idx]:.1f}%",
            ],
            "Kay's Strategy (D = $0)": [
                "$0",
                f"${kay_avg:,.0f}",
                f"${kay_median:,.0f}",
                f"${kay_std:,.0f}",
                f"${kay_p5:,.0f}",
                f"${kay_p95:,.0f}",
                f"{kay_accept:.1f}%",
            ],
            "Difference": [
                "—",
                f"+${npv_diff:,.0f} ({pct_improvement:.1f}%)",
                f"+${median_npvs[best_idx] - kay_median:,.0f}",
                f"-${kay_std - std_npvs[best_idx]:,.0f} (less risk)",
                f"+${pct_5[best_idx] - kay_p5:,.0f}",
                f"+${pct_95[best_idx] - kay_p95:,.0f}",
                f"{pct_accepted[best_idx] - kay_accept:+.1f}pp",
            ],
        }
        comparison_df = pd.DataFrame(comparison_data)

        # Style the table
        st.dataframe(
            comparison_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Metric": st.column_config.TextColumn(width="medium"),
            }
        )

        st.divider()

        # ── Overlaid NPV Distribution Histogram ─────────────────────────
        st.markdown("#### 📊 NPV Distribution Comparison")

        fig_overlay = go.Figure()

        fig_overlay.add_trace(go.Histogram(
            x=kay_npvs,
            nbinsx=60,
            marker_color="#EF553B",
            opacity=0.55,
            name="Kay (Accept First Offer)",
        ))
        fig_overlay.add_trace(go.Histogram(
            x=best_npv_all,
            nbinsx=60,
            marker_color="#636EFA",
            opacity=0.55,
            name=f"Optimal (D* = ${best_D:,.0f})",
        ))

        # Mean lines
        fig_overlay.add_vline(
            x=kay_avg, line_dash="dash", line_color="#EF553B", line_width=2,
            annotation_text=f"Kay Mean: ${kay_avg:,.0f}",
            annotation_position="top left",
            annotation_font_color="#EF553B",
        )
        fig_overlay.add_vline(
            x=best_avg, line_dash="dash", line_color="#636EFA", line_width=2,
            annotation_text=f"D* Mean: ${best_avg:,.0f}",
            annotation_position="top right",
            annotation_font_color="#636EFA",
        )

        fig_overlay.update_layout(
            barmode="overlay",
            title="NPV Distribution: Your Optimal Strategy vs. Kay's Strategy",
            xaxis_title="Net Present Value of Lifetime Earnings ($)",
            yaxis_title="Frequency",
            height=500,
            template="plotly_white",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_overlay, use_container_width=True)

        # ── Box Plot Comparison ──────────────────────────────────────────
        st.markdown("#### 📦 Box Plot Comparison")

        fig_box = go.Figure()
        fig_box.add_trace(go.Box(
            y=best_npv_all,
            name=f"Optimal (D* = ${best_D:,.0f})",
            marker_color="#636EFA",
            boxmean=True,
        ))
        fig_box.add_trace(go.Box(
            y=kay_npvs,
            name="Kay (D = $0)",
            marker_color="#EF553B",
            boxmean=True,
        ))
        fig_box.update_layout(
            title="NPV Box Plot: Optimal Strategy vs. Kay's Strategy",
            yaxis_title="Net Present Value ($)",
            height=450,
            template="plotly_white",
        )
        st.plotly_chart(fig_box, use_container_width=True)

        # ── Bar Chart: Key Metrics Side by Side ──────────────────────────
        st.markdown("#### 📊 Key Metrics Bar Chart")

        metrics_names = ["Average NPV", "Median NPV", "5th Percentile", "95th Percentile"]
        optimal_vals = [best_avg, median_npvs[best_idx], pct_5[best_idx], pct_95[best_idx]]
        kay_vals = [kay_avg, kay_median, kay_p5, kay_p95]

        fig_bar = go.Figure()
        fig_bar.add_trace(go.Bar(
            x=metrics_names, y=optimal_vals,
            name=f"Optimal (D* = ${best_D:,.0f})",
            marker_color="#636EFA",
            text=[f"${v:,.0f}" for v in optimal_vals],
            textposition="outside",
        ))
        fig_bar.add_trace(go.Bar(
            x=metrics_names, y=kay_vals,
            name="Kay (D = $0)",
            marker_color="#EF553B",
            text=[f"${v:,.0f}" for v in kay_vals],
            textposition="outside",
        ))
        fig_bar.update_layout(
            barmode="group",
            title="Side-by-Side Metric Comparison",
            yaxis_title="NPV ($)",
            height=450,
            template="plotly_white",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

        # ── Written Analysis ─────────────────────────────────────────────
        st.divider()
        st.markdown("#### 💡 Analysis")

        prob_exceed = 100 * (1 - 0.5 * (1 + math.erf(
            (best_D - mean_salary) / (std_salary * math.sqrt(2))
        )))

        st.markdown(f"""
        The optimal threshold strategy **(D\\* = ${best_D:,.0f})** dominates Kay's accept-first
        approach on **both return and risk**:

        - **Average NPV:** ${best_avg:,.0f} vs. ${kay_avg:,.0f} — an advantage of
          **${npv_diff:,.0f} (+{pct_improvement:.1f}%)**.
        - **Median NPV:** ${median_npvs[best_idx]:,.0f} vs. ${kay_median:,.0f} — confirming the
          advantage is not driven by outliers.
        - **Standard deviation:** ${std_npvs[best_idx]:,.0f} vs. ${kay_std:,.0f} — the optimal
          strategy is **less risky** because it filters out low-salary offers.
        - **Worst-case (5th pctl):** ${pct_5[best_idx]:,.0f} vs. ${kay_p5:,.0f} — even in bad
          luck scenarios, the threshold strategy delivers a higher floor.

        **Why does waiting pay off?**
        At D\\* = ${best_D:,.0f}, roughly {prob_exceed:.1f}% of offers exceed the threshold, so the
        expected wait is only a few months. The higher starting salary compounds with 3%–8% annual
        raises over ~{retire_age - start_age} years, far outweighing the small delay. Kay starts
        earning immediately but at the population mean (~${mean_salary:,.0f}), locking in a lower
        trajectory for her entire career.
        """)

else:
    st.info("👆 Configure parameters in the sidebar and click **Run Simulation** to start.")
