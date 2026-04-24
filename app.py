import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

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

mean_salary = st.sidebar.number_input(
    "Mean salary ($)", value=80000, step=5000, format="%d"
)
std_salary = st.sidebar.number_input(
    "Salary std deviation ($)", value=20000, step=5000, format="%d"
)
mean_offer_months = st.sidebar.number_input(
    "Avg months between offers", value=1.0, min_value=0.1, step=0.5
)
start_age = st.sidebar.number_input("Start age", value=25, min_value=18, max_value=60)
retire_age = st.sidebar.number_input("Retirement age", value=65, min_value=30, max_value=80)
discount_rate = st.sidebar.slider(
    "Yearly discount rate (%)", min_value=0.0, max_value=15.0, value=5.0, step=0.5
) / 100.0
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
        # Generate offers until one exceeds D
        accepted_salary = None
        elapsed_months = 0.0

        while True:
            wait = rng.exponential(scale=mean_offer_months)
            elapsed_months += wait
            # Check if we've run out of working life waiting
            elapsed_years = elapsed_months / 12.0
            if elapsed_years >= working_years:
                # Never accepted — NPV = 0
                break
            salary = rng.normal(mean_salary, std_salary)
            if salary > D:
                accepted_salary = salary
                break

        if accepted_salary is None:
            npvs[i] = 0.0
            continue

        # Years remaining after accepting
        accept_year_frac = elapsed_months / 12.0
        years_left = working_years - accept_year_frac
        full_years = int(years_left)

        # Compute NPV of earnings
        current_salary = accepted_salary
        npv = 0.0
        for y in range(full_years):
            t = accept_year_frac + y  # time from age 25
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

    best_npv_all = None  # store NPV array for best D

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

    # Build results dataframe
    results = pd.DataFrame({
        "Threshold D ($)": d_values,
        "Avg NPV ($)": avg_npvs,
        "Std NPV ($)": std_npvs,
        "Median NPV ($)": median_npvs,
        "5th Percentile ($)": pct_5,
        "95th Percentile ($)": pct_95,
        "% Accepted Before 65": pct_accepted,
    })

    best_idx = np.argmax(avg_npvs)
    best_D = d_values[best_idx]
    best_avg = avg_npvs[best_idx]

    # ── Key Metrics ──────────────────────────────────────────────────────
    st.divider()
    st.subheader("📊 Results")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Optimal Threshold D*", f"${best_D:,.0f}")
    col2.metric("Max Avg NPV", f"${best_avg:,.0f}")
    col3.metric("Median NPV at D*", f"${median_npvs[best_idx]:,.0f}")
    col4.metric("Acceptance Rate at D*", f"{pct_accepted[best_idx]:.1f}%")

    # ── Chart 1: Average NPV vs D ───────────────────────────────────────
    fig1 = make_subplots(specs=[[{"secondary_y": True}]])

    # Confidence band
    fig1.add_trace(go.Scatter(
        x=list(d_values) + list(d_values[::-1]),
        y=list(pct_5) + list(pct_95[::-1]),
        fill="toself",
        fillcolor="rgba(99,110,250,0.15)",
        line=dict(color="rgba(255,255,255,0)"),
        name="5th–95th Percentile",
        showlegend=True,
    ), secondary_y=False)

    fig1.add_trace(go.Scatter(
        x=d_values, y=avg_npvs,
        mode="lines+markers",
        name="Average NPV",
        line=dict(color="#636EFA", width=3),
        marker=dict(size=5),
    ), secondary_y=False)

    fig1.add_trace(go.Scatter(
        x=d_values, y=median_npvs,
        mode="lines",
        name="Median NPV",
        line=dict(color="#00CC96", width=2, dash="dash"),
    ), secondary_y=False)

    # Acceptance rate on secondary axis
    fig1.add_trace(go.Scatter(
        x=d_values, y=pct_accepted,
        mode="lines",
        name="Acceptance %",
        line=dict(color="#EF553B", width=2, dash="dot"),
    ), secondary_y=True)

    # Optimal marker
    fig1.add_trace(go.Scatter(
        x=[best_D], y=[best_avg],
        mode="markers+text",
        name=f"Optimal D* = ${best_D:,.0f}",
        marker=dict(color="gold", size=14, symbol="star", line=dict(width=2, color="black")),
        text=[f"D*=${best_D:,.0f}"],
        textposition="top center",
    ), secondary_y=False)

    fig1.update_layout(
        title="Average NPV of Lifetime Earnings vs. Threshold D",
        xaxis_title="Threshold D ($)",
        height=500,
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig1.update_yaxes(title_text="NPV ($)", secondary_y=False)
    fig1.update_yaxes(title_text="Acceptance Rate (%)", secondary_y=True)

    st.plotly_chart(fig1, use_container_width=True)

    # ── Chart 2: NPV Distribution at Optimal D ──────────────────────────
    col_left, col_right = st.columns(2)

    with col_left:
        fig2 = go.Figure()
        fig2.add_trace(go.Histogram(
            x=best_npv_all,
            nbinsx=60,
            marker_color="#636EFA",
            opacity=0.75,
            name="NPV Distribution",
        ))
        fig2.add_vline(x=np.mean(best_npv_all), line_dash="dash", line_color="red",
                       annotation_text=f"Mean: ${np.mean(best_npv_all):,.0f}")
        fig2.update_layout(
            title=f"NPV Distribution at Optimal D* = ${best_D:,.0f}",
            xaxis_title="NPV ($)",
            yaxis_title="Frequency",
            height=400,
            template="plotly_white",
        )
        st.plotly_chart(fig2, use_container_width=True)

    with col_right:
        # Sample salary trajectory at optimal D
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
                x=ages, y=traj,
                mode="lines",
                name=f"Trial {i+1}",
                opacity=0.8,
            ))
        fig3.update_layout(
            title=f"Sample Salary Trajectories (D* = ${best_D:,.0f})",
            xaxis_title="Age",
            yaxis_title="Annual Salary ($)",
            height=400,
            template="plotly_white",
        )
        st.plotly_chart(fig3, use_container_width=True)

    # ── Data Table ───────────────────────────────────────────────────────
    with st.expander("📋 Full Results Table"):
        fmt_results = results.copy()
        for col in fmt_results.columns:
            if col != "% Accepted Before 65":
                fmt_results[col] = fmt_results[col].apply(lambda x: f"${x:,.0f}" if isinstance(x, (int, float, np.integer, np.floating)) else x)
            else:
                fmt_results[col] = fmt_results[col].apply(lambda x: f"{x:.1f}%")
        st.dataframe(fmt_results, use_container_width=True, hide_index=True)

    # ── Interpretation ───────────────────────────────────────────────────
    st.divider()
    st.subheader("💡 Interpretation")
    st.markdown(f"""
    - **Optimal threshold D\\* = ${best_D:,.0f}** maximizes the average NPV at **${best_avg:,.0f}**.
    - At this threshold, **{pct_accepted[best_idx]:.1f}%** of simulations result in accepting an offer before age 65.
    - Setting D too low means you accept a mediocre salary early. Setting D too high means you
      waste years waiting (losing discounted earning years) or never find an offer.
    - The sweet spot balances salary quality against the opportunity cost of waiting.
    """)

else:
    st.info("👆 Configure parameters in the sidebar and click **Run Simulation** to start.")
