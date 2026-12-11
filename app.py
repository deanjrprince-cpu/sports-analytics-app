import streamlit as st
import math
from scipy.stats import norm

st.set_page_config(page_title="Master Sports Analytics Engine", page_icon="📊", layout="centered")

st.title("📊 Master Sports Analytics Engine")
st.caption("5-Game Causal Regression • Island Luck Odds Audit • 3-Case Winner & O/U Override")

sport = st.selectbox("Select Sport", ["NBA", "NHL", "NFL (Points)", "NFL (Yards)", "MLB"])

thresholds = {
    "NBA": {"steyx": 8.0, "high_steyx": 10.0, "margin": 3.0, "surge": 4.0, "spread_mult": 6.8, "unit": "pts"},
    "NHL": {"steyx": 1.2, "high_steyx": 1.5, "margin": 0.5, "surge": 0.8, "spread_mult": 1.5, "unit": "goals"},
    "NFL (Points)": {"steyx": 6.5, "high_steyx": 8.5, "margin": 2.5, "surge": 4.5, "spread_mult": 7.0, "unit": "pts"},
    "NFL (Yards)": {"steyx": 55.0, "high_steyx": 75.0, "margin": 25.0, "surge": 40.0, "spread_mult": 35.0, "unit": "yds"},
    "MLB": {"steyx": 1.5, "high_steyx": 1.8, "margin": 1.5, "surge": 1.5, "spread_mult": 1.5, "unit": "runs"},
}[sport]

col1, col2 = st.columns(2)
with col1:
    t1_name = st.text_input("Team 1 Name", "Team 1")
    t1_odds = st.number_input("Team 1 Island Luck ML", value=-178, step=1)
with col2:
    t2_name = st.text_input("Team 2 Name", "Team 2")
    t2_odds = st.number_input("Team 2 Island Luck ML", value=164, step=1)

st.subheader("5-Game Cause (X) & Effect (Y) Logs")
c1, c2 = st.columns(2)
t1_x, t1_y, t2_x, t2_y = [], [], [], []
default_t1 = [(52.2, 119.0), (36.9, 89.0), (41.0, 105.0), (47.8, 118.0), (47.2, 114.0)]
default_t2 = [(39.8, 86.0), (46.1, 108.0), (43.9, 112.0), (57.9, 131.0), (41.1, 101.0)]

with c1:
    st.markdown(f"**{t1_name} (G1–G5)**")
    for i in range(5):
        x_val = st.number_input(f"T1 G{i+1} Cause (X)", value=default_t1[i][0], key=f"t1x_{i}")
        y_val = st.number_input(f"T1 G{i+1} Effect (Y)", value=default_t1[i][1], key=f"t1y_{i}")
        t1_x.append(x_val)
        t1_y.append(y_val)

with c2:
    st.markdown(f"**{t2_name} (G1–G5)**")
    for i in range(5):
        x_val = st.number_input(f"T2 G{i+1} Cause (X)", value=default_t2[i][0], key=f"t2x_{i}")
        y_val = st.number_input(f"T2 G{i+1} Effect (Y)", value=default_t2[i][1], key=f"t2y_{i}")
        t2_x.append(x_val)
        t2_y.append(y_val)

def calc_regression(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxx = sum((xi - mx) ** 2 for xi in x)
    syy = sum((yi - my) ** 2 for yi in y)
    sxy = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y))
    slope = sxy / sxx if sxx else 0.0
    intercept = my - slope * mx
    r2 = (sxy ** 2) / (sxx * syy) if (sxx * syy) else 0.0
    sse = max(0.0, syy - slope * sxy)
    steyx = math.sqrt(sse / (n - 2)) if n > 2 else 0.0
    proj_x = (mx + sum(x[3:]) / 2) / 2
    proj_y = max(0.0, intercept + slope * proj_x)
    return slope, intercept, r2, steyx, proj_x, proj_y

def implied_prob(odds):
    if odds < 0:
        return abs(odds) / (abs(odds) + 100.0)
    return 100.0 / (odds + 100.0)

if st.button("🚀 Run Full System Audit", use_container_width=True):
    s1, i1, r2_1, stx1, px1, py1 = calc_regression(t1_x, t1_y)
    s2, i2, r2_2, stx2, px2, py2 = calc_regression(t2_x, t2_y)
    comb_stx = math.sqrt(stx1 ** 2 + stx2 ** 2)
    z_score = (py1 - py2) / comb_stx if comb_stx > 0 else 0.0
    t1_win = float(norm.cdf(z_score))
    t2_win = 1.0 - t1_win
    proj_total = py1 + py2

    b1_prob = implied_prob(t1_odds)
    b2_prob = implied_prob(t2_odds)
    gap = max(abs(t1_win - b1_prob), abs(t2_win - b2_prob))
    est_ou = round((sum(t1_y) / 5.0) + (sum(t2_y) / 5.0) + 0.5, 1)

    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric(f"{t1_name} Proj", f"{py1:.1f} {thresholds['unit']}", f"R² {r2_1:.2f} | STEYX {stx1:.1f}")
    m2.metric(f"{t2_name} Proj", f"{py2:.1f} {thresholds['unit']}", f"R² {r2_2:.2f} | STEYX {stx2:.1f}")
    m3.metric("Proj Total", f"{proj_total:.1f}", f"Est. Book {est_ou:.1f}")

    # 3-Case Winner Engine (Matches Row 157 Logic)
    if t1_odds > 0 and (t1_win - b1_prob) >= 0.12 and r2_1 >= 0.80 and stx1 < thresholds["steyx"] and stx2 < thresholds["steyx"]:
        st.success(f"🏆 SHARP DOG OVERRIDE: **{t1_name} (+{t1_odds})** | +{(t1_win - b1_prob)*100:.1f}% Edge | R² {r2_1:.2f} & Fav STEYX Controlled")
    elif t2_odds > 0 and (t2_win - b2_prob) >= 0.12 and r2_2 >= 0.80 and stx2 < thresholds["steyx"] and stx1 < thresholds["steyx"]:
        st.success(f"🏆 SHARP DOG OVERRIDE: **{t2_name} (+{t2_odds})** | +{(t2_win - b2_prob)*100:.1f}% Edge | R² {r2_2:.2f} & Fav STEYX Controlled")
    elif gap > 0.12:
        fav_name = f"{t1_name} ({t1_odds})" if t1_odds < t2_odds else f"{t2_name} ({t2_odds})"
        adj_win = (t1_win * 0.25 + b1_prob * 0.75) if t1_odds < t2_odds else (t2_win * 0.25 + b2_prob * 0.75)
        st.warning(f"🚨 HIDDEN NEWS / FAV VOLATILITY OVERRIDE ({gap*100:.1f}% Gap): **{fav_name}** | Market-Adj Win%: {adj_win*100:.1f}%")
    else:
        blend1 = t1_win * 0.70 + b1_prob * 0.30
        blend2 = t2_win * 0.70 + b2_prob * 0.30
        winner = f"{t1_name} ({t1_odds})" if blend1 > blend2 else f"{t2_name} ({t2_odds})"
        st.info(f"✅ ODDS ALIGNED ({gap*100:.1f}% Gap) ➔ 🏆 BLENDED WINNER: **{winner}** ({max(blend1, blend2)*100:.1f}%)")

    # Over / Under & Blind-Spot Veto Engine (Matches E54/E55 Logic)
    g45_sum = sum(t1_y[3:]) + sum(t2_y[3:])
    g15_sum = sum(t1_y) + sum(t2_y)
    if gap > 0.12:
        if max(stx1, stx2) >= thresholds["high_steyx"]:
            st.error(f"📉 VOLATILITY UNDER LEAN: **UNDER {est_ou}** (High STEYX {max(stx1, stx2):.1f} Drag)")
        elif r2_1 >= 0.80 and r2_2 >= 0.80 and max(stx1, stx2) < thresholds["steyx"] and abs(py1 - py2) < thresholds["margin"]:
            st.error(f"❄️ LOW-VOLATILITY UNDER LEAN: **UNDER {est_ou}** (High R² + Tight Margin)")
        else:
            st.write(f"⚖️ O/U NEUTRAL: Pass Total (Est. Book {est_ou})")
    else:
        if max(stx1, stx2) < thresholds["steyx"] and g45_sum > g15_sum + thresholds["surge"]:
            st.success(f"🔥 SURGING PACE / OT OVER LEAN: **OVER {est_ou}** (G4–G5 Surge + Tight Odds)")
        elif max(stx1, stx2) >= thresholds["high_steyx"]:
            st.error(f"📉 VOLATILITY UNDER LEAN: **UNDER {est_ou}** (High STEYX {max(stx1, stx2):.1f} Drag)")
        else:
            st.write(f"⚖️ NEUTRAL TOTAL: Est. Book {est_ou}")
