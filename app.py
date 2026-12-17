"""
app.py  --  Smart Greenhouse Controller (Project 04)
=====================================================
Streamlit dashboard. This file contains ONLY the user interface.
  * environment.py : the greenhouse world (GreenhouseEnv, plant health, energy)
  * agent.py       : the three controllers + compare_agents()

app.py never makes decisions itself: it asks the agent for an action
(agent.act), gives the action to the environment (env.step) and shows the result.

Run with:   streamlit run app.py
"""

import base64

import streamlit as st
import matplotlib
matplotlib.use("Agg")                      # draw charts without a pop-up window
import matplotlib.pyplot as plt

from environment import GreenhouseEnv, plant_health, HOURS_PER_DAY, NUM_DAYS
from agent import (
    SimpleReflexAgent, ModelBasedAgent, UtilityBasedAgent,
    make_agents, compare_agents, HEALTH_WEIGHT, ENERGY_WEIGHT,
)

# The page must be configured before any other Streamlit call.
st.set_page_config(page_title="Smart Greenhouse Controller", page_icon="🌿", layout="wide")

# Agent names used inside agent.py -> names shown on the screen
AGENT_NAMES = [SimpleReflexAgent.name, ModelBasedAgent.name, UtilityBasedAgent.name]
AGENT_LABELS = {
    SimpleReflexAgent.name: "Simple Reflex Agent",
    ModelBasedAgent.name: "Model-Based Agent",
    UtilityBasedAgent.name: "Utility-Based Agent",
}
SHORT_NAMES = {SimpleReflexAgent.name: "Reflex", ModelBasedAgent.name: "Model-Based",
               UtilityBasedAgent.name: "Utility-Based"}
AGENT_DESCRIPTIONS = {
    SimpleReflexAgent.name: "Uses simple IF-ELSE rules based on the current conditions only. "
                            "It is the baseline controller.",
    ModelBasedAgent.name: "Remembers the past and predicts the next hour (temperature, moisture, light) "
                          "with an internal model, then acts on the prediction.",
    UtilityBasedAgent.name: "Predicts all 8 heater/fan/sprinkler combinations and picks the one with "
                            "the best balance of plant health and energy cost.",
}

# Chart colours
C_GREEN, C_BLUE, C_ORANGE, C_RED, C_GOLD = "#43a047", "#1e88e5", "#fb8c00", "#e53935", "#f9a825"


# ======================================================================
# DRAWINGS (small SVG pictures, no image files needed)
# ======================================================================

def greenhouse_svg(sky=True):
    """A simple greenhouse picture drawn with SVG shapes."""
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 240 170">',
             '<defs><linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">'
             '<stop offset="0" stop-color="#bfe6f7"/><stop offset="1" stop-color="#eaf7e4"/>'
             '</linearGradient></defs>']
    if sky:
        parts.append('<rect width="240" height="170" fill="url(#sky)"/>'
                     '<circle cx="204" cy="26" r="22" fill="#ffd54f" opacity="0.30"/>'
                     '<circle cx="204" cy="26" r="13" fill="#ffd54f"/>')
        parts.append('<rect y="142" width="240" height="28" fill="#7cb342"/>')
    # glass house
    parts.append('<polygon points="36,142 36,72 120,26 204,72 204,142" fill="#dff3fb" '
                 'fill-opacity="0.9" stroke="#2e6b3a" stroke-width="4" stroke-linejoin="round"/>')
    for x in (78, 120, 162):
        parts.append('<line x1="%d" y1="%d" x2="%d" y2="142" stroke="#2e6b3a" stroke-width="2.5"/>'
                     % (x, 26 if x == 120 else 49, x))
    parts.append('<line x1="36" y1="72" x2="204" y2="72" stroke="#2e6b3a" stroke-width="3"/>')
    parts.append('<line x1="36" y1="108" x2="204" y2="108" stroke="#2e6b3a" stroke-width="2"/>')
    # rows of plants inside
    for x in range(52, 200, 20):
        parts.append('<line x1="%d" y1="142" x2="%d" y2="122" stroke="#2e7d32" stroke-width="3"/>' % (x, x))
        parts.append('<ellipse cx="%d" cy="120" rx="9" ry="5" fill="#43a047" transform="rotate(-25 %d 120)"/>'
                     % (x - 6, x - 6))
        parts.append('<ellipse cx="%d" cy="118" rx="9" ry="5" fill="#66bb6a" transform="rotate(25 %d 118)"/>'
                     % (x + 6, x + 6))
    # big leaves in the front corners
    parts.append('<ellipse cx="22" cy="140" rx="20" ry="9" fill="#2e7d32" transform="rotate(-50 22 140)"/>'
                 '<ellipse cx="14" cy="150" rx="18" ry="8" fill="#43a047" transform="rotate(-20 14 150)"/>'
                 '<ellipse cx="222" cy="140" rx="20" ry="9" fill="#2e7d32" transform="rotate(50 222 140)"/>'
                 '<ellipse cx="230" cy="150" rx="18" ry="8" fill="#43a047" transform="rotate(20 230 150)"/>')
    parts.append('</svg>')
    return "".join(parts)


def svg_img(svg, css_class):
    """Turn SVG text into an <img> tag (works inside st.markdown)."""
    data = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return '<img class="%s" src="data:image/svg+xml;base64,%s"/>' % (css_class, data)


# ======================================================================
# STYLE (CSS) AND SMALL HTML HELPERS
# ======================================================================

def inject_css():
    """Green-and-white dashboard theme (same look as the design image)."""
    st.markdown("""
    <style>
    .stApp { background: linear-gradient(180deg, #e4f3e0 0px, #f1f8ef 260px, #f1f8ef 100%); }
    header[data-testid="stHeader"] { background: transparent; }
    footer { visibility: hidden; }
    .block-container { padding-top: 1rem; max-width: 1500px; }
    [data-testid="stSidebar"] { background: #e9f4e7; }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1rem; }

    /* text colours (so the page is readable in Light or Dark mode) */
    .stApp h1, .stApp h2, .stApp h3, .stApp label, .stApp label p,
    .stApp [data-testid="stMarkdownContainer"] p,
    .stApp [data-testid="stCaptionContainer"],
    .stApp [data-testid="stWidgetLabel"] p { color: #1d3b24; }

    /* top banner */
    .banner { display: flex; align-items: center; gap: 18px; padding: 4px 8px 12px 8px; }
    .banner img { height: 105px; border-radius: 12px; }
    .banner .titles { flex: 1; }
    .banner h1 { color: #1b5e20 !important; margin: 0; padding: 0; font-size: 2.7rem;
                 font-weight: 800; line-height: 1.1; }
    .banner p { color: #1d3b24 !important; margin: 6px 0 0 0; font-size: 1.05rem; }
    .banner .tag { background: #1b5e20; color: #ffffff; border-radius: 999px; padding: 8px 20px;
                   font-weight: 600; white-space: nowrap; }

    /* dark-green section headers */
    .section-header { background: #1f4d2b; color: #ffffff; padding: 9px 16px; border-radius: 10px;
                      font-weight: 700; font-size: 1.05rem; margin: 0 0 10px 0; }
    .sidebar-header { background: #1f4d2b; color: #ffffff; padding: 11px 16px; border-radius: 10px;
                      font-weight: 700; font-size: 1.1rem; margin-bottom: 8px; }

    /* white panels (every st.container(border=True, key="panel_...")) */
    [class*="st-key-panel"] { background: #ffffff; border: 1px solid #cfe3cf; border-radius: 14px;
                              padding: 12px 14px 20px 14px; box-shadow: 0 1px 3px rgba(0,60,0,0.08); }

    /* metric cards */
    .mcard { display: flex; align-items: center; gap: 14px; border-radius: 14px; padding: 14px 16px;
             border: 1px solid rgba(0,0,0,0.06); min-height: 92px; }
    .micon { font-size: 2.3rem; line-height: 1; }
    .mlabel { font-size: 0.95rem; color: #1d3b24; }
    .mvalue { font-size: 1.85rem; font-weight: 700; color: #1d3b24; line-height: 1.2; }

    /* device pills and chips */
    .pill { display: block; padding: 9px 16px; border-radius: 999px; font-weight: 700;
            margin: 0 0 10px 0; font-size: 1.05rem; }
    .pill-on { background: #c9ecc9; color: #1b5e20; }
    .pill-off { background: #e4e7ea; color: #4a5560; }
    .inforow { display: flex; align-items: center; gap: 10px; margin: 6px 0; color: #1d3b24; }
    .inforow .k { width: 118px; font-size: 0.95rem; }
    .chip { background: #dff3df; color: #1d3b24; border-radius: 8px; padding: 5px 10px;
            font-size: 0.88rem; }
    .status-img { width: 100%; border-radius: 10px; border: 1px solid #cfe3cf; }

    /* agent info boxes */
    .agentbox { background: #e3f5e1; border: 1px solid #b9dfb9; border-radius: 12px;
                padding: 12px 16px; color: #1d3b24; }
    .agentbox b { font-size: 1.05rem; }
    .predbox { background: #e1eefc; border-radius: 12px; padding: 12px 16px; color: #1d3b24;
               min-height: 160px; }
    .utilbox { background: #fdebd0; border-radius: 12px; padding: 12px 16px; color: #1d3b24;
               min-height: 160px; }
    .boxtitle { font-weight: 700; margin-bottom: 8px; }
    .boxrow { display: flex; justify-content: space-between; margin: 4px 0; }
    .bigscore { font-size: 2.3rem; font-weight: 800; color: #e65100; }

    /* tables */
    table.tbl { width: 100%; border-collapse: collapse; background: #ffffff; color: #1d3b24;
                font-size: 0.9rem; border: 1px solid #c9d4c9; }
    table.tbl th { background: #f1f4f1; padding: 7px 9px; text-align: center; border: 1px solid #c9d4c9; }
    table.tbl td { padding: 7px 9px; text-align: center; border: 1px solid #dde5dd; }
    table.tbl td:first-child, table.tbl th:first-child { text-align: left; }
    table.tbl td.best { background: #d7f0da; font-weight: 700; }
    table.tbl tr.chosen td { background: #d7f0da; font-weight: 700; }

    /* buttons (green is the default; Reset grey, Step blue) */
    div.stButton { width: 100%; }
    div.stButton > button { background: #2e9e4f; border: 1px solid #23823f; border-radius: 10px;
                            font-weight: 700; width: 100%; min-height: 3rem; line-height: 1.2;
                            padding: 0.4rem 0.5rem; }
    div.stButton > button p { white-space: normal; text-align: center; }
    div.stButton > button, div.stButton > button p, div.stButton > button span { color: #ffffff; }
    div.stButton > button:hover { background: #23823f; border-color: #1b6a33; }
    div.stButton > button:disabled { background: #b9c9b9; border-color: #b9c9b9; opacity: 0.8; }
    div.st-key-btn_reset div.stButton > button { background: #dde1e5; border-color: #c4cad0; }
    div.st-key-btn_reset div.stButton > button p,
    div.st-key-btn_reset div.stButton > button span { color: #33404d; }
    div.st-key-btn_reset div.stButton > button:hover { background: #cdd3d9; border-color: #b5bcc4; }
    div.st-key-btn_step div.stButton > button { background: #cfe0fb; border-color: #aac6f3; }
    div.st-key-btn_step div.stButton > button p,
    div.st-key-btn_step div.stButton > button span { color: #17408b; }
    div.st-key-btn_step div.stButton > button:hover { background: #bcd3f7; border-color: #94b7ee; }
    div.st-key-btn_step div.stButton > button:disabled { background: #e3ebf7; border-color: #e3ebf7; }

    /* tabs and slider in green instead of the default red */
    button[role="tab"][aria-selected="true"], button[role="tab"][aria-selected="true"] p { color: #1b5e20 !important; }
    [data-baseweb="tab-highlight"] { background-color: #2e9e4f !important; }
    [data-testid="stSlider"] [role="slider"] { background-color: #2e9e4f !important; }

    .about { background: #e3effc; border: 1px solid #c4daf3; border-radius: 12px;
             padding: 12px 14px; color: #1d3b24; font-size: 0.92rem; margin-top: 8px; }
    .about b { font-size: 1.02rem; }
    </style>
    """, unsafe_allow_html=True)


def section_header(title):
    st.markdown('<div class="section-header">%s</div>' % title, unsafe_allow_html=True)


def metric_card(icon, label, value, background):
    return ('<div class="mcard" style="background:%s"><div class="micon">%s</div>'
            '<div><div class="mlabel">%s</div><div class="mvalue">%s</div></div></div>'
            % (background, icon, label, value))


def device_pill(icon, name, is_on):
    css = "pill pill-on" if is_on else "pill pill-off"
    return '<span class="%s">%s %s: %s</span>' % (css, icon, name, "ON" if is_on else "OFF")


def html_table(headers, rows, best_cells=(), chosen_rows=()):
    """
    Simple HTML table. rows = list of lists of text.
    best_cells = set of (row, col) to highlight; chosen_rows = set of row numbers to highlight.
    """
    out = '<table class="tbl"><tr>' + "".join("<th>%s</th>" % h for h in headers) + "</tr>"
    for r, row in enumerate(rows):
        out += '<tr class="chosen">' if r in chosen_rows else "<tr>"
        for c, cell in enumerate(row):
            out += '<td class="best">%s</td>' % cell if (r, c) in best_cells else "<td>%s</td>" % cell
        out += "</tr>"
    return out + "</table>"


def action_label(action):
    """(1, 0, 1) -> 'Heater + Sprinkler'"""
    names = [n for n, v in zip(("Heater", "Fan", "Sprinkler"), action) if v]
    return " + ".join(names) if names else "All OFF"


def action_chip_text(action):
    """(1, 0, 1) -> 'Heater: ON, Sprinkler: ON'"""
    names = [n + ": ON" for n, v in zip(("Heater", "Fan", "Sprinkler"), action) if v]
    return ", ".join(names) if names else "All devices OFF"


# ======================================================================
# SIMULATION STATE (st.session_state)
# ======================================================================

def current_config():
    """The settings the running simulation was built with."""
    name = st.session_state.agent_choice
    weight = float(st.session_state.energy_weight) if name == UtilityBasedAgent.name else None
    return (name, int(st.session_state.seed_input), weight)


def init_simulation():
    """
    (Re)start the simulation: fresh environment + fresh agent + empty history.
    Called at the start, on Reset, and when the agent / seed / weight is changed.
    """
    name = st.session_state.agent_choice
    seed = int(st.session_state.seed_input)
    energy_weight = float(st.session_state.energy_weight)
    st.session_state.env = GreenhouseEnv(seed=seed)
    st.session_state.agent = make_agents(HEALTH_WEIGHT, energy_weight)[name]   # fresh agent
    st.session_state.history = []                 # one record per simulated hour
    st.session_state.last_action = (0, 0, 0)      # nothing has been done yet
    st.session_state.last_info = None
    st.session_state.config = current_config()


def do_step():
    """Advance the simulation by exactly ONE hour."""
    env = st.session_state.env
    agent = st.session_state.agent
    if env.done:
        return
    percept = env.get_percept()                       # 1. what the agent sees
    action = agent.act(percept)                       # 2. the agent decides
    new_percept, done, info = env.step(action)        # 3. the environment applies it
    st.session_state.last_action = action
    st.session_state.last_info = info
    st.session_state.history.append({                 # 4. remember for the graphs
        "t": env.t,
        "temperature": new_percept["temperature"],
        "moisture": new_percept["moisture"],
        "light": new_percept["light"],
        "health": info["health"],
    })


def run_all():
    """Run the selected agent until the 30-day experiment (720 hours) is complete."""
    while not st.session_state.env.done:
        do_step()


def run_compare():
    """Run all three agents for 30 days with the same seed (uses agent.compare_agents)."""
    seed = int(st.session_state.seed_input)
    weight = float(st.session_state.energy_weight)
    st.session_state.compare = {
        "results": compare_agents(seed=seed, health_weight=HEALTH_WEIGHT, energy_weight=weight),
        "seed": seed,
        "energy_weight": weight,
    }


# ======================================================================
# CHARTS (Matplotlib)
# ======================================================================

def plot_history(history, last_24):
    """Four small line graphs of the simulation so far."""
    if last_24:
        records = history[-HOURS_PER_DAY:]
        x = [h["t"] for h in records]
        xlabel = "Hours"
    else:
        records = history
        x = [h["t"] / HOURS_PER_DAY for h in records]
        xlabel = "Day"
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 5.4))
    panels = [
        (axes[0][0], "temperature", "Temperature Over Time", "Temp (°C)", C_RED),
        (axes[0][1], "moisture", "Soil Moisture Over Time", "Moisture (%)", C_BLUE),
        (axes[1][0], "light", "Light Intensity Over Time", "Light (%)", C_GOLD),
        (axes[1][1], "health", "Plant Health Over Time", "Health (%)", C_GREEN),
    ]
    for ax, key, title, ylabel, color in panels:
        ax.plot(x, [h[key] for h in records], color=color, linewidth=1.6)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=8)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.25)
    axes[0][1].set_ylim(0, 100)
    axes[1][0].set_ylim(0, 105)
    axes[1][1].set_ylim(0, 105)
    fig.tight_layout()
    return fig


def plot_bar(results, key, ylabel, ylim=None, suffix=""):
    """One bar chart comparing the three agents (green, blue, orange bars)."""
    names = list(results.keys())
    values = [results[n][key] for n in names]
    fig, ax = plt.subplots(figsize=(4.4, 3.3))
    bars = ax.bar(range(len(names)), values, color=[C_GREEN, C_BLUE, C_ORANGE], width=0.7)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([SHORT_NAMES.get(n, n) for n in names], fontsize=8)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.tick_params(axis="y", labelsize=8)
    if ylim:
        ax.set_ylim(*ylim)
    for bar, v in zip(bars, values):               # value written on top of each bar
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), "%.2f%s" % (v, suffix)
                if suffix else "%.1f" % v, ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.margins(y=0.12)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    return fig


# ======================================================================
# PAGE
# ======================================================================

inject_css()

# ---------------- top banner ----------------
st.markdown(
    '<div class="banner">%s<div class="titles"><h1>Smart Greenhouse Controller</h1>'
    '<p>AI-Powered Greenhouse Management with Simple Reflex, Model-Based and Utility-Based Agents</p>'
    '</div><div class="tag">Project 04 - AI Semester Project</div></div>'
    % svg_img(greenhouse_svg(sky=False), "banner-img"), unsafe_allow_html=True)

# ---------------- SIDEBAR: simulation controls ----------------
with st.sidebar:
    st.markdown('<div class="sidebar-header">⚙️ Simulation Controls</div>', unsafe_allow_html=True)
    st.selectbox("Select Agent:", AGENT_NAMES, key="agent_choice",
                 format_func=lambda n: AGENT_LABELS[n])
    st.number_input("Random Seed:", min_value=0, max_value=9999, value=1, step=1, key="seed_input")
    st.slider("Energy Weight (Utility agent):", min_value=0.0, max_value=5.0,
              value=float(ENERGY_WEIGHT), step=0.5, key="energy_weight",
              help="Utility = health weight × predicted health − energy weight × energy. "
                   "Higher value = saves more energy. Also used in the 30-day comparison.")

# Create the simulation the first time, or rebuild it if agent/seed/weight changed.
if "env" not in st.session_state or st.session_state.config != current_config():
    init_simulation()

env = st.session_state.env
agent = st.session_state.agent
history = st.session_state.history

with st.sidebar:
    b1, b2 = st.columns(2)
    b1.button("↻ Reset", key="btn_reset", on_click=init_simulation)
    b2.button("▶ Step (1 Hour)", key="btn_step", on_click=do_step, disabled=env.done)
    st.button("▶ Run Simulation (30 Days)", key="btn_run", on_click=run_all, disabled=env.done)
    st.button("⚖️ Compare All Three Agents", key="btn_compare", on_click=run_compare)
    st.markdown(
        '<div class="about"><b>💡 About This Project</b><br>A smart greenhouse controller using '
        'Simple Reflex, Model-Based and Utility-Based AI agents to keep the plants in their best '
        'conditions while saving energy.<br><br>'
        '<b>Same seed = same weather</b> for every agent, so comparisons are fair. '
        'Reset restarts the whole 30-day experiment.</div>', unsafe_allow_html=True)

# ---------------- current values ----------------
percept = env.get_percept()
health_now = plant_health(percept["temperature"], percept["moisture"], percept["light"], percept["hour"])
heater_on, fan_on, sprinkler_on = st.session_state.last_action

# ---------------- top metric cards ----------------
if env.done:
    day_text = "Day: %d<br>Finished" % NUM_DAYS
else:
    day_text = "Day: %d<br>Hour: %d" % (percept["day"], percept["hour"])

cards = st.columns(5)
cards[0].markdown(metric_card("🌡️", "Temperature", "%.1f °C" % percept["temperature"], "#dff3dc"),
                  unsafe_allow_html=True)
cards[1].markdown(metric_card("💧", "Soil Moisture", "%.1f %%" % percept["moisture"], "#dcecfb"),
                  unsafe_allow_html=True)
cards[2].markdown(metric_card("☀️", "Light Intensity", "%.1f %%" % percept["light"], "#fdf0d5"),
                  unsafe_allow_html=True)
cards[3].markdown(metric_card("🍃", "Plant Health", "%.1f %%" % health_now, "#dff3dc"),
                  unsafe_allow_html=True)
cards[4].markdown(metric_card("📅", "&nbsp;", day_text, "#e8e2f8"), unsafe_allow_html=True)

st.progress(env.t / env.total_steps,
            text="Experiment progress: hour %d of %d   |   energy used so far: %.1f   |   "
                 "average plant health so far: %.1f %%"
                 % (env.t, env.total_steps, env.total_energy, env.average_health))
if env.done:
    st.success("30-day experiment complete (%d hours). Average plant health: %.2f %% | "
               "total energy used: %.1f. Press Reset to start again."
               % (env.t, env.average_health, env.total_energy))

# ---------------- middle row: Greenhouse Status | Agent Details ----------------
col_status, col_agent = st.columns(2)

with col_status:
    with st.container(border=True, key="panel_status"):
        section_header("🏠 Greenhouse Status")
        img_col, dev_col = st.columns([1, 1])
        with img_col:
            st.markdown(svg_img(greenhouse_svg(sky=True), "status-img"), unsafe_allow_html=True)
        with dev_col:
            st.markdown(device_pill("🔥", "Heater", heater_on) + device_pill("🌀", "Fan", fan_on)
                        + device_pill("💧", "Sprinkler", sprinkler_on), unsafe_allow_html=True)
        st.markdown(
            '<div class="inforow"><span class="k">Current Agent:</span><span class="chip">%s</span></div>'
            '<div class="inforow"><span class="k">Current Action:</span><span class="chip">%s</span></div>'
            '<div class="inforow"><span class="k">Current Percept:</span><span class="chip">'
            'T: %.1f°C, M: %.1f%%, L: %.1f%%</span></div>'
            % (AGENT_LABELS[agent.name], action_chip_text(st.session_state.last_action),
               percept["temperature"], percept["moisture"], percept["light"]), unsafe_allow_html=True)
        if st.session_state.last_info is not None:
            st.caption("Outdoor temperature last hour: %.1f °C (the agent cannot see this)."
                       % st.session_state.last_info["outdoor_temp"])

with col_agent:
    with st.container(border=True, key="panel_agent"):
        section_header("🧠 Agent Details")
        tabs = st.tabs(["Simple Reflex", "Model-Based", "Utility-Based"])
        for tab, name in zip(tabs, AGENT_NAMES):
            with tab:
                selected = (agent.name == name)
                if selected and agent.last_reason:
                    decision = "Last decision: " + agent.last_reason
                elif selected:
                    decision = "No decision yet - press Step or Run Simulation."
                else:
                    decision = "This agent is not selected (choose it in the sidebar)."
                st.markdown('<div class="agentbox">✅ <b>%s</b><br>%s<br><i>%s</i></div>'
                            % (AGENT_LABELS[name], AGENT_DESCRIPTIONS[name], decision),
                            unsafe_allow_html=True)
                # extra detail for the utility agent: all 8 actions and their utility
                if name == UtilityBasedAgent.name and selected and agent.last_scores:
                    ranked = sorted(agent.last_scores, key=lambda s: s["utility"], reverse=True)
                    rows, chosen = [], set()
                    for i, s in enumerate(ranked):
                        rows.append([action_label(s["action"]), "%.1f" % s["health"],
                                     "%.1f" % s["energy"], "%.1f" % s["utility"]])
                        if s["action"] == tuple(st.session_state.last_action):
                            chosen.add(i)
                    st.markdown(html_table(["Action", "Predicted health", "Energy", "Utility"],
                                           rows, chosen_rows=chosen), unsafe_allow_html=True)
                    st.caption("Utility = %.1f × predicted health − %.1f × energy. "
                               "The highlighted row was chosen." % (agent.health_weight, agent.energy_weight))
                if name == ModelBasedAgent.name and selected and agent.prediction_errors:
                    e = agent.prediction_errors[-1]
                    st.caption("Error of the last prediction: temperature %.2f °C, moisture %.2f %%, "
                               "light %.2f %%." % (e["temperature"], e["moisture"], e["light"]))

        box1, box2 = st.columns(2)
        with box1:                                           # Next Hour Predictions
            if agent.name == ModelBasedAgent.name and not env.done:
                f = agent.predict_next(percept, (0, 0, 0))   # prediction if all devices stay OFF
                body = ('<div class="boxrow"><span>Temperature:</span><b>%.1f °C</b></div>'
                        '<div class="boxrow"><span>Soil Moisture:</span><b>%.1f %%</b></div>'
                        '<div class="boxrow"><span>Light Intensity:</span><b>%.1f %%</b></div>'
                        '<small>Predicted for the next hour (devices OFF).</small>'
                        % (f["temperature"], f["moisture"], f["light"]))
            else:
                body = '<br><small>Select the <b>Model-Based Agent</b> to see its next-hour predictions.</small>'
            st.markdown('<div class="predbox"><div class="boxtitle">📈 Next Hour Predictions<br>'
                        '<small>(Model-Based Agent)</small></div>%s</div>' % body, unsafe_allow_html=True)
        with box2:                                           # Utility Info
            if agent.name == UtilityBasedAgent.name and agent.last_scores:
                chosen_score = [s for s in agent.last_scores
                                if s["action"] == tuple(st.session_state.last_action)][0]["utility"]
                body = ('<div class="boxrow"><span>Utility Score:</span>'
                        '<span class="bigscore">%.1f</span></div>'
                        '<small>Balances plant health and energy cost.</small>' % chosen_score)
            else:
                body = ('<br><small>Select the <b>Utility-Based Agent</b> and press Step to see '
                        'its utility score.</small>')
            st.markdown('<div class="utilbox"><div class="boxtitle">⭐ Utility Info<br>'
                        '<small>(Utility-Based Agent)</small></div>%s</div>' % body, unsafe_allow_html=True)

# ---------------- bottom row: 30-Day Comparison | Simulation History ----------------
col_cmp, col_hist = st.columns([1.05, 1])

with col_cmp:
    with st.container(border=True, key="panel_compare"):
        section_header("📊 30-Day Comparison")
        if "compare" in st.session_state:
            cmp = st.session_state.compare
            results = cmp["results"]
            names = list(results.keys())
            keys = ["average_health", "total_energy", "energy_heater", "energy_fan", "energy_sprinkler"]
            fmts = ["%.2f", "%.1f", "%.1f", "%.1f", "%.1f"]
            rows = [[SHORT_NAMES[n] if n != SimpleReflexAgent.name else "Simple Reflex (Baseline)"]
                    + [f % results[n][k] for k, f in zip(keys, fmts)] for n in names]
            best = set()                                      # highlight the best value per column
            for c, k in enumerate(keys, start=1):
                values = [results[n][k] for n in names]
                target = max(values) if k == "average_health" else min(values)
                best |= {(r, c) for r, v in enumerate(values) if v == target}
            st.markdown(html_table(["Agent", "Avg Health (%)", "Total Energy", "Heater", "Fan", "Sprinkler"],
                                   rows, best_cells=best), unsafe_allow_html=True)
            st.caption("Seed %d, 30 days (720 hours), same weather for all agents. Heater/Fan/Sprinkler = "
                       "energy used by that device. Green cell = best value (highest health, lowest energy)."
                       % cmp["seed"])
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**🍃 Plant Health Comparison**")
                fig = plot_bar(results, "average_health", "Health (%)", ylim=(0, 100), suffix="%")
                st.pyplot(fig)
                plt.close(fig)
            with c2:
                st.markdown("**⚡ Energy Consumption**")
                fig = plot_bar(results, "total_energy", "Energy Units")
                st.pyplot(fig)
                plt.close(fig)
        else:
            st.info("Press **⚖️ Compare All Three Agents** in the sidebar. All three agents will run for "
                    "30 days (720 hours) with the same seed, and the table and charts will appear here.")

with col_hist:
    with st.container(border=True, key="panel_history"):
        section_header("🕒 Simulation History")
        if history:
            view = st.radio("History view", ["Full simulation", "Last 24 hours"], horizontal=True,
                            label_visibility="collapsed", key="history_view")
            fig = plot_history(history, last_24=(view == "Last 24 hours"))
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("Press **Step** or **Run Simulation** to see temperature, soil moisture, light "
                    "intensity and plant health over time.")