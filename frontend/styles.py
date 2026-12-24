"""Visual styling for the dashboard. Pure CSS injected once per page load.

Palette is deliberately matched to the colors the backend's own
matplotlib plots already use (src/evaluate.py), so the dashboard and the
static report figures read as one consistent system rather than two
different tools bolted together:
    reactive / baseline  -> amber  #D97706
    proactive / proposed -> blue   #2563EB
    SLA breach / danger  -> red    #DC2626
    normal / healthy     -> green  #16A34A
"""

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stat-number {
    font-family: 'IBM Plex Mono', 'Courier New', monospace;
}

/* --- Header --------------------------------------------------------- */
.dash-header {
    padding: 0.25rem 0 1.1rem 0;
    border-bottom: 1px solid rgba(229, 233, 240, 0.12);
    margin-bottom: 1.4rem;
}
.dash-header h1 {
    font-size: 1.65rem;
    font-weight: 700;
    margin: 0;
    letter-spacing: -0.01em;
    color: #E5E9F0;
}
.dash-header p {
    font-size: 0.95rem;
    color: #93A0B4;
    margin: 0.25rem 0 0 0;
}

/* --- Metric cards ----------------------------------------------------
   Deliberately NOT identical rounded cards with a uniform grey shadow:
   each card carries a left accent border keyed to what it represents,
   so color itself encodes meaning (reactive/proactive/status) instead
   of decorating. */
.metric-card {
    background: #121A2E;
    border: 1px solid rgba(229, 233, 240, 0.08);
    border-left: 3px solid var(--accent, #2563EB);
    border-radius: 6px;
    padding: 0.9rem 1.05rem;
    height: 100%;
}
.metric-card .label {
    font-size: 0.78rem;
    color: #93A0B4;
    margin-bottom: 0.3rem;
}
.metric-card .value {
    font-size: 1.55rem;
    font-weight: 600;
    color: #E5E9F0;
    line-height: 1.15;
}
.metric-card .sub {
    font-size: 0.78rem;
    color: #6B7A93;
    margin-top: 0.25rem;
}
.metric-card.accent-blue   { --accent: #2563EB; }
.metric-card.accent-amber  { --accent: #D97706; }
.metric-card.accent-green  { --accent: #16A34A; }
.metric-card.accent-red    { --accent: #DC2626; }
.metric-card.accent-grey   { --accent: #6B7A93; }

/* --- Status pill ------------------------------------------------------ */
.status-pill {
    display: inline-block;
    padding: 0.18rem 0.65rem;
    border-radius: 4px;
    font-size: 0.8rem;
    font-weight: 600;
}
.status-pill.ok    { background: rgba(22, 163, 74, 0.16);  color: #4ADE80; }
.status-pill.warn  { background: rgba(217, 119, 6, 0.18);  color: #FBBF24; }
.status-pill.bad   { background: rgba(220, 38, 38, 0.18);  color: #F87171; }
.status-pill.muted { background: rgba(107, 122, 147, 0.18); color: #93A0B4; }

/* --- Architecture flow ------------------------------------------------ */
.flow-wrap {
    display: flex;
    flex-direction: column;
    align-items: stretch;
    gap: 0;
}
.flow-box {
    background: #121A2E;
    border: 1px solid rgba(229, 233, 240, 0.12);
    border-left: 3px solid #2563EB;
    border-radius: 6px;
    padding: 0.7rem 1rem;
    color: #E5E9F0;
    font-size: 0.92rem;
    font-weight: 500;
}
.flow-box .flow-sub {
    display: block;
    font-size: 0.76rem;
    font-weight: 400;
    color: #93A0B4;
    margin-top: 0.15rem;
    font-family: 'IBM Plex Mono', monospace;
}
.flow-arrow {
    text-align: center;
    color: #6B7A93;
    font-size: 1.1rem;
    line-height: 1.4rem;
}

/* --- Section note / disclaimer box ------------------------------------ */
.note-box {
    background: rgba(217, 119, 6, 0.08);
    border: 1px solid rgba(217, 119, 6, 0.28);
    border-radius: 6px;
    padding: 0.7rem 1rem;
    font-size: 0.86rem;
    color: #E5E9F0;
}
.note-box.blue {
    background: rgba(37, 99, 235, 0.08);
    border-color: rgba(37, 99, 235, 0.28);
}

/* Tighten default streamlit block spacing a touch */
div[data-testid="stVerticalBlock"] > div { padding-top: 0rem; }
</style>
"""


def inject(st):
    st.markdown(CSS, unsafe_allow_html=True)


def metric_card(label: str, value: str, sub: str = "", accent: str = "blue") -> str:
    return f"""
    <div class="metric-card accent-{accent}">
        <div class="label">{label}</div>
        <div class="value stat-number">{value}</div>
        <div class="sub">{sub}</div>
    </div>
    """


def status_pill(text: str, kind: str = "muted") -> str:
    return f'<span class="status-pill {kind}">{text}</span>'
