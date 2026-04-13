import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, mean_squared_error

# ══════════════════════════════════════════════════════════
#  PAGE CONFIG  — larger, real SVG favicon
# ══════════════════════════════════════════════════════════
# A proper bar-chart icon rendered at 64×64 in a rounded-rect
_FAVICON = (
    "data:image/svg+xml,"
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'>"
    "<rect width='64' height='64' rx='14' fill='%231DA1F2'/>"
    "<rect x='10' y='34' width='10' height='20' rx='2' fill='white' opacity='0.9'/>"
    "<rect x='27' y='22' width='10' height='32' rx='2' fill='white'/>"
    "<rect x='44' y='12' width='10' height='42' rx='2' fill='white' opacity='0.75'/>"
    "<circle cx='15' cy='30' r='4' fill='%23FFF' opacity='0.6'/>"
    "<circle cx='32' cy='18' r='4' fill='%23FFF' opacity='0.6'/>"
    "<circle cx='49' cy='8'  r='4' fill='%23FFF' opacity='0.6'/>"
    "<polyline points='15,30 32,18 49,8' stroke='white' stroke-width='2' fill='none' opacity='0.55'/>"
    "</svg>"
)

st.set_page_config(
    page_title="SocialPulse — Analytics Dashboard",
    page_icon=_FAVICON,
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ══════════════════════════════════════════════════════════
#  DESIGN TOKENS
# ══════════════════════════════════════════════════════════
BLUE      = "#1DA1F2"
PINK      = "#E1306C"
GREEN     = "#17BF63"
AMBER     = "#FFAD1F"
PURPLE    = "#794BC4"
SLATE     = "#657786"
INDIGO    = "#3B5BDB"

BG        = "#F0F4F8"
CARD      = "#FFFFFF"
BORDER    = "#DDE3EA"
T1        = "#0F1923"
T2        = "#5A6878"
T3        = "#A8B5C1"

PALETTE   = [BLUE, PINK, GREEN, AMBER, PURPLE, "#F45D22", "#17A589", INDIGO]

# ── Matplotlib global theme ─────────────────────────────
plt.rcParams.update({
    "figure.facecolor":   CARD,
    "axes.facecolor":     CARD,
    "axes.edgecolor":     BORDER,
    "axes.labelcolor":    T2,
    "axes.labelsize":     10,
    "axes.titlesize":     12,
    "axes.titleweight":   "semibold",
    "axes.titlecolor":    T1,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "xtick.color":        T2,
    "ytick.color":        T2,
    "xtick.labelsize":    9,
    "ytick.labelsize":    9,
    "grid.color":         "#EBF0F4",
    "grid.linestyle":     "--",
    "grid.alpha":         0.7,
    "font.family":        "DejaVu Sans",
    "text.color":         T1,
    "legend.framealpha":  1,
    "legend.edgecolor":   BORDER,
    "legend.fontsize":    9,
    "lines.linewidth":    2,
})

# ══════════════════════════════════════════════════════════
#  SVG ICON LIBRARY
# ══════════════════════════════════════════════════════════
def icon(name, color=T2, size=18):
    s = size
    paths = {
        "heart":    f'<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="{color}"><path d="M12 21.35l-1.45-1.32C5.4 15.36 2 12.28 2 8.5 2 5.42 4.42 3 7.5 3c1.74 0 3.41.81 4.5 2.09C13.09 3.81 14.76 3 16.5 3 19.58 3 22 5.42 22 8.5c0 3.78-3.4 6.86-8.55 11.54L12 21.35z"/></svg>',
        "share":    f'<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="{color}"><path d="M18 16.08c-.76 0-1.44.3-1.96.77L8.91 12.7c.05-.23.09-.46.09-.7s-.04-.47-.09-.7l7.05-4.11c.54.5 1.25.81 2.04.81 1.66 0 3-1.34 3-3s-1.34-3-3-3-3 1.34-3 3c0 .24.04.47.09.7L8.04 9.81C7.5 9.31 6.79 9 6 9c-1.66 0-3 1.34-3 3s1.34 3 3 3c.79 0 1.5-.31 2.04-.81l7.12 4.16c-.05.21-.08.43-.08.65 0 1.61 1.31 2.92 2.92 2.92 1.61 0 2.92-1.31 2.92-2.92s-1.31-2.92-2.92-2.92z"/></svg>',
        "comment":  f'<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="{color}"><path d="M21.99 4c0-1.1-.89-2-1.99-2H4c-1.1 0-2 .9-2 2v12c0 1.1.9 2 2 2h14l4 4-.01-18z"/></svg>',
        "chart":    f'<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="{color}"><path d="M5 9.2h3V19H5V9.2zM10.6 5h2.8v14h-2.8V5zm5.6 8H19v6h-2.8v-6z"/></svg>',
        "users":    f'<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="{color}"><path d="M16 11c1.66 0 2.99-1.34 2.99-3S17.66 5 16 5c-1.66 0-3 1.34-3 3s1.34 3 3 3zm-8 0c1.66 0 2.99-1.34 2.99-3S9.66 5 8 5C6.34 5 5 6.34 5 8s1.34 3 3 3zm0 2c-2.33 0-7 1.17-7 3.5V19h14v-2.5c0-2.33-4.67-3.5-7-3.5zm8 0c-.29 0-.62.02-.97.05 1.16.84 1.97 1.97 1.97 3.45V19h6v-2.5c0-2.33-4.67-3.5-7-3.5z"/></svg>',
        "trending": f'<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="{color}"><path d="M16 6l2.29 2.29-4.88 4.88-4-4L2 16.59 3.41 18l6-6 4 4 6.3-6.29L22 12V6z"/></svg>',
        "star":     f'<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="{color}"><path d="M12 17.27L18.18 21l-1.64-7.03L22 9.24l-7.19-.61L12 2 9.19 8.63 2 9.24l5.46 4.73L5.82 21z"/></svg>',
        "clock":    f'<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="{color}"><path d="M11.99 2C6.47 2 2 6.48 2 12s4.47 10 9.99 10C17.52 22 22 17.52 22 12S17.52 2 11.99 2zM12 20c-4.42 0-8-3.58-8-8s3.58-8 8-8 8 3.58 8 8-3.58 8-8 8zm.5-13H11v6l5.25 3.15.75-1.23-4.5-2.67V7z"/></svg>',
        "bolt":     f'<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="{color}"><path d="M7 2v11h3v9l7-12h-4l4-8z"/></svg>',
        "eye":      f'<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="{color}"><path d="M12 4.5C7 4.5 2.73 7.61 1 12c1.73 4.39 6 7.5 11 7.5s9.27-3.11 11-7.5c-1.73-4.39-6-7.5-11-7.5zM12 17c-2.76 0-5-2.24-5-5s2.24-5 5-5 5 2.24 5 5-2.24 5-5 5zm0-8c-1.66 0-3 1.34-3 3s1.34 3 3 3 3-1.34 3-3-1.34-3-3-3z"/></svg>',
        "brain":    f'<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="{color}"><path d="M13 3c-4.42 0-8 3.58-8 8H3l3.89 3.89.07.14L11 11H9c0-2.21 1.79-4 4-4 2.21 0 4 1.79 4 4s-1.79 4-4 4c-1.1 0-2.1-.45-2.83-1.17L8.76 15.24C9.9 16.34 11.37 17 13 17c3.31 0 6-2.69 6-6S16.31 3 13 3z"/></svg>',
        "robot":    f'<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="{color}"><path d="M20 9V7c0-1.1-.9-2-2-2h-3c0-1.66-1.34-3-3-3S9 3.34 9 5H6C4.9 5 4 5.9 4 7v2c-1.1 0-2 .9-2 2v4c0 1.1.9 2 2 2v2c0 1.1.9 2 2 2h12c1.1 0 2-.9 2-2v-2c1.1 0 2-.9 2-2v-4c0-1.1-.9-2-2-2zm-4 8H8v-2h8v2zm-7-4c-.83 0-1.5-.67-1.5-1.5S8.17 10 9 10s1.5.67 1.5 1.5S9.83 13 9 13zm6 0c-.83 0-1.5-.67-1.5-1.5S14.17 10 15 10s1.5.67 1.5 1.5S15.83 13 15 13z"/></svg>',
        "pin":      f'<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="{color}"><path d="M12 2C8.13 2 5 5.13 5 9c0 5.25 7 13 7 13s7-7.75 7-13c0-3.87-3.13-7-7-7zm0 9.5c-1.38 0-2.5-1.12-2.5-2.5s1.12-2.5 2.5-2.5 2.5 1.12 2.5 2.5-1.12 2.5-2.5 2.5z"/></svg>',
        "scatter":  f'<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="{color}"><circle cx="7" cy="14" r="2.5"/><circle cx="11" cy="8" r="2"/><circle cx="16" cy="16" r="1.5"/><circle cx="18" cy="10" r="2"/><circle cx="5" cy="19" r="1.5"/></svg>',
        "filter":   f'<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="{color}"><path d="M4.25 5.61C6.27 8.2 10 13 10 13v6c0 .55.45 1 1 1h2c.55 0 1-.45 1-1v-6s3.72-4.8 5.74-7.39A.998.998 0 0 0 18.95 4H5.04a1 1 0 0 0-.79 1.61z"/></svg>',
        "upload":   f'<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="{color}"><path d="M9 16h6v-6h4l-7-7-7 7h4v6zm-4 2h14v2H5v-2z"/></svg>',
        "grid":     f'<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="{color}"><path d="M3 3h8v8H3V3zm0 10h8v8H3v-8zm10-10h8v8h-8V3zm0 10h8v8h-8v-8z"/></svg>',
        "warning":  f'<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="{color}"><path d="M1 21h22L12 2 1 21zm12-3h-2v-2h2v2zm0-4h-2v-4h2v4z"/></svg>',
        "pulse":    f'<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>',
    }
    return paths.get(name, paths["chart"])


def svg_icon(name, color=T2, size=18):
    return f'<span style="vertical-align:middle;line-height:1;">{icon(name, color, size)}</span>'


# ══════════════════════════════════════════════════════════
#  GLOBAL CSS
# ══════════════════════════════════════════════════════════
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {{
    background-color: {BG};
    color: {T1};
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    font-size: 14px;
}}
.stApp {{ background-color: {BG}; }}
#MainMenu, footer, header {{ visibility: hidden; }}

/* ── Top nav bar ─────────────────────────────────── */
.topbar {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: linear-gradient(135deg, {T1} 0%, #1a2940 100%);
    border-bottom: none;
    padding: 0.85rem 2rem;
    margin: -1rem -1rem 1.5rem -1rem;
    box-shadow: 0 2px 12px rgba(0,0,0,0.15);
}}
.topbar-brand {{
    display: flex; align-items: center; gap: 12px;
    font-size: 20px; font-weight: 800; color: #ffffff;
    letter-spacing: -0.5px;
}}
.brand-logo {{
    width: 40px; height: 40px; border-radius: 10px;
    background: {BLUE}; display: flex; align-items: center;
    justify-content: center; box-shadow: 0 2px 8px rgba(29,161,242,0.4);
    flex-shrink: 0;
}}
.topbar-brand .dot {{ color: {BLUE}; }}
.topbar-right {{ display:flex; gap:10px; align-items:center; }}
.topbar-date {{
    font-size: 12px; color: rgba(255,255,255,0.65);
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(255,255,255,0.15);
    border-radius: 20px; padding: 5px 14px;
    display: flex; align-items: center; gap: 5px;
}}
.topbar-version {{
    font-size: 11px; font-weight: 600;
    color: {BLUE};
    background: rgba(29,161,242,0.15);
    border: 1px solid rgba(29,161,242,0.3);
    border-radius: 20px; padding: 4px 10px;
}}

/* ── Platform pill badges ────────────────────────── */
.platform-bar {{ display:flex; gap:10px; margin-bottom:1.8rem; flex-wrap:wrap; align-items:center; }}
.platform-pill {{
    display: inline-flex; align-items: center; gap: 8px;
    padding: 7px 16px; border-radius: 24px;
    font-size: 12px; font-weight: 700;
    border: 1.5px solid; cursor: default;
    transition: transform 0.18s, box-shadow 0.18s;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06);
    letter-spacing: 0.1px;
}}
.platform-pill:hover {{
    transform: translateY(-2px);
    box-shadow: 0 4px 14px rgba(0,0,0,0.12);
}}
.platform-pill svg {{ flex-shrink:0; }}
.pill-twitter   {{ background:#E8F5FE; color:#1A8CD8; border-color:#1A8CD8; }}
.pill-instagram {{ background:#FDE8F4; color:#C13584; border-color:#C13584; }}
.pill-facebook  {{ background:#E8EEFB; color:#1877F2; border-color:#1877F2; }}
.pill-youtube   {{ background:#FEE8E8; color:#FF0000; border-color:#FF0000; }}
.pill-linkedin  {{ background:#E8F0FE; color:#0A66C2; border-color:#0A66C2; }}

/* ── Stat cards ──────────────────────────────────── */
.stat-row {{ display:flex; gap:14px; margin-bottom:1.5rem; flex-wrap:wrap; }}
.stat-card {{
    flex:1; min-width:140px;
    background:{CARD}; border:1px solid {BORDER};
    border-radius:14px; padding:18px;
    position:relative; overflow:hidden;
    box-shadow: 0 1px 4px rgba(0,0,0,0.05);
    transition: box-shadow 0.2s, transform 0.2s;
}}
.stat-card:hover {{
    box-shadow: 0 4px 16px rgba(0,0,0,0.1);
    transform: translateY(-2px);
}}
.stat-card-accent {{
    position: absolute; top: 0; left: 0;
    width: 4px; height: 100%;
    border-radius: 14px 0 0 14px;
}}
.stat-card-top {{
    display:flex; align-items:center;
    justify-content:space-between; margin-bottom:12px;
}}
.stat-card-label {{
    font-size:11px; font-weight:700; color:{T2};
    text-transform:uppercase; letter-spacing:0.6px;
}}
.stat-icon-circle {{
    width:36px; height:36px; border-radius:10px;
    display:flex; align-items:center; justify-content:center;
}}
.stat-card-value {{
    font-size:26px; font-weight:800; color:{T1};
    letter-spacing:-1px; line-height:1.1;
}}
.stat-card-sub {{
    font-size:11px; color:{T2}; margin-top:4px;
    display:flex; align-items:center; gap:4px;
}}
.badge-up   {{ color:{GREEN}; font-weight:600; }}
.badge-down {{ color:#E0245E; font-weight:600; }}

/* ── Section headers ─────────────────────────────── */
.section-header {{
    display:flex; align-items:center; gap:10px;
    margin: 2rem 0 1.2rem;
    padding-bottom:12px;
    border-bottom: 2px solid {BORDER};
}}
.section-title {{
    font-size:16px; font-weight:700; color:{T1};
    letter-spacing: -0.2px;
}}
.section-badge {{
    font-size:10px; font-weight:700; text-transform:uppercase;
    letter-spacing:0.6px; padding:3px 10px; border-radius:20px;
    background:#E8F5FE; color:{BLUE};
}}

/* ── Chart wrapper cards ─────────────────────────── */
.chart-card {{
    background:{CARD}; border:1px solid {BORDER};
    border-radius:14px; padding:20px 20px 10px;
    margin-bottom:14px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.04);
}}
.chart-title {{
    font-size:13px; font-weight:600; color:{T1};
    margin-bottom:14px; display:flex; align-items:center; gap:7px;
}}

/* ── Score bars ──────────────────────────────────── */
.model-row {{
    display:flex; align-items:center; gap:14px;
    margin:10px 0; padding:14px 16px;
    background:{BG}; border-radius:10px;
    border:1px solid {BORDER};
    transition: box-shadow 0.15s;
}}
.model-row:hover {{ box-shadow: 0 2px 8px rgba(0,0,0,0.08); }}
.model-name {{
    min-width:170px; font-size:13px;
    font-weight:600; color:{T1};
}}
.model-bar-bg {{
    flex:1; background:#EAF0F5;
    border-radius:999px; height:10px; overflow:hidden;
}}
.model-bar-fill {{
    height:100%; border-radius:999px;
    transition: width 0.6s ease;
}}
.model-score {{
    min-width:48px; text-align:right;
    font-size:14px; font-weight:800; color:{T1};
    font-variant-numeric: tabular-nums;
}}

/* ── Insight rows ────────────────────────────────── */
.insight-row {{
    display:flex; align-items:center; gap:14px;
    padding:14px 18px; border-radius:12px;
    border:1px solid {BORDER}; background:{CARD};
    margin-bottom:8px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    transition: transform 0.15s;
}}
.insight-row:hover {{ transform: translateX(4px); }}
.insight-icon-wrap {{
    width:40px; height:40px; border-radius:10px;
    display:flex; align-items:center; justify-content:center;
    flex-shrink:0;
}}
.insight-label {{
    font-size:10px; font-weight:700; color:{T2};
    text-transform:uppercase; letter-spacing:0.6px;
}}
.insight-value {{
    font-size:15px; font-weight:700; color:{T1};
    letter-spacing: -0.2px;
}}

/* ── Upload area ─────────────────────────────────── */
[data-testid="stFileUploader"] {{
    border: 2px dashed {BORDER} !important;
    border-radius: 14px !important;
    background: {CARD} !important;
    padding: 1.5rem !important;
}}
[data-baseweb="select"] > div {{
    background: {CARD} !important;
    border-color: {BORDER} !important;
    border-radius: 8px !important;
}}
[data-testid="stDataFrame"] {{
    border:1px solid {BORDER}; border-radius:12px; overflow:hidden;
}}
div[data-testid="stExpander"] {{
    border:1px solid {BORDER} !important;
    border-radius:12px !important;
    background:{CARD} !important;
}}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════
def section_header(icon_name, title, badge=None, icon_color=BLUE):
    badge_html = f'<span class="section-badge">{badge}</span>' if badge else ""
    st.markdown(f"""
    <div class="section-header">
      {svg_icon(icon_name, icon_color, 16)}
      <span class="section-title">{title}</span>
      {badge_html}
    </div>""", unsafe_allow_html=True)


def stat_cards(cards):
    inner = ""
    for c in cards:
        bg_color  = c.get("icon_bg", "#E8F5FE")
        ic_color  = c.get("icon_color", BLUE)
        acc_color = c.get("accent", ic_color)
        inner += f"""
        <div class="stat-card">
          <div class="stat-card-accent" style="background:{acc_color};"></div>
          <div class="stat-card-top">
            <span class="stat-card-label">{c['label']}</span>
            <div class="stat-icon-circle" style="background:{bg_color};">
              {icon(c.get('icon','chart'), ic_color, 18)}
            </div>
          </div>
          <div class="stat-card-value">{c['value']}</div>
          <div class="stat-card-sub">{c.get('sub','')}</div>
        </div>"""
    st.markdown(f'<div class="stat-row">{inner}</div>', unsafe_allow_html=True)


def model_score_bar(name, value, color=BLUE):
    pct = min(value * 100, 100)
    st.markdown(f"""
    <div class="model-row">
      <div class="model-name">{name}</div>
      <div class="model-bar-bg">
        <div class="model-bar-fill" style="width:{pct:.1f}%; background:{color};"></div>
      </div>
      <div class="model-score">{value:.1%}</div>
    </div>""", unsafe_allow_html=True)


def insight_row(icon_name, label, value, bg, ic_color):
    st.markdown(f"""
    <div class="insight-row">
      <div class="insight-icon-wrap" style="background:{bg};">
        {icon(icon_name, ic_color, 18)}
      </div>
      <div>
        <div class="insight-label">{label}</div>
        <div class="insight-value">{value}</div>
      </div>
    </div>""", unsafe_allow_html=True)


def clean_fig(figsize=(7, 4)):
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(CARD)
    ax.set_facecolor(CARD)
    return fig, ax


def safe_idxmax(series):
    s = series.dropna()
    if s.empty:
        return None
    return s.idxmax()


def fmt_num(n):
    if n >= 1_000_000:
        return f"{n/1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n/1_000:.1f}K"
    return f"{n:,.0f}"


# ══════════════════════════════════════════════════════════
#  TOP NAV BAR  — dark branded header with real logo
# ══════════════════════════════════════════════════════════
import datetime
today = datetime.date.today().strftime("%b %d, %Y")

# Inline bar-chart SVG logo (same as favicon design, white version)
_LOGO_SVG = """
<svg width="22" height="22" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
  <rect x="2"  y="12" width="4" height="10" rx="1.5" fill="white" opacity="0.9"/>
  <rect x="10" y="6"  width="4" height="16" rx="1.5" fill="white"/>
  <rect x="18" y="2"  width="4" height="20" rx="1.5" fill="white" opacity="0.75"/>
  <polyline points="4,8 12,3 20,1" stroke="white" stroke-width="1.5"
            fill="none" stroke-linecap="round" opacity="0.5"/>
  <circle cx="4"  cy="8"  r="2" fill="white" opacity="0.6"/>
  <circle cx="12" cy="3"  r="2" fill="white" opacity="0.6"/>
  <circle cx="20" cy="1"  r="2" fill="white" opacity="0.6"/>
</svg>
"""

st.markdown(f"""
<div class="topbar">
  <div class="topbar-brand">
    <div class="brand-logo">{_LOGO_SVG}</div>
    SocialPulse<span class="dot">.</span>
  </div>
  <div class="topbar-right">
    <span class="topbar-version">v2.0</span>
    <span class="topbar-date">{icon("clock","rgba(255,255,255,0.6)",13)}&nbsp;{today}</span>
  </div>
</div>
""", unsafe_allow_html=True)

# Platform filter pills — real brand SVG icons
st.markdown("""
<div class="platform-bar">

  <!-- Twitter / X -->
  <span class="platform-pill pill-twitter">
    <svg width="15" height="15" viewBox="0 0 24 24" fill="#1A8CD8">
      <path d="M18.244 2.25h3.308l-7.227 8.26 8.502 11.24H16.17l-4.714-6.231-5.401 6.231H2.747l7.73-8.835L1.254 2.25H8.08l4.253 5.622zm-1.161 17.52h1.833L7.084 4.126H5.117z"/>
    </svg>
    Twitter / X
  </span>

  <!-- Instagram -->
  <span class="platform-pill pill-instagram">
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none">
      <defs>
        <radialGradient id="ig1" cx="30%" cy="107%" r="150%">
          <stop offset="0%" stop-color="#fdf497"/>
          <stop offset="5%" stop-color="#fdf497"/>
          <stop offset="45%" stop-color="#fd5949"/>
          <stop offset="60%" stop-color="#d6249f"/>
          <stop offset="90%" stop-color="#285AEB"/>
        </radialGradient>
      </defs>
      <rect width="24" height="24" rx="6" fill="url(#ig1)"/>
      <rect x="2" y="2" width="20" height="20" rx="5" fill="none" stroke="white" stroke-width="1.5"/>
      <circle cx="12" cy="12" r="4.5" fill="none" stroke="white" stroke-width="1.5"/>
      <circle cx="17.5" cy="6.5" r="1.2" fill="white"/>
    </svg>
    Instagram
  </span>

  <!-- Facebook -->
  <span class="platform-pill pill-facebook">
    <svg width="15" height="15" viewBox="0 0 24 24" fill="#1877F2">
      <path d="M24 12.073c0-6.627-5.373-12-12-12s-12 5.373-12 12c0 5.99 4.388 10.954 10.125 11.854v-8.385H7.078v-3.47h3.047V9.43c0-3.007 1.792-4.669 4.533-4.669 1.312 0 2.686.235 2.686.235v2.953H15.83c-1.491 0-1.956.925-1.956 1.874v2.25h3.328l-.532 3.47h-2.796v8.385C19.612 23.027 24 18.062 24 12.073z"/>
    </svg>
    Facebook
  </span>

  <!-- YouTube -->
  <span class="platform-pill pill-youtube">
    <svg width="15" height="15" viewBox="0 0 24 24" fill="#FF0000">
      <path d="M23.498 6.186a3.016 3.016 0 0 0-2.122-2.136C19.505 3.545 12 3.545 12 3.545s-7.505 0-9.377.505A3.017 3.017 0 0 0 .502 6.186C0 8.07 0 12 0 12s0 3.93.502 5.814a3.016 3.016 0 0 0 2.122 2.136c1.871.505 9.376.505 9.376.505s7.505 0 9.377-.505a3.015 3.015 0 0 0 2.122-2.136C24 15.93 24 12 24 12s0-3.93-.502-5.814zM9.545 15.568V8.432L15.818 12l-6.273 3.568z"/>
    </svg>
    YouTube
  </span>

  <!-- LinkedIn -->
  <span class="platform-pill pill-linkedin">
    <svg width="15" height="15" viewBox="0 0 24 24" fill="#0A66C2">
      <path d="M20.447 20.452h-3.554v-5.569c0-1.328-.027-3.037-1.852-3.037-1.853 0-2.136 1.445-2.136 2.939v5.667H9.351V9h3.414v1.561h.046c.477-.9 1.637-1.85 3.37-1.85 3.601 0 4.267 2.37 4.267 5.455v6.286zM5.337 7.433a2.062 2.062 0 0 1-2.063-2.065 2.064 2.064 0 1 1 2.063 2.065zm1.782 13.019H3.555V9h3.564v11.452zM22.225 0H1.771C.792 0 0 .774 0 1.729v20.542C0 23.227.792 24 1.771 24h20.451C23.2 24 24 23.227 24 22.271V1.729C24 .774 23.2 0 22.222 0h.003z"/>
    </svg>
    LinkedIn
  </span>

</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════
#  FILE UPLOAD
# ══════════════════════════════════════════════════════════
uploaded_file = st.file_uploader(
    f"{svg_icon('upload', BLUE)}  Upload your social media CSV",
    type=["csv"],
    help="Expected columns: likes_count, shares_count, comments_count, timestamp, sentiment_label, platform / post_type"
)

if uploaded_file is None:
    st.markdown(f"""
    <div style="text-align:center; padding:5rem 1rem; background:{CARD};
                border:2px dashed {BORDER}; border-radius:20px; margin-top:1rem;
                box-shadow: 0 2px 12px rgba(0,0,0,0.04);">
      <div style="margin-bottom:20px;">
        <div style="width:72px;height:72px;border-radius:18px;background:#E8F5FE;
                    display:inline-flex;align-items:center;justify-content:center;">
          {icon("upload", BLUE, 36)}
        </div>
      </div>
      <div style="font-size:18px; font-weight:800; color:{T1}; margin-bottom:8px; letter-spacing:-0.3px;">
        Drop your data here
      </div>
      <div style="font-size:13px; color:{T2}; max-width:400px; margin:0 auto; line-height:1.7;">
        Upload a <strong style="color:{T1};">CSV file</strong> with your social media data.
        Supports likes, shares, comments, timestamps and sentiment labels.
      </div>
      <div style="margin-top:20px;display:inline-flex;gap:8px;flex-wrap:wrap;justify-content:center;">
        <span style="font-size:11px;font-weight:600;padding:4px 12px;border-radius:20px;
                     background:#E8F5FE;color:{BLUE};border:1px solid #B3D9F7;">likes_count</span>
        <span style="font-size:11px;font-weight:600;padding:4px 12px;border-radius:20px;
                     background:#FDE8EF;color:{PINK};border:1px solid #F7B3C9;">shares_count</span>
        <span style="font-size:11px;font-weight:600;padding:4px 12px;border-radius:20px;
                     background:#E6F9F2;color:{GREEN};border:1px solid #A7E9CC;">timestamp</span>
        <span style="font-size:11px;font-weight:600;padding:4px 12px;border-radius:20px;
                     background:#FEF6E0;color:{AMBER};border:1px solid #FFD97A;">sentiment_label</span>
      </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()


# ══════════════════════════════════════════════════════════
#  DATA LOADING & CLEANING
# ══════════════════════════════════════════════════════════
df = pd.read_csv(uploaded_file)
df.drop_duplicates(inplace=True)

datetime_cols = []
for col in df.columns:
    if "date" in col.lower() or "time" in col.lower():
        df[col] = pd.to_datetime(df[col], errors="coerce")
        datetime_cols.append(col)

num_cols = df.select_dtypes(include=np.number).columns
cat_cols = df.select_dtypes(include="object").columns

if len(num_cols) > 0:
    df[num_cols] = df[num_cols].fillna(df[num_cols].mean())
for col in cat_cols:
    if not df[col].mode().empty:
        df[col].fillna(df[col].mode()[0], inplace=True)
    else:
        df[col].fillna("Unknown", inplace=True)

# Feature engineering
if all(c in df.columns for c in ["likes_count", "shares_count", "comments_count"]):
    df["engagement"] = df["likes_count"] + df["shares_count"] + df["comments_count"]
elif "engagement" not in df.columns:
    for candidate in ["engagement_count", "total_engagement", "interactions"]:
        if candidate in df.columns:
            df["engagement"] = df[candidate]
            break

if "timestamp" in df.columns:
    df["hour"]  = df["timestamp"].dt.hour
    df["day"]   = df["timestamp"].dt.day_name()
    df["month"] = df["timestamp"].dt.strftime("%b %Y")


# ══════════════════════════════════════════════════════════
#  OVERVIEW STATS
# ══════════════════════════════════════════════════════════
section_header("grid", "Overview", "Dashboard", BLUE)

total_rows  = len(df)
num_feat    = len(df.select_dtypes(include=np.number).columns)
missing_pct = round(df.isnull().mean().mean() * 100, 1)
has_eng     = "engagement" in df.columns

eng_avg = fmt_num(df["engagement"].mean())  if has_eng else "—"
eng_max = fmt_num(df["engagement"].max())   if has_eng else "—"

likes_tot    = fmt_num(df["likes_count"].sum())    if "likes_count"    in df.columns else "—"
shares_tot   = fmt_num(df["shares_count"].sum())   if "shares_count"   in df.columns else "—"
comments_tot = fmt_num(df["comments_count"].sum()) if "comments_count" in df.columns else "—"

stat_cards([
    {"label":"Total Posts",    "value":fmt_num(total_rows), "icon":"eye",     "icon_bg":"#E8F5FE","icon_color":BLUE,   "accent":BLUE,   "sub":"in dataset"},
    {"label":"Total Likes",    "value":likes_tot,           "icon":"heart",   "icon_bg":"#FDE8EF","icon_color":PINK,   "accent":PINK,   "sub":"cumulative"},
    {"label":"Total Shares",   "value":shares_tot,          "icon":"share",   "icon_bg":"#E6F9F2","icon_color":GREEN,  "accent":GREEN,  "sub":"cumulative"},
    {"label":"Total Comments", "value":comments_tot,        "icon":"comment", "icon_bg":"#FEF6E0","icon_color":AMBER,  "accent":AMBER,  "sub":"cumulative"},
    {"label":"Avg Engagement", "value":eng_avg,             "icon":"trending","icon_bg":"#EFE8FE","icon_color":PURPLE, "accent":PURPLE, "sub":"per post"},
    {"label":"Peak Engagement","value":eng_max,             "icon":"star",    "icon_bg":"#E8F5FE","icon_color":BLUE,   "accent":BLUE,   "sub":"single post"},
])

with st.expander(f"{svg_icon('filter', T2)}  View raw data  ({total_rows:,} rows)", expanded=False):
    st.dataframe(df.head(50), use_container_width=True)

st.markdown("<hr style='border:none;border-top:2px solid #E8EEF3;margin:1.8rem 0;'>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════
#  EDA
# ══════════════════════════════════════════════════════════
numeric_df = df.select_dtypes(include=np.number)
section_header("chart", "Exploratory Analysis", "EDA", PURPLE)

col_left, col_right = st.columns(2, gap="medium")

with col_left:
    st.markdown(f'<div class="chart-card"><div class="chart-title">{svg_icon("filter",T2,14)} &nbsp; Correlation Heatmap</div>', unsafe_allow_html=True)
    if numeric_df.shape[1] > 1:
        fig, ax = clean_fig((6.5, 4.5))
        mask = np.triu(np.ones_like(numeric_df.corr(), dtype=bool))
        cmap = sns.light_palette(BLUE, as_cmap=True)
        sns.heatmap(
            numeric_df.corr(), mask=mask, annot=True, fmt=".2f",
            cmap=cmap, linewidths=0.8, linecolor=BG,
            annot_kws={"size": 7, "color": T1}, ax=ax,
            cbar_kws={"shrink": 0.7}
        )
        ax.set_title("")
        fig.tight_layout(pad=1)
        st.pyplot(fig, use_container_width=True)
    else:
        st.info("Need at least 2 numeric columns.")
    st.markdown('</div>', unsafe_allow_html=True)

with col_right:
    st.markdown(f'<div class="chart-card"><div class="chart-title">{svg_icon("chart",T2,14)} &nbsp; Distribution</div>', unsafe_allow_html=True)
    if len(numeric_df.columns) > 0:
        col_sel = st.selectbox("Select feature", numeric_df.columns, key="dist_sel")
        data = df[col_sel].dropna()
        fig, ax = clean_fig((6.5, 4.5))
        n, bins, patches = ax.hist(data, bins=35, color=BLUE, alpha=0.45,
                                    edgecolor=CARD, linewidth=0.5)
        # Color bars by height
        norm = plt.Normalize(n.min(), n.max())
        for val, patch in zip(n, patches):
            patch.set_facecolor(plt.cm.Blues(0.3 + 0.6 * norm(val)))
        ax2 = ax.twinx()
        data.plot.kde(ax=ax2, color=PINK, linewidth=2.2, linestyle="-")
        ax2.set_ylabel("Density", color=T2, fontsize=9)
        ax2.set_facecolor(CARD)
        ax2.tick_params(colors=T2)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_color(BORDER)
        ax.set_title(f"{col_sel} — distribution", pad=8)
        ax.set_xlabel(col_sel); ax.set_ylabel("Count")
        fig.tight_layout(pad=1)
        st.pyplot(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("<hr style='border:none;border-top:2px solid #E8EEF3;margin:1.8rem 0;'>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════
#  ENGAGEMENT ANALYSIS
# ══════════════════════════════════════════════════════════
if has_eng:
    section_header("bolt", "Engagement Breakdown", "Trends", GREEN)

    c1, c2 = st.columns(2, gap="medium")

    if "day" in df.columns:
        with c1:
            st.markdown(f'<div class="chart-card"><div class="chart-title">{svg_icon("clock",T2,14)} &nbsp; By Day of Week</div>', unsafe_allow_html=True)
            day_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
            day_data  = df.groupby("day")["engagement"].mean().reindex(day_order).dropna()
            if not day_data.empty:
                fig, ax = clean_fig((6.5, 4))
                bar_colors = [BLUE if v == day_data.max() else "#C0DCF0" for v in day_data.values]
                bars = ax.bar(day_data.index, day_data.values, color=bar_colors,
                              width=0.6, edgecolor=CARD, linewidth=0,
                              zorder=3)
                # Rounded tops via extra thin caps
                for bar, val in zip(bars, day_data.values):
                    ax.text(bar.get_x() + bar.get_width()/2,
                            val + day_data.max()*0.018,
                            fmt_num(val), ha="center", va="bottom",
                            fontsize=8, fontweight="700", color=T2)
                ax.set_title("Average engagement per day", pad=8)
                ax.grid(axis="y", zorder=0, alpha=0.5)
                ax.set_ylabel("Avg engagement")
                plt.xticks(rotation=30, ha="right", fontsize=8)
                fig.tight_layout(pad=1)
                st.pyplot(fig, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

    if "hour" in df.columns:
        with c2:
            st.markdown(f'<div class="chart-card"><div class="chart-title">{svg_icon("trending",T2,14)} &nbsp; By Hour of Day</div>', unsafe_allow_html=True)
            hour_data = df.groupby("hour")["engagement"].mean()
            if not hour_data.empty:
                fig, ax = clean_fig((6.5, 4))
                ax.fill_between(hour_data.index, hour_data.values,
                                alpha=0.1, color=GREEN)
                ax.plot(hour_data.index, hour_data.values,
                        color=GREEN, linewidth=2.5,
                        marker="o", markersize=4.5,
                        markerfacecolor=CARD,
                        markeredgecolor=GREEN,
                        markeredgewidth=2, zorder=3)
                peak_h = hour_data.idxmax()
                ax.annotate(
                    f"Peak: {int(peak_h):02d}:00",
                    xy=(peak_h, hour_data[peak_h]),
                    xytext=(peak_h+1.5, hour_data[peak_h]*1.07),
                    fontsize=8.5, color=GREEN, fontweight="700",
                    arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.2)
                )
                ax.set_title("Average engagement by hour", pad=8)
                ax.set_xlabel("Hour of day")
                ax.set_ylabel("Avg engagement")
                ax.set_xticks(range(0, 24, 2))
                ax.grid(axis="y", alpha=0.5)
                fig.tight_layout(pad=1)
                st.pyplot(fig, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

    metric_cols = [c for c in ["likes_count","shares_count","comments_count"] if c in df.columns]
    if len(metric_cols) > 1 and "day" in df.columns:
        section_header("chart", "Metric Breakdown by Day", "", BLUE)
        agg = df.groupby("day")[metric_cols].mean().reindex(day_order).dropna()
        if not agg.empty:
            st.markdown(f'<div class="chart-card"><div class="chart-title">{svg_icon("chart",T2,14)} &nbsp; Likes / Shares / Comments — daily average</div>', unsafe_allow_html=True)
            fig, ax = clean_fig((10, 4))
            x      = np.arange(len(agg))
            width  = 0.28
            colors = [PINK, BLUE, AMBER]
            labels = ["Likes","Shares","Comments"]
            for i, (mc, col, lbl) in enumerate(zip(metric_cols, colors, labels)):
                bars = ax.bar(x + i*width, agg[mc], width,
                              label=lbl, color=col, alpha=0.88,
                              edgecolor=CARD, linewidth=0)
            ax.set_xticks(x + width)
            ax.set_xticklabels(agg.index, rotation=30, ha="right", fontsize=8)
            ax.set_ylabel("Average count")
            ax.grid(axis="y", alpha=0.5)
            ax.legend(frameon=True, loc="upper right")
            fig.tight_layout(pad=1)
            st.pyplot(fig, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

    cat_col = next((c for c in ["platform","post_type","content_type","source"] if c in df.columns), None)
    if cat_col:
        section_header("users", f"Engagement Share by {cat_col.replace('_',' ').title()}", "", PURPLE)
        pie_data = df.groupby(cat_col)["engagement"].sum().sort_values(ascending=False)
        pie_data = pie_data[pie_data > 0]
        if not pie_data.empty:
            c1p, c2p = st.columns(2, gap="medium")
            with c1p:
                st.markdown(f'<div class="chart-card"><div class="chart-title">{svg_icon("chart",T2,14)} &nbsp; Engagement distribution</div>', unsafe_allow_html=True)
                fig, ax = clean_fig((6, 4))
                wedges, texts, autotexts = ax.pie(
                    pie_data.values, labels=pie_data.index,
                    autopct="%1.1f%%", colors=PALETTE[:len(pie_data)],
                    startangle=140,
                    wedgeprops={"edgecolor": CARD, "linewidth": 2.5},
                    pctdistance=0.78,
                )
                for t in texts:     t.set_fontsize(9);  t.set_color(T1)
                for t in autotexts: t.set_fontsize(8);  t.set_color("white"); t.set_fontweight("bold")
                ax.set_title(f"Engagement by {cat_col}", pad=8)
                fig.tight_layout(pad=1)
                st.pyplot(fig, use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)

            with c2p:
                st.markdown(f'<div class="chart-card"><div class="chart-title">{svg_icon("chart",T2,14)} &nbsp; Post count distribution</div>', unsafe_allow_html=True)
                count_data = df[cat_col].value_counts()
                fig, ax = clean_fig((6, 4))
                bars = ax.barh(count_data.index[:8], count_data.values[:8],
                               color=PALETTE[:len(count_data[:8])],
                               edgecolor=CARD, height=0.6, linewidth=0)
                for i, (idx, val) in enumerate(count_data[:8].items()):
                    ax.text(val + count_data.max()*0.012, i, f"{val:,}",
                            va="center", fontsize=8.5, fontweight="700", color=T2)
                ax.set_title(f"Post count by {cat_col}", pad=8)
                ax.set_xlabel("Number of posts")
                ax.invert_yaxis()
                ax.grid(axis="x", alpha=0.5)
                fig.tight_layout(pad=1)
                st.pyplot(fig, use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("<hr style='border:none;border-top:2px solid #E8EEF3;margin:1.8rem 0;'>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════
#  SENTIMENT ANALYSIS
# ══════════════════════════════════════════════════════════
if "sentiment_label" in df.columns and has_eng:
    section_header("star", "Sentiment Analysis", "NLP", AMBER)

    sent_df = df[["sentiment_label","engagement"]].dropna()

    if not sent_df.empty and sent_df["sentiment_label"].nunique() > 0:
        c1, c2 = st.columns(2, gap="medium")

        with c1:
            st.markdown(f'<div class="chart-card"><div class="chart-title">{svg_icon("trending",T2,14)} &nbsp; Avg engagement per sentiment</div>', unsafe_allow_html=True)
            sent_avg = sent_df.groupby("sentiment_label")["engagement"].mean().sort_values(ascending=False)
            fig, ax  = clean_fig((6, 4))
            bar_colors = PALETTE[:len(sent_avg)]
            bars = ax.barh(sent_avg.index, sent_avg.values,
                           color=bar_colors, edgecolor=CARD, height=0.5, linewidth=0)
            for bar, val in zip(bars, sent_avg.values):
                ax.text(val + sent_avg.max()*0.012,
                        bar.get_y() + bar.get_height()/2,
                        fmt_num(val), va="center", ha="left",
                        fontsize=9, fontweight="700", color=T1)
            ax.set_title("Mean engagement by sentiment", pad=8)
            ax.set_xlabel("Avg engagement")
            ax.invert_yaxis()
            ax.grid(axis="x", alpha=0.5)
            fig.tight_layout(pad=1)
            st.pyplot(fig, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with c2:
            st.markdown(f'<div class="chart-card"><div class="chart-title">{svg_icon("users",T2,14)} &nbsp; Post volume by sentiment</div>', unsafe_allow_html=True)
            sent_counts = sent_df["sentiment_label"].value_counts()
            fig, ax = clean_fig((6, 4))
            wedges, texts, autotexts = ax.pie(
                sent_counts.values, labels=sent_counts.index,
                autopct="%1.1f%%", colors=PALETTE[:len(sent_counts)],
                startangle=90,
                wedgeprops={"edgecolor": CARD, "linewidth": 2.5},
                pctdistance=0.74,
            )
            for t in texts:     t.set_fontsize(9);  t.set_color(T1)
            for t in autotexts: t.set_fontsize(8);  t.set_color("white"); t.set_fontweight("bold")
            ax.set_title("Volume by sentiment", pad=8)
            fig.tight_layout(pad=1)
            st.pyplot(fig, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("<hr style='border:none;border-top:2px solid #E8EEF3;margin:1.8rem 0;'>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════
#  ML PREP
# ══════════════════════════════════════════════════════════
df_enc = pd.get_dummies(df, drop_first=True)
for col in datetime_cols:
    if col in df_enc.columns:
        df_enc.drop(col, axis=1, inplace=True)
df_enc = df_enc.select_dtypes(include=np.number)

if "engagement" not in df_enc.columns:
    st.markdown(f"""
    <div style="display:flex;align-items:center;gap:12px;padding:16px 18px;
                background:#FFF8E1;border:1.5px solid #FFE082;border-radius:12px;">
      {icon("warning",AMBER,18)}
      <span style="font-size:13px;color:{T1};">No <strong>engagement</strong> column found — ML models skipped.</span>
    </div>""", unsafe_allow_html=True)
    st.stop()

y = df_enc["engagement"]
X = df_enc.drop("engagement", axis=1)

if X.shape[1] == 0:
    st.warning("Not enough features for ML after encoding.")
    st.stop()

scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)


# ══════════════════════════════════════════════════════════
#  PCA
# ══════════════════════════════════════════════════════════
section_header("brain", "PCA — Feature Space", "ML", PURPLE)

if X_scaled.shape[1] >= 2:
    pca   = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    ev    = pca.explained_variance_ratio_

    st.markdown(f'<div class="chart-card"><div class="chart-title">{svg_icon("scatter",T2,14)} &nbsp; PCA 2-D projection — {ev.sum()*100:.1f}% variance explained</div>', unsafe_allow_html=True)
    fig, ax = clean_fig((10, 4.5))
    sc = ax.scatter(X_pca[:, 0], X_pca[:, 1],
                    c=y, cmap="YlOrRd", alpha=0.5, s=16,
                    edgecolors=CARD, linewidths=0.3)
    cbar = plt.colorbar(sc, ax=ax, shrink=0.8, pad=0.01)
    cbar.set_label("Engagement", color=T2, fontsize=9)
    cbar.ax.tick_params(colors=T2, labelsize=8)
    cbar.outline.set_edgecolor(BORDER)
    ax.set_title(f"PC1 ({ev[0]*100:.1f}%)  vs  PC2 ({ev[1]*100:.1f}%)", pad=8)
    ax.set_xlabel("Principal component 1")
    ax.set_ylabel("Principal component 2")
    ax.grid(True, alpha=0.4)
    fig.tight_layout(pad=1)
    st.pyplot(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("<hr style='border:none;border-top:2px solid #E8EEF3;margin:1.8rem 0;'>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════
#  REGRESSION
# ══════════════════════════════════════════════════════════
section_header("trending", "Regression Model", "Predict", GREEN)

X_tr, X_te, y_tr, y_te = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
lr = LinearRegression()
lr.fit(X_tr, y_tr)
y_pred = lr.predict(X_te)
mse    = mean_squared_error(y_te, y_pred)
r2     = max(lr.score(X_te, y_te), 0)

c1, c2 = st.columns([1, 2], gap="medium")
with c1:
    stat_cards([
        {"label":"Mean Squared Error", "value":fmt_num(mse), "icon":"warning",  "icon_bg":"#FEF6E0","icon_color":AMBER, "accent":AMBER, "sub":"lower is better"},
        {"label":"R² Score",           "value":f"{r2:.3f}",  "icon":"trending", "icon_bg":"#E6F9F2","icon_color":GREEN, "accent":GREEN, "sub":"variance explained"},
    ])

with c2:
    st.markdown(f'<div class="chart-card"><div class="chart-title">{svg_icon("scatter",T2,14)} &nbsp; Actual vs predicted engagement</div>', unsafe_allow_html=True)
    fig, ax = clean_fig((7, 4))
    sample  = min(400, len(y_te))
    idx     = np.random.choice(len(y_te), sample, replace=False)
    ax.scatter(y_te.iloc[idx], y_pred[idx],
               color=BLUE, alpha=0.45, s=16,
               edgecolors=CARD, linewidths=0.3, zorder=3)
    lims = [min(y_te.min(), y_pred.min()), max(y_te.max(), y_pred.max())]
    ax.plot(lims, lims, color=PINK, linewidth=2,
            linestyle="--", label="Perfect fit", zorder=4)
    ax.set_xlabel("Actual engagement")
    ax.set_ylabel("Predicted engagement")
    ax.set_title("Linear regression — actual vs predicted", pad=8)
    ax.legend(); ax.grid(True, alpha=0.4)
    fig.tight_layout(pad=1)
    st.pyplot(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("<hr style='border:none;border-top:2px solid #E8EEF3;margin:1.8rem 0;'>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════
#  CLASSIFICATION
# ══════════════════════════════════════════════════════════
section_header("robot", "Classification Models", "ML", PURPLE)

y_class = (y > y.mean()).astype(int)
Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(
    X_scaled, y_class, test_size=0.2, random_state=42
)

model_defs = {
    "Logistic Regression": (LogisticRegression(max_iter=1000), BLUE),
    "Decision Tree":       (DecisionTreeClassifier(random_state=42), GREEN),
    "Random Forest":       (RandomForestClassifier(n_estimators=100, random_state=42), PURPLE),
}

results = {}
for name, (mdl, col) in model_defs.items():
    mdl.fit(Xc_tr, yc_tr)
    results[name] = (accuracy_score(yc_te, mdl.predict(Xc_te)), col)

c1, c2 = st.columns([3, 2], gap="medium")

with c1:
    st.markdown("<div style='margin-top:0.2rem;'>", unsafe_allow_html=True)
    for name, (acc, col) in results.items():
        model_score_bar(name, acc, col)
    st.markdown("</div>", unsafe_allow_html=True)

with c2:
    st.markdown(f'<div class="chart-card"><div class="chart-title">{svg_icon("users",T2,14)} &nbsp; Class balance</div>', unsafe_allow_html=True)
    class_counts = y_class.value_counts()
    fig, ax = clean_fig((4.5, 3.5))
    wedges, texts, autotexts = ax.pie(
        class_counts.values,
        labels=["Low engagement", "High engagement"],
        autopct="%1.1f%%",
        colors=[T3, BLUE],
        startangle=90,
        wedgeprops={"edgecolor": CARD, "linewidth": 2.5},
        pctdistance=0.72,
    )
    for t in texts:     t.set_fontsize(9);  t.set_color(T1)
    for t in autotexts: t.set_fontsize(9);  t.set_color("white"); t.set_fontweight("bold")
    ax.set_title("High vs low engagement split", pad=8)
    fig.tight_layout(pad=1)
    st.pyplot(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

best_name = max(results, key=lambda k: results[k][0])
best_acc  = results[best_name][0]
st.markdown(f"""
<div style="display:flex;align-items:center;gap:12px;padding:14px 18px;
            background:#E6F9F2;border:1.5px solid #A7E9CC;border-radius:12px;margin-top:0.5rem;">
  {icon("star",GREEN,18)}
  <span style="font-size:14px;color:{T1};">
    Best model: <strong>{best_name}</strong> with accuracy
    <strong style="color:{GREEN};">{best_acc:.1%}</strong>
  </span>
</div>""", unsafe_allow_html=True)

st.markdown("<hr style='border:none;border-top:2px solid #E8EEF3;margin:1.8rem 0;'>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════
#  KEY INSIGHTS
# ══════════════════════════════════════════════════════════
section_header("pin", "Key Insights", "Auto-generated", BLUE)

if "day" in df.columns and has_eng:
    best_day = safe_idxmax(df.groupby("day")["engagement"].mean())
    if best_day:
        insight_row("clock", "Best Posting Day", best_day, "#E8F5FE", BLUE)

if "hour" in df.columns and has_eng:
    best_hour = safe_idxmax(df.groupby("hour")["engagement"].mean())
    if best_hour is not None:
        insight_row("clock", "Best Posting Hour", f"{int(best_hour):02d}:00", "#E6F9F2", GREEN)

if "sentiment_label" in df.columns and has_eng:
    sent_s    = df.groupby("sentiment_label")["engagement"].mean()
    best_sent = safe_idxmax(sent_s)
    if best_sent:
        insight_row("star", "Best Performing Sentiment", best_sent, "#FEF6E0", AMBER)

if has_eng:
    top_avg = df.nlargest(10, "engagement")["engagement"].mean()
    insight_row("trending", "Top-10 Posts Avg Engagement", fmt_num(top_avg), "#EFE8FE", PURPLE)
    insight_row("heart", "Overall Avg Engagement", fmt_num(df["engagement"].mean()), "#FDE8EF", PINK)

# ── Footer ───────────────────────────────────────────────
st.markdown(f"""
<div style="text-align:center; padding:2.5rem 0 1rem; color:{T2};
            font-size:12px; letter-spacing:0.5px; font-weight:500;">
  <span style="display:inline-flex;align-items:center;gap:8px;">
    {icon("pulse", T3, 14)}
    SocialPulse Analytics &nbsp;·&nbsp; Built with Streamlit &amp; scikit-learn &nbsp;·&nbsp; v2.0
  </span>
</div>
""", unsafe_allow_html=True)