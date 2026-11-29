"""Visual identity for the GeoDiffusion dashboard.

Palette is taken from how satellite imagery is actually displayed: a cool survey-sheet
ground, ink-navy text, infrared red (vegetation in a false-colour composite) as the accent,
and water teal as the secondary colour.
"""
INK = "#14213D"
SHEET = "#EEF3F2"
PAPER = "#FBFCFC"
INFRARED = "#B3202E"
WATER = "#1F7A8C"
CONTOUR = "#C9D6D3"

# faint topographic contour lines (hand-made SVG paths, tiled in the hero)
CONTOURS_SVG = (
    "data:image/svg+xml;utf8,"
    "<svg xmlns='http://www.w3.org/2000/svg' width='640' height='220' viewBox='0 0 640 220'>"
    "<g fill='none' stroke='%23C9D6D3' stroke-width='1.1'>"
    "<path d='M-20 160 C 80 120 140 190 240 150 S 420 80 520 120 S 640 170 680 140'/>"
    "<path d='M-20 135 C 90 95 150 165 250 125 S 420 55 520 95 S 640 145 680 115'/>"
    "<path d='M-20 110 C 100 70 160 140 260 100 S 430 30 525 70 S 640 120 680 90'/>"
    "<path d='M-20 85 C 110 45 170 115 270 75 S 440 5 530 45 S 640 95 680 65'/>"
    "<path d='M-20 185 C 70 145 130 215 230 175 S 410 105 515 145 S 640 195 680 165'/>"
    "<ellipse cx='455' cy='60' rx='38' ry='16'/><ellipse cx='455' cy='60' rx='18' ry='7'/>"
    "</g></svg>"
)

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@112,600;125,700;125,800&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

html, body, [class*="css"], .stMarkdown, .stText, p, li, label, input, textarea, button {{
  font-family: 'IBM Plex Sans', system-ui, sans-serif;
}}
h1, h2, h3, h4 {{
  font-family: 'Archivo', 'IBM Plex Sans', sans-serif !important;
  font-stretch: 125%;
  color: {INK};
  letter-spacing: -0.01em;
}}
h2 {{ font-size: 1.35rem !important; font-weight: 700 !important; }}
h3 {{ font-size: 1.08rem !important; font-weight: 700 !important; }}
.stApp {{ background: {SHEET}; }}
.block-container {{ padding-top: 4.2rem; max-width: 1240px; }}
header[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stAppDeployButton"], [data-testid="stMainMenu"], [data-testid="stDecoration"], #MainMenu {{ display: none !important; }}
section[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] * {{ color: {INK} !important; -webkit-text-fill-color: {INK} !important; opacity: 1 !important; }}

/* sidebar: ink panel */
section[data-testid="stSidebar"] > div {{ background: {INK}; }}
section[data-testid="stSidebar"] * {{ color: #E6ECEF !important; }}
section[data-testid="stSidebar"] div[data-baseweb="select"] > div,
section[data-testid="stSidebar"] div[data-baseweb="select"] div {{
  background: #1E2D50 !important; border-color: #33466F !important; color: #E6ECEF !important;
}}
section[data-testid="stSidebar"] div[data-baseweb="select"] svg {{ fill: #E6ECEF; }}
section[data-testid="stSidebar"] hr {{ border-color: #2C3C63; }}
.side-brand {{ font-family: 'Archivo', sans-serif; font-stretch: 125%; font-weight: 800;
  font-size: 1.15rem; line-height: 1.15; margin: 0.2rem 0 0.15rem; }}
.side-sub {{ font-size: 0.82rem; opacity: 0.75; margin-bottom: 0.9rem; }}
.api-chip {{ display:inline-flex; align-items:center; gap:.45rem; font-size:.8rem;
  padding:.25rem .6rem; border:1px solid #33466F; border-radius: 999px; }}
.api-dot {{ width:.5rem; height:.5rem; border-radius:50%; background:#4FBF8B; }}

/* hero */
.hero {{
  position: relative; overflow: hidden;
  background: {PAPER} url("{CONTOURS_SVG}") repeat-x right center / auto 100%;
  border: 1px solid {CONTOUR}; border-radius: 6px;
  padding: 1.6rem 1.8rem 1.4rem; margin-bottom: 1.1rem;
}}
.hero h1 {{
  font-size: clamp(2rem, 4.4vw, 3.3rem) !important; font-weight: 800 !important;
  line-height: 1.0; margin: 0 0 .55rem; padding: 0 !important; color: {INK};
}}
.hero p {{ max-width: 62ch; color: #3A4A66; font-size: 1.02rem; margin: 0; }}
.hero .coords {{ position:absolute; right:1.2rem; bottom:.7rem; font-size:.75rem; color:#7A8AA0; }}

/* pipeline tracker (the one bold element) */
.track {{ display:grid; grid-template-columns: repeat(6, 1fr); gap: 0; margin: .4rem 0 1rem;
  border:1px solid {CONTOUR}; border-radius:6px; overflow:hidden; background:{PAPER}; }}
.track .st {{ padding:.6rem .7rem; border-right:1px solid {CONTOUR}; position:relative; }}
.track .st:last-child {{ border-right:0; }}
.track .n {{ font-family:'Archivo',sans-serif; font-stretch:125%; font-weight:800; font-size:1.05rem; color:#9AA8B8; }}
.track .l {{ font-size:.82rem; color:#55657E; }}
.track .st.done {{ background:#E3EEEC; }}
.track .st.done .n {{ color:{WATER}; }}
.track .st.now {{ background:{INFRARED}; }}
.track .st.now .n, .track .st.now .l {{ color:#fff; }}
.track .st.now::after {{ content:""; position:absolute; left:0; bottom:0; height:3px; width:100%;
  background:rgba(255,255,255,.7); animation: scan 1.6s linear infinite; transform-origin:left; }}
@keyframes scan {{ from {{ transform:scaleX(0); }} to {{ transform:scaleX(1); }} }}
@media (prefers-reduced-motion: reduce) {{ .track .st.now::after {{ animation:none; }} }}
@media (max-width: 760px) {{ .track {{ grid-template-columns: repeat(3, 1fr); }} }}

/* tabs */
.stTabs [data-baseweb="tab-list"] {{ gap: .2rem; border-bottom: 1px solid {CONTOUR}; }}
.stTabs [data-baseweb="tab"] {{ font-weight: 500; color: #44546E; padding: .55rem .8rem; }}
.stTabs [aria-selected="true"] {{ color: {INK} !important; }}
.stTabs [data-baseweb="tab-highlight"] {{ background: {INFRARED}; height: 3px; }}

/* buttons */
.stButton > button, .stDownloadButton > button {{ border-radius: 4px; font-weight: 600; border:1px solid {INK}; }}
.stButton > button[kind="primary"] {{ background:{INFRARED}; border-color:{INFRARED}; color:#fff; }}
.stButton > button[kind="primary"]:hover {{ background:#951A26; border-color:#951A26; color:#fff; }}
.stButton > button:focus-visible {{ outline: 3px solid {WATER}; outline-offset: 2px; }}

/* metrics as instrument readouts */
div[data-testid="stMetric"] {{ background:{PAPER}; border:1px solid {CONTOUR}; border-left:4px solid {WATER};
  border-radius:4px; padding:.6rem .8rem; }}
div[data-testid="stMetricLabel"] p {{ font-size:.8rem; color:#55657E; }}
div[data-testid="stMetricValue"] {{ font-family:'Archivo',sans-serif; font-stretch:112%; font-size:1.45rem; color:{INK}; }}

.flag {{ display:inline-block; padding:.1rem .55rem; border-radius:999px; font-size:.8rem; font-weight:600; margin-right:.35rem; }}
.flag.bad {{ background:#F6DADD; color:{INFRARED}; }}
.flag.ok {{ background:#DCEDEA; color:#1B5E52; }}
.legend {{ display:flex; flex-wrap:wrap; gap:.4rem .9rem; font-size:.82rem; color:#3A4A66; margin:.3rem 0 .6rem; }}
.legend i {{ display:inline-block; width:.8rem; height:.8rem; border-radius:2px; margin-right:.35rem; vertical-align:-1px; }}
.empty {{ border:1px dashed #A9B9B6; border-radius:6px; padding:1.4rem; color:#44546E; background:{PAPER}; }}
.meta {{ display:grid; grid-template-columns: max-content 1fr; gap:.35rem 1.2rem; background:{PAPER};
  border:1px solid {CONTOUR}; border-radius:6px; padding:.9rem 1.1rem; font-size:.92rem; }}
.meta .k {{ color:#66768E; }} .meta .v {{ color:{INK}; font-weight:500; word-break:break-all; }}
.stTabs .stMarkdown h1 {{ font-size: 1.5rem !important; }}
.stTabs .stMarkdown h2 {{ font-size: 1.12rem !important; }}
.foot {{ margin-top:2rem; padding-top:.8rem; border-top:1px solid {CONTOUR}; font-size:.8rem; color:#66768E; }}
</style>
"""

STAGES = [("Read", "reading"), ("Check quality", "quality"), ("Restore", "restoration"),
          ("Map land cover", "land-cover"), ("Outline buildings", "SAM 2"), ("Write report", "report")]


def tracker(active: int = -1, finished: bool = False) -> str:
    cells = []
    for i, (label, _) in enumerate(STAGES):
        cls = "done" if finished or i < active else ("now" if i == active else "")
        cells.append(f'<div class="st {cls}"><div class="n">{i + 1}</div><div class="l">{label}</div></div>')
    return '<div class="track" role="list" aria-label="Pipeline progress">' + "".join(cells) + "</div>"


def stage_index(msg: str) -> int:
    msg = (msg or "").lower()
    for i, (_, key) in enumerate(STAGES):
        if key.lower() in msg:
            return i
    return 0
