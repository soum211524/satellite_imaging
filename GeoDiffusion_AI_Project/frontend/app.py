"""GeoDiffusion AI - GIS dashboard (SDS 4.7). Run:  streamlit run frontend/app.py"""
import base64
import json
import os
import time

import folium
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components
from streamlit_folium import st_folium

import sys
sys.path.insert(0, os.path.dirname(__file__))
from style import CSS, INFRARED, INK, WATER, stage_index, tracker  # noqa: E402

API = os.getenv("API_URL", "http://127.0.0.1:8000")
st.set_page_config(page_title="GeoDiffusion AI", page_icon="🛰️", layout="wide")

st.markdown(CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------- helpers
@st.cache_data(show_spinner=False, ttl=600)
def fetch_bytes(path: str) -> bytes:
    r = requests.get(API + path, timeout=60)
    r.raise_for_status()
    return r.content


def data_url(path: str) -> str:
    return "data:image/png;base64," + base64.b64encode(fetch_bytes(path)).decode()


def api_ok() -> bool:
    try:
        return requests.get(API + "/health", timeout=3).ok
    except requests.RequestException:
        return False


def before_after(left_path, right_path, left_label="Raw", right_label="Enhanced", height=520):
    a, b = data_url(left_path), data_url(right_path)
    components.html(f"""
    <style>
      .ba {{ position:relative; height:{height}px; border-radius:6px; overflow:hidden; background:#14213D; }}
      .ba img {{ position:absolute; inset:0; width:100%; height:100%; object-fit:contain; }}
      .ba .top {{ clip-path: inset(0 50% 0 0); }}
      .ba .bar {{ position:absolute; top:0; bottom:0; left:50%; width:2px; background:#fff; box-shadow:0 0 6px #000; pointer-events:none; }}
      .ba .tag {{ position:absolute; top:10px; color:#fff; background:#14213Dcc; padding:3px 9px; border-radius:3px; font:13px 'IBM Plex Sans',sans-serif; }}
      input[type=range] {{ width:100%; accent-color:#B3202E; margin-top:8px; }}
    </style>
    <div class="ba" id="ba">
      <img src="{b}" alt="{right_label}">
      <img src="{a}" class="top" id="top" alt="{left_label}">
      <div class="bar" id="bar"></div>
      <span class="tag" style="left:10px">{left_label}</span>
      <span class="tag" style="right:10px">{right_label}</span>
    </div>
    <input type="range" min="0" max="100" value="50" id="sl" aria-label="Drag to compare {left_label} and {right_label}">
    <script>
      const top_=document.getElementById('top'), bar=document.getElementById('bar');
      document.getElementById('sl').oninput=e=>{{ const v=e.target.value; top_.style.clipPath='inset(0 '+(100-v)+'% 0 0)'; bar.style.left=v+'%'; }};
    </script>""", height=height + 40)


def flag(v):
    return '<span class="flag bad">flagged</span>' if v else '<span class="flag ok">ok</span>'


SAMPLES = os.path.join(os.path.dirname(__file__), "samples")
SAMPLE_INFO = {
    "demo1_hazy_city.png": "Hazy city (dehaze)",
    "demo2_noisy_city.png": "Noisy city (denoise)",
    "demo3_lowres_village.png": "Low-resolution village (super-resolution)",
    "demo4_clean_village.png": "Clean village (no repair needed)",
}


def upload_bytes(name: str, data: bytes):
    r = requests.post(API + "/api/v1/upload", files={"file": (name, data)}, timeout=300)
    r.raise_for_status()
    return r.json()


def run_and_wait(scene_id: str, body: dict, on_progress=None):
    run_id = requests.post(f"{API}/api/v1/process/{scene_id}", json=body, timeout=30).json()["run_id"]
    while True:
        s_ = requests.get(f"{API}/api/v1/status/{run_id}", timeout=10).json()
        if on_progress:
            on_progress(s_.get("progress") or s_["status"])
        if s_["status"] in ("completed", "failed"):
            break
        time.sleep(1.5)
    if s_["status"] == "failed":
        raise RuntimeError(s_.get("error") or "run failed")
    return requests.get(f"{API}/api/v1/result/{run_id}", timeout=30).json()


def png_array(path: str):
    import numpy as np
    from PIL import Image
    import io as _io
    return np.asarray(Image.open(_io.BytesIO(fetch_bytes(path))).convert("RGB"))


def clean_reference(filename: str):
    """Clean original of a built-in sample, if the image is one (for PSNR/SSIM)."""
    import numpy as np
    from PIL import Image
    p = os.path.join(SAMPLES, "clean", os.path.basename(filename))
    return np.asarray(Image.open(p).convert("RGB")) if os.path.exists(p) else None


def scores(img, ref):
    import numpy as np
    from skimage.metrics import structural_similarity
    if ref is None or img.shape != ref.shape:
        return None
    mse = np.mean((img.astype(float) - ref.astype(float)) ** 2)
    return (10 * np.log10(255 ** 2 / mse) if mse else 99.0, structural_similarity(img, ref, channel_axis=2, data_range=255))


# ----------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown('<div class="side-brand">GeoDiffusion AI</div><div class="side-sub">Restore satellite images, then map what changed</div>', unsafe_allow_html=True)
    if api_ok():
        st.markdown('<span class="api-chip"><span class="api-dot"></span>Backend connected</span>', unsafe_allow_html=True)
    else:
        st.error(f"The backend at {API} is not answering. Start it with START_APP.bat, then refresh this page.")
        st.stop()
    st.markdown("#### Settings")
    method = st.radio("Restoration method", ["diffusion", "classical"], horizontal=True,
                      help="diffusion = pretrained latent-diffusion 4x SR model; classical = OpenCV baseline")
    branch = st.selectbox("Restoration branch", ["auto", "denoise", "deblur", "dehaze", "super_resolution", "none"],
                          help="auto = chosen by the quality-assessment module")
    run_seg = st.checkbox("Land-cover segmentation (SegFormer)", True)
    run_sam = st.checkbox("Buildings & roads (SAM 2)", True, disabled=not run_seg)
    st.divider()
    scenes = requests.get(API + "/api/v1/scenes", timeout=10).json()
    st.caption(f"{len(scenes)} image(s) uploaded so far")

st.markdown('''<div class="hero"><h1>GeoDiffusion AI</h1>
<p>Upload a hazy, noisy or low-resolution satellite image. The system cleans it with a diffusion model,
maps land cover, outlines buildings and roads, and tells you what changed between two dates.</p>
<span class="coords">26.85&deg; N, 75.66&deg; E &middot; Jaipur</span></div>''', unsafe_allow_html=True)

tab_up, tab_q, tab_ba, tab_cmp, tab_map, tab_cd, tab_eval, tab_rep, tab_hist = st.tabs(
    ["Upload & run", "Image quality", "Before / after", "Compare methods", "Map", "Change over time", "Evaluation",
     "Report & export", "History"])

# ----------------------------------------------------------------- upload + process
with tab_up:
    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.subheader("Upload an image")
        up = st.file_uploader("GeoTIFF (Sentinel-2 / Landsat / any) or PNG/JPG", type=["tif", "tiff", "png", "jpg", "jpeg"])
        if up and st.button("Upload", type="primary"):
            r = requests.post(API + "/api/v1/upload", files={"file": (up.name, up.getvalue())}, timeout=300)
            if r.ok:
                st.session_state["scene"] = r.json()
                st.success(f"Uploaded {up.name}")
            else:
                st.error(r.text)
        st.markdown("**Or try a sample image**")
        sc1, sc2 = st.columns([3, 1])
        sample = sc1.selectbox("Sample image", list(SAMPLE_INFO), format_func=SAMPLE_INFO.get, label_visibility="collapsed")
        if sc2.button("Use sample"):
            with open(os.path.join(SAMPLES, sample), "rb") as f:
                st.session_state["scene"] = upload_bytes(sample, f.read())
            st.session_state.pop("result", None)
            st.rerun()
        if scenes:
            labels = {f"{s['filename']} · {s['width']}×{s['height']} · {s['bands']} band(s) · {s['scene_id']}": s for s in scenes}
            pick = st.selectbox("…or choose an existing scene", list(labels))
            if st.button("Use this scene"):
                st.session_state["scene"] = labels[pick]
    with c2:
        scene = st.session_state.get("scene")
        st.subheader("Image details")
        if scene:
            b = scene.get("bounds")
            rows = [("File", scene["filename"]), ("Type", {"sentinel-2": "Sentinel-2 multispectral", "geotiff": "GeoTIFF", "image": "Plain image (no location)"}.get(scene["source"], scene["source"])),
                    ("Size", f'{scene["width"]} \u00d7 {scene["height"]} px, {scene["bands"]} band(s)'),
                    ("Coordinate system", scene["crs"] or "None"), ("Date", scene["acquisition_date"] or "Unknown"),
                    ("Location", f"{(b[1] + b[3]) / 2:.4f}\u00b0 N, {(b[0] + b[2]) / 2:.4f}\u00b0 E" if b else "Not georeferenced")]
            st.markdown('<div class="meta">' + "".join(f'<div class="k">{k}</div><div class="v">{v}</div>' for k, v in rows) + "</div>", unsafe_allow_html=True)
        else:
            st.markdown('<div class="empty">No image selected yet. Upload a GeoTIFF, PNG or JPG on the left.</div>', unsafe_allow_html=True)
    if scene:
        st.subheader("Run the pipeline")
        if method == "diffusion":
            st.caption("With diffusion on a laptop CPU, expect about a minute per 512×512 image. Large images are split into tiles automatically.")
        track = st.empty()
        track.markdown(tracker(-1, finished=bool(st.session_state.get("result"))), unsafe_allow_html=True)
        if st.button("Run pipeline", type="primary"):
            body = {"method": method, "restoration": branch, "run_segmentation": run_seg, "run_sam2": run_sam and run_seg}
            run_id = requests.post(f"{API}/api/v1/process/{scene['scene_id']}", json=body, timeout=30).json()["run_id"]
            box = st.empty()
            while True:
                s = requests.get(f"{API}/api/v1/status/{run_id}", timeout=10).json()
                msg = s.get("progress") or s["status"]
                track.markdown(tracker(stage_index(msg), finished=s["status"] == "completed"), unsafe_allow_html=True)
                box.caption(f"Now: {msg}")
                if s["status"] in ("completed", "failed"):
                    break
                time.sleep(1.5)
            if s["status"] == "failed":
                box.error("The run stopped with an error. Details: " + (s.get("error") or "")[:600])
            else:
                box.success("Done. Open the other tabs to see the results.")
                st.session_state["result"] = requests.get(f"{API}/api/v1/result/{run_id}", timeout=30).json()

res = st.session_state.get("result")


def need_result():
    st.markdown('<div class="empty">Nothing to show yet. Run the pipeline on an image in the Upload &amp; run tab.</div>', unsafe_allow_html=True)


# ----------------------------------------------------------------- quality
with tab_q:
    if not res:
        need_result()
    else:
        q = res["quality"]
        cols = st.columns(5)
        cols[0].metric("Blur (Laplacian var.)", q["blur_score"])
        cols[1].metric("Noise σ estimate", q["noise_score"])
        cols[2].metric("Haze (dark channel)", q["haze_score"])
        cols[3].metric("Cloud fraction", f"{100 * q['cloud_score']:.1f} %")
        cols[4].metric("High-freq. ratio", q["hf_ratio"])
        st.markdown(" · ".join(f"**{k.replace('_flag', '')}**: {flag(q[k])}" for k in
                               ("blur_flag", "noise_flag", "haze_flag", "cloud_flag", "lowres_flag")), unsafe_allow_html=True)
        st.success(f"Routed to restoration branch: **{q['branch']}**  →  used: **{res['restoration']['branch']}** "
                   f"with **{res['restoration']['method']}** ({res['restoration']['seconds']} s)")

# ----------------------------------------------------------------- before / after
with tab_ba:
    if not res:
        need_result()
    else:
        u = res["urls"]
        st.subheader("Original and restored image")
        before_after(u["raw"], u["enhanced"], "Raw", f"Enhanced ({res['restoration']['method']})")
        if "landcover" in u:
            st.subheader("Land cover from each image")
            lc = res["land_cover"]
            st.caption(f"Model: {lc['model']} — pixel agreement between the two maps: {100 * lc['raw_vs_enhanced_agreement']:.1f} %")
            st.markdown('<div class="legend">' + "".join(f'<span><i style="background:rgb{c}"></i>{n}</span>' for n, c in [
                ("Background", (200, 200, 200)), ("Building", (220, 40, 40)), ("Road", (250, 210, 60)), ("Water", (40, 110, 230)),
                ("Barren", (160, 110, 60)), ("Forest", (20, 130, 50)), ("Agriculture", (150, 220, 90))]) + "</div>", unsafe_allow_html=True)
            before_after(u["landcover_raw"], u["landcover"], "Land cover (raw)", "Land cover (enhanced)", 420)
            df = pd.DataFrame({"raw": lc["fractions_raw"], "enhanced": lc["fractions"]}) * 100
            st.bar_chart(df, height=260, y_label="% of scene")
        if "infrastructure" in u:
            st.subheader("Buildings and roads")
            st.markdown('<div class="legend"><span><i style="background:#E62828"></i>Building</span><span><i style="background:#FFD700"></i>Road</span></div>', unsafe_allow_html=True)
            inf = res["infrastructure"]
            c = st.columns(3)
            c[0].metric("Building objects", inf.get("building_objects"))
            c[1].metric("Road segments", inf.get("road_objects"))
            c[2].metric("Built-up share", f"{100 * inf.get('building_fraction', 0):.1f} %")
            st.image(fetch_bytes(u["infrastructure"]), width="stretch")

# ----------------------------------------------------------------- compare methods
with tab_cmp:
    scene = st.session_state.get("scene")
    st.subheader("Classical and diffusion on the same image")
    if not scene:
        st.markdown('<div class="empty">Choose an image in the Upload &amp; run tab first. The built-in samples work best, because their clean originals are known.</div>', unsafe_allow_html=True)
    else:
        st.caption(f"Image: {scene['filename']}. Only the repair step runs here, so it is quicker than the full pipeline.")
        if st.button("Run both methods", type="primary"):
            out = {}
            with st.status("Repairing with both methods", expanded=True) as stt:
                for m in ("classical", "diffusion"):
                    stt.write(f"Running {m}...")
                    out[m] = run_and_wait(scene["scene_id"], {"method": m, "restoration": branch, "run_segmentation": False, "run_sam2": False})
                stt.update(label="Both methods finished", state="complete")
            st.session_state["compare"] = {"scene": scene, **out}
        cmpres = st.session_state.get("compare")
        if cmpres and cmpres["scene"]["scene_id"] == scene["scene_id"]:
            ref = clean_reference(scene["filename"])
            raw = png_array(cmpres["classical"]["urls"]["raw"])
            cols = st.columns(3 if ref is None else 4)
            panels = [("Input", raw, None)] + [(m.capitalize(), png_array(cmpres[m]["urls"]["enhanced"]), cmpres[m]["restoration"]["seconds"]) for m in ("classical", "diffusion")]
            if ref is not None:
                panels.append(("Clean original", ref, None))
            for col, (title, img, secs) in zip(cols, panels):
                col.image(img, caption=title, width="stretch")
                sc_ = scores(img, ref) if title not in ("Clean original",) else None
                if sc_:
                    col.metric("PSNR / SSIM", f"{sc_[0]:.1f} dB / {sc_[1]:.3f}")
                if secs is not None:
                    col.caption(f"{secs} s")
            if ref is None:
                st.caption("PSNR and SSIM need a clean reference, so they are shown only for the built-in samples.")

    st.divider()
    st.subheader("Test all four kinds of damage")
    st.caption("Takes one clean sample, damages it four ways, repairs each one and scores it against the clean image.")
    t1, t2 = st.columns([3, 1])
    clean_pick = t1.selectbox("Clean image", sorted(os.listdir(os.path.join(SAMPLES, "clean"))), format_func=lambda f: SAMPLE_INFO.get(f, f).split(" (")[0])
    with_diff = t2.checkbox("Include diffusion", value=False, help="About 1 minute per image on a laptop CPU")
    if st.button("Run the four tests"):
        import io as _io
        import numpy as np
        from PIL import Image
        sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
        from backend.app.services.degrade import degrade
        clean = np.asarray(Image.open(os.path.join(SAMPLES, "clean", clean_pick)).convert("RGB"))
        rows, thumbs = [], []
        methods = ["classical"] + (["diffusion"] if with_diff else [])
        with st.status("Running the four tests", expanded=True) as stt:
            for kind, br in (("noise", "denoise"), ("blur", "deblur"), ("haze", "dehaze"), ("lowres", "super_resolution")):
                deg = degrade(clean, kind, seed=3)
                b_ = _io.BytesIO()
                Image.fromarray(deg).save(b_, format="PNG")
                sc_ = upload_bytes(f"test_{kind}_{clean_pick}", b_.getvalue())
                p0 = scores(deg, clean)
                row = {"Damage": kind, "Damaged PSNR": round(p0[0], 2), "Damaged SSIM": round(p0[1], 3)}
                th = [deg]
                for m in methods:
                    stt.write(f"{kind}: {m}")
                    r_ = run_and_wait(sc_["scene_id"], {"method": m, "restoration": br, "run_segmentation": False, "run_sam2": False})
                    img = png_array(r_["urls"]["enhanced"])
                    p = scores(img, clean)
                    row[f"{m.capitalize()} PSNR"], row[f"{m.capitalize()} SSIM"] = round(p[0], 2), round(p[1], 3)
                    th.append(img)
                rows.append(row)
                thumbs.append((kind, th))
            stt.update(label="All four tests finished", state="complete")
        st.session_state["four"] = (rows, thumbs, methods)
    if st.session_state.get("four"):
        rows, thumbs, methods = st.session_state["four"]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        for kind, th in thumbs:
            cols = st.columns(len(th))
            for col, img, title in zip(cols, th, ["Damaged"] + [m.capitalize() for m in methods]):
                col.image(img, caption=f"{kind}: {title}", width="stretch")

# ----------------------------------------------------------------- history
with tab_hist:
    st.subheader("Earlier runs")
    hist = requests.get(API + "/api/v1/runs", timeout=10).json()
    if not hist:
        st.markdown('<div class="empty">No runs yet. Results appear here after you run the pipeline.</div>', unsafe_allow_html=True)
    else:
        dfh = pd.DataFrame(hist).reindex(columns=["created_at", "filename", "restoration", "branch", "status", "seconds", "run_id"])
        if dfh["filename"].isna().all():
            names = {s_["scene_id"]: s_["filename"] for s_ in scenes}
            dfh["filename"] = [names.get(h.get("scene_id"), "") for h in hist]
            for h in hist:
                h.setdefault("filename", names.get(h.get("scene_id"), ""))
        from datetime import datetime as _dt
        dfh["created_at"] = (pd.to_datetime(dfh["created_at"]).dt.tz_localize("UTC")
                             .dt.tz_convert(_dt.now().astimezone().tzinfo).dt.strftime("%d %b %H:%M:%S"))
        dfh.columns = ["Time", "Image", "Method", "Branch", "Status", "Seconds", "Run ID"]
        st.dataframe(dfh, hide_index=True, width="stretch")
        done = [h for h in hist if h["status"] == "completed"]
        if done:
            opts = {f'{h["created_at"]}  {h["filename"]}  ({h["restoration"]})': h for h in done}
            pick = st.selectbox("Open a finished run", list(opts))
            if st.button("Open run"):
                h = opts[pick]
                st.session_state["result"] = requests.get(f"{API}/api/v1/result/{h['run_id']}", timeout=30).json()
                st.session_state["scene"] = next((s_ for s_ in scenes if s_["scene_id"] == h["scene_id"]), st.session_state.get("scene"))
                st.success("Run opened. The Image quality, Before / after and Report tabs now show it.")

# ----------------------------------------------------------------- map
with tab_map:
    if not res:
        need_result()
    else:
        lay = requests.get(f"{API}/api/v1/layers/{res['run_id']}", timeout=20).json()
        if not lay["georeferenced"] or not lay["bounds"]:
            st.warning("This image has no georeferencing, so it cannot be placed on the map. Upload a GeoTIFF to use the map view.")
        else:
            w, s_, e, n = lay["bounds"]
            m = folium.Map(location=[(s_ + n) / 2, (w + e) / 2], zoom_start=13, tiles=None, control_scale=True)
            folium.TileLayer("OpenStreetMap", name="OpenStreetMap").add_to(m)
            folium.TileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                             attr="Esri World Imagery", name="Esri imagery").add_to(m)
            show = {"enhanced": True}
            for name, path in lay["raster_layers"].items():
                folium.raster_layers.ImageOverlay(data_url(path), bounds=[[s_, w], [n, e]], name=name.replace("_", " "),
                                                  opacity=0.75 if "landcover" in name or "infra" in name else 1.0,
                                                  show=show.get(name, False)).add_to(m)
            colors = {"building": "#dc2828", "road": "#fad23c", "water": "#286ee6", "forest": "#148232",
                      "agriculture": "#96dc5a", "barren": "#a06e3c"}
            for name, path in lay["vector_layers"].items():
                gj = json.loads(fetch_bytes(path))
                folium.GeoJson(gj, name=name.replace("_geojson", " (vector)"), show=False,
                               style_function=lambda f: {"color": colors.get(f["properties"]["class"], "#555"), "weight": 1, "fillOpacity": 0.35},
                               tooltip=folium.GeoJsonTooltip(["class", "area_map_units"])).add_to(m)
            folium.Rectangle([[s_, w], [n, e]], color="#ff00aa", fill=False, tooltip="scene footprint").add_to(m)
            folium.LayerControl(collapsed=False).add_to(m)
            st_folium(m, height=620, use_container_width=True, returned_objects=[])
            st.caption("Toggle raster and vector layers with the control at the top right.")

# ----------------------------------------------------------------- change detection
with tab_cd:
    st.subheader("Compare two dates of the same place")
    if len(scenes) < 2:
        st.markdown('<div class="empty">Upload two images of the same place taken on different dates, for example data/sentinel/jaipur_2019.tif and jaipur_2025.tif.</div>', unsafe_allow_html=True)
    else:
        labels = {f"{s['filename']} ({s.get('acquisition_date') or 'no date'}) · {s['scene_id']}": s["scene_id"] for s in scenes}
        keys = list(labels)
        a = st.selectbox("Earlier date", keys, index=min(1, len(keys) - 1))
        b = st.selectbox("Later date", keys, index=0)
        if st.button("Detect changes", type="primary"):
            with st.spinner("Co-registering and comparing…"):
                r = requests.post(API + "/api/v1/change-detection", json={"scene_a_id": labels[a], "scene_b_id": labels[b]}, timeout=900)
            if r.ok:
                st.session_state["change"] = r.json()
            else:
                st.error(r.text)
        ch = st.session_state.get("change")
        if ch:
            st.caption(f"Method: {ch['method']}")
            sm = ch["summary"]
            c = st.columns(4)
            for col, key, label in zip(c, ["vegetation_loss", "water_gain_flood", "urban_growth"],
                                       ["🌳 Vegetation loss", "🌊 Water gain / flood", "🏙️ Urban growth"]):
                v = sm[key]
                col.metric(label, f"{v.get('hectares', '')} ha" if "hectares" in v else f"{100 * v['fraction']:.2f} %",
                           f"{100 * v['fraction']:.2f} % of area", delta_color="off")
            c[3].metric("Co-registration shift (px)", str(sm["coregistration"]["shift_px"]))
            before_after(ch["urls"]["date_a"], ch["urls"]["date_b_aligned"], "Earlier", "Later (aligned)", 420)
            i1, i2 = st.columns(2)
            i1.image(fetch_bytes(ch["urls"]["change_map"]), caption="Change map — orange: vegetation loss, blue: water gain, red: urban growth", width="stretch")
            i2.image(fetch_bytes(ch["urls"]["change_heatmap"]), caption="Pixel-difference heat map", width="stretch")
            with st.expander("AI-generated change report", expanded=True):
                st.markdown(ch["report"])

# ----------------------------------------------------------------- evaluation
with tab_eval:
    st.subheader("Does restoring the image give a better map?")
    r = requests.get(API + "/api/v1/evaluation", timeout=20)
    if not r.ok:
        st.markdown('<div class="empty">No experiment results yet. Run SETUP_AND_RUN.bat once, then refresh this page.</div>', unsafe_allow_html=True)
    else:
        ev = r.json()
        st.caption(f"{ev['n_images']} LoveDA test images · SegFormer: {ev['segformer_model']} · diffusion: {ev['diffusion']['model']} "
                   f"({ev['diffusion']['steps']} steps)")
        rows = []
        for cond, v in ev["conditions"].items():
            d, _, m = cond.partition("/")
            rows.append({"degradation": d if m else "—", "input": m or "clean", "mIoU": v["segformer"]["miou"],
                         "mIoU + SAM2": v.get("segformer_sam2", {}).get("miou"),
                         "building F1": v["segformer"]["building"]["f1"], "road F1": v["segformer"]["road"]["f1"],
                         "PSNR": v.get("psnr"), "SSIM": v.get("ssim"), "restore s": v.get("restore_s")})
        df = pd.DataFrame(rows)
        st.dataframe(df, hide_index=True, width="stretch")
        piv = df[df["input"] != "clean"].pivot(index="degradation", columns="input", values="mIoU")
        st.bar_chart(piv, height=300, y_label="mIoU", stack=False)
        st.markdown("**Quality-assessment routing accuracy**")
        st.dataframe(pd.DataFrame(ev["routing"]).T, width="stretch")

# ----------------------------------------------------------------- report + export
with tab_rep:
    if not res:
        need_result()
    else:
        st.caption(f"Written by: {res.get('report_provider')}")
        st.markdown(res["report"])
        st.divider()
        st.subheader("Export")
        c = st.columns(4)
        c[0].download_button("All outputs (.zip)", fetch_bytes(f"/api/v1/export/{res['run_id']}"),
                             f"geodiffusion_{res['run_id']}.zip", "application/zip")
        u = res["urls"]
        if "enhanced_tif" in u:
            c[1].download_button("Enhanced GeoTIFF", fetch_bytes(u["enhanced_tif"]), "enhanced.tif")
        if "landcover_geojson" in u:
            c[2].download_button("Land cover GeoJSON", fetch_bytes(u["landcover_geojson"]), "landcover.geojson")
        c[3].download_button("Report (.md)", res["report"].encode(), "report.md")
        try:
            st.download_button("Download PDF report", fetch_bytes(f"/api/v1/report/{res['run_id']}/pdf"),
                               f"geodiffusion_report_{res['run_id']}.pdf", "application/pdf", type="primary")
        except Exception as exc:
            st.caption(f"PDF not available: {exc}")

st.markdown('<div class="foot">GeoDiffusion AI, AI400M Minor Project MO-2026, BIT Mesra Jaipur Campus. Harsh Chaturvedi, Soumyadip Manna, Krishnanshu Yadav. Mentor: Mr. Binay Kumar Singh.</div>', unsafe_allow_html=True)
