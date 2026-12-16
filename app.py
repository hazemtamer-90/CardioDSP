import json

import streamlit as st
import streamlit.components.v1 as components
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal as scipy_signal

from core.analysis import load_ecg
from core.noise import add_powerline_noise, add_baseline_wander
from core.filters import remove_powerline_noise, remove_baseline_wander
from core.detection import detect_r_peaks, calculate_heart_rate, evaluate_detection
from core.hrv import calculate_hrv
from core.evaluation import calculate_snr, calculate_rmse
from modules.plots import plot_ecg, plot_frequency_spectrum, plot_r_peaks
from core.acquisition.live_ecg import LiveECG


# ============================================================
# UI THEME — CARDIODSP "MONITOR" DESIGN
# ============================================================

st.set_page_config(
    page_title="CardioDSP | ECG Processing Lab",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BG, PANEL, LINE, TEXT, MUTED = "#05090d", "#0b1218", "#1c2a33", "#e9f2f1", "#7f969e"
TRACE, ALERT, AMBER = "#3dfc9e", "#ff5d6c", "#ffc857"

PAGES = {
    "Signal acquisition": ("Signal acquisition", "The loaded MIT-BIH recording and its reference annotations."),
    "Powerline filtering": ("50 Hz powerline noise", "Add narrowband interference, then suppress it with an IIR notch filter."),
    "Baseline correction": ("Baseline wander", "Add low-frequency drift, then remove it with a Butterworth high-pass filter."),
    "Combined pipeline": ("Combined DSP pipeline", "Both noise sources, cleaned by two cascaded filter stages."),
    "R-peak detection": ("R-peak detection", "Locate heartbeats and score them against the MIT-BIH annotations."),
    "HRV analysis": ("Heart rate variability", "How the time between normal beats changes across the recording."),
    "Live ECG": ("Live ECG acquisition", "Acquire ECG samples from the Arduino UNO R3 and AD8232 sensor."),
    "DSP Concepts Lab": ("DSP Concepts & Applications Lab", "Z-Transform, FIR/IIR, DTFT, DFT, convolution, and LTI system analysis using ECG data."),
}

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Sora:wght@400;500;600;700&display=swap');

    .stApp { background: #05090d; color: #e9f2f1; }
    .stApp, .stApp p, .stApp label, .stApp li, .stApp button, .stApp input { font-family: 'Sora', sans-serif; }
    [data-testid="stHeader"] { background: transparent; }
    .block-container { max-width: 1320px; padding: 3.2rem 2.2rem 4rem; }
    h1, h2, h3 { font-family: 'Sora', sans-serif !important; color: #e9f2f1 !important; letter-spacing: -.025em; }
    h2 { font-size: 1.6rem !important; }
    h3 { font-size: 1.02rem !important; font-weight: 600 !important; margin-top: 1.4rem !important; }
    .stApp p, .stApp li { color: #b4c6cb; }

    /* Sidebar + navigation */
    [data-testid="stSidebar"] { background: #080e13; border-right: 1px solid #1c2a33; }
    .brand { display:flex; align-items:center; gap:12px; margin-bottom:22px; }
    .brand-mark { width:42px; height:42px; border-radius:12px; display:grid; place-items:center; background:#0f2a20; border:1px solid #1f5a40; }
    .brand b { display:block; font-size:1.15rem; color:#e9f2f1; }
    .brand small { color:#7f969e; font-size:.74rem; }
    [data-testid="stSidebar"] [role="radiogroup"] { gap: 3px; width: 100%; }
    [data-testid="stSidebar"] [role="radiogroup"] label { width:100%; margin:0; padding:10px 12px; border-radius:10px; border:1px solid transparent; transition: background .15s; }
    [data-testid="stSidebar"] [role="radiogroup"] label:hover { background:#0f1a21; }
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { background:#0f2a20; border-color:#1f5a40; }
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p { color:#3dfc9e; font-weight:600; }
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:focus-visible) { outline:2px solid #3dfc9e; }

    /* Controls */
    div.stButton > button { background:#3dfc9e; border:1px solid #3dfc9e; border-radius:10px; padding:.55rem 1.2rem; transition: .15s; }
    div.stButton > button p { color:#03140c !important; font-weight:700; }
    div.stButton > button:hover { background:#6dffb7; border-color:#6dffb7; }
    div.stButton > button:focus-visible { outline:2px solid #e9f2f1; outline-offset:2px; }
    div[data-baseweb="select"] > div { background:#0b1218; border-color:#26404a; border-radius:10px; color:#e9f2f1; }
    div[data-baseweb="popover"] ul { background:#0b1218; }
    div[data-baseweb="popover"] li { color:#e9f2f1; }

    /* Readouts */
    [data-testid="stMetric"] { background:#0b1218; border:1px solid #1c2a33; border-radius:14px; padding:16px 18px; min-height:108px; }
    [data-testid="stMetricLabel"] p { color:#7f969e !important; font-size:.8rem !important; }
    [data-testid="stMetricValue"] { font-family:'IBM Plex Mono', monospace; font-size:1.65rem !important; color:#e9f2f1 !important; }

    [data-testid="stAlert"] { border-radius:12px; }
    [data-testid="stImage"] img { border-radius:14px; border:1px solid #1c2a33; }
    hr { border-color:#1c2a33 !important; }

    /* Monitor header */
    .monitor { border:1px solid #1c2a33; border-radius:18px; overflow:hidden; background:#070d11; margin-bottom:28px; }
    .monitor-bar { display:flex; justify-content:space-between; flex-wrap:wrap; gap:14px; padding:18px 22px; border-bottom:1px solid #1c2a33; }
    .monitor-title { font-size:1.7rem; font-weight:700; letter-spacing:-.03em; color:#e9f2f1; }
    .monitor-sub { color:#7f969e; font-size:.86rem; }
    .readouts { display:flex; gap:30px; }
    .readout span { display:block; color:#7f969e; font-size:.72rem; }
    .readout b { font-family:'IBM Plex Mono', monospace; font-weight:500; font-size:1.25rem; color:#3dfc9e; }
    .paper { height:170px; background-color:#06100d;
      background-image: linear-gradient(rgba(61,252,158,.13) 1px, transparent 1px), linear-gradient(90deg, rgba(61,252,158,.13) 1px, transparent 1px), linear-gradient(rgba(61,252,158,.05) 1px, transparent 1px), linear-gradient(90deg, rgba(61,252,158,.05) 1px, transparent 1px);
      background-size: 60px 60px, 60px 60px, 12px 12px, 12px 12px; }
    .paper svg { width:100%; height:100%; display:block; }
    .paper polyline { fill:none; stroke:#3dfc9e; stroke-width:1.8; vector-effect:non-scaling-stroke; filter: drop-shadow(0 0 4px rgba(61,252,158,.65)); }
    .reveal { animation: sweep 2.8s linear both; }
    @keyframes sweep { from { clip-path: inset(0 100% 0 0); } to { clip-path: inset(0 0 0 0); } }
    @media (prefers-reduced-motion: reduce) { .reveal { animation:none; } }
    .page-head { margin: 0 0 18px; }
    .page-head h2 { margin:0 !important; padding:0 !important; }
    .page-head p { margin:6px 0 0; color:#7f969e; }
    @media (max-width: 760px) { .block-container { padding:3rem 1rem; } .readouts { gap:18px; } .paper { height:120px; } }
    /* Premium layer */
    .stApp { background: radial-gradient(900px 500px at 85% -5%, rgba(53,217,255,.12), transparent 60%), radial-gradient(800px 500px at 15% 0%, rgba(61,252,158,.11), transparent 60%), #05090d; }
    [data-testid="stMetric"] { background: linear-gradient(160deg, rgba(22,40,48,.85), rgba(8,15,20,.9)); box-shadow: inset 0 1px 0 rgba(255,255,255,.05), 0 14px 34px rgba(0,0,0,.35); transition: transform .2s, border-color .2s, box-shadow .2s; }
    [data-testid="stMetric"]:hover { transform: translateY(-4px); border-color:#3dfc9e; box-shadow: 0 16px 40px rgba(61,252,158,.18); }
    [data-testid="stMetricValue"] { color:#fff !important; text-shadow: 0 0 22px rgba(61,252,158,.45); }
    div.stButton > button { background: linear-gradient(100deg,#3dfc9e,#35d9ff); border:0; box-shadow: 0 0 24px rgba(61,252,158,.3); }
    div.stButton > button:hover { background: linear-gradient(100deg,#6dffb7,#7ae6ff); transform: translateY(-2px); box-shadow: 0 0 36px rgba(53,217,255,.5); }
    .flow { display:flex; align-items:center; flex-wrap:wrap; row-gap:10px; margin: 0 0 26px; }
    .flow span { padding:9px 16px; border-radius:99px; border:1px solid #1f5a40; background:rgba(15,42,32,.7); color:#d8fff0; font-size:.8rem; font-weight:600; }
    .flow i { flex:1; min-width:18px; max-width:80px; height:2px; background: linear-gradient(90deg, transparent, #3dfc9e, transparent) 0 0 / 40px 2px repeat-x, #17302b; animation: flow 1s linear infinite; }
    [data-testid="stMetric"], [data-testid="stImage"] { animation: rise .6s ease-out; }
    @keyframes rise { from { opacity:0; translate:0 18px; } to { opacity:1; translate:0 0; } }
    @media (prefers-reduced-motion: reduce) { [data-testid="stMetric"], [data-testid="stImage"] { animation:none; } }
    @keyframes flow { to { background-position: 40px 0, 0 0; } }
    @media (prefers-reduced-motion: reduce) { .flow i { animation:none; } [data-testid="stMetric"], div.stButton > button { transition:none; } }
    </style>
    """,
    unsafe_allow_html=True,
)


def style_figure(fig):
    """Re-colour a Matplotlib figure for the dark theme (data is unchanged)."""
    fig.patch.set_facecolor(PANEL)
    for ax in fig.axes:
        ax.set_facecolor(PANEL)
        ax.title.set_color(TEXT)
        ax.xaxis.label.set_color(MUTED)
        ax.yaxis.label.set_color(MUTED)
        ax.tick_params(colors=MUTED, which="both")
        for spine in ax.spines.values():
            spine.set_color(LINE)
        ax.grid(True, color=LINE, alpha=0.8, linewidth=0.6)
        # Only continuous traces are re-coloured; peak markers keep their colours.
        for line in list(ax.get_lines()):
            if line.get_linestyle() not in ("None", "none", "", " "):
                line.set_color(TRACE)
                line.set_linewidth(1.1)
                x, y = line.get_data()
                for width, alpha in ((6, 0.07), (3, 0.16)):
                    ax.plot(x, y, color=TRACE, linewidth=width, alpha=alpha,
                            label="_glow", zorder=line.get_zorder() - 0.1)
        legend = ax.get_legend()
        if legend is not None:
            handles, labels = ax.get_legend_handles_labels()
            ax.legend(handles, labels, facecolor=PANEL, edgecolor=LINE, labelcolor=TEXT)
    return fig


def render_figure(fig):
    st.pyplot(style_figure(fig), width="stretch")
    plt.close(fig)


MONITOR_HTML = """
<!doctype html><meta charset="utf-8">
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@500;600&family=Sora:wght@400;600;800&display=swap');
*{box-sizing:border-box;margin:0}
body{background:transparent;font-family:Sora,sans-serif;color:#e9f2f1;overflow:hidden}
.m{height:462px;border-radius:24px;border:1px solid #1f3a34;background:radial-gradient(120% 90% at 0 0,#0d2a22 0,#070d11 55%);display:flex;flex-direction:column;overflow:hidden}
.top{display:flex;justify-content:space-between;align-items:center;gap:16px;padding:18px 24px 12px}
h1{font-size:34px;font-weight:800;letter-spacing:-.04em;background:linear-gradient(90deg,#fff 30%,#3dfc9e 70%,#35d9ff);-webkit-background-clip:text;color:transparent}
.sub{font-size:12.5px;color:#8aa5a8}
.hr{display:flex;align-items:center;gap:12px}
.heart{width:34px;height:34px;fill:#ff5d6c;filter:drop-shadow(0 0 8px #ff5d6c99);transition:transform .18s}
.heart.beat{transform:scale(1.3);transition:transform .04s}
.bpm{font:600 46px 'IBM Plex Mono',monospace;color:#3dfc9e;text-shadow:0 0 18px #3dfc9e88;min-width:84px;text-align:right}
.unit{font-size:11px;color:#8aa5a8;width:62px;line-height:1.35}
.stage{flex:1;display:grid;grid-template-columns:minmax(0,2.3fr) minmax(0,1fr);border-block:1px solid #17302b;min-height:0}.screen{position:relative}.core{position:relative;border-left:1px solid #17302b;background:radial-gradient(closest-side,#ff5d6c22,transparent)}
canvas{position:absolute;inset:0;width:100%;height:100%}
@media(max-width:600px){.stage{grid-template-columns:minmax(0,1.5fr) minmax(0,1fr)}}
.bottom{display:grid;grid-template-columns:repeat(4,1fr)}
.r{padding:11px 24px;border-right:1px solid #17302b}.r:last-child{border:0}
.r span{display:block;font-size:11px;color:#7f969e}.r b{font:500 19px 'IBM Plex Mono',monospace}
@media(max-width:600px){h1{font-size:24px}.sub,.unit{display:none}.bpm{font-size:30px;min-width:50px}.r{padding:9px 10px}.r b{font-size:13px}}
</style>
<div class="m">
 <div class="top">
  <div><h1>CardioDSP</h1><div class="sub">Advanced ECG Signal Processing &amp; Analysis System</div></div>
  <div class="hr"><svg class="heart" viewBox="0 0 24 24"><path d="M12 21S3 15.5 3 8.9C3 6 5.2 4 7.8 4c1.8 0 3.400 1 4.200 2.500C12.800 5 14.400 4 16.200 4 18.800 4 21 6 21 8.900 21 15.500 12 21 12 21z"/></svg>
   <div class="bpm">--</div><div class="unit">BPM, from reference beats</div></div>
 </div>
 <div class="stage"><div class="screen"><canvas id="ecg"></canvas></div><div class="core"><canvas id="h3d" aria-label="Rotating 3D heart illustration"></canvas></div></div>
 <div class="bottom" id="r"></div>
</div>
<script>
const D = __DATA__;
document.getElementById('r').innerHTML = D.readouts.map(x=>`<div class="r"><span>${x[0]}</span><b>${x[1]}</b></div>`).join('');
const c=document.getElementById('ecg'), g=c.getContext('2d'), heart=document.querySelector('.heart'), bpm=document.querySelector('.bpm');
const S=D.samples, WINDOW=6, still=matchMedia('(prefers-reduced-motion: reduce)').matches;
let W,H,lo=0,hi=1;
if(S.length){lo=Math.min(...S);hi=Math.max(...S)}
function size(){const k=devicePixelRatio||1;W=c.clientWidth;H=c.clientHeight;c.width=W*k;c.height=H*k;g.setTransform(k,0,0,k,0,0)}
addEventListener('resize',()=>{size();if(still)draw(WINDOW)});size();
const y=v=>H-18-(v-lo)/((hi-lo)||1)*(H-36);
function grid(){for(let x=0,i=0;x<W;x+=14,i++){g.fillStyle=i%5?'#3dfc9e0d':'#3dfc9e24';g.fillRect(x,0,1,H)}
 for(let v=0,i=0;v<H;v+=14,i++){g.fillStyle=i%5?'#3dfc9e0d':'#3dfc9e24';g.fillRect(0,v,W,1)}}
// Sweep display: new samples overwrite old ones from left to right, like a bedside monitor.
function draw(t){
 g.clearRect(0,0,W,H);grid();
 const n=Math.floor(WINDOW*D.fs), head=Math.floor(t*D.fs), pos=head%n, gap=Math.floor(n*.04);
 g.lineWidth=2.2;g.lineJoin='round';g.strokeStyle='#3dfc9e';g.shadowColor='#3dfc9e';g.shadowBlur=10;
 g.beginPath();let pen=false;
 for(let i=0;i<n;i++){
  let idx=head-pos+i; if(i>pos){idx-=n; if(i<pos+gap)idx=-1}
  const v=S.length?(idx<0?null:S[idx%S.length]):0;
  if(v===null){pen=false;continue}
  const px=i/n*W, py=S.length?y(v):H/2;
  pen?g.lineTo(px,py):g.moveTo(px,py);pen=true}
 g.stroke();
 if(S.length&&!still){g.fillStyle='#fff';g.shadowBlur=18;g.beginPath();g.arc(pos/n*W,y(S[head%S.length]),3.5,0,7);g.fill()}
 g.shadowBlur=0}
let start=null,last=-1;
// 3D particle heart: points on the implicit heart surface, rotated and projected.
const hc=document.getElementById('h3d'), h=hc.getContext('2d'), P=[];
const F=(x,y,z)=>(x*x+2.25*y*y+z*z-1)**3-x*x*z*z*z-.1125*y*y*z*z*z;
for(let i=0;i<2600;i++){
 const u=1-2*(i+.5)/2600, a=i*2.39996, q=Math.sqrt(1-u*u), d=[q*Math.cos(a),q*Math.sin(a),u];
 let lo3=0,hi3=2;for(let k=0;k<22;k++){const m=(lo3+hi3)/2;F(d[0]*m,d[1]*m,d[2]*m)<0?lo3=m:hi3=m}
 P.push([d[0]*lo3,d[1]*lo3,d[2]*lo3])}
let pulse=0;
function heart3d(t){
 const k=devicePixelRatio||1,w=hc.clientWidth,hh=hc.clientHeight;
 if(hc.width!==Math.round(w*k)||hc.height!==Math.round(hh*k)){hc.width=Math.round(w*k);hc.height=Math.round(hh*k)}
 h.setTransform(k,0,0,k,0,0);h.clearRect(0,0,w,hh);h.globalCompositeOperation='lighter';
 const R=Math.min(w,hh)*.34*(1+.13*pulse), cos=Math.cos(t*.7), sin=Math.sin(t*.7);
 for(const [x,y,z] of P){
  const rx=x*cos-y*sin, depth=x*sin+y*cos, f=3.4/(3.4+depth), near=Math.max(0,Math.min(1,(1-depth)/2));
  h.fillStyle=`rgba(255,${Math.round(70+90*near+60*pulse)},${Math.round(108+50*near)},${.18+.65*near})`;
  h.fillRect(w/2+rx*R*f, hh/2-(z-.1)*R*f, 1.7*f, 1.7*f)}
 h.globalCompositeOperation='source-over';pulse*=.9}
function frame(ts){
 start??=ts;const t=(ts-start)/1000;draw(t);
 if(S.length){const now=t%(S.length/D.fs);let k=-1;while(k+1<D.beats.length&&D.beats[k+1]<=now)k++;
  if(k!==last){if(k>0){bpm.textContent=Math.round(60/(D.beats[k]-D.beats[k-1]));heart.classList.add('beat');pulse=1;setTimeout(()=>heart.classList.remove('beat'),130)}last=k}}
 heart3d(t);requestAnimationFrame(frame)}
if(still){draw(WINDOW-.001);heart3d(.4);if(D.beats.length>1)bpm.textContent=Math.round(60*(D.beats.length-1)/(D.beats.at(-1)-D.beats[0]))}
else requestAnimationFrame(frame);
</script>
"""


def monitor_header(record="—", rate="—", duration="—", beats="—",
                   trace=None, fs=360.0, beat_samples=()):
    """Live bedside-monitor header that replays the loaded recording."""
    samples, beat_times, shown_fs = [], [], float(fs)
    if trace is not None:
        step = max(1, int(round(fs / 180)))
        samples = np.round(np.asarray(trace, dtype=float)[::step], 3).tolist()
        shown_fs = fs / step
        limit = len(trace)
        beat_times = [float(b) / fs for b in beat_samples if 0 <= b < limit]
    data = {
        "samples": samples,
        "fs": shown_fs,
        "beats": beat_times,
        "readouts": [["Record", record], ["Sampling", rate],
                     ["Duration", duration], ["Reference beats", beats]],
    }
    components.html(MONITOR_HTML.replace("__DATA__", json.dumps(data)), height=470)


def pipeline_flow(steps):
    """Animated diagram of the processing chain for the current page."""
    nodes = "<i></i>".join(f"<span>{step}</span>" for step in steps)
    st.markdown(f"<div class='flow'>{nodes}</div>", unsafe_allow_html=True)


FLOWS = {
    "Signal acquisition": ["MIT-BIH record", "ECG waveform", "Beat annotations"],
    "Powerline filtering": ["Clean ECG", "+ 50 Hz noise", "IIR notch", "SNR / RMSE"],
    "Baseline correction": ["Clean ECG", "+ 0.3 Hz drift", "0.5 Hz high-pass", "SNR / RMSE"],
    "Combined pipeline": ["Clean ECG", "+ drift and 50 Hz", "High-pass", "Notch", "SNR / RMSE"],
    "R-peak detection": ["Clean ECG", "Peak detector", "50 ms matching", "F1 score"],
    "HRV analysis": ["Reference beats", "NN intervals", "SDNN · RMSSD · pNN50"],
    "Live ECG": ["Arduino UNO R3", "AD8232 signal", "Serial acquisition", "DSP filtering"],
    "DSP Concepts Lab": ["ECG input", "FIR / IIR design", "Z-domain analysis", "Frequency & time-domain validation"],
}


# ============================================================

def as_float_array(values, name="signal"):
    """Convert input to a finite one-dimensional NumPy array."""
    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional signal.")
    if array.size == 0:
        raise ValueError(f"{name} cannot be empty.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains NaN or infinite values.")
    return array


def extract_signal(result):
    """
    Noise-generation functions may return either:
      1) a signal array
      2) (signal array, extra information such as achieved SNR)
    This helper consistently returns only the signal.
    """
    if isinstance(result, tuple):
        result = result[0]
    return as_float_array(result)


def ensure_same_length(reference, test_signal, label="signals"):
    reference = as_float_array(reference, "reference")
    test_signal = as_float_array(test_signal, "test signal")
    if reference.size != test_signal.size:
        raise ValueError(
            f"{label} must have the same number of samples "
            f"({reference.size} != {test_signal.size})."
        )
    return reference, test_signal


def show_signal_comparison(
    first_signal,
    second_signal,
    sampling_rate,
    first_title,
    second_title,
    seconds=5,
):
    """Display two ECG signals over the same short time window."""
    first_signal, second_signal = ensure_same_length(
        first_signal, second_signal
    )
    sample_count = min(
        len(first_signal),
        max(1, int(seconds * sampling_rate)),
    )

    col1, col2 = st.columns(2)

    with col1:
        fig = plot_ecg(
            first_signal[:sample_count],
            sampling_rate,
            title=first_title,
        )
        render_figure(fig)

    with col2:
        fig = plot_ecg(
            second_signal[:sample_count],
            sampling_rate,
            title=second_title,
        )
        render_figure(fig)


def show_frequency_comparison(
    first_signal,
    second_signal,
    sampling_rate,
    first_title,
    second_title,
):
    """Display one-sided FFT spectra for two signals."""
    first_signal, second_signal = ensure_same_length(
        first_signal, second_signal
    )
    sample_count = min(len(first_signal), len(second_signal), 8192)

    col1, col2 = st.columns(2)

    with col1:
        fig = plot_frequency_spectrum(
            first_signal[:sample_count],
            sampling_rate,
            title=first_title,
        )
        render_figure(fig)

    with col2:
        fig = plot_frequency_spectrum(
            second_signal[:sample_count],
            sampling_rate,
            title=second_title,
        )
        render_figure(fig)


def evaluate_one_filter(reference_before, noisy, reference_after, filtered):
    """Evaluate residual noise against a matched clean reference at each stage.

    The noisy input is compared with the original clean ECG. The filtered
    output is compared with the clean ECG processed by the same filter chain.
    This prevents the filter's intended frequency response from being counted
    as residual noise in the post-filter metrics.
    """
    reference_before, noisy = ensure_same_length(
        reference_before, noisy, "pre-filter reference and noisy signal"
    )
    reference_after, filtered = ensure_same_length(
        reference_after, filtered, "post-filter reference and filtered signal"
    )

    noisy_metrics = {
        "snr_db": calculate_snr(reference_before, noisy),
        "rmse": calculate_rmse(reference_before, noisy),
    }
    filtered_metrics = {
        "snr_db": calculate_snr(reference_after, filtered),
        "rmse": calculate_rmse(reference_after, filtered),
    }

    return noisy_metrics, filtered_metrics


def metric_value(metrics, key):
    value = metrics.get(key, np.nan)
    try:
        value = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return value


def display_filter_metrics(
    reference_before, noisy, reference_after, filtered, title
):
    """Show SNR/RMSE using stage-matched clean references."""
    noisy_metrics, filtered_metrics = evaluate_one_filter(
        reference_before, noisy, reference_after, filtered
    )

    snr_before = metric_value(noisy_metrics, "snr_db")
    snr_after = metric_value(filtered_metrics, "snr_db")
    rmse_before = metric_value(noisy_metrics, "rmse")
    rmse_after = metric_value(filtered_metrics, "rmse")

    st.subheader(title)
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "SNR Before",
        f"{snr_before:.2f} dB" if np.isfinite(snr_before) else "N/A",
    )
    col2.metric(
        "SNR After",
        f"{snr_after:.2f} dB" if np.isfinite(snr_after) else "N/A",
        delta=(
            f"{snr_after - snr_before:+.2f} dB"
            if np.isfinite(snr_before) and np.isfinite(snr_after)
            else None
        ),
    )
    col3.metric(
        "RMSE Before",
        f"{rmse_before:.5f}" if np.isfinite(rmse_before) else "N/A",
    )
    col4.metric(
        "RMSE After",
        f"{rmse_after:.5f}" if np.isfinite(rmse_after) else "N/A",
        delta=(
            f"{rmse_after - rmse_before:+.5f}"
            if np.isfinite(rmse_before) and np.isfinite(rmse_after)
            else None
        ),
        delta_color="inverse",
    )

    return {
        "snr_before": snr_before,
        "snr_after": snr_after,
        "rmse_before": rmse_before,
        "rmse_after": rmse_after,
    }


def safe_filter_call(filter_function, signal, fs, **kwargs):
    """Run a filter and validate that its output is usable."""
    output = filter_function(signal, fs, **kwargs)
    output = as_float_array(output, "filtered signal")
    if output.size != len(signal):
        raise ValueError("Filter changed the number of samples.")
    return output


# ============================================================
# 3. SESSION STATE
# ============================================================

STATE_DEFAULTS = {
    "ecg": None,
    "powerline_noisy": None,
    "powerline_filtered": None,
    "baseline_noisy": None,
    "baseline_filtered": None,
    "combined_noisy": None,
    "combined_stage1": None,
    "combined_filtered": None,
    "detection_results": None,
    "hrv_results": None,
    "live_device": None,
    "live_signal": None,
    "live_filtered": None,
    "live_error": None,
}

for state_key, default_value in STATE_DEFAULTS.items():
    if state_key not in st.session_state:
        st.session_state[state_key] = default_value


def open_team_page():
    st.session_state["show_team_page"] = True


def open_analysis_page():
    st.session_state["show_team_page"] = False


if "show_team_page" not in st.session_state:
    st.session_state["show_team_page"] = False


with st.sidebar:
    st.markdown(
        "<div class='brand'><div class='brand-mark'><svg width='26' height='26' viewBox='0 0 24 24' fill='none' "
        "stroke='#3dfc9e' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'>"
        "<path d='M2 12h4l2-6 4 13 3-10 2 3h5'/></svg></div>"
        "<div><b>CardioDSP</b><small>ECG signal processing lab</small></div></div>",
        unsafe_allow_html=True,
    )
    st.button("✦  Our Team", key="open_team_page", on_click=open_team_page, use_container_width=True)
    st.markdown("---")
    selected_record = st.selectbox(
        "Select MIT-BIH Record", options=("100", "101", "102"), index=0,
        help="Choose a recording for signal processing, R-peak detection, and HRV analysis.",
    )
    if st.button("Load ECG Signal", key="load_ecg"):
        try:
            with st.spinner(f"Loading MIT-BIH Record {selected_record}..."):
                loaded_ecg = load_ecg(selected_record)
                loaded_ecg["record_name"] = selected_record
                loaded_signal = as_float_array(loaded_ecg["signal"], "ECG signal")
                loaded_fs = float(loaded_ecg["sampling_rate"])
                if loaded_fs <= 0:
                    raise ValueError("Sampling frequency must be positive.")
                st.session_state.ecg = loaded_ecg
                for state_key in STATE_DEFAULTS:
                    if state_key != "ecg":
                        st.session_state[state_key] = None
            st.success(f"ECG signal loaded successfully ({len(loaded_signal):,} samples at {loaded_fs:g} Hz).")
        except Exception as error:
            st.error(f"ECG loading failed: {error}")
    st.markdown("---")
    page = st.radio("Analysis modules", list(PAGES), key="page", on_change=open_analysis_page)
    st.markdown("---")
    st.caption("MIT-BIH Arrhythmia Database")
    st.caption("Research / educational prototype. Not intended for medical diagnosis.")


# ============================================================
# LIVE ECG — ARDUINO UNO R3 + AD8232
# ============================================================

if st.session_state.show_team_page:
    st.markdown(
        "<div class='page-head'><h2>Our Team</h2><p>The people behind the CardioDSP project.</p></div>",
        unsafe_allow_html=True,
    )
    team_members = [
        ("01", "Hazem Tamer", "921240048"),
        ("02", "Nada Mohamed Ahmed", "921240216"),
        ("03", "Aliaa Ali", "921240121"),
        ("04", "Fatma Nasser", "921240142"),
        ("05", "Karyn Ayman", "921240144"),
    ]
    rows = "".join(
        f"<tr><td class='team-no'>{number}</td><td>{name}</td><td class='team-code'>{code}</td></tr>"
        for number, name, code in team_members
    )
    st.markdown(
        """
        <style>
        .team-card{background:linear-gradient(145deg,rgba(22,40,48,.92),rgba(8,15,20,.96));
        border:1px solid #1c2a33;border-radius:18px;padding:22px;
        box-shadow:inset 0 1px 0 rgba(255,255,255,.04),0 16px 38px rgba(0,0,0,.24)}
        .team-card table{width:100%;border-collapse:collapse}
        .team-card th{color:#7f969e;font-size:.78rem;font-weight:600;text-align:left;
        padding:13px 14px;border-bottom:1px solid #26404a}
        .team-card td{color:#e9f2f1;padding:17px 14px;border-bottom:1px solid #1c2a33;font-size:.94rem}
        .team-card tr:last-child td{border-bottom:0}
        .team-card .team-no{color:#3dfc9e;font-family:'IBM Plex Mono',monospace;width:12%}
        .team-card .team-code{color:#35d9ff;font-family:'IBM Plex Mono',monospace}
        .team-card tr:hover td{background:rgba(61,252,158,.035)}
        @media(max-width:600px){.team-card{padding:10px;overflow-x:auto}.team-card td{padding:13px 9px;font-size:.82rem}.team-card th{padding:10px 9px}}
        </style>
        <div class="team-card"><table><thead><tr><th>#</th><th>Member Name</th><th>University Code</th></tr></thead>
        <tbody>""" + rows + """</tbody></table></div>""",
        unsafe_allow_html=True,
    )
    st.caption("CardioDSP · ECG Signal Processing & Analysis System")
    st.stop()


# ============================================================
# LIVE ECG — ARDUINO UNO R3 + AD8232 (REAL-TIME MONITOR)
# ============================================================

if page == "Live ECG":
    st.subheader("CardioDSP · Live ECG Monitor")
    st.caption(
        "Real-time serial waveform, DSP conditioning, R-peak visualization "
        "and estimated beat-to-beat rate."
    )

    live_port = st.text_input(
        "Serial port",
        value="/dev/cu.usbmodem1101",
        help="Use the Arduino port shown by your operating system.",
        key="live_serial_port",
    )

    live_device = st.session_state.live_device
    live_status = {}
    live_running = False
    if live_device is not None:
        try:
            live_status = live_device.get_status()
            live_running = bool(live_status.get("running", False))
        except Exception as error:
            st.warning(f"Could not read Arduino status: {error}")

    connect_col, disconnect_col = st.columns(2)
    with connect_col:
        if st.button(
            "Connect Arduino", key="live_connect",
            disabled=live_running, type="primary",
            use_container_width=True,
        ):
            try:
                if live_device is not None:
                    try:
                        live_device.disconnect()
                    except Exception:
                        pass
                device = LiveECG(port=live_port.strip(), sampling_rate=360)
                device.connect()
                st.session_state.live_device = device
                st.session_state.live_signal = None
                st.session_state.live_filtered = None
                st.session_state.live_error = None
                st.rerun()
            except Exception as error:
                st.session_state.live_error = str(error)
                st.error(f"Connection failed: {error}")

    with disconnect_col:
        if st.button(
            "Disconnect Arduino", key="live_disconnect",
            disabled=not live_running, use_container_width=True,
        ):
            try:
                live_device.disconnect()
                st.session_state.live_device = None
                st.session_state.live_signal = None
                st.session_state.live_filtered = None
                st.session_state.live_error = None
                st.rerun()
            except Exception as error:
                st.error(f"Disconnect failed: {error}")

    if st.session_state.live_error:
        st.error(st.session_state.live_error)

    live_device = st.session_state.live_device
    if live_device is None:
        st.info("Connect the Arduino to start the live monitor.")
        st.stop()

    st.markdown(
        """
        <div style="padding:12px 16px;border:1px solid #1c2a33;border-radius:12px;
        background:#0b1218;margin:12px 0 18px;color:#b4c6cb">
        <b style="color:#3dfc9e">LIVE MONITOR</b>
        &nbsp; · &nbsp; Rolling 8-second window
        &nbsp; · &nbsp; Refresh target: 2 frames/second
        </div>
        """,
        unsafe_allow_html=True,
    )

    @st.fragment(run_every=0.5)
    def live_monitor():
        device = st.session_state.live_device
        if device is None:
            st.info("Arduino is disconnected.")
            return

        status = device.get_status()
        fs_live = float(status.get("sampling_rate_target", 360))
        window_seconds = 8
        wanted = int(window_seconds * fs_live)

        received = int(status.get("received", 0))
        missing = int(status.get("missing", 0))
        invalid = int(status.get("invalid", 0))
        running = bool(status.get("running", False))
        lo_plus = int(status.get("lo_plus", 0))
        lo_minus = int(status.get("lo_minus", 0))

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Serial", "STREAMING" if running else "STOPPED")
        m2.metric("Received", f"{received:,}")
        m3.metric("Missing", f"{missing:,}")
        m4.metric("Invalid", f"{invalid:,}")

        if status.get("error"):
            st.error(status["error"])
        if lo_plus or lo_minus:
            st.warning(
                f"Lead-off status from board: LO+={lo_plus}, LO-={lo_minus}"
            )

        try:
            # ECGSerialReceiver retains the most recent samples in its ring buffer.
            samples = np.asarray(
                device.receiver.get_latest_samples(wanted), dtype=float
            )
            samples = samples[np.isfinite(samples)]
        except Exception as error:
            st.error(f"Could not read the live sample buffer: {error}")
            return

        if samples.size < max(30, int(fs_live * 1.0)):
            st.info(
                f"Waiting for samples… {samples.size}/{wanted} samples "
                f"currently available."
            )
            return

        # Keep the display length consistent with the available buffer.
        t = np.arange(samples.size, dtype=float) / fs_live

        # Conditioning is applied to a display copy; the original ADC samples
        # remain unchanged and are used for export.
        centered = samples - np.median(samples)
        filtered = centered.copy()
        try:
            if fs_live > 1.2:
                sos_hp = scipy_signal.butter(
                    2, 0.5, btype="highpass", fs=fs_live, output="sos"
                )
                filtered = scipy_signal.sosfiltfilt(sos_hp, filtered)
            if fs_live / 2 > 50:
                b_notch, a_notch = scipy_signal.iirnotch(
                    50, 30, fs=fs_live
                )
                filtered = scipy_signal.filtfilt(
                    b_notch, a_notch, filtered
                )
        except (ValueError, TypeError):
            filtered = centered.copy()

        # Build a parallel FIR band-pass result for a transparent IIR/FIR comparison.
        # This is a display/analysis branch; raw ADC samples remain untouched.
        fir_filtered = filtered.copy()
        try:
            fir_taps = min(101, max(31, int(fs_live * 0.28) // 2 * 2 + 1))
            fir_taps = min(fir_taps, max(5, (samples.size // 3) * 2 - 1))
            if fir_taps >= 5:
                fir_coeff = scipy_signal.firwin(
                    fir_taps, [0.5, min(40.0, fs_live / 2 - 1)],
                    pass_zero=False, fs=fs_live
                )
                fir_filtered = scipy_signal.filtfilt(fir_coeff, [1.0], centered)
        except (ValueError, TypeError):
            fir_filtered = filtered.copy()

        # Find candidate positive and negative QRS deflections, then use the
        # polarity with the stronger aggregate prominence.
        min_distance = max(1, int(fs_live * 0.35))
        robust_scale = max(
            float(np.percentile(np.abs(filtered), 75)), 1.0
        )
        prominence = max(robust_scale * 0.65, 3.0)
        peaks_pos, props_pos = scipy_signal.find_peaks(
            filtered, distance=min_distance, prominence=prominence
        )
        peaks_neg, props_neg = scipy_signal.find_peaks(
            -filtered, distance=min_distance, prominence=prominence
        )
        score_pos = float(np.sum(props_pos.get("prominences", [])))
        score_neg = float(np.sum(props_neg.get("prominences", [])))
        peaks = peaks_pos if score_pos >= score_neg else peaks_neg

        rr_seconds = np.diff(peaks) / fs_live if peaks.size >= 2 else np.array([])
        valid_rr = rr_seconds[
            (rr_seconds >= 60 / 180) & (rr_seconds <= 60 / 40)
        ]
        bpm = (
            60.0 / float(np.median(valid_rr))
            if valid_rr.size
            else None
        )

        q1, q99 = np.percentile(samples, [1, 99])
        adc_min, adc_max = float(np.min(samples)), float(np.max(samples))
        clipping_count = int(np.sum((samples <= 1) | (samples >= 1022)))

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Estimated rate", f"{bpm:.0f} BPM" if bpm else "—")
        r2.metric("Detected peaks", str(int(peaks.size)))
        r3.metric("Window", f"{samples.size / fs_live:.1f} s")
        r4.metric("ADC range", f"{adc_min:.0f}–{adc_max:.0f}")

        if clipping_count:
            st.warning(
                f"{clipping_count} samples are at/near ADC limits; inspect "
                "the raw signal before interpreting detected peaks."
            )

        fig, axes = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
        fig.patch.set_facecolor(PANEL)
        for ax in axes:
            ax.set_facecolor(PANEL)
            ax.tick_params(colors=MUTED)
            ax.grid(True, color=LINE, alpha=0.8, linewidth=0.6)
            for spine in ax.spines.values():
                spine.set_color(LINE)

        axes[0].plot(t, samples, color=TRACE, linewidth=1.0)
        axes[0].set_title("Live AD8232 Input · Raw ADC", color=TEXT)
        axes[0].set_ylabel("ADC counts", color=MUTED)

        axes[1].plot(t, filtered, color=TRACE, linewidth=1.0, label="Filtered")
        if peaks.size:
            axes[1].scatter(
                t[peaks], filtered[peaks], color=ALERT, s=28,
                zorder=4, label="Candidate R-peaks"
            )
        axes[1].set_title(
            "Conditioned Signal · Candidate R-Peaks", color=TEXT
        )
        axes[1].set_xlabel("Time (s)", color=MUTED)
        axes[1].set_ylabel("Relative amplitude", color=MUTED)
        axes[1].legend(facecolor=PANEL, edgecolor=LINE, labelcolor=TEXT)
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

        # Full comparison panels requested for the live acquisition workflow.
        st.subheader("Original vs Filtered Signal")
        compare_fig, compare_axes = plt.subplots(2, 1, figsize=(13, 5), sharex=True)
        compare_fig.patch.set_facecolor(PANEL)
        for ax in compare_axes:
            ax.set_facecolor(PANEL)
            ax.tick_params(colors=MUTED)
            ax.grid(True, color=LINE, alpha=0.8, linewidth=0.6)
            for spine in ax.spines.values():
                spine.set_color(LINE)
        compare_axes[0].plot(t, samples, color="#35d9ff", linewidth=0.9)
        compare_axes[0].set_title("Original live signal", color=TEXT)
        compare_axes[0].set_ylabel("ADC counts", color=MUTED)
        compare_axes[1].plot(t, filtered, color=TRACE, linewidth=0.9, label="IIR: high-pass + notch")
        compare_axes[1].plot(t, fir_filtered, color="#ffad5c", linewidth=0.8, alpha=0.85, label="FIR band-pass")
        compare_axes[1].set_title("Filtered signal comparison", color=TEXT)
        compare_axes[1].set_xlabel("Time (s)", color=MUTED)
        compare_axes[1].set_ylabel("Relative amplitude", color=MUTED)
        compare_axes[1].legend(facecolor=PANEL, edgecolor=LINE, labelcolor=TEXT)
        compare_fig.tight_layout()
        st.pyplot(compare_fig, width="stretch")
        plt.close(compare_fig)

        st.subheader("Frequency-Domain Comparison (FFT)")
        fft_fig, fft_axes = plt.subplots(1, 2, figsize=(13, 4))
        fft_fig.patch.set_facecolor(PANEL)
        for ax, trace, title in zip(
            fft_axes, (centered, filtered), ("Original spectrum", "Filtered spectrum")
        ):
            freqs, power = scipy_signal.periodogram(trace, fs=fs_live, detrend="constant")
            ax.plot(freqs, 10 * np.log10(power + 1e-12), color=TRACE, linewidth=0.9)
            ax.set_xlim(0, min(100, fs_live / 2))
            ax.set_title(title, color=TEXT)
            ax.set_xlabel("Frequency (Hz)", color=MUTED)
            ax.set_ylabel("Power (dB/Hz)", color=MUTED)
            ax.tick_params(colors=MUTED)
            ax.grid(True, color=LINE, alpha=0.8, linewidth=0.6)
            ax.set_facecolor(PANEL)
            for spine in ax.spines.values():
                spine.set_color(LINE)
        fft_fig.tight_layout()
        st.pyplot(fft_fig, width="stretch")
        plt.close(fft_fig)

        st.subheader("Time-Frequency Analysis (STFT Spectrogram)")
        stft_fig, stft_ax = plt.subplots(figsize=(13, 3.8))
        stft_fig.patch.set_facecolor(PANEL)
        stft_ax.set_facecolor(PANEL)
        f_stft, t_stft, z_stft = scipy_signal.stft(
            filtered, fs=fs_live, nperseg=min(256, samples.size),
            noverlap=min(192, max(0, min(256, samples.size) - 1))
        )
        stft_db = 20 * np.log10(np.abs(z_stft) + 1e-9)
        mesh = stft_ax.pcolormesh(t_stft, f_stft, stft_db, shading="auto", cmap="viridis")
        stft_ax.set_ylim(0, min(100, fs_live / 2))
        stft_ax.set_title("Live ECG Spectrogram — STFT", color=TEXT)
        stft_ax.set_xlabel("Time (s)", color=MUTED)
        stft_ax.set_ylabel("Frequency (Hz)", color=MUTED)
        stft_ax.tick_params(colors=MUTED)
        for spine in stft_ax.spines.values():
            spine.set_color(LINE)
        cbar = stft_fig.colorbar(mesh, ax=stft_ax, pad=0.01)
        cbar.set_label("Magnitude (dB)", color=MUTED)
        cbar.ax.yaxis.set_tick_params(color=MUTED)
        stft_fig.tight_layout()
        st.pyplot(stft_fig, width="stretch")
        plt.close(stft_fig)

        st.subheader("Average Heartbeat Template")
        pre_samples = int(0.20 * fs_live)
        post_samples = int(0.45 * fs_live)
        beat_segments = [
            filtered[int(pk) - pre_samples:int(pk) + post_samples]
            for pk in peaks
            if int(pk) - pre_samples >= 0 and int(pk) + post_samples <= len(filtered)
        ]
        if len(beat_segments) >= 2:
            template_matrix = np.vstack(beat_segments)
            average_template = np.mean(template_matrix, axis=0)
            template_time = (np.arange(average_template.size) - pre_samples) / fs_live
            template_fig, template_ax = plt.subplots(figsize=(11, 3.4))
            template_fig.patch.set_facecolor(PANEL)
            template_ax.set_facecolor(PANEL)
            template_ax.plot(template_time, average_template, color=TRACE, linewidth=1.6)
            template_ax.axvline(0, color=ALERT, linestyle="--", linewidth=1, label="Detected peak")
            template_ax.set_title(
                f"Average heartbeat template ({len(beat_segments)} candidate beats)", color=TEXT
            )
            template_ax.set_xlabel("Time relative to candidate R-peak (s)", color=MUTED)
            template_ax.set_ylabel("Relative amplitude", color=MUTED)
            template_ax.tick_params(colors=MUTED)
            template_ax.grid(True, color=LINE, alpha=0.8, linewidth=0.6)
            template_ax.legend(facecolor=PANEL, edgecolor=LINE, labelcolor=TEXT)
            for spine in template_ax.spines.values():
                spine.set_color(LINE)
            template_fig.tight_layout()
            st.pyplot(template_fig, width="stretch")
            plt.close(template_fig)
        else:
            st.info("At least two complete candidate beats are needed to build an average heartbeat template.")

        st.caption(
            f"Target sampling rate: {fs_live:g} Hz · "
            f"Lead-off counters: {int(status.get('lead_off_count', 0))} · "
            f"ADC 1st–99th percentile: {q1:.0f}–{q99:.0f}"
        )

        if valid_rr.size:
            rr_ms = valid_rr * 1000
            st.subheader("Beat-to-beat intervals")
            st.line_chart(
                {
                    "RR interval (ms)": rr_ms
                },
                height=180,
            )
        else:
            st.info(
                "Not enough stable candidate peaks yet to estimate beat-to-beat rate."
            )

        if st.button(
            "Save Current 8-Second Window",
            key="live_save_window",
            use_container_width=True,
        ):
            st.session_state.live_signal = samples.copy()
            st.session_state.live_filtered = filtered.copy()
            st.success("Current live window saved for offline analysis.")

    live_monitor()

    if st.session_state.live_signal is not None:
        saved = as_float_array(
            st.session_state.live_signal, "saved live signal"
        )
        st.divider()
        st.subheader("Saved Live Segment")
        st.metric("Saved samples", f"{len(saved):,}")
        saved_fs = float(
            st.session_state.live_device.sampling_rate
            if st.session_state.live_device is not None else 360
        )
        saved_time = np.arange(len(saved)) / saved_fs
        csv_data = "sample_index,time_seconds,adc_count\n" + "\n".join(
            f"{i},{saved_time[i]:.6f},{value:.0f}"
            for i, value in enumerate(saved)
        )
        st.download_button(
            "Download Live ECG CSV",
            data=csv_data,
            file_name="cardiodsp_live_ecg.csv",
            mime="text/csv",
            key="live_download_csv",
        )
        if st.button("Clear Saved Segment", key="live_clear_saved"):
            st.session_state.live_signal = None
            st.session_state.live_filtered = None
            st.rerun()

    st.caption(
        "R-peak markers and BPM are algorithmic estimates from the displayed "
        "window. Review signal quality and artifacts before using the results."
    )
    st.stop()


# ============================================================
# 5. MAIN ANALYSIS DASHBOARD
# ============================================================

if st.session_state.ecg is None:
    monitor_header()
    st.info("Choose a record in the sidebar, then click 'Load ECG Signal' to begin.")
    st.stop()

ecg = st.session_state.ecg
signal = as_float_array(ecg["signal"], "ECG signal")
fs = float(ecg["sampling_rate"])
annotations = np.asarray(ecg["annotations"], dtype=int)
annotation_symbols = np.asarray(ecg.get("symbols", []), dtype=str)

# MIT-BIH annotation files contain both beat labels and non-beat markers.
# Keep only recognized beat annotations before detection evaluation and HRV.
VALID_BEAT_SYMBOLS = {"N", "A", "V", "/", "f"}
if annotation_symbols.size == annotations.size:
    beat_mask = np.isin(annotation_symbols, list(VALID_BEAT_SYMBOLS))
    beat_annotations = annotations[beat_mask]
    beat_symbols = annotation_symbols[beat_mask]
    reference_beats = beat_annotations
else:
    annotation_symbols = None
    beat_annotations = np.array([], dtype=int)
    beat_symbols = None
    reference_beats = np.array([], dtype=int)

if fs <= 0:
    st.error("The sampling frequency in the loaded record is invalid.")
    st.stop()

monitor_header(
    record=ecg.get("record_name", "100"),
    rate=f"{fs:g} Hz",
    duration=f"{len(signal) / fs / 60:.1f} min",
    beats=f"{len(reference_beats):,}" if annotation_symbols is not None else "N/A",
    trace=signal[: int(30 * fs)],
    fs=fs,
    beat_samples=reference_beats,
)

page_title, page_note = PAGES[page]
st.markdown(
    f"<div class='page-head'><h2>{page_title}</h2><p>{page_note}</p></div>",
    unsafe_allow_html=True,
)
pipeline_flow(FLOWS[page])


if page == "Signal acquisition":
    signal_col1, signal_col2, signal_col3 = st.columns(3)
    signal_col1.metric("Original Samples", f"{len(signal):,}")
    signal_col2.metric("Sampling Frequency", f"{fs:g} Hz")
    signal_col3.metric("Signal Duration", f"{len(signal) / fs:.2f} s")

    st.subheader("Original ECG Signal")
    original_count = min(len(signal), int(5 * fs))
    fig = plot_ecg(
        signal[:original_count],
        fs,
        title="Original ECG Signal — First 5 Seconds",
    )
    render_figure(fig)


# ============================================================
# PAGE: POWERLINE FILTERING
# ============================================================

if page == "Powerline filtering":
    st.write(
        "A synthetic 50 Hz sinusoidal interference is added to the ECG. "
        "The IIR notch filter is then used to attenuate the powerline component."
    )

    if st.button("Simulate 50 Hz Noise", key="simulate_powerline"):
        try:
            with st.spinner("Generating 50 Hz interference..."):
                generated = add_powerline_noise(
                    signal,
                    fs,
                    frequency=50,
                    target_snr_db=10,
                )
                st.session_state.powerline_noisy = extract_signal(generated)
                st.session_state.powerline_filtered = None
        except Exception as error:
            st.error(f"Powerline-noise simulation failed: {error}")

    if st.session_state.powerline_noisy is not None:
        powerline_noisy = as_float_array(
            st.session_state.powerline_noisy, "powerline noisy ECG"
        )
        ensure_same_length(signal, powerline_noisy)

        st.success("50 Hz interference generated.")
        show_signal_comparison(
            signal,
            powerline_noisy,
            fs,
            "Clean ECG",
            "ECG with 50 Hz Interference",
        )

        st.subheader("IIR Notch Filter")
        st.write(
            "The notch filter is centered at 50 Hz. Its purpose is to suppress "
            "the narrowband powerline component while preserving the ECG waveform."
        )

        if st.button("Apply 50 Hz Notch Filter", key="apply_notch"):
            try:
                with st.spinner("Applying IIR notch filter..."):
                    # The project's remove_powerline_noise function uses its
                    # own default quality factor unless explicitly configured.
                    st.session_state.powerline_filtered = safe_filter_call(
                        remove_powerline_noise,
                        powerline_noisy,
                        fs,
                        frequency=50,
                    )
            except Exception as error:
                st.error(f"Notch filtering failed: {error}")

        if st.session_state.powerline_filtered is not None:
            powerline_filtered = as_float_array(
                st.session_state.powerline_filtered, "filtered ECG"
            )

            # Apply the same filter to the clean reference. This avoids counting
            # the filter's own frequency response as residual added noise.
            clean_notch_reference = safe_filter_call(
                remove_powerline_noise,
                signal,
                fs,
                frequency=50,
            )

            try:
                powerline_metrics = display_filter_metrics(
                    signal,
                    powerline_noisy,
                    clean_notch_reference,
                    powerline_filtered,
                    "Powerline Filtering Performance",
                )
            except Exception as error:
                st.warning(f"Could not calculate filtering metrics: {error}")
                powerline_metrics = None

            st.subheader("Time-Domain Result")
            show_signal_comparison(
                powerline_noisy,
                powerline_filtered,
                fs,
                "Before Notch Filtering",
                "After Notch Filtering",
            )

            st.subheader("Frequency-Domain Result (FFT)")
            show_frequency_comparison(
                powerline_noisy,
                powerline_filtered,
                fs,
                "Spectrum Before Notch",
                "Spectrum After Notch",
            )

            if powerline_metrics is not None:
                st.caption(
                    "Before-filter metrics use the original clean ECG. After-filter "
                    "metrics use the clean ECG processed by the same notch filter, "
                    "so the filter's intended response is not counted as residual noise."
                )


# ============================================================
# PAGE: BASELINE CORRECTION
# ============================================================

if page == "Baseline correction":
    st.write(
        "Baseline wander is simulated as a low-frequency drift. "
        "A Butterworth high-pass filter is used to attenuate this drift."
    )

    if st.button("Simulate Baseline Wander", key="simulate_baseline"):
        try:
            with st.spinner("Generating baseline wander..."):
                generated = add_baseline_wander(
                    signal,
                    fs,
                    frequency=0.3,
                    amplitude=0.2,
                )
                st.session_state.baseline_noisy = extract_signal(generated)
                st.session_state.baseline_filtered = None
        except Exception as error:
            st.error(f"Baseline-wander simulation failed: {error}")

    if st.session_state.baseline_noisy is not None:
        baseline_noisy = as_float_array(
            st.session_state.baseline_noisy, "baseline-wander ECG"
        )
        ensure_same_length(signal, baseline_noisy)

        st.success("Baseline wander generated.")
        show_signal_comparison(
            signal,
            baseline_noisy,
            fs,
            "Clean ECG",
            "ECG with Baseline Wander",
        )

        st.subheader("Butterworth High-Pass Filter")
        st.write(
            "The high-pass filter uses a 0.5 Hz cutoff to reduce slow baseline "
            "movement. The output must still be inspected for morphology changes."
        )

        if st.button("Apply High-Pass Filter", key="apply_highpass"):
            try:
                with st.spinner("Applying Butterworth high-pass filter..."):
                    st.session_state.baseline_filtered = safe_filter_call(
                        remove_baseline_wander,
                        baseline_noisy,
                        fs,
                        cutoff=0.5,
                    )
            except Exception as error:
                st.error(f"High-pass filtering failed: {error}")

        if st.session_state.baseline_filtered is not None:
            baseline_filtered = as_float_array(
                st.session_state.baseline_filtered, "baseline-filtered ECG"
            )

            clean_baseline_reference = safe_filter_call(
                remove_baseline_wander,
                signal,
                fs,
                cutoff=0.5,
            )

            try:
                display_filter_metrics(
                    signal,
                    baseline_noisy,
                    clean_baseline_reference,
                    baseline_filtered,
                    "Baseline-Wander Filtering Performance",
                )
            except Exception as error:
                st.warning(f"Could not calculate filtering metrics: {error}")

            st.subheader("Time-Domain Result")
            show_signal_comparison(
                baseline_noisy,
                baseline_filtered,
                fs,
                "Before High-Pass Filtering",
                "After High-Pass Filtering",
            )

            st.subheader("Frequency-Domain Result (FFT)")
            show_frequency_comparison(
                baseline_noisy,
                baseline_filtered,
                fs,
                "Spectrum Before High-Pass",
                "Spectrum After High-Pass",
            )


# ============================================================
# PAGE: COMBINED PIPELINE
# ============================================================

if page == "Combined pipeline":
    st.write(
        "This experiment combines baseline wander and 50 Hz powerline "
        "interference, then processes the signal using two cascaded filters."
    )

    if st.button("Generate Combined Noisy ECG", key="generate_combined"):
        try:
            with st.spinner("Generating combined interference..."):
                baseline_result = add_baseline_wander(
                    signal,
                    fs,
                    frequency=0.3,
                    amplitude=0.2,
                )
                baseline_component = extract_signal(baseline_result)

                powerline_result = add_powerline_noise(
                    baseline_component,
                    fs,
                    frequency=50,
                    target_snr_db=10,
                )
                combined_component = extract_signal(powerline_result)

                ensure_same_length(signal, combined_component)

                st.session_state.combined_noisy = combined_component
                st.session_state.combined_stage1 = None
                st.session_state.combined_filtered = None
        except Exception as error:
            st.error(f"Combined-noise generation failed: {error}")

    if st.session_state.combined_noisy is not None:
        combined_noisy = as_float_array(
            st.session_state.combined_noisy, "combined noisy ECG"
        )
        ensure_same_length(signal, combined_noisy)

        st.success("Combined interference generated.")
        show_signal_comparison(
            signal,
            combined_noisy,
            fs,
            "Clean ECG",
            "ECG with Combined Noise",
        )

        st.subheader("Complete DSP Pipeline")
        st.markdown(
            """
            1. **Stage 1 — Butterworth High-Pass:** attenuates low-frequency baseline wander.
            2. **Stage 2 — IIR Notch:** attenuates the 50 Hz powerline component.
            """
        )

        if st.button("Run Complete DSP Pipeline", key="run_pipeline"):
            try:
                with st.spinner("Running the cascaded DSP filters..."):
                    stage1 = safe_filter_call(
                        remove_baseline_wander,
                        combined_noisy,
                        fs,
                        cutoff=0.5,
                    )
                    stage2 = safe_filter_call(
                        remove_powerline_noise,
                        stage1,
                        fs,
                        frequency=50,
                    )

                    st.session_state.combined_stage1 = stage1
                    st.session_state.combined_filtered = stage2
            except Exception as error:
                st.error(f"DSP pipeline failed: {error}")

        if st.session_state.combined_filtered is not None:
            combined_stage1 = as_float_array(
                st.session_state.combined_stage1, "stage-one ECG"
            )
            combined_filtered = as_float_array(
                st.session_state.combined_filtered, "processed ECG"
            )

            clean_stage1 = safe_filter_call(
                remove_baseline_wander,
                signal,
                fs,
                cutoff=0.5,
            )
            clean_combined_reference = safe_filter_call(
                remove_powerline_noise,
                clean_stage1,
                fs,
                frequency=50,
            )

            try:
                display_filter_metrics(
                    signal,
                    combined_noisy,
                    clean_combined_reference,
                    combined_filtered,
                    "Combined Pipeline Performance",
                )
            except Exception as error:
                st.warning(f"Could not calculate pipeline metrics: {error}")

            st.subheader("Complete Pipeline — Before and After")
            show_signal_comparison(
                combined_noisy,
                combined_filtered,
                fs,
                "Before Complete Processing",
                "After Complete Processing",
            )

            st.subheader("Frequency-Domain Comparison")
            show_frequency_comparison(
                combined_noisy,
                combined_filtered,
                fs,
                "Combined Noise Spectrum",
                "Processed ECG Spectrum",
            )

            st.subheader("Individual Processing Stages")
            show_signal_comparison(
                combined_noisy,
                combined_stage1,
                fs,
                "Input: Combined Noise",
                "Stage 1: High-Pass Output",
            )
            show_signal_comparison(
                combined_stage1,
                combined_filtered,
                fs,
                "Stage 1: High-Pass Output",
                "Stage 2: Notch Output",
            )

            stage_col1, stage_col2 = st.columns(2)
            stage_col1.metric("Original Samples", f"{len(signal):,}")
            stage_col2.metric("Processed Samples", f"{len(combined_filtered):,}")

            if len(signal) == len(combined_filtered):
                st.success("The processing pipeline preserved the sample count.")
            else:
                st.error("The processing pipeline changed the sample count.")


# ============================================================
# PAGE: R-PEAK DETECTION
# ============================================================

if page == "R-peak detection":
    st.write(
        "Detected R-peaks are compared with valid MIT-BIH beat annotations "
        "(N, A, V, /, f). Non-beat rhythm and signal markers are excluded. "
        "The evaluation uses a one-to-one matching tolerance of 50 milliseconds."
    )

    if st.button("Run R-Peak Detection", key="run_detection"):
        try:
            with st.spinner("Detecting R-peaks and evaluating performance..."):
                detected_peaks = np.asarray(
                    detect_r_peaks(signal, fs), dtype=int
                )
                heart_rate = float(
                    calculate_heart_rate(detected_peaks, fs)
                )
                if annotation_symbols is not None:
                    evaluation = evaluate_detection(
                        detected_peaks,
                        reference_beats,
                        fs,
                        tolerance_seconds=0.05,
                    )
                else:
                    evaluation = None
                    st.warning(
                        "Beat annotation symbols are unavailable. Detection metrics "
                        "are hidden rather than calculated against non-beat markers."
                    )

                # HRV must use beat annotations only. MIT-BIH also contains
                # non-beat markers, so passing the unfiltered annotation stream
                # would create invalid RR intervals around those markers.
                hrv_results = None
                if annotation_symbols is not None and beat_annotations.size >= 3:
                    try:
                        hrv_results = calculate_hrv(
                            beat_annotations,
                            fs,
                            beat_symbols=beat_symbols,
                        )
                    except ValueError as hrv_error:
                        st.warning(f"HRV could not be calculated: {hrv_error}")
                else:
                    st.warning(
                        "HRV is unavailable because valid beat annotations and "
                        "their symbols are not available."
                    )

                st.session_state.detection_results = {
                    "detected_peaks": detected_peaks,
                    "heart_rate": heart_rate,
                    "evaluation": evaluation,
                }
                st.session_state.hrv_results = hrv_results

        except Exception as error:
            st.error(f"R-peak detection failed: {error}")

    if st.session_state.detection_results is not None:
        detection = st.session_state.detection_results
        detected_peaks = np.asarray(detection["detected_peaks"], dtype=int)
        heart_rate = float(detection["heart_rate"])
        evaluation = detection["evaluation"]

        st.success("R-Peak Detection Completed Successfully")

        col1, col2 = st.columns(2)
        col1.metric("Detected R-Peaks", f"{len(detected_peaks):,}")
        col2.metric("Average Heart Rate", f"{heart_rate:.2f} BPM")

        if evaluation is not None:
            st.subheader("Detection Performance")
            p_col, s_col, f_col = st.columns(3)
            p_col.metric(
                "Precision",
                f"{float(evaluation['precision']) * 100:.3f}%",
            )
            s_col.metric(
                "Sensitivity",
                f"{float(evaluation['sensitivity']) * 100:.3f}%",
            )
            f_col.metric(
                "F1 Score",
                f"{float(evaluation['f1_score']) * 100:.3f}%",
            )

            st.subheader("Detection Evaluation")
            tp_col, fp_col, fn_col = st.columns(3)
            tp_col.metric("True Positives", f"{evaluation['true_positives']:,}")
            fp_col.metric("False Positives", f"{evaluation['false_positives']:,}")
            fn_col.metric("False Negatives", f"{evaluation['false_negatives']:,}")
        else:
            st.warning("Precision, sensitivity, and F1 are unavailable without valid beat symbols.")

        st.subheader("R-Peak Detection Visualization")
        fig = plot_r_peaks(
            signal=signal,
            sampling_rate=fs,
            detected_peaks=detected_peaks,
            reference_peaks=reference_beats,
            duration=5,
        )
        render_figure(fig)

        st.caption(
            "Red circles: detected R-peaks. Green crosses: valid MIT-BIH beat "
            "annotations. Matching tolerance for metrics: 50 ms."
        )
    else:
        st.info("Run R-Peak Detection to calculate heart rate and detection metrics.")


# ============================================================
# PAGE: HRV ANALYSIS
# ============================================================

if page == "HRV analysis":
    hrv_results = st.session_state.hrv_results

    if hrv_results is None:
        st.info("Run R-Peak Detection to calculate HRV metrics.")
    else:
        st.caption(
            "HRV is calculated using MIT-BIH reference beat annotations, "
            "not the detected R-peaks. Only intervals between two consecutive "
            "normal (N) beats are included in the NN series. Implausible and "
            "outlier intervals are excluded using the configured screening criteria."
        )

        # Accept the key names used by the current HRV module and provide
        # a fallback for earlier versions of the module.
        if "nn_intervals_ms" in hrv_results:
            intervals_ms = np.asarray(
                hrv_results["nn_intervals_ms"], dtype=float
            )
            interval_label = "NN Intervals"
            interval_description = (
                "Cleaned NN intervals after the project's artifact-screening stage."
            )
        elif "nn_intervals" in hrv_results:
            intervals_ms = (
                np.asarray(hrv_results["nn_intervals"], dtype=float) * 1000.0
            )
            interval_label = "NN Intervals"
            interval_description = (
                "Cleaned NN intervals after the project's artifact-screening stage."
            )
        elif "rr_intervals" in hrv_results:
            intervals_ms = (
                np.asarray(hrv_results["rr_intervals"], dtype=float) * 1000.0
            )
            interval_label = "RR Intervals"
            interval_description = (
                "Raw intervals between consecutive reference R-peaks."
            )
        else:
            intervals_ms = np.array([], dtype=float)
            interval_label = "Intervals"
            interval_description = "No interval series was returned by the HRV module."

        metric_col1, metric_col2, metric_col3 = st.columns(3)
        metric_col1.metric(
            "Mean NN",
            f"{float(hrv_results.get('mean_nn_ms', hrv_results.get('mean_rr_ms', np.nan))):.2f} ms",
        )
        metric_col2.metric(
            "SDNN",
            (
                f"{float(hrv_results['sdnn_ms']):.2f} ms"
                if np.isfinite(hrv_results.get("sdnn_ms", np.nan))
                else "N/A"
            ),
        )
        metric_col3.metric(
            "RMSSD",
            (
                f"{float(hrv_results['rmssd_ms']):.2f} ms"
                if np.isfinite(hrv_results.get("rmssd_ms", np.nan))
                else "N/A"
            ),
        )

        metric_col4, metric_col5 = st.columns(2)
        metric_col4.metric(
            "pNN50",
            (
                f"{float(hrv_results['pnn50_percent']):.2f}%"
                if np.isfinite(hrv_results.get("pnn50_percent", np.nan))
                else "N/A"
            ),
        )
        metric_col5.metric(
            "Average Heart Rate",
            f"{float(hrv_results.get('average_heart_rate', np.nan)):.2f} BPM",
        )

        count_col1, count_col2, count_col3 = st.columns(3)
        count_col1.metric(
            "Normal Reference Beats",
            f"{int(hrv_results.get('normal_beat_count', 0)):,}",
        )
        count_col2.metric(
            "Valid NN Intervals",
            f"{int(hrv_results.get('valid_nn_count', len(intervals_ms))):,}",
        )
        count_col3.metric(
            "Rejected NN Intervals",
            f"{int(hrv_results.get('removed_interval_count', 0)):,}",
        )

        intervals_ms = intervals_ms[
            np.isfinite(intervals_ms) & (intervals_ms > 0)
        ]

        st.subheader(f"{interval_label} Variation")
        if intervals_ms.size:
            if "nn_interval_indices" in hrv_results:
                # The HRV module may return indices of the original RR intervals
                # that survived normal-beat selection and artifact screening.
                interval_indices = np.asarray(
                    hrv_results["nn_interval_indices"], dtype=int
                )
                ending_indices = interval_indices + 1

                if (
                    ending_indices.size == intervals_ms.size
                    and np.all(ending_indices < beat_annotations.size)
                ):
                    elapsed_time = beat_annotations[ending_indices] / fs
                else:
                    elapsed_time = np.cumsum(intervals_ms) / 1000.0
            else:
                elapsed_time = np.cumsum(intervals_ms) / 1000.0

            fig, ax = plt.subplots(figsize=(12, 4))
            ax.plot(
                elapsed_time,
                intervals_ms,
                marker=".",
                markersize=3,
                linewidth=0.8,
                label=interval_label,
            )
            ax.set_title(f"{interval_label} Variation")
            ax.set_xlabel("Elapsed Time (seconds)")
            ax.set_ylabel("Interval Duration (ms)")
            ax.grid(True, alpha=0.3)
            ax.legend()
            fig.tight_layout()
            render_figure(fig)

            st.caption(interval_description)
            summary_col1, summary_col2 = st.columns(2)
            summary_col1.metric("Intervals Displayed", f"{len(intervals_ms):,}")
            summary_col2.metric(
                "Mean Displayed Interval",
                f"{np.mean(intervals_ms):.2f} ms",
            )
        else:
            st.info("No valid intervals are available for HRV visualization.")

        st.caption(
            "SDNN: standard deviation of retained NN intervals. RMSSD: root mean "
            "square of successive NN-interval differences. pNN50: percentage of "
            "successive differences greater than 50 ms. These are educational "
            "signal-analysis outputs, not a medical diagnosis."
        )



# ============================================================
# PAGE: DSP CONCEPTS & APPLICATIONS LAB
# ============================================================

if page == "DSP Concepts Lab":
    st.write(
        "A practical companion to the course lectures. Each experiment below "
        "uses the selected MIT-BIH ECG record and connects the mathematical "
        "concept to an actual signal-processing task."
    )
    st.info(
        "The demonstrations use the loaded MIT-BIH record. Filter designs and "
        "plots are educational experiments; they are not clinical settings."
    )

    # Use a bounded segment for responsive plots and direct DFT calculations.
    max_seconds = min(8.0, len(signal) / fs)
    if max_seconds <= 0:
        st.error("The selected ECG record is empty.")
        st.stop()
    segment_seconds = st.slider(
        "ECG segment duration for experiments (seconds)",
        min_value=1.0,
        max_value=float(max(1.0, min(8.0, np.floor(max_seconds)))),
        value=float(max(1.0, min(5.0, np.floor(max_seconds)))),
        step=1.0,
        key="concept_segment_seconds",
    )
    n_segment = min(len(signal), int(segment_seconds * fs))
    x = as_float_array(signal[:n_segment], "DSP concepts ECG segment")
    x = x - np.mean(x)
    time_axis = np.arange(len(x)) / fs

    st.subheader("Experiment 1 — FIR vs IIR Filtering")
    st.markdown(
        "Both filters are designed as ECG band-pass filters. FIR uses a finite "
        "impulse response; IIR uses a recursive Butterworth implementation."
    )
    fir_taps = st.select_slider(
        "FIR number of taps",
        options=[31, 51, 81, 101, 151],
        value=101,
        key="concept_fir_taps",
    )
    iir_order = st.select_slider(
        "IIR Butterworth order",
        options=[2, 3, 4, 5, 6],
        value=4,
        key="concept_iir_order",
    )
    low_cut = 0.5
    high_cut = min(40.0, fs / 2 - 1.0)
    try:
        fir_b = scipy_signal.firwin(
            int(fir_taps), [low_cut, high_cut],
            pass_zero=False, fs=fs, window="hamming"
        )
        fir_a = np.array([1.0])
        iir_b, iir_a = scipy_signal.butter(
            int(iir_order), [low_cut, high_cut],
            btype="bandpass", fs=fs, output="ba"
        )
        fir_y = scipy_signal.lfilter(fir_b, fir_a, x)
        iir_y = scipy_signal.lfilter(iir_b, iir_a, x)

        c1, c2 = st.columns(2)
        with c1:
            st.metric("FIR coefficients", len(fir_b))
            st.metric("FIR group-delay estimate", f"{(len(fir_b)-1)/(2*fs)*1000:.1f} ms")
        with c2:
            st.metric("IIR order", int(iir_order))
            st.metric("IIR poles", len(np.roots(iir_a)))

        st.subheader("ECG output comparison")
        show_signal_comparison(
            x, fir_y, fs, "ECG input (DC removed)", "FIR band-pass output",
            seconds=min(5, len(x) / fs)
        )
        show_signal_comparison(
            x, iir_y, fs, "ECG input (DC removed)", "IIR Butterworth output",
            seconds=min(5, len(x) / fs)
        )

        w_fir, h_fir = scipy_signal.freqz(fir_b, fir_a, worN=2048, fs=fs)
        w_iir, h_iir = scipy_signal.freqz(iir_b, iir_a, worN=2048, fs=fs)
        fig, ax = plt.subplots(figsize=(11, 4))
        ax.plot(w_fir, 20*np.log10(np.maximum(np.abs(h_fir), 1e-10)), label="FIR")
        ax.plot(w_iir, 20*np.log10(np.maximum(np.abs(h_iir), 1e-10)), label="IIR")
        ax.set_xlim(0, min(80, fs/2))
        ax.set_ylim(-100, 10)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Magnitude (dB)")
        ax.set_title("FIR and IIR Magnitude Responses")
        ax.legend()
        fig.tight_layout()
        render_figure(fig)

        st.caption(
            "The displayed outputs use causal lfilter processing. FIR has a finite "
            "impulse response and linear phase for this symmetric design; IIR is "
            "recursive and generally has nonlinear phase."
        )
    except Exception as error:
        st.error(f"FIR/IIR experiment failed: {error}")

    st.divider()
    st.subheader("Experiment 2 — Z-Transform, Poles, Zeros, ROC & Stability")
    st.markdown(
        "For a causal LTI filter, the transfer function is represented by "
        r"$H(z)=B(z)/A(z)$. Its poles are the roots of the denominator and its "
        "zeros are the roots of the numerator."
    )
    z_filter = st.selectbox(
        "Choose a filter for Z-domain analysis",
        ["IIR Butterworth", "FIR band-pass"],
        key="concept_z_filter",
    )

    if z_filter == "IIR Butterworth":
        z_b, z_a = np.asarray(iir_b, dtype=float), np.asarray(iir_a, dtype=float)
        filter_kind = "IIR"
    else:
        z_b, z_a = np.asarray(fir_b, dtype=float), np.asarray(fir_a, dtype=float)
        filter_kind = "FIR"

    # Convert H(z) from powers of z^-1 to ordinary polynomials in z.
    # Padding the shorter coefficient array at the END preserves the FIR
    # denominator z^M and therefore its M poles at the origin.
    poly_len = max(len(z_b), len(z_a))
    b_z = np.pad(z_b, (0, poly_len - len(z_b)))
    a_z = np.pad(z_a, (0, poly_len - len(z_a)))
    zeros_all = np.roots(b_z) if np.any(np.abs(b_z) > 0) else np.array([], dtype=complex)
    poles_all = np.roots(a_z) if np.any(np.abs(a_z) > 0) else np.array([], dtype=complex)

    # Cancel common roots numerically before reporting the reduced transfer function.
    poles_remaining = list(poles_all)
    zeros_remaining = []
    for zero in zeros_all:
        match = next(
            (i for i, pole in enumerate(poles_remaining)
             if abs(zero - pole) <= 1e-7 * (1 + abs(zero))),
            None,
        )
        if match is None:
            zeros_remaining.append(zero)
        else:
            poles_remaining.pop(match)
    zeros = np.asarray(zeros_remaining, dtype=complex)
    poles = np.asarray(poles_remaining, dtype=complex)
    pole_radii = np.abs(poles)
    max_pole_radius = float(np.max(pole_radii)) if poles.size else 0.0
    causal_stable = bool(np.all(pole_radii < 1.0 - 1e-9))

    zc1, zc2, zc3 = st.columns(3)
    zc1.metric("Zeros", f"{len(zeros):,}")
    zc2.metric("Poles", f"{len(poles):,}")
    zc3.metric("Causal stability", "Stable" if causal_stable else "Unstable")

    fig, ax = plt.subplots(figsize=(8, 7))
    theta = np.linspace(0, 2 * np.pi, 600)
    ax.plot(np.cos(theta), np.sin(theta), "--", color="#7f969e",
            linewidth=1.2, label="Unit circle")
    if zeros.size:
        ax.scatter(zeros.real, zeros.imag, marker="o", facecolors="none",
                   edgecolors="#35d9ff", s=65, linewidths=1.5,
                   label="Zeros", zorder=3)
    if poles.size:
        ax.scatter(poles.real, poles.imag, marker="x", color="#ff5d6c",
                   s=65, linewidths=1.8, label="Poles", zorder=4)
    ax.axhline(0, color="#3dfc9e", linewidth=0.9, alpha=0.8)
    ax.axvline(0, color="#3dfc9e", linewidth=0.9, alpha=0.8)
    all_roots = np.concatenate([zeros, poles]) if (zeros.size or poles.size) else np.array([0j])
    extent = min(max(1.15, float(np.max(np.abs(all_roots))) * 1.12), 3.0)
    ax.set_xlim(-extent, extent)
    ax.set_ylim(-extent, extent)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Real")
    ax.set_ylabel("Imaginary")
    ax.set_title(f"{filter_kind} Pole-Zero Plot with Unit Circle")
    ax.legend(loc="best")
    fig.tight_layout()
    render_figure(fig)

    if filter_kind == "FIR":
        st.write(
            f"Equivalent z-polynomial: {len(poles)} pole(s) at the origin "
            "before any pole-zero cancellation."
        )
        st.success(
            "This causal FIR filter is BIBO stable because its impulse response "
            "has finite duration. Its ROC is the entire z-plane except any "
            "origin singularity remaining after pole-zero cancellation."
        )
    elif causal_stable:
        st.success(
            f"All {len(poles)} poles are strictly inside the unit circle "
            f"(maximum pole radius = {max_pole_radius:.6f}). For the causal "
            "realization, the ROC is outside the outermost pole and includes "
            "the unit circle, so the system is BIBO stable."
        )
    else:
        st.warning(
            f"The maximum pole radius is {max_pole_radius:.6f}. At least one "
            "pole is on or outside the unit circle, so the causal realization "
            "is not BIBO stable."
        )
    st.caption(
        "Pole-zero counts are computed from the equivalent polynomials in z, "
        "with common roots cancelled numerically. ROC statements assume a "
        "causal (right-sided) realization; a different-sided sequence can "
        "have a different ROC."
    )

    st.divider()
    st.subheader("Experiment 3 — DTFT and Frequency Response")
    st.markdown(
        "The DTFT is continuous in digital frequency. For a rational LTI system, "
        "evaluating its Z-transform on the unit circle (z = eʲω) gives the "
        "frequency response, provided the unit circle belongs to the ROC."
    )
    dtft_b, dtft_a = (iir_b, iir_a) if z_filter == "IIR Butterworth" else (fir_b, fir_a)
    f_dtft, h_dtft = scipy_signal.freqz(dtft_b, dtft_a, worN=2048, fs=fs)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    ax1.plot(f_dtft, 20*np.log10(np.maximum(np.abs(h_dtft), 1e-10)))
    ax1.set_ylabel("Magnitude (dB)")
    ax1.set_title("DTFT / LTI Frequency Response")
    ax1.set_xlim(0, min(80, fs/2))
    ax2.plot(f_dtft, np.unwrap(np.angle(h_dtft)))
    ax2.set_xlabel("Frequency (Hz)")
    ax2.set_ylabel("Phase (radians)")
    fig.tight_layout()
    render_figure(fig)
    st.caption(
        "This is the filter frequency response evaluated on the unit circle, "
        "not a claim that a finite-length FFT plot is itself a separate DTFT implementation."
    )

    st.divider()
    st.subheader("Experiment 4 — DFT vs FFT")
    st.markdown(
        "The DFT is calculated directly from its summation for a short ECG block, "
        "then compared with the FFT algorithm, which computes the same DFT more efficiently."
    )
    dft_n = min(128, len(x))
    dft_x = x[:dft_n]
    n_idx = np.arange(dft_n)
    k_idx = np.arange(dft_n)
    dft_matrix = np.exp(-2j * np.pi * np.outer(k_idx, n_idx) / dft_n)
    dft_direct = dft_matrix @ dft_x
    dft_fast = np.fft.fft(dft_x)
    dft_error = float(np.max(np.abs(dft_direct - dft_fast)))
    freqs = np.fft.fftfreq(dft_n, d=1/fs)
    positive = freqs >= 0
    dcol1, dcol2 = st.columns(2)
    dcol1.metric("DFT block length", dft_n)
    dcol2.metric("Maximum |DFT − FFT|", f"{dft_error:.3e}")
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(freqs[positive], np.abs(dft_direct[positive]), label="Direct DFT")
    ax.plot(freqs[positive], np.abs(dft_fast[positive]), "--", label="FFT")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude")
    ax.set_title("Direct DFT and FFT — Same Spectrum")
    ax.legend()
    fig.tight_layout()
    render_figure(fig)
    st.success("The direct DFT and FFT should agree up to floating-point numerical precision.")

    st.divider()
    st.subheader("Experiment 5 — Convolution and Impulse Response")
    st.markdown(
        "For an LTI system, y[n] = x[n] * h[n]. The following experiment "
        "compares direct linear convolution with the causal FIR filtering result."
    )
    conv_len = min(256, len(x))
    conv_x = x[:conv_len]
    conv_h = fir_b
    conv_direct = np.convolve(conv_x, conv_h, mode="full")
    conv_filter = scipy_signal.lfilter(conv_h, [1.0], conv_x)
    conv_error = float(np.max(np.abs(conv_direct[:conv_len] - conv_filter)))
    cc1, cc2 = st.columns(2)
    cc1.metric("Impulse-response length", len(conv_h))
    cc2.metric("Convolution / FIR output error", f"{conv_error:.3e}")
    fig, ax = plt.subplots(figsize=(11, 4))
    plot_count = min(500, len(conv_direct))
    ax.plot(np.arange(plot_count)/fs, conv_direct[:plot_count], label="Linear convolution")
    ax.plot(np.arange(conv_len)/fs, conv_filter, "--", label="lfilter output")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Amplitude")
    ax.set_title("Convolution and FIR Filtering")
    ax.legend()
    fig.tight_layout()
    render_figure(fig)

    st.divider()
    st.subheader("Experiment 6 — Z-Transform Special Cases")
    st.markdown(
        "These short sequence demonstrations follow the lecture's impulse, "
        "unit-step, time-shifting, and linearity properties."
    )
    special_choice = st.selectbox(
        "Select a sequence experiment",
        [
            "Impulse δ[n]",
            "Unit step u[n]",
            "Right-sided exponential aⁿu[n]",
            "Time shift u[n−k]",
            "Linearity: 2x₁[n] − x₂[n]",
        ],
        key="concept_special_case",
    )
    if special_choice == "Impulse δ[n]":
        ns = np.arange(-5, 16)
        ys = (ns == 0).astype(float)
        st.latex(r"\delta[n] \xleftrightarrow{\mathcal{Z}} 1,\quad ROC: \text{entire z-plane}")
    elif special_choice == "Unit step u[n]":
        ns = np.arange(-5, 16)
        ys = (ns >= 0).astype(float)
        st.latex(r"u[n] \xleftrightarrow{\mathcal{Z}} \frac{1}{1-z^{-1}},\quad ROC: |z|>1")
    elif special_choice == "Right-sided exponential aⁿu[n]":
        a_value = st.slider("a value", -0.9, 0.9, 0.5, 0.1, key="concept_a_value")
        ns = np.arange(-5, 26)
        ys = np.where(ns >= 0, a_value ** np.maximum(ns, 0), 0.0)
        st.latex(r"a^n u[n] \xleftrightarrow{\mathcal{Z}} \frac{1}{1-az^{-1}},\quad ROC: |z|>|a|")
    elif special_choice == "Time shift u[n−k]":
        k_shift = st.slider("Shift k", 1, 8, 3, key="concept_shift")
        ns = np.arange(-5, 21)
        ys = (ns >= k_shift).astype(float)
        st.latex(r"u[n-k] \xleftrightarrow{\mathcal{Z}} z^{-k}\frac{1}{1-z^{-1}},\quad ROC: |z|>1")
    else:
        ns = np.arange(-5, 21)
        x1 = np.where(ns >= 0, 0.7 ** np.maximum(ns, 0), 0.0)
        x2 = np.where(ns >= 0, 0.4 ** np.maximum(ns, 0), 0.0)
        ys = 2*x1 - x2
        st.latex(r"2x_1[n]-x_2[n] \xleftrightarrow{\mathcal{Z}} 2X_1(z)-X_2(z)")
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.stem(ns, ys)
    ax.set_xlabel("Sample index n")
    ax.set_ylabel("Amplitude")
    ax.set_title(f"Discrete sequence: {special_choice}")
    fig.tight_layout()
    render_figure(fig)
    st.caption(
        "These are discrete-time mathematical sequence demonstrations from the "
        "lecture. They complement the ECG experiments; they are not presented as "
        "measured physiological signals."
    )


st.divider()
st.caption(
    "Educational DSP prototype based on the MIT-BIH Arrhythmia Database. "
    "It is not intended for medical diagnosis or clinical decision-making."
)
