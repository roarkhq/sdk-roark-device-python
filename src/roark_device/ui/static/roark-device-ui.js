// <roark-device-ui>: the screen for a roark-device voice agent.
//
// Reads the device's local event stream (roark_device.ui, PROTOCOL.md) and shows an orb that
// follows the microphone and the speaker, live captions, action chips, confirmation cards,
// toasts and timers. Self-contained: one custom element with its own shadow DOM and styles.
// All motion is transform and opacity (compositor-only), so it stays smooth on small GPUs.
//
//   <script src="http://localhost:8787/roark-device-ui.js"></script>
//   <roark-device-ui mode="overlay"></roark-device-ui>
//
// Attributes:
//   src   the event stream (default: the server this script came from, /events, with the
//         page's ?token= when it has one)
//   mode  "page": a full screen with a resting orb and a hint while idle (the SDK's own page);
//         "overlay" (default): invisible while idle, over any page (a dashboard, a kiosk app)
//   hint  the idle hint in page mode (default: the device's, e.g. "Say “hey jarvis” or tap")
// Theming: CSS custom properties --roark-font, --roark-accent, --roark-bottom on the element.
(() => {
  if (customElements.get("roark-device-ui")) return;
  const SCRIPT = document.currentScript && document.currentScript.src;
  const DEFAULT_SRC = (() => {
    const src = SCRIPT ? new URL("/events", SCRIPT) : new URL("ws://127.0.0.1:8787/events");
    // A device that needs a token: the page's ?token= (or the script's) goes on the stream.
    const token = new URLSearchParams(location.search).get("token") || (SCRIPT && new URL(SCRIPT).searchParams.get("token"));
    if (token) src.searchParams.set("token", token);
    return src.href.replace(/^http/, "ws");
  })();
  const STATES = ["idle", "wake", "listening", "thinking", "speaking"];
  const STATUSES = ["pending", "done", "error"];
  const PROTOCOL = 1;

  const ICONS = {
    power: '<path d="M12 3v8"/><path d="M6.3 6.3a8 8 0 1 0 11.4 0"/>',
    light: '<path d="M9 18h6"/><path d="M10 21h4"/><path d="M12 3a6 6 0 0 0-3.6 10.8c.6.5 1 1.2 1 2V16h5.2v-.2c0-.8.4-1.5 1-2A6 6 0 0 0 12 3z"/>',
    light_off: '<path d="M9 18h6"/><path d="M10 21h4"/><path d="M12 3a6 6 0 0 0-3.6 10.8c.6.5 1 1.2 1 2V16h5.2v-.2c0-.8.4-1.5 1-2A6 6 0 0 0 12 3z"/><path d="M4 4l16 16"/>',
    thermo: '<path d="M14 14.8V5a2 2 0 0 0-4 0v9.8a4 4 0 1 0 4 0z"/>',
    eye: '<path d="M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/>',
    clock: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
    timer: '<circle cx="12" cy="13" r="8"/><path d="M12 9v4l2 2"/><path d="M10 2h4"/>',
    list: '<path d="M9 6h11M9 12h11M9 18h11"/><circle cx="4.5" cy="6" r="1"/><circle cx="4.5" cy="12" r="1"/><circle cx="4.5" cy="18" r="1"/>',
    media: '<path d="M8 5v14l11-7z"/>',
    volume: '<path d="M11 5 6 9H3v6h3l5 4z"/><path d="M15.5 8.5a5 5 0 0 1 0 7"/>',
    speaker: '<rect x="6" y="3" width="12" height="18" rx="2"/><circle cx="12" cy="14" r="3"/>',
    auto: '<path d="M12 3l1.8 4.7L18.5 9l-4.7 1.8L12 15.5l-1.8-4.7L5.5 9l4.7-1.3z"/><path d="M18 15l.8 2.2L21 18l-2.2.8L18 21l-.8-2.2L15 18l2.2-.8z"/>',
    check: '<path d="M5 12.5l4.5 4.5L19 7.5"/>',
    x: '<path d="M6 6l12 12M18 6 6 18"/>',
    trash: '<path d="M4 7h16"/><path d="M10 11v6M14 11v6"/><path d="M6 7l1 13h10l1-13"/><path d="M9 7V4h6v3"/>',
    mic: '<rect x="9" y="3" width="6" height="11" rx="3"/><path d="M5 11a7 7 0 0 0 14 0"/><path d="M12 18v3"/>',
  };
  const icon = (n) => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">${ICONS[n] || ICONS.auto}</svg>`;

  const CSS = `
  :host { all: initial; }
  * { box-sizing: border-box; }
  #root {
    --font: var(--roark-font, -apple-system, "SF Pro Display", "SF Pro Text", "Inter", "Segoe UI", system-ui, sans-serif);
    position: fixed; inset: 0; z-index: 2147483000; pointer-events: none;
    font-family: var(--font); color: #fff; -webkit-font-smoothing: antialiased;
    contain: strict;
  }

  /* ---------- scrim (readability for text over any dashboard) ---------- */
  .scrim {
    position: absolute; inset: auto 0 0 0; height: 55vh;
    background: linear-gradient(to top, rgba(6,6,14,.62), rgba(6,6,14,.28) 45%, transparent);
    opacity: 0; transition: opacity .45s ease;
  }
  #root.on .scrim { opacity: 1; }

  /* ---------- edge glow (Apple-Intelligence style) ----------
     Cheap on the i5/HD620: a thin moving colour line on each edge (small, unmasked layers that only
     translate) + static soft glow strips whose *opacity* follows the audio level. */
  .edge { position: absolute; inset: 0; opacity: 0; transition: opacity .18s ease-out; will-change: opacity; }
  #root.on .edge { opacity: 1; }
  .glowlvl { position: absolute; inset: 0; will-change: opacity; }
  .side { position: absolute; overflow: hidden; }
  .side.t { left: 0; right: 0; top: 0; height: 4px; } .side.b { left: 0; right: 0; bottom: 0; height: 4px; }
  .side.l { top: 0; bottom: 0; left: 0; width: 4px; }  .side.r { top: 0; bottom: 0; right: 0; width: 4px; }
  .flow { position: absolute; will-change: transform; animation-duration: 6s; animation-timing-function: linear;
    animation-iteration-count: infinite; animation-play-state: paused; }
  #root.on .flow { animation-play-state: running; }
  .t .flow, .b .flow { top: 0; bottom: 0; left: 0; width: 200%; background-size: 50% 100%; }
  .l .flow, .r .flow { left: 0; right: 0; top: 0; height: 200%; background-size: 100% 50%; }
  .t .flow { animation-name: fx; } .b .flow { animation-name: fx; animation-direction: reverse; }
  .r .flow { animation-name: fy; } .l .flow { animation-name: fy; animation-direction: reverse; }
  @keyframes fx { from { transform: translateX(-50%) } to { transform: translateX(0) } }
  @keyframes fy { from { transform: translateY(-50%) } to { transform: translateY(0) } }
  .t .cool, .b .cool { background-image: linear-gradient(90deg, #4f8cff, #8d6bff, #d05cff, #ff7ad9, #6fd6ff, #4f8cff); }
  .l .cool, .r .cool { background-image: linear-gradient(180deg, #4f8cff, #8d6bff, #d05cff, #ff7ad9, #6fd6ff, #4f8cff); }
  .t .warm, .b .warm { background-image: linear-gradient(90deg, #ff8a5c, #ff5f9e, #c56bff, #ffb35c, #ff6f7d, #ff8a5c); }
  .l .warm, .r .warm { background-image: linear-gradient(180deg, #ff8a5c, #ff5f9e, #c56bff, #ffb35c, #ff6f7d, #ff8a5c); }
  .warm { opacity: 0; transition: opacity .5s ease; }
  #root[data-state="speaking"] .warm { opacity: 1; }
  #root[data-state="thinking"] .flow { animation-duration: 1.8s; }
  /* soft inner glow: static gradients, pre-rastered once; only opacity changes */
  .glow { position: absolute; inset: 0; }
  .glow i { position: absolute; display: block; }
  .glow .gt { left: 0; right: 0; top: 0; height: 70px; }
  .glow .gb { left: 0; right: 0; bottom: 0; height: 70px; }
  .glow .gl { top: 0; bottom: 0; left: 0; width: 70px; }
  .glow .gr { top: 0; bottom: 0; right: 0; width: 70px; }
  .glow.cool .gt { background: linear-gradient(to bottom, rgba(120,110,255,.55), rgba(120,110,255,0)); }
  .glow.cool .gb { background: linear-gradient(to top, rgba(220,100,255,.55), rgba(220,100,255,0)); }
  .glow.cool .gl { background: linear-gradient(to right, rgba(80,150,255,.5), rgba(80,150,255,0)); }
  .glow.cool .gr { background: linear-gradient(to left, rgba(255,110,210,.5), rgba(255,110,210,0)); }
  .glow.warm .gt { background: linear-gradient(to bottom, rgba(255,140,90,.55), rgba(255,140,90,0)); }
  .glow.warm .gb { background: linear-gradient(to top, rgba(255,95,160,.55), rgba(255,95,160,0)); }
  .glow.warm .gl { background: linear-gradient(to right, rgba(200,110,255,.5), rgba(200,110,255,0)); }
  .glow.warm .gr { background: linear-gradient(to left, rgba(255,180,90,.5), rgba(255,180,90,0)); }
  .think-pulse { position: absolute; inset: 0; }
  #root[data-state="thinking"] .think-pulse { animation: pulse 1.2s ease-in-out infinite; }
  @keyframes spin { to { transform: rotate(360deg); } }
  @keyframes pulse { 0%,100% { opacity: .55 } 50% { opacity: 1 } }

  /* wake flash: the very first frame after the wake word */
  .flash { position: absolute; inset: 0; opacity: 0; border-radius: 26px;
    box-shadow: inset 0 0 120px 30px rgba(160,140,255,.55); will-change: opacity, transform; }
  #root.waking .flash { animation: flash .7s cubic-bezier(.2,.8,.2,1) both; }
  @keyframes flash { 0% { opacity: 0; transform: scale(1.04) } 12% { opacity: 1 } 100% { opacity: 0; transform: scale(1) } }

  /* ---------- bottom stack ---------- */
  .stack {
    position: absolute; left: 50%; bottom: var(--roark-bottom, 34px); transform: translateX(-50%);
    display: flex; flex-direction: column; align-items: center; gap: 14px; width: min(760px, 92vw);
  }

  /* ---------- liquid glass material ---------- */
  .glass {
    position: relative;
    background: linear-gradient(135deg, rgba(255,255,255,.14), rgba(255,255,255,.03) 40%, rgba(255,255,255,.06)), rgba(16,16,26,.42);
    -webkit-backdrop-filter: blur(28px) saturate(1.9) brightness(1.05);
    backdrop-filter: blur(28px) saturate(1.9) brightness(1.05);
    border: 1px solid rgba(255,255,255,.28);
    box-shadow:
      inset 0 1px 0 rgba(255,255,255,.55),
      inset 0 -1px 0 rgba(255,255,255,.08),
      inset 0 0 22px rgba(255,255,255,.06),
      0 18px 50px rgba(0,0,0,.35), 0 2px 8px rgba(0,0,0,.18);
  }
  .glass::before { /* specular highlight */
    content: ""; position: absolute; inset: 0; border-radius: inherit; pointer-events: none;
    background: radial-gradient(120% 80% at 15% -10%, rgba(255,255,255,.35), transparent 45%);
    mix-blend-mode: screen; opacity: .6;
  }

  /* ---------- orb ---------- */
  /* Touch targets exist only while active (an invisible idle orb used to swallow dashboard taps). */
  #root.on .orbwrap, #root.on .caption.show, #root.on .chip, #root.on .card.show { pointer-events: auto; cursor: pointer; }
  .orbwrap { position: relative; width: 108px; height: 108px; pointer-events: none;
    opacity: 0; transform: translateY(30px) scale(.4);
    transition: opacity .25s ease, transform .55s cubic-bezier(.34,1.56,.64,1); will-change: transform, opacity; }
  #root.on .orbwrap { opacity: 1; transform: none; }
  #root.idle-tap .orbwrap { opacity: 0; }
  .orb { position: absolute; inset: 0; border-radius: 50%; overflow: hidden; }
  .orb .lvl { position: absolute; inset: 0; will-change: transform; }
  .blob { position: absolute; width: 78%; height: 78%; border-radius: 50%; opacity: .95; will-change: transform; }
  .b1 { left: -8%; top: 4%;  background: radial-gradient(circle at 40% 40%, #5aa2ff, rgba(90,162,255,0) 70%); animation: o1 5.5s ease-in-out infinite; }
  .b2 { right: -10%; top: 12%; background: radial-gradient(circle at 50% 50%, #c25cff, rgba(194,92,255,0) 70%); animation: o2 6.5s ease-in-out infinite; }
  .b3 { left: 12%; bottom: -14%; background: radial-gradient(circle at 50% 50%, #ff6fb5, rgba(255,111,181,0) 70%); animation: o3 4.8s ease-in-out infinite; }
  .b4 { left: 22%; top: 20%; width: 56%; height: 56%; background: radial-gradient(circle, #7ff0ff, rgba(127,240,255,0) 70%); animation: o2 3.9s ease-in-out infinite reverse; opacity: .7; }
  #root[data-state="speaking"] .b1 { background: radial-gradient(circle at 40% 40%, #ff9a5c, rgba(255,154,92,0) 70%); }
  #root[data-state="speaking"] .b4 { background: radial-gradient(circle, #ffe08a, rgba(255,224,138,0) 70%); }
  #root[data-state="thinking"] .blob { animation-duration: 1.6s; }
  #root:not(.on) .blob { animation-play-state: paused; }
  @keyframes o1 { 0%,100% { transform: translate(0,0) scale(1) } 50% { transform: translate(18%,10%) scale(1.15) } }
  @keyframes o2 { 0%,100% { transform: translate(0,0) rotate(0) } 50% { transform: translate(-16%,14%) rotate(40deg) scale(.9) } }
  @keyframes o3 { 0%,100% { transform: translate(0,0) } 50% { transform: translate(12%,-18%) scale(1.2) } }
  .orb.glass { background: radial-gradient(circle at 50% 60%, rgba(28,22,56,.92), rgba(10,8,24,.96));
    -webkit-backdrop-filter: none; backdrop-filter: none; } /* opaque glass look, no per-frame backdrop blur */
  .gloss { position: absolute; inset: 0; border-radius: 50%; pointer-events: none;
    background:
      radial-gradient(60% 40% at 32% 18%, rgba(255,255,255,.75), rgba(255,255,255,0) 70%),
      radial-gradient(80% 50% at 50% 110%, rgba(255,255,255,.25), rgba(255,255,255,0) 70%);
    box-shadow: inset 0 0 0 1px rgba(255,255,255,.35), inset 0 -8px 18px rgba(255,255,255,.12); }
  .halo { position: absolute; inset: -40%; border-radius: 50%; pointer-events: none;
    background: radial-gradient(circle, rgba(150,120,255,.45), rgba(150,120,255,0) 62%);
    will-change: opacity; animation: pulse 2.4s ease-in-out infinite; animation-play-state: paused; }
  #root.on .halo { animation-play-state: running; }
  #root[data-state="speaking"] .halo { background: radial-gradient(circle, rgba(255,140,120,.45), rgba(255,140,120,0) 62%); }

  /* ---------- caption ---------- */
  .caption { max-width: 100%; border-radius: 26px; padding: 14px 22px; text-align: center;
    font-size: 23px; line-height: 1.32; letter-spacing: -.01em; font-weight: 500;
    opacity: 0; transform: translateY(10px) scale(.98); transition: opacity .25s ease, transform .35s cubic-bezier(.2,.8,.2,1); }
  .caption.show { opacity: 1; transform: none; }
  .caption .who { display: block; font-size: 12px; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; opacity: .55; margin-bottom: 4px; }
  .caption.user .txt { color: rgba(255,255,255,.82); }
  /* Three lines at most. Longer text overflows at the top, so the newest words stay in view. */
  .caption .txt { text-shadow: 0 1px 12px rgba(0,0,0,.35); max-height: calc(3 * 1.32em); overflow: hidden;
    display: flex; flex-direction: column; justify-content: flex-end; }

  /* ---------- action chips ---------- */
  .actions { display: flex; flex-wrap: wrap; justify-content: center; gap: 10px; }
  .chip { display: flex; align-items: center; gap: 10px; padding: 9px 16px 9px 10px; border-radius: 999px;
    font-size: 16px; font-weight: 500; white-space: nowrap;
    animation: chipIn .45s cubic-bezier(.34,1.56,.64,1) both; }
  .chip.out { animation: chipOut .35s ease forwards; }
  .chip .ic { width: 30px; height: 30px; border-radius: 50%; display: grid; place-items: center;
    background: rgba(255,255,255,.16); }
  .chip .ic svg, .card svg, .toast svg, .timer svg { width: 18px; height: 18px; }
  .chip .det { opacity: .7; }
  .chip .st { width: 20px; height: 20px; display: grid; place-items: center; margin-left: 2px; }
  .chip .st .spinner { width: 16px; height: 16px; border-radius: 50%; border: 2px solid rgba(255,255,255,.25);
    border-top-color: #fff; animation: spin .8s linear infinite; }
  .chip.done .st { color: #6dffb0; } .chip.error .st { color: #ff8a8a; }
  .chip.done .ic { background: rgba(109,255,176,.18); }
  @keyframes chipIn { from { opacity: 0; transform: translateY(12px) scale(.85) } to { opacity: 1; transform: none } }
  @keyframes chipOut { to { opacity: 0; transform: translateY(-6px) scale(.92) } }

  /* ---------- confirmation card ---------- */
  .card { width: min(620px, 92vw); border-radius: 30px; background-color: rgba(14,14,24,.38); padding: 20px 22px 18px; display: none; pointer-events: none; }
  .card.show { display: block; animation: cardIn .55s cubic-bezier(.34,1.4,.64,1) both; }
  .card.out { animation: cardOut .3s ease forwards; }
  @keyframes cardIn { from { opacity: 0; transform: translateY(24px) scale(.94) } to { opacity: 1; transform: none } }
  @keyframes cardOut { to { opacity: 0; transform: translateY(10px) scale(.97) } }
  .card .hdr { display: flex; align-items: center; gap: 12px; margin-bottom: 14px; }
  .card .badge { width: 40px; height: 40px; border-radius: 13px; display: grid; place-items: center;
    background: var(--roark-accent, linear-gradient(135deg, #7d6bff, #c45cff 55%, #ff7ad9)); box-shadow: 0 6px 18px rgba(160,90,255,.45); }
  .card .badge svg { width: 22px; height: 22px; }
  .card .kind { font-size: 12px; letter-spacing: .09em; text-transform: uppercase; opacity: .6; font-weight: 600; }
  .card .title { font-size: 21px; font-weight: 600; letter-spacing: -.01em; margin-top: 2px; }
  .card .rows { display: grid; grid-template-columns: auto 1fr; gap: 10px 16px; padding: 14px 16px;
    border-radius: 20px; background: rgba(0,0,0,.18); border: 1px solid rgba(255,255,255,.08); }
  .card .lbl { font-size: 13px; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; opacity: .55; padding-top: 3px; }
  .card .val { font-size: 18px; line-height: 1.35; }
  .card .hint { display: flex; align-items: center; justify-content: center; gap: 8px; margin-top: 14px; font-size: 16px; opacity: .85; }
  .card .hint svg { animation: pulse 1.4s ease-in-out infinite; }
  .card.danger .badge { background: linear-gradient(135deg, #ff6f7d, #ff9a5c); box-shadow: 0 6px 18px rgba(255,100,110,.45); }

  /* ---------- toast + timers ---------- */
  .toast { position: absolute; left: 50%; top: 28px; display: flex; align-items: center; gap: 12px;
    padding: 12px 20px 12px 12px; border-radius: 999px; font-size: 17px; font-weight: 500;
    transform: translate(-50%, -140%); opacity: 0; transition: transform .5s cubic-bezier(.34,1.56,.64,1), opacity .3s; }
  .toast.show { transform: translate(-50%, 0); opacity: 1; }
  .toast .ic { width: 32px; height: 32px; border-radius: 50%; display: grid; place-items: center; background: rgba(255,255,255,.18); }
  .toast.alert .ic { background: linear-gradient(135deg, #ff9a5c, #ff5f9e); }
  .toast .det { opacity: .7; }
  .timers { position: absolute; right: 24px; top: 24px; display: flex; flex-direction: column; gap: 8px; align-items: flex-end; }
  .timer { display: flex; align-items: center; gap: 10px; padding: 8px 16px 8px 10px; border-radius: 999px; font-size: 17px;
    font-variant-numeric: tabular-nums; font-weight: 600; animation: chipIn .45s cubic-bezier(.34,1.56,.64,1) both; }
  .timer .lab { font-weight: 500; opacity: .75; }

  @media (prefers-reduced-motion: reduce) { .spin, .blob { animation-duration: 30s !important; } }

  /* ---------- page mode: a resting orb and a hint while idle ---------- */
  :host([mode="page"]) .orbwrap { opacity: .55; transform: scale(.82); pointer-events: auto; cursor: pointer; }
  :host([mode="page"]) #root.on .orbwrap { opacity: 1; transform: none; }
  .hint-idle { font-size: 17px; opacity: 0; transition: opacity .4s ease; text-align: center; }
  :host([mode="page"]) #root:not(.on) .hint-idle { opacity: .6; }
  #root.on .hint-idle { display: none; }
  .nolink { position: absolute; left: 50%; top: 24px; transform: translateX(-50%); font-size: 14px; opacity: 0; transition: opacity .4s; }
  :host([mode="page"]) #root.unlinked .nolink { opacity: .5; }
  `;

  class RoarkDeviceUI extends HTMLElement {
    connectedCallback() {
      if (this._init) return;
      this._init = true;
      const root = this.attachShadow({ mode: "open" });
      root.innerHTML = `<style>${CSS}</style>
      <div id="root" data-state="idle">
        <div class="scrim"></div>
        <div class="edge">
          <div class="glowlvl"><div class="think-pulse"><div class="glow cool"><i class="gt"></i><i class="gb"></i><i class="gl"></i><i class="gr"></i></div><div class="glow warm"><i class="gt"></i><i class="gb"></i><i class="gl"></i><i class="gr"></i></div></div></div>
          <div class="side t"><div class="flow cool"></div><div class="flow warm"></div></div><div class="side b"><div class="flow cool"></div><div class="flow warm"></div></div><div class="side l"><div class="flow cool"></div><div class="flow warm"></div></div><div class="side r"><div class="flow cool"></div><div class="flow warm"></div></div>
          <div class="flash"></div>
        </div>
        <div class="nolink">Not connected to the device</div>
        <div class="timers"></div>
        <div class="toast glass"><div class="ic"></div><div><span class="ttl"></span> <span class="det"></span></div></div>
        <div class="stack">
          <div class="card glass"></div>
          <div class="actions"></div>
          <div class="caption glass"><span class="who"></span><span class="txt"></span></div>
          <div class="orbwrap">
            <div class="halo"></div>
            <div class="orb glass"><div class="lvl"><div class="blob b1"></div><div class="blob b2"></div><div class="blob b3"></div><div class="blob b4"></div></div><div class="gloss"></div></div>
          </div>
          <div class="hint-idle"></div>
        </div>
      </div>`;
      const $ = (s) => root.querySelector(s);
      this.$ = { root: $("#root"), glow: root.querySelectorAll(".glowlvl"), lvl: $(".orb .lvl"),
        caption: $(".caption"), who: $(".caption .who"), txt: $(".caption .txt"), actions: $(".actions"),
        card: $(".card"), toast: $(".toast"), timers: $(".timers"), hint: $(".hint-idle") };
      this.state = "idle";
      this.level = { mic: 0, speaker: 0 };
      this.call = null;
      this.smooth = 0;
      this.timers = [];
      this.chips = new Map();
      this.turn = { role: null, id: -1 };
      this.$.hint.textContent = this.getAttribute("hint") || "Tap to talk";
      this.setOffline(true);
      // While idle a tap on the orb starts a call; while active a tap anywhere on the stack ends it.
      $(".stack").addEventListener("click", () => {
        if (this.state === "idle") { if (this.getAttribute("mode") === "page") this.send({ type: "tap" }); }
        else this.dismiss();
      });
      this.connect();
      this._raf = (t) => this.frame(t);
      this._tick = setInterval(() => this.renderTimers(), 1000);
    }
    disconnectedCallback() {
      this._closed = true;
      clearInterval(this._tick); clearTimeout(this._rt);
      cancelAnimationFrame(this._frame); this._frame = 0;
      if (this.ws) this.ws.close();
    }

    // ------------------------------------------------------------------ socket
    connect() {
      if (this._closed) return;
      this.fails = this.fails || 0;
      let ws;
      try { ws = new WebSocket(this.getAttribute("src") || DEFAULT_SRC); } catch (e) { return this.retry(); }
      this.ws = ws;
      ws.onopen = () => { this.fails = 0; this.setOffline(false); };
      ws.onmessage = (e) => { try { this.onMsg(JSON.parse(e.data)); } catch (err) { /* ignore */ } };
      ws.onclose = () => { this.ws = null; this.setOffline(true); this.setState("idle"); this.retry(); };
      ws.onerror = () => {};
    }
    retry() {
      this.fails++;
      // Fast while the device restarts; back off on a machine that has no device.
      const delay = this.fails < 10 ? 1000 : this.fails < 20 ? 5000 : 60000;
      clearTimeout(this._rt);
      this._rt = setTimeout(() => this.connect(), delay);
    }
    send(m) { try { this.ws && this.ws.readyState === 1 && this.ws.send(JSON.stringify(m)); } catch (e) {} }
    setOffline(v) { this.$.root.classList.toggle("unlinked", v); }

    // Feed a message by hand (a demo, a test, or an app with its own transport).
    onMsg(m) {
      switch (m.type) {
        case "hello":
          if (m.protocol > PROTOCOL) console.warn(`roark-device-ui: protocol ${m.protocol} is newer than ${PROTOCOL}; update the UI`);
          if (m.hint && !this.getAttribute("hint")) this.$.hint.textContent = m.hint;
          break;
        case "state":
          if (m.call !== undefined && m.call !== this.call) { this.call = m.call; this.turn = { role: null, id: -1 }; }
          if (this.dismissedAt && m.state !== "wake" && m.state !== "idle" && performance.now() - this.dismissedAt < 1500) break;
          if (m.state === "wake") this.dismissedAt = 0;
          this.setState(m.state);
          break;
        case "level": this.level = m; break;
        case "transcript":
          // Turn ids start again at 1 in each call.
          if (m.call !== undefined && m.call !== this.call) { this.call = m.call; this.turn = { role: null, id: -1 }; }
          if (this.state !== "idle") this.caption(m);
          break;
        case "action": if (this.state !== "idle") this.action({ ...m, status: STATUSES.includes(m.status) ? m.status : "pending" }); break;
        case "confirm": if (this.state !== "idle") this.confirm(m); break;
        case "confirm_clear": this.clearConfirm(); break;
        case "toast": this.showToast(m); break;
        case "timers": this.timers = m.timers || []; this.renderTimers(); break;
      }
    }

    dismiss() {
      if (this.state === "idle") return;
      this.dismissedAt = performance.now();
      this.setState("idle");
      this.send({ type: "stop" });
    }

    // ------------------------------------------------------------------ state
    setState(s) {
      // A state this version does not know counts as some kind of active one.
      const known = STATES.includes(s);
      const r = this.$.root;
      const was = this.state;
      this.state = s;
      r.dataset.state = known ? s : "listening";
      const on = s !== "idle";
      r.classList.toggle("on", on);
      this.animate();
      if (s === "wake") {
        r.classList.remove("waking"); void r.offsetWidth; r.classList.add("waking");
        this.clearCaption();
      }
      if (!on && was !== "idle") {
        this.clearCaption();
        for (const [id, el] of this.chips) this.dropChip(id, el, 0);
        this.clearConfirm();
      }
    }

    // Frames are asked for only while there is something to move: a call, and the moment after
    // it in which the level falls back to rest. An idle page draws nothing.
    animate() { if (!this._frame && !this._closed) this._frame = requestAnimationFrame(this._raf); }
    frame(t) {
      this._frame = 0;
      if (this.state !== "idle" || this.smooth > 0) this.animate();
      if (t - (this._lastT || 0) < 32) return; // ~30 fps is plenty for level-following
      this._lastT = t;
      const lv = this.state === "speaking" ? this.level.speaker || 0 : this.state === "idle" ? 0 : this.level.mic || 0;
      const target = this.state === "thinking" ? 0.35 : this.state === "wake" ? 0.9 : lv;
      this.smooth += (target - this.smooth) * (target > this.smooth ? 0.35 : 0.12);
      if (this.state === "idle" && this.smooth < 0.01) this.smooth = 0; // at rest: the last frame
      const a = this.smooth;
      if (a !== this._applied && (a === 0 || Math.abs(a - (this._applied ?? -1)) > 0.015)) {
        this._applied = a;
        const op = (0.35 + 0.65 * Math.min(1, a * 1.4)).toFixed(2);
        for (const g of this.$.glow) g.style.opacity = op;
        this.$.lvl.style.transform = `scale(${(1 + a * 0.28).toFixed(3)})`;
      }
    }

    // ------------------------------------------------------------------ caption
    // One caption per turn: a later partial of the same turn replaces the text in place, a new
    // turn (a new id) replaces the caption, and an older turn's late message is ignored.
    caption(m) {
      const id = m.turn ?? 0;
      if (id < this.turn.id) return;
      this.turn = { role: m.role, id };
      const text = (m.text || "").trim();
      const c = this.$.caption;
      if (!text) return this.clearCaption();
      const user = m.role === "user";
      c.classList.toggle("user", user);
      this.$.who.textContent = user ? "You" : "";
      this.$.who.style.display = user ? "" : "none";
      this.$.txt.textContent = text;
      c.classList.add("show");
    }
    clearCaption() { this.$.caption.classList.remove("show"); this.turn = { role: null, id: -1 }; }

    // ------------------------------------------------------------------ chips
    action(m) {
      if (m.quiet && m.status === "pending") {
        // Shown only if it is still pending a moment later (a quick read needs no chip).
        clearTimeout(this._quiet && this._quiet[m.id]);
        this._quiet = this._quiet || {};
        this._quiet[m.id] = setTimeout(() => this.action({ ...m, quiet: false }), 1200);
        return;
      }
      if (this._quiet && this._quiet[m.id]) { clearTimeout(this._quiet[m.id]); delete this._quiet[m.id]; }
      let el = this.chips.get(m.id);
      if (!el) {
        if (m.quiet) return;
        el = document.createElement("div");
        el.className = "chip glass";
        this.$.actions.appendChild(el);
        this.chips.set(m.id, el);
        while (this.chips.size > 3) { const [k, v] = this.chips.entries().next().value; this.dropChip(k, v, 0); }
      }
      el.classList.toggle("done", m.status === "done");
      el.classList.toggle("error", m.status === "error");
      const st = m.status === "pending" ? '<div class="spinner"></div>' : icon(m.status === "done" ? "check" : "x");
      el.innerHTML = `<div class="ic">${icon(m.icon)}</div><div>${esc(m.title)}${m.detail ? ` <span class="det">· ${esc(m.detail)}</span>` : ""}</div><div class="st">${st}</div>`;
      if (m.status !== "pending") this.dropChip(m.id, el, 6000);
    }
    dropChip(id, el, ms) {
      clearTimeout(el._t);
      el._t = setTimeout(() => { el.classList.add("out"); setTimeout(() => el.remove(), 380); this.chips.delete(id); }, ms);
    }

    // ------------------------------------------------------------------ confirm card
    confirm(m) {
      const c = this.$.card;
      c.className = `card glass show ${m.tone === "danger" ? "danger" : ""}`;
      c.innerHTML = `<div class="hdr"><div class="badge">${icon(m.icon || (m.tone === "danger" ? "trash" : "auto"))}</div>
        <div><div class="kind">${esc(m.label || "Confirm")}</div><div class="title">${esc(m.title)}</div></div></div>
        ${(m.rows || []).length ? `<div class="rows">${m.rows.map(([l, v]) => `<div class="lbl">${esc(l)}</div><div class="val">${esc(v)}</div>`).join("")}</div>` : ""}
        <div class="hint">${icon("mic")}<span>${esc(m.hint || "Say “yes” to confirm")}</span></div>`;
    }
    clearConfirm() {
      const c = this.$.card;
      if (!c.classList.contains("show")) return;
      c.classList.add("out");
      setTimeout(() => { c.className = "card glass"; c.innerHTML = ""; }, 320);
    }

    // ------------------------------------------------------------------ toast / timers
    showToast(m) {
      const t = this.$.toast;
      t.classList.toggle("alert", !!m.alert);
      t.querySelector(".ic").innerHTML = icon(m.icon);
      t.querySelector(".ttl").textContent = m.title || "";
      t.querySelector(".det").textContent = m.detail ? `· ${m.detail}` : "";
      t.classList.add("show");
      clearTimeout(this._tt);
      this._tt = setTimeout(() => t.classList.remove("show"), m.alert ? 8000 : 3500);
    }
    renderTimers() {
      const now = Date.now();
      const box = this.$.timers;
      const want = this.timers.filter((t) => t.ends_at > now - 1000);
      const ids = new Set(want.map((t) => String(t.id)));
      for (const el of [...box.children]) if (!ids.has(el.dataset.id)) el.remove();
      for (const t of want) {
        let el = [...box.children].find((e) => e.dataset.id === String(t.id));
        if (!el) {
          el = document.createElement("div");
          el.className = "timer glass"; el.dataset.id = String(t.id);
          el.innerHTML = `${icon("timer")}<span class="lab"></span><span class="rem"></span>`;
          box.appendChild(el);
        }
        const s = Math.max(0, Math.round((t.ends_at - now) / 1000));
        const h = Math.floor(s / 3600), mm = Math.floor((s % 3600) / 60), ss = s % 60;
        el.querySelector(".lab").textContent = t.label;
        el.querySelector(".rem").textContent = (h ? `${h}:${String(mm).padStart(2, "0")}` : `${mm}`) + `:${String(ss).padStart(2, "0")}`;
      }
    }
  }

  function esc(s) { return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); }

  customElements.define("roark-device-ui", RoarkDeviceUI);
})();
