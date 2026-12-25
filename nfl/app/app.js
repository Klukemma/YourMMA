// YourNFL Pick Desk: the week's NFL games, the model's picks blended with
// the betting market, each team's form, and the model's own measured record.
//
// Data comes from data/*.json (served build) or from window.__YOURNFL_DATA__
// (the standalone file, nfl/engine/nfl_standalone.py). No module imports:
// the standalone build inlines this file as a classic script.

// desk.js:begin - copied from shared/desk.js by scripts/sync_desk.py; edit that file
// The Desk app chrome, shared by YourMMA, YourNFL and YourSoccer: install,
// the app menu, theme, the update notice, the icons and the small pieces
// every match card is built from. This file is the source;
// scripts/sync_desk.py copies it into every app's app.js, and a test fails
// if any copy drifts.
//
// No module syntax and one name (DESK): the MMA app runs as a module, the
// other apps and every standalone file as classic scripts, and the MMA
// standalone concatenates this with matchup.js.
const DESK = (() => {
  const ICONS = {
    list: '<path d="M8 6h12M8 12h12M8 18h12"/><circle cx="4" cy="6" r="1"/><circle cx="4" cy="12" r="1"/><circle cx="4" cy="18" r="1"/>',
    compare: '<path d="M7 4v16M17 4v16"/><path d="M3 8h8M13 16h8"/>',
    chart: '<path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/>',
    info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7.5v.5"/>',
    calendar: '<rect x="3" y="5" width="18" height="16" rx="3"/><path d="M3 10h18M8 3v4M16 3v4"/>',
    shield: '<path d="M12 3l8 3v6c0 4.5-3.4 8.3-8 9-4.6-.7-8-4.5-8-9V6z"/>',
    download: '<path d="M12 4v11M7 10l5 5 5-5"/><path d="M5 20h14"/>',
    more: '<circle cx="5" cy="12" r="1.6"/><circle cx="12" cy="12" r="1.6"/><circle cx="19" cy="12" r="1.6"/>',
    check: '<path d="M5 12.5l4.5 4.5L19 7.5"/>',
    chevron: '<path d="M6 9l6 6 6-6"/>',
    share: '<path d="M12 3v12M8 7l4-4 4 4"/><path d="M6 11H5a1 1 0 00-1 1v8a1 1 0 001 1h14a1 1 0 001-1v-8a1 1 0 00-1-1h-1"/>',
    plus: '<rect x="4" y="4" width="16" height="16" rx="4"/><path d="M12 8v8M8 12h8"/>',
    sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>',
    moon: '<path d="M20 14.5A8 8 0 019.5 4 8 8 0 1020 14.5z"/>',
    auto: '<circle cx="12" cy="12" r="9"/><path d="M12 3v18" /><path d="M12 3a9 9 0 010 18z" fill="currentColor"/>',
    refresh: '<path d="M20 11a8 8 0 10-2.3 5.7"/><path d="M20 4v7h-7"/>',
    swap: '<path d="M7 4L3 8l4 4M3 8h14M17 20l4-4-4-4M21 16H7"/>',
    globe: '<circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3c2.5 2.6 3.8 5.6 3.8 9s-1.3 6.4-3.8 9c-2.5-2.6-3.8-5.6-3.8-9S9.5 5.6 12 3z"/>',
    copy: '<rect x="8" y="8" width="12" height="12" rx="2.5"/><path d="M16 8V6a2 2 0 00-2-2H6a2 2 0 00-2 2v8a2 2 0 002 2h2"/>',
    close: '<path d="M6 6l12 12M18 6L6 18"/>',
    alert: '<path d="M12 3l9.5 17h-19z"/><path d="M12 10v4.5M12 17.5v.3"/>',
    search: '<circle cx="11" cy="11" r="7"/><path d="M20 20l-3.6-3.6"/>',
  };
  const icon = (name, extra = "") =>
    `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"
      stroke-linejoin="round" aria-hidden="true" ${extra}>${ICONS[name] || ""}</svg>`;

  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const store = {
    get(k) { try { return localStorage.getItem(k); } catch (e) { return null; } },
    set(k, v) { try { localStorage.setItem(k, v); } catch (e) { /* private mode */ } },
  };

  const calm = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // A side's whole-number chance - unless another side would print the same
  // number, when it gets a decimal, so a pick is never "50% v 50%".
  const share = (s, ...others) => {
    const a = Math.round(s * 100);
    return others.some((o) => o != null && Math.round(o * 100) === a) ? (s * 100).toFixed(1) : String(a);
  };

  // I1-04: one formatter for every American price the four apps print,
  // with the decimal price beside it when the phone asks: "+170 (2.70)".
  // One choice for all four (they share an origin, so one key); storage
  // blocked reads as off, and a change still holds for the visit.
  const ODDS_KEY = "desk.odds";
  let oddsMem = null;
  const oddsDecimal = () => (store.get(ODDS_KEY) ?? oddsMem) === "decimal";
  const decimalOf = (a) => (a > 0 ? 1 + a / 100 : a < 0 ? 1 + 100 / -a : null);
  // a: the American odds (null: "—"). opt.dec: the exact decimal price when
  // the caller has it, else worked out from a. opt.bare: the decimal is
  // printed beside it already. opt.inner: it sits in brackets already, so
  // the decimal follows a dot instead of a second pair.
  function odds(a, opt = {}) {
    const n = a == null || a === "" ? NaN : Number(a);
    if (!Number.isFinite(n)) return "—";
    const r = Math.round(n);
    const am = r > 0 ? `+${r}` : r < 0 ? `−${Math.abs(r)}` : "0";
    if (opt.bare || !oddsDecimal()) return am;
    const d = +opt.dec > 1 ? +opt.dec : decimalOf(n);
    if (d == null) return am;
    return opt.inner ? `${am} · ${d.toFixed(2)}` : `${am} (${d.toFixed(2)})`;
  }

  // The Close button at the foot of an opened match.
  const closer = (label) =>
    `<button class="detail-close" type="button" data-collapse aria-label="Close ${esc(label)}">${icon("chevron")}Close</button>`;

  // A secondary section of an opened match, folded to its title. The caller
  // escapes the title; an empty body draws nothing.
  const sub = (title, body) => !body ? "" :
    `<details class="fold sub"><summary><span class="clip"><b>${title}</b></span><span class="more">Show</span></summary><div class="fold-body">${body}</div></details>`;

  // A record card folded to its title and what it found; the table and its
  // caveats are one tap away, never gone.
  const cardFold = (title, take, body) =>
    `<div class="card"><details class="cardfold"><summary><div class="cf-head"><h2>${title}</h2>${icon("chevron")}</div>${take ? `<div class="take">${take}</div>` : ""}</summary><div class="cardfold-body">${body}</div></details></div>`;

  let reopening = false;
  // An opened match whose summary sits low on the screen scrolls up to it,
  // so the tap visibly does something. toggle does not bubble, hence capture.
  document.addEventListener("toggle", (e) => {
    const d = e.target;
    if (!d.matches || !d.matches("details.match") || !d.open || reopening) return;
    const bar = document.querySelector(".tabbar");
    const limit = (bar ? bar.getBoundingClientRect().top : window.innerHeight) - 160;
    if (d.querySelector("summary").getBoundingClientRect().bottom > limit)
      d.scrollIntoView({ block: "start", behavior: calm() ? "auto" : "smooth" });
  }, true);
  document.addEventListener("click", (e) => {
    const c = e.target.closest("[data-collapse]");
    if (!c) return;
    const d = c.closest("details.match");
    if (!d) return;
    d.open = false;
    const head = document.querySelector(".appbar");
    if (d.getBoundingClientRect().top < (head ? head.getBoundingClientRect().bottom : 0)) d.scrollIntoView({ block: "start" });
  });
  // iOS applies :active (the press feedback) only with a touchstart listener.
  document.addEventListener("touchstart", () => {}, { passive: true });

  // How long ago, for a stamp: "just now", "3h ago", "2d ago".
  function ago(iso) {
    const t = new Date(iso).getTime();
    if (!Number.isFinite(t)) return "";
    const m = (Date.now() - t) / 6e4;
    if (m < 0) return "just now";
    if (m < 2) return "just now";
    if (m < 60) return `${Math.round(m)} min ago`;
    if (m < 60 * 24) return `${Math.round(m / 60)}h ago`;
    return `${Math.round(m / 1440)}d ago`;
  }

  let cfg = null;

  /* ------------------------------------------------------------ theme */
  const THEME_BG = { light: "#f3f4f7", dark: "#0b0c10" };
  function applyTheme(mode) {
    const root = document.documentElement;
    if (mode === "light" || mode === "dark") root.setAttribute("data-theme", mode);
    else root.removeAttribute("data-theme");
    // The status bar follows the chosen theme, not only the system's.
    for (const m of document.querySelectorAll('meta[name="theme-color"]')) {
      const scheme = /dark/.test(m.getAttribute("media") || "") ? "dark" : "light";
      m.setAttribute("content", THEME_BG[mode === "light" || mode === "dark" ? mode : scheme]);
    }
  }
  const theme = () => store.get(`${cfg.key}.theme`) || "auto";

  /* ------------------------------------------------------------ sheet */
  // A labelled modal with a close button: the page behind is inert (focus
  // cannot walk out onto it) and held still, and a swipe down dismisses it.
  let openSheet = null;
  function sheet(html) {
    closeSheet();
    const back = document.createElement("div");
    back.className = "sheet-back";
    back.innerHTML = `<div class="sheet" role="dialog" aria-modal="true"><div class="grab" aria-hidden="true"></div><button class="iconbtn sheet-x" type="button" data-close aria-label="Close">${icon("close")}</button>${html}</div>`;
    back.addEventListener("click", (e) => { if (e.target === back || e.target.closest("[data-close]")) closeSheet(); });
    const sh = back.querySelector(".sheet");
    const h = sh.querySelector("h2");
    if (h) { h.id = "sheet-title"; sh.setAttribute("aria-labelledby", "sheet-title"); }
    const prev = document.activeElement;
    const behind = [...document.body.children];
    document.body.appendChild(back);
    behind.forEach((el) => { el.inert = true; });
    openSheet = { back, prev, behind };
    let y0 = null;
    sh.addEventListener("touchstart", (e) => { y0 = sh.scrollTop <= 0 ? e.touches[0].clientY : null; }, { passive: true });
    sh.addEventListener("touchmove", (e) => { if (y0 != null) sh.style.transform = `translateY(${Math.max(0, e.touches[0].clientY - y0)}px)`; }, { passive: true });
    sh.addEventListener("touchend", (e) => {
      if (y0 == null) return;
      const dy = e.changedTouches[0].clientY - y0;
      y0 = null;
      if (dy > 90) closeSheet();
      else sh.style.transform = "";
    });
    const first = back.querySelector("button,a,[tabindex]");
    if (first) first.focus({ preventScroll: true });
    return sh;
  }
  function closeSheet() {
    if (!openSheet) return;
    const { back, prev, behind } = openSheet;
    openSheet = null;
    behind.forEach((el) => { el.inert = false; });
    back.remove();
    if (prev && prev.focus) prev.focus({ preventScroll: true });
  }
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeSheet(); });

  /* ------------------------------------------------------------ toast */
  let toastTimer = null;
  function toast(text, action, onAction, ms = 5000) {
    document.querySelectorAll(".toast").forEach((t) => t.remove());
    const t = document.createElement("div");
    t.className = "toast";
    t.setAttribute("role", "status");
    t.innerHTML = `<span>${esc(text)}</span>${action ? `<button type="button">${esc(action)}</button>` : ""}`;
    if (action) t.querySelector("button").addEventListener("click", () => { t.remove(); onAction && onAction(); });
    document.body.appendChild(t);
    clearTimeout(toastTimer);
    if (ms) toastTimer = setTimeout(() => t.remove(), ms);
  }

  /* ---------------------------------------------------------- install */
  // A phone installs the app from the browser's own menu. Chrome tells the
  // page it can (beforeinstallprompt) and the page can then offer a button;
  // Safari never does, so on an iPhone the button opens the three steps
  // instead. Inside another app's browser (a chat or social app) neither
  // works, and the honest answer is to open the page in the real browser.
  let deferred = null;
  const ua = navigator.userAgent || "";
  const isIOS = /iphone|ipad|ipod/i.test(ua) || (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
  const isAndroid = /android/i.test(ua);
  const inAppBrowser = /FBAN|FBAV|Instagram|Line\/|Snapchat|Twitter|TikTok|GSA\/|; wv\)|WhatsApp|Telegram|Discord/i.test(ua);
  const standalone = () =>
    window.matchMedia("(display-mode: standalone)").matches || window.navigator.standalone === true;
  const served = () => location.protocol.startsWith("http");
  const canOfferInstall = () => served() && !standalone();
  // I1-02: the four apps install as one (app/manifest.json, scoped to the
  // whole site), under that manifest's short_name, whichever page it is
  // installed from; the switch between them then stays in its window.
  const SUITE = "YourMMA";
  const ONE_APP = "One app holds all four - MMA, NFL, Soccer and Multi - and switching between them stays inside it.";

  window.addEventListener("beforeinstallprompt", (e) => {
    e.preventDefault();
    deferred = e;
    refreshInstallUI();
  });
  window.addEventListener("appinstalled", () => {
    deferred = null;
    refreshInstallUI();
    toast(`${SUITE} is installed. Open it from your home screen.`);
  });

  async function install() {
    if (deferred) {
      const e = deferred;
      deferred = null;
      e.prompt();
      try { await e.userChoice; } catch (err) { /* dismissed */ }
      refreshInstallUI();
      return;
    }
    installHelp();
  }

  function copyLink() {
    const url = location.href.split("#")[0];
    const done = () => toast("Link copied. Paste it into Safari or Chrome.");
    if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(url).then(done, () => toast(url, null, null, 9000));
    else toast(url, null, null, 9000);
  }

  function installHelp() {
    const name = esc(cfg.name);
    let body;
    if (inAppBrowser) {
      body = `<h2>Open it in your browser</h2>
        <p class="mini">This page is open inside another app, which cannot install apps.
          Open it in ${isIOS ? "Safari" : "Chrome"}, then install from there.</p>
        <ol class="steps">
          <li><span>Tap the ${icon("more", 'class="inl"')} or ${icon("share", 'class="inl"')} menu of this screen</span></li>
          <li><span>Choose <b>Open in ${isIOS ? "Safari" : "browser"}</b></span></li>
          <li><span>Tap <b>Install</b> in ${name}'s menu</span></li>
        </ol>
        <div class="actions"><button class="btn ghost" type="button" data-copy>${icon("copy")} Copy link</button>
          <button class="btn" type="button" data-close>Done</button></div>`;
    } else if (isIOS) {
      body = `<h2>Install ${name}</h2>
        <p class="mini">It opens full screen from your home screen and works with no signal. ${ONE_APP}</p>
        <ol class="steps">
          <li><span>Tap ${icon("share", 'class="inl"')} <b>Share</b> in Safari's toolbar</span></li>
          <li><span>Scroll down and tap ${icon("plus", 'class="inl"')} <b>Add to Home Screen</b></span></li>
          <li><span>Tap <b>Add</b></span></li>
        </ol>
        <p class="mini">Opened from another app's link? Tap ${icon("globe", 'class="inl"')} to open the page in
          Safari first - only Safari itself can add it. In Chrome on iPhone the Share button is in the
          address bar. Already installed? Open ${name} from your home screen.</p>
        <div class="actions"><button class="btn" type="button" data-close>Got it</button></div>`;
    } else {
      body = `<h2>Install ${esc(SUITE)}</h2>
        <p class="mini">It opens full screen from your home screen and works with no signal. ${ONE_APP}</p>
        <ol class="steps">
          <li><span>Open the browser menu ${icon("more", 'class="inl" style="transform:rotate(90deg)"')}</span></li>
          <li><span>Tap <b>Install app</b> or <b>Add to Home screen</b></span></li>
          <li><span>Tap <b>Install</b></span></li>
        </ol>
        <p class="mini">${isAndroid ? "Use Chrome, Edge or Samsung Internet." : "In Chrome or Edge on a computer, the install button is in the address bar."}
          If the menu has no install option, the app may already be installed.</p>
        <div class="actions"><button class="btn" type="button" data-close>Got it</button></div>`;
    }
    const s = sheet(body);
    const c = s.querySelector("[data-copy]");
    if (c) c.addEventListener("click", copyLink);
  }

  // The banner a tab can show above its content, from the second visit
  // (the menu offers install from the first), until installed or waved off.
  function banner() {
    if (!canOfferInstall() || store.get(`${cfg.key}.install-dismissed`)
        || (+store.get(`${cfg.key}.visits`) || 0) < 2) return "";
    return `<div class="banner" data-install-banner>
      <img src="${esc(cfg.icon)}" alt="">
      <div class="txt"><b>Install ${esc(isIOS ? cfg.name : SUITE)}</b><span>All four apps in one, works offline</span></div>
      <button class="btn small" type="button" data-install>${icon("download")} Install</button>
      <button class="iconbtn" type="button" data-dismiss aria-label="Not now">${icon("close")}</button>
    </div>`;
  }
  function refreshInstallUI() {
    document.querySelectorAll("[data-install-banner]").forEach((b) => {
      if (!canOfferInstall()) b.remove();
    });
  }
  document.addEventListener("click", (e) => {
    if (e.target.closest("[data-install]")) { e.preventDefault(); install(); }
    const d = e.target.closest("[data-dismiss]");
    if (d) {
      store.set(`${cfg.key}.install-dismissed`, "1");
      const b = d.closest("[data-install-banner]");
      if (b) b.remove();
      toast("You can install it any time from the menu.");
    }
  });

  /* ------------------------------------------------------------- menu */
  function menu() {
    const t = theme();
    const opt = (mode, label, ic) =>
      `<button type="button" data-theme-set="${mode}" aria-pressed="${t === mode}">${icon(ic, 'style="width:16px;height:16px;display:inline;vertical-align:-3px;margin-right:5px"')}${label}</button>`;
    const rows = [];
    if (canOfferInstall()) rows.push(`<button class="row" type="button" data-install>
      <span class="ic">${icon("download")}</span><span class="t">Install ${esc(isIOS ? cfg.name : SUITE)}<small>All four apps in one, full screen, offline</small></span></button>`);
    if (served()) for (const sib of cfg.siblings || (cfg.sibling ? [cfg.sibling] : [])) rows.push(`<a class="row" href="${esc(sib.href)}">
      <span class="ic">${icon("swap")}</span><span class="t">Open ${esc(sib.name)}<small>${esc(sib.blurb || "")}</small></span></a>`);
    rows.push(`<button class="row" type="button" data-reload>
      <span class="ic">${icon("refresh")}</span><span class="t">Refresh<small>${esc(cfg.stamp ? cfg.stamp() : "Fetch the latest picks")}</small></span></button>`);
    const dec = oddsDecimal();
    const sample = () => `Prices read ${odds(150)}, in all four apps.`;
    const s = sheet(`<h2>${esc(cfg.name)}</h2>
      <div class="eyebrow" style="margin:14px 0 8px">Appearance</div>
      <div class="seg" role="group" aria-label="Theme">${opt("auto", "System", "auto")}${opt("light", "Light", "sun")}${opt("dark", "Dark", "moon")}</div>
      <div class="eyebrow" style="margin:14px 0 8px">Odds</div>
      <div class="seg" role="group" aria-label="Odds"><button type="button" data-odds-set="american" aria-pressed="${!dec}">American</button><button type="button" data-odds-set="decimal" aria-pressed="${dec}">With decimal</button></div>
      <p class="mini" data-odds-sample style="margin-top:6px">${esc(sample())}</p>
      <div style="margin-top:8px">${rows.join("")}</div>
      <p class="mini" style="margin-top:10px">For entertainment and analysis. Not betting advice.</p>`);
    s.addEventListener("click", (e) => {
      const b = e.target.closest("[data-theme-set]");
      if (b) {
        const mode = b.getAttribute("data-theme-set");
        store.set(`${cfg.key}.theme`, mode);
        applyTheme(mode);
        s.querySelectorAll("[data-theme-set]").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      }
      const o = e.target.closest("[data-odds-set]");
      if (o) {
        setOdds(o.getAttribute("data-odds-set") === "decimal");
        s.querySelectorAll("[data-odds-set]").forEach((x) => x.setAttribute("aria-pressed", String(x === o)));
        s.querySelector("[data-odds-sample]").textContent = sample();
      }
      if (e.target.closest("[data-reload]")) { closeSheet(); reload(); }
    });
  }

  // The odds choice, kept on the phone; the tab on screen redraws with it.
  function setOdds(on) {
    const v = on ? "decimal" : "american";
    if (v === (oddsDecimal() ? "decimal" : "american")) return;
    oddsMem = v;
    store.set(ODDS_KEY, v);
    if (redrawTab) redrawTab();
  }

  function reload() {
    if (cfg.onReload) cfg.onReload();
    else location.reload();
  }

  /* --------------------------------------------------- service worker */
  // The worker is what makes the app installable and what makes it open with
  // no signal. It is skipped on file:// because a file:// page has no origin
  // to scope one to - the standalone build carries its data on the page.
  // When a new version takes over, say so and offer the reload, rather than
  // leaving the old screen up until the next launch.
  function serviceWorker() {
    if (!("serviceWorker" in navigator) || !location.protocol.startsWith("http")) return;
    const hadController = !!navigator.serviceWorker.controller;
    navigator.serviceWorker.addEventListener("controllerchange", () => {
      if (hadController) toast("A new version is ready.", "Reload", () => location.reload(), 0);
    });
    const go = () => navigator.serviceWorker.register("sw.js").catch(() => {
      // No worker means no offline copy. The app still works online, so this
      // is not worth a message on the page.
    });
    if (document.readyState === "complete") go();
    else window.addEventListener("load", go);
  }

  /* ------------------------------------------------------------- init */
  // cfg: { key, name, icon, siblings: [{name, href, blurb}], stamp(), onReload() }
  function init(options) {
    cfg = options;
    store.set(`${cfg.key}.visits`, String((+store.get(`${cfg.key}.visits`) || 0) + 1));
    applyTheme(theme());
    const m = document.getElementById("menu-btn");
    if (m) m.addEventListener("click", menu);
    // The sport switch links to the other apps on the same site; a saved
    // file has no neighbour to link to.
    const sw = document.getElementById("sport-switch");
    if (sw && !served()) sw.hidden = true;
    if (!served()) document.querySelectorAll("[data-served-only]").forEach((x) => { x.hidden = true; });
    if (served() && lastApp()) return;
    serviceWorker();
    if (served()) runnerBar();
  }
  // I1-02: the one window starts at MMA's start_url with ?open=last and goes
  // on to the app used last, if it is one of the four; every app notes
  // itself as it opens. The worker is registered before leaving, so the
  // start page still opens with no signal next time.
  const LAST_KEY = "desk.last";
  function lastApp() {
    const here = location.pathname;
    const last = store.get(LAST_KEY);
    const four = (cfg.siblings || []).map((x) => new URL(x.href, location.href).pathname);
    if (new URLSearchParams(location.search).get("open") === "last" && last && last !== here && four.includes(last)) {
      const go = () => location.replace(last);
      if ("serviceWorker" in navigator) navigator.serviceWorker.register("sw.js").then(go, go);
      else go();
      return true;
    }
    store.set(LAST_KEY, here);
    return false;
  }
  // F1-15: when the runner that updates this app failed, say so on screen -
  // when, and in which step - until a run succeeds and clears the file. No
  // file, or one that cannot be read, says nothing: it is the runner's
  // news, not a guess.
  const runnerLine = (r) => (r && r.failing
    ? `The last update failed${r.failed_at ? ` on ${clock(r.failed_at)}` : ""}${r.step ? ` (${r.step})` : ""}, so these picks may be out of date.`
    : "");
  // F1-16: which input is old. `sources` (the app file's, written by the
  // engine): [{name, at, limit_h, why}] - when each input was last fetched
  // and how old it may be. A line only when an event starts within
  // STALE_AHEAD_H and an input is past its limit, or has no time (its why).
  const STALE_AHEAD_H = 48;
  const staleLine = (sources, starts, now = Date.now()) => {
    const soon = (starts || []).some((s) => {
      const t = Date.parse(s);
      return t > now && t - now <= STALE_AHEAD_H * 36e5;
    });
    if (!soon) return "";
    const old = (sources || []).map((s) => {
      if (!s.at) return s.why ? `${s.name}: ${s.why}` : null;
      const h = (now - Date.parse(s.at)) / 36e5;
      if (!(h > s.limit_h)) return null;
      return `${s.name} ${h < 48 ? `${Math.round(h)} h` : `${Math.round(h / 24)} days`} old`;
    }).filter(Boolean);
    return old.length ? `Before the next start: ${old.join(" · ")}.` : "";
  };
  // One bar for both lines (the last update failed; an input is old), never two.
  const BAR = { runner: "", stale: "" };
  function paintBar() {
    const lines = [BAR.runner, BAR.stale].filter(Boolean);
    const main = document.querySelector("main");
    let bar = document.getElementById("desk-runner");
    if (!lines.length) { if (bar) bar.remove(); return; }
    if (!main) return;
    if (!bar) {
      bar = document.createElement("div");
      bar.id = "desk-runner";
      bar.className = "fresh";
      bar.setAttribute("role", "status");
      main.insertBefore(bar, main.firstChild);
    }
    bar.innerHTML = lines.map((l) => `<b>${esc(l)}</b>`).join(" ");
  }
  function staleBar(sources, starts, now) {
    BAR.stale = staleLine(sources, starts, now);
    paintBar();
  }
  async function runnerBar() {
    let r = null;
    try {
      const res = await fetch("data/runner.json", { cache: "no-store" });
      if (res.ok) r = await res.json();
    } catch (e) { return; }
    BAR.runner = runnerLine(r);
    paintBar();
  }

  let redrawTab = null;
  // Wire a bottom tab bar: tabs are <button id="tab-NAME">, views
  // <section id="view-NAME">. boot[NAME]() runs the first time a tab opens.
  // Each tab keeps its scroll position, as a native tab bar does.
  function tabs(names, boot, storageKey, fallback) {
    const started = {}, pos = {};
    let current = null;
    for (const t of names) {
      const v = document.getElementById(`view-${t}`);
      v.setAttribute("role", "tabpanel");
      v.setAttribute("aria-labelledby", `tab-${t}`);
    }
    function show(name, scroll) {
      if (current) pos[current] = window.scrollY;
      for (const t of names) {
        document.getElementById(`view-${t}`).hidden = t !== name;
        const tab = document.getElementById(`tab-${t}`);
        tab.setAttribute("aria-selected", String(t === name));
        tab.tabIndex = t === name ? 0 : -1;
      }
      current = name;
      store.set(storageKey, name);
      if (scroll) window.scrollTo({ top: pos[name] || 0 });
      if (!started[name]) { started[name] = true; boot[name](); }
    }
    for (const t of names) {
      document.getElementById(`tab-${t}`).addEventListener("click", () => {
        const already = document.getElementById(`tab-${t}`).getAttribute("aria-selected") === "true";
        // Tapping the open tab again goes back to its top, as native apps do.
        if (already) { pos[t] = 0; window.scrollTo({ top: 0, behavior: calm() ? "auto" : "smooth" }); }
        else show(t, true);
      });
    }
    const list = document.querySelector('[role="tablist"]');
    if (list) list.addEventListener("keydown", (e) => {
      const i = names.findIndex((t) => document.getElementById(`tab-${t}`) === document.activeElement);
      if (i < 0) return;
      const n = names.length;
      const j = { ArrowRight: (i + 1) % n, ArrowLeft: (i + n - 1) % n, Home: 0, End: n - 1 }[e.key];
      if (j == null) return;
      e.preventDefault();
      document.getElementById(`tab-${names[j]}`).focus();
      show(names[j], true);
    });
    // A home-screen shortcut opens a tab directly (manifest "shortcuts").
    let first = new URLSearchParams(location.search).get("tab") || store.get(storageKey);
    if (!names.includes(first)) first = fallback;
    show(first, false);
    // A display choice changed, not the data: the tab on screen draws again
    // through its boot, keeping its scroll and the cards that were open;
    // the others draw afresh when next shown.
    redrawTab = async () => {
      const name = current;
      const v = document.getElementById(`view-${name}`);
      const open = [...v.querySelectorAll("details")].map((d, i) => (d.open ? i : -1)).filter((i) => i >= 0);
      const y = window.scrollY;
      for (const t of names) if (t !== name) started[t] = false;
      try { await boot[name](); } catch (e) { /* the boot says its own failure */ }
      if (current !== name) return;
      const all = v.querySelectorAll("details");
      reopening = true;
      for (const i of open) if (all[i]) all[i].open = true;
      setTimeout(() => { reopening = false; window.scrollTo({ top: y }); }, 60);
    };
    return { show, restart(name) { started[name] = false; } };
  }

  /* ------------------------------------------------------------- freshness */
  // I1-12: a data file the service worker served from the phone's cache,
  // because the network failed or hung, carries x-desk-saved (when it was
  // fetched). fetched() returns that time - "" when unknown - or undefined
  // for a fresh copy, and remembers each file's ETag / Last-Modified for
  // the re-check below.
  const seen = {};
  let checkedAt = Date.now();
  function fetched(url, res) {
    const h = res && res.headers;
    if (!h) return undefined;
    const saved = h.get("x-desk-saved");
    if (saved == null) seen[url] = { etag: h.get("etag"), lm: h.get("last-modified") };
    checkedAt = Date.now();
    return saved == null ? undefined : saved;
  }
  const clock = (iso) => {
    const t = new Date(iso);
    return Number.isFinite(t.getTime())
      ? t.toLocaleString(undefined, { weekday: "short", month: "short", day: "numeric", hour: "numeric", minute: "2-digit" }) : "";
  };
  // The line under the header (MMA, Soccer, Multi; the NFL app has its own
  // freshness bar): "No connection: this is the copy saved on this phone".
  function savedBar(at) {
    const main = document.querySelector("main");
    if (!main) return;
    let bar = document.getElementById("desk-saved");
    if (!bar) {
      bar = document.createElement("div");
      bar.id = "desk-saved";
      bar.className = "fresh";
      bar.setAttribute("role", "status");
      main.insertBefore(bar, main.firstChild);
      bar.addEventListener("click", (e) => { if (e.target.closest("[data-retry-fresh]")) reload(); });
    }
    const when = at ? clock(at) : "";
    bar.innerHTML = `<b>No connection: this is the copy saved on this phone${when ? `, fetched ${esc(when)}` : ""}.</b>
      <button type="button" class="btn small ghost" data-retry-fresh>${icon("refresh")} Try again</button>`;
  }
  // I1-13: back on screen after ten minutes or more, ask each data file
  // loaded fresh whether it changed (a HEAD request, which the service worker
  // lets through); only when one has, a notice offers the newer picks.
  const RECHECK = 10 * 60 * 1000;
  const due = (last, now) => now - last >= RECHECK;
  async function recheck() {
    if (document.hidden || !due(checkedAt, Date.now())) return;
    checkedAt = Date.now();
    for (const [url, was] of Object.entries(seen)) {
      if (!was.etag && !was.lm) continue;
      try {
        const r = await fetch(url, { method: "HEAD", cache: "no-store" });
        if (!r.ok) continue;
        const etag = r.headers.get("etag"), lm = r.headers.get("last-modified");
        if ((was.etag && etag && etag !== was.etag) || (!was.etag && was.lm && lm && lm !== was.lm)) {
          toast("Newer picks are in.", "Show", () => reload(), 0);
          return;
        }
      } catch (e) { return; }
    }
  }
  document.addEventListener("visibilitychange", () => { recheck(); });

  // I1-18: "did betting this make money?" in one wording for every app.
  // r: { roi, interval: [lo, hi], bets, record: "Backtest" | "Live record",
  // period: "2020 onward" }. The verdict follows the range: zero inside it
  // (or on its edge) is "not distinguishable from zero"; all of it below,
  // "lost money"; all above, "above zero in this record", with the warning
  // that one of many records can clear zero by luck.
  function verdict(r) {
    r = r || {};
    const head = [r.record || "This record", r.period].filter(Boolean).join(", ");
    if (r.bets === 0 || (r.bets == null && r.roi == null)) return `${head}: nothing settled yet.`;
    const what = r.bets != null ? `${head}, ${Number(r.bets).toLocaleString()} bets` : head;
    if (r.roi == null) return `${what}: return not measured.`;
    const iv = r.interval;
    if (!Array.isArray(iv) || iv[0] == null || iv[1] == null) return `${what}: range not measured, so no verdict.`;
    if (iv[0] <= 0 && iv[1] >= 0) return `${what}: not distinguishable from zero.`;
    if (iv[1] < 0) return `${what}: lost money.`;
    return `${what}: above zero in this record; with many records on these pages, one can clear zero by luck.`;
  }

  // G1-16: our record and the market's own on the same games, from an
  // engine's vs_market block (shared/market_record.py): two lines, then
  // the paired log-loss difference with its interval - or, on a small
  // sample, that it is one. `unit`: "games" or "matches"; `groups`: what
  // the interval is grouped on ("weeks"). Every number and its reading come from the block.
  const vsMarket = (vm, unit = "games", groups = "weeks") => {
    if (!vm || !vm.all) return "";
    const n = (x) => Number(x).toLocaleString();
    const p1 = (x) => (x == null ? "—" : `${(x * 100).toFixed(1)}%`);
    const f = (x, d) => (x == null ? "—" : Number(x).toFixed(d));
    const sg = (x) => (x == null ? "—" : `${x > 0 ? "+" : x < 0 ? "−" : ""}${Math.abs(x).toFixed(4)}`);
    const count = (k, many) => `${n(k)} ${k === 1 ? ({ matches: "match", games: "game", weeks: "week", matchdays: "matchday", picks: "pick" }[many] || many) : many}`;
    const own = vm.market_own ? `<p class="mini">${count(vm.market_own, "picks")} ${vm.market_own === 1 ? "was" : "were"} the market's own price, cut removed: left out, as there is nothing to compare.</p>` : "";
    if (!vm.priced) return vm.all.games ? `<div class="vsm"><p class="mini">No price was logged, so there is no market record beside these.</p>${own}</div>`
      : own ? `<div class="vsm">${own}</div>` : "";
    const o = vm.ours, m = vm.market, d = vm.diff || {};
    const partial = vm.priced < vm.all.games
      ? `<p class="mini">${n(vm.priced)} of ${n(vm.all.games)} had a price logged before kickoff; both lines are those ${unit} only.</p>` : "";
    const level = `${Math.round((d.level ?? vm.level) * 100)}%`;
    const reading = vm.small
      ? `A small sample - ${count(vm.priced, unit)} over ${count(d.groups, groups)}: the interval is rough, and which side it leans is not a finding.`
      : d.lo == null ? ""
      : d.lo <= 0 && d.hi >= 0 ? "The interval holds zero: no difference is shown."
      : d.hi < 0 ? `Ours were closer than the market's on these ${unit}.` : `The market's were closer than ours on these ${unit}.`;
    return `<div class="vsm">
      <p><b>Ours</b> ${n(o.right)} of ${n(o.games)} right (${p1(o.rate)}) · log loss ${f(o.log_loss, 3)}</p>
      <p><b>The market's favourite</b>, same ${unit}: ${n(m.right)} right (${p1(m.rate)}) · log loss ${f(m.log_loss, 3)}</p>
      <p class="mini">Log loss, ours minus the market's: ${sg(d.mean)}${d.lo == null ? "" : `, ${level} interval ${sg(d.lo)} to ${sg(d.hi)} over ${count(d.groups, groups)}`}. Below zero means ours were closer. ${reading}</p>
      ${partial}${own}</div>`;
  };

  // G1-20: this season's count right beside the range the logged chances
  // expected, from an engine's expected_range block (shared/expected_range.py).
  // The scope, the word's sentence and the caveat are the block's own; with
  // nothing settled, its reason. Several on one screen (the ticket meters)
  // pass caveat=false and show expectedRangeCaveat once beneath them; a
  // ticket "won" where a pick is "right".
  const expectedRange = (er, caveat = true, verb = "right") => {
    if (!er || !er.scope) return "";
    if (!er.settled) return `<div class="er"><p class="mini">Expected range ${esc(er.scope)}: ${esc(er.reason)}.</p></div>`;
    const n = (x) => Number(x).toLocaleString();
    return `<div class="er"><p><b>${n(er.right)} of ${n(er.settled)} ${esc(verb)}</b> ${esc(er.scope)}; our chances expected ${n(er.lo)}–${n(er.hi)} (${Math.round(er.level * 100)}% range). ${esc(er.sentence)}</p>
      ${caveat ? `<p class="mini">${esc(er.caveat)}</p>` : ""}</div>`;
  };
  const expectedRangeCaveat = (ers) => {
    const er = (ers || []).find((x) => x && x.settled && x.caveat);
    return er ? `<div class="er"><p class="mini">${esc(er.caveat)}</p></div>` : "";
  };

  const skeleton = (n = 4) =>
    `<div class="skeleton" aria-label="Loading"><i class="short"></i>${"<i></i>".repeat(n)}</div>`;

  // The quick view (the owner's): one day, and/or only the high-confidence
  // picks, across every league or card at once - the high-confidence ones
  // with the best payout on top. Days are the phone's own calendar days.
  const dayStart = (t) => { const d = new Date(t); d.setHours(0, 0, 0, 0); return d.getTime(); };
  const dayOf = (iso, now = Date.now()) => {
    const t = iso ? Date.parse(iso) : NaN;
    if (!Number.isFinite(t)) return null;
    const diff = Math.round((dayStart(t) - dayStart(now)) / 86400000);
    return diff < 0 ? "past" : diff === 0 ? "today" : diff === 1 ? "tomorrow" : diff <= 6 ? "week" : "later";
  };
  const QUICK_DAYS = [["all", "All"], ["today", "Today"], ["tomorrow", "Tomorrow"], ["week", "7 days"]];
  const inDay = (day, iso, now = Date.now()) => {
    if (day === "all") return true;
    const k = dayOf(iso, now);
    return day === "week" ? k === "today" || k === "tomorrow" || k === "week" : k === day;
  };
  const quickGet = (key) => {
    try {
      const q = JSON.parse(sessionStorage.getItem(key) || "null");
      if (q && QUICK_DAYS.some(([k]) => k === q.day)) return { day: q.day, high: !!q.high, dog: !q.high && !!q.dog };
    } catch (e) { /* storage blocked: the default */ }
    return { day: "all", high: false, dog: false };
  };
  const quickSet = (key, q) => { try { sessionStorage.setItem(key, JSON.stringify(q)); } catch (e) { /* storage blocked */ } };
  // counts: {all, today, tomorrow, week, high, dog} - high and dog count within the chosen day.
  const quickBar = (q, counts, highLabel = "High confidence") => `<div class="quickbar" role="group" aria-label="Quick view">
      <div class="seg qdays">${QUICK_DAYS.map(([k, label]) => `<button type="button" data-qday="${k}" aria-pressed="${q.day === k}">${label}${
        counts[k] != null ? ` <span class="num">${esc(counts[k])}</span>` : ""}</button>`).join("")}</div>
      <div class="chips">
        <button type="button" class="chip qhigh" data-qhigh aria-pressed="${!!q.high}">${esc(highLabel)}${counts.high != null ? ` <span class="num">${esc(counts.high)}</span>` : ""}</button>
        <button type="button" class="chip qhigh" data-qdog aria-pressed="${!!q.dog}">Upsets${counts.dog != null ? ` <span class="num">${esc(counts.dog)}</span>` : ""}</button>
      </div>
    </div>`;
  // The owner's upset filter: an underdog the market pays well on (decimal
  // UPSET.dec or more at the best price on file) that our chance gives at
  // least UPSET.chance - the draw never. The record each app carries
  // (upset_record, a registered test) says how such underdogs have done.
  const UPSET = { dec: 2.5, chance: 0.3 };
  const upsetRule = (rec) => ({ dec: (rec && rec.min_decimal) || UPSET.dec, chance: (rec && rec.min_chance) || UPSET.chance });
  const isUpset = (dec, chance, rule = UPSET) => dec != null && chance != null && dec >= rule.dec && chance >= rule.chance;
  const pctS = (x) => `${Math.round(x * 100)}%`;
  const americanS = (dec) => odds(dec >= 2 ? (dec - 1) * 100 : -100 / (dec - 1), { bare: true });
  const upsetNote = (rec) => {
    const r = upsetRule(rec);
    const what = `Upsets: underdogs paying ${americanS(r.dec)} or more (${r.dec.toFixed(1)} decimal) that our chance gives ${pctS(r.chance)} or more, the biggest payout first.`;
    const how = rec && rec.sentence ? rec.sentence
      : "How such underdogs have done is not measured yet: a test is being run, and its record will show here; until then read the chances alone.";
    return `${what} ${how} Most of them still lose: a decent chance is not a likely win, and the market is hard to beat.`;
  };
  // A click on the bar: the new choice (kept for this visit), or null.
  const quickClick = (e, key) => {
    const t = e.target.closest && e.target.closest("[data-qday],[data-qhigh],[data-qdog],[data-qclear]");
    if (!t) return null;
    const q = quickGet(key);
    if (t.hasAttribute("data-qday")) q.day = t.getAttribute("data-qday");
    else if (t.hasAttribute("data-qhigh")) { q.high = !q.high; if (q.high) q.dog = false; }
    else if (t.hasAttribute("data-qdog")) { q.dog = !q.dog; if (q.dog) q.high = false; }
    else { q.day = "all"; q.high = false; q.dog = false; }
    quickSet(key, q);
    return q;
  };
  const quickOn = (q) => q.day !== "all" || !!q.high || !!q.dog;
  // Best payout first; an item with no price goes last, in its first order.
  const byPayout = (items, payout) => items.map((x, i) => [x, payout(x), i])
    .sort((a, b) => (a[1] == null) - (b[1] == null) || (b[1] ?? 0) - (a[1] ?? 0) || a[2] - b[2]).map(([x]) => x);

  return { icon, esc, ago, sheet, closeSheet, toast, install, banner, init, tabs, skeleton, store,
    share, closer, sub, cardFold, calm, fetched, savedBar, due, verdict, runnerLine, vsMarket, expectedRange, expectedRangeCaveat, staleLine, staleBar,
    dayOf, inDay, quickGet, quickSet, quickBar, quickClick, quickOn, byPayout, upsetRule, isUpset, upsetNote,
    odds, oddsDecimal, setOdds };
})();
// desk.js:end

const $ = (id) => document.getElementById(id);
const pct = (x, d = 0) => (x == null ? "—" : `${(x * 100).toFixed(d)}%`);
// A bar (a cut-off the rule sets): whole when it is one, else to a tenth - 0.725 is "72.5%".
const barPct = (x) => (x == null ? "—" : pct(x, Math.round(x * 1000) % 10 ? 1 : 0));
// Rounded before the sign is taken: -0.004 is "0.00", not "−0.00".
const signed = (x, d = 1) => {
  if (x == null) return "—";
  const r = Number(Number(x).toFixed(d));
  return r === 0 ? (0).toFixed(d) : `${r > 0 ? "+" : "−"}${Math.abs(r).toFixed(d)}`;
};
const num = (x, d = 2) => (x == null ? "—" : Number(x).toFixed(d));
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
// American odds as a bookmaker prints them, through the shared formatter:
// the decimal beside them when the phone asks for it (I1-04).
const odds = (o, opt) => DESK.odds(o, opt);
// A spread from one side's point of view: "KC −7.5", "BUF +3", "PK".
const line = (team, pts) =>
  pts == null ? "—" : pts === 0 ? `${team} PK` : `${team} ${pts > 0 ? "+" : "−"}${Math.abs(pts)}`;
const icon = DESK.icon;
const shortDate = (d) => {
  const t = new Date(`${d}T12:00:00Z`);
  return Number.isNaN(t.getTime()) ? (d || "") : t.toLocaleDateString(undefined, { day: "numeric", month: "short", timeZone: "UTC" });
};

// Each club's colours, for the badge behind its code: [background, text].
const TEAM_COLOURS = {
  ARI: ["#97233F", "#fff"], ATL: ["#A71930", "#fff"], BAL: ["#241773", "#fff"], BUF: ["#00338D", "#fff"],
  CAR: ["#0085CA", "#000"], CHI: ["#0B162A", "#F26522"], CIN: ["#FB4F14", "#000"], CLE: ["#311D00", "#FF3C00"],
  DAL: ["#003594", "#fff"], DEN: ["#FB4F14", "#002244"], DET: ["#0076B6", "#fff"], GB: ["#203731", "#FFB612"],
  HOU: ["#03202F", "#fff"], IND: ["#002C5F", "#fff"], JAX: ["#006778", "#fff"], KC: ["#E31837", "#fff"],
  LA: ["#003594", "#FFD100"], LAC: ["#0072B0", "#fff"], LV: ["#000000", "#A5ACAF"], MIA: ["#007780", "#fff"],
  MIN: ["#4F2683", "#FFC62F"], NE: ["#002244", "#fff"], NO: ["#D3BC8D", "#101820"], NYG: ["#0B2265", "#fff"],
  NYJ: ["#125740", "#fff"], PHI: ["#004C54", "#fff"], PIT: ["#FFB612", "#101820"], SEA: ["#002244", "#69BE28"],
  SF: ["#AA0000", "#fff"], TB: ["#D50A0A", "#fff"], TEN: ["#0C2340", "#4B92DB"], WAS: ["#5A1414", "#FFB612"],
};
const teamChip = (code) => {
  const [bg, fg] = TEAM_COLOURS[code] || ["var(--ink-3)", "#fff"];
  return `<span class="teamchip" style="background:${bg};color:${fg}">${esc(code)}</span>`;
};

// Tests set window.__YOURNFL_EAGER__ to draw every folded part at once.
const EAGER = !!(typeof window !== "undefined" && window.__YOURNFL_EAGER__);

async function load(name) {
  const embedded = window.__YOURNFL_DATA__;
  if (embedded && embedded[name]) return embedded[name];
  const res = await fetch(`data/${name}.json`, { cache: "no-cache" });
  if (!res.ok) throw new Error(`${name}.json — ${res.status}`);
  // sw.js marks a saved copy it served because the network failed or hung.
  const saved = DESK.fetched(`data/${name}.json`, res);
  if (saved !== undefined) OFFLINE = { at: saved || null };
  return res.json();
}

// A caveat folded to its first two lines, the rest one tap away.
const fold = (text, extra = "") => !text ? "" : `<details class="fold">
    <summary><span class="ic">${icon("info")}</span><span class="clip">${esc(text)}</span><span class="more">More</span></summary>
    ${extra ? `<div class="fold-body">${extra}</div>` : ""}</details>`;

// A failed load says so in words and offers to try again; the developer's
// hint is one tap away.
function fail(el, error, what, retry) {
  el.innerHTML = `<div class="note err"><b>Could not load ${esc(what)}.</b> Check the connection and try again.${
    retry ? `<div style="margin-top:10px"><button class="btn small ghost" type="button" data-retry>${icon("refresh")} Try again</button></div>` : ""}</div>
    ${fold(`${error.message}. The runner writes these files; to build them locally, run python nfl/engine/nfl_predict.py.`)}`;
  const b = el.querySelector("[data-retry]");
  if (b) b.addEventListener("click", () => retry());
}

// ---------------------------------------------------------------- form

// A team's record and last five games beside its name, newest on the left:
// a filled teal circle a win, an orange ring a loss, grey a tie, and the number inside is the
// margin. This season's regular-season record; the last five reach back into
// last season when this one is young. Not a model input.
const RESULT_WORD = { W: "Win", L: "Loss", T: "Tie" };
// A game's day as "Dec 13" (the payload's date is the schedule's own day),
// and the mark before an opponent: @ away, vs at a neutral site.
const shortDay = (iso) => {
  const t = new Date(`${iso}T12:00:00Z`);
  return Number.isNaN(t.getTime()) ? String(iso || "")
    : t.toLocaleDateString(undefined, { month: "short", day: "numeric", timeZone: "UTC" });
};
const awayMark = (b) => (b.neutral ? "vs " : b.home === false ? "@" : "");
const RESULT_CLASS = { W: "w", L: "l", T: "t" };
const FORM_LEGEND = `Under each team: this season's record. Open a game for its last five
  games, newest first, with opponents and scores - a filled teal circle a win, an orange ring a loss,
  grey a tie. The number in the circle is the margin: a teal 7 is a seven-point win.`;
// What a screen reader hears instead of the dots: "won by 7, lost by 3".
const saidFive = (last5) => (last5 || []).length
  ? `<span class="sr">, last ${last5.length}: ${esc(last5.map((b) => b.result === "T" ? "tied" : `${b.result === "W" ? "won" : "lost"} by ${b.code}`).join(", "))}</span>` : "";

const GAME_WORD = { WC: "Wild Card", DIV: "Divisional", CON: "Conference final", SB: "Super Bowl" };
function weekName(b) {
  return b.game_type && b.game_type !== "REG" ? (GAME_WORD[b.game_type] || b.game_type) : `Week ${b.week}`;
}
function gameTip(b) {
  const where = b.neutral ? "vs" : b.home ? "vs" : "at";
  return `${RESULT_WORD[b.result] || b.result} ${b.score} ${where} ${b.opponent} · ${weekName(b)} ${b.season} · ${b.date}`;
}

// The closed card's line under a team: this season's record only. The last
// five games, with opponents and scores, are in the opened game (formDetail).
function recLine(form) {
  if (form === undefined) return "";
  if (!form || !form.record) return `<span class="rec none">no games yet</span>`;
  const r = form.record;
  return `<span class="rec num">${esc(`${r.wins}-${r.losses}${r.ties ? `-${r.ties}` : ""}`)}</span>`;
}

function formLine(form) {
  // An absent key means the data predates records; null means no games yet.
  if (form === undefined) return "";
  if (!form || !form.record) return `<span class="rec none">no games yet</span>`;
  const r = form.record;
  const text = `${r.wins}-${r.losses}${r.ties ? `-${r.ties}` : ""}`;
  const dots = (form.last5 || []).map((b) => {
    const cls = RESULT_CLASS[b.result] || "t";
    return `<span class="res ${cls}" title="${esc(gameTip(b))}" aria-hidden="true">${esc(b.code)}</span>`;
  }).join("");
  return `<span class="rec num">${esc(text)}</span><span class="last5">${dots}</span>${saidFive(form.last5)}`;
}

// A team's last games as a small table, newest first: the date, the
// opponent (@ away, vs at a neutral site), won or lost, the score (points
// for-against) and our call before kickoff - favourite or underdog at the
// chance our system logged (nfl_form.our_call), or the payload's reason
// when it logged none. Every figure and word is read from the payload; a
// file written before the calls were shows no call column.
const CALL_WORD = (b) => (b.our_favourite === "even" ? "even" : b.our_favourite ? "favourite" : "underdog");
function ourCall(b) {
  if (b.our_prob == null) return `<span class="mini">${esc(b.our_reason || "")}</span>`;
  return `${esc(CALL_WORD(b))} <span class="num">${pct(b.our_prob, 1)}</span>`;
}
function formDetail(code, form, season = null) {
  if (!form || !form.last5 || !form.last5.length) return "";
  const calls = form.last5.some((b) => "our_prob" in b);
  const rows = form.last5.map((b) => {
    const cls = RESULT_CLASS[b.result] || "t";
    const year = season != null && b.season !== season ? `<span class="mini">${esc(String(b.date).slice(0, 4))}</span>` : "";
    const stage = b.game_type && b.game_type !== "REG" ? `<span class="mini">${esc(b.game_type)}</span>` : "";
    return `<tr><td>${esc(shortDay(b.date))}${year}${stage}</td><td>${awayMark(b)}${esc(b.opponent)}</td>
      <td><span class="res ${cls}" title="${esc(gameTip(b))}">${esc(b.result)}</span></td>
      <td class="n">${esc(b.score)}</td>${calls ? `<td class="call">${ourCall(b)}</td>` : ""}</tr>`;
  }).join("");
  const po = form.playoffs ? ` · playoffs ${form.playoffs.wins}-${form.playoffs.losses}` : "";
  const n = form.last5.length;
  return `<div class="panel"><div class="eyebrow">${esc(code)} · last ${esc(n)}${esc(po)}</div>
    <table class="tight f5"><thead><tr><th>Date</th><th>Opp</th><th>W/L</th><th class="n">Score</th>${
      calls ? "<th>Our call</th>" : ""}</tr></thead><tbody>${rows}</tbody></table></div>`;
}

// ---------------------------------------------------------------- week

const TIER_TONE = { STRONG: "good", SOLID: "good", LEAN: "flat", "TOSS-UP": "flat" };
const STATUS_WORD = { final: "Final", started: "Kicked off", upcoming: "" };
// Where a game stands by the phone's own clock. The data says "upcoming"
// until the next run, hours after kickoff on a busy Sunday; past its kickoff
// a game is no longer upcoming, whatever the file says. Nothing here reads a
// result - "final" still comes only from the data.
const phase = (g, now = Date.now()) => g.status === "final" ? "final"
  : Date.parse(g.kickoff) <= now ? "started" : "upcoming";
const localStamp = (iso) => {
  const t = new Date(iso);
  return Number.isNaN(t.getTime()) ? String(iso || "") : t.toLocaleString(undefined,
    { weekday: "short", day: "numeric", month: "short", hour: "numeric", minute: "2-digit" });
};

// How long until a game's scheduled kickoff, by the phone's clock (H1-05):
// "in 1h 25m", "in 2d 4h", or "past scheduled kickoff" - never a result.
function countdown(iso, now = Date.now()) {
  const ms = Date.parse(iso) - now;
  if (!(ms > 0)) return "past scheduled kickoff";
  const m = Math.floor(ms / 60000);
  if (m < 1) return "in under a minute";
  const d = Math.floor(m / 1440), h = Math.floor((m % 1440) / 60), mm = m % 60;
  return `in ${d ? `${d}d ${h}h` : h ? `${h}h ${mm}m` : `${mm}m`}`;
}

// Kickoff is stored in UTC; the phone shows its own time zone.
const kickTime = (iso) => new Date(iso).toLocaleString(undefined,
  { weekday: "short", hour: "numeric", minute: "2-digit" });
const dayKey = (iso) => new Date(iso).toLocaleDateString(undefined,
  { weekday: "long", month: "short", day: "numeric" });

// One team: club badge, nickname over record and last five, and on the right
// its chance - or its score once the game is under way.
function teamRow(g, side) {
  const code = g[side];
  const full = g[`${side}_name`] || "";
  const name = full.split(" ").slice(-1)[0];
  const p = g.home_prob == null ? null : side === "home" ? g.home_prob : 1 - g.home_prob;
  const picked = g.pick && g.pick === code;
  const scored = g.score && g.score[side] != null;
  const lost = g.status === "final" && g.score && g.score[side] < g.score[side === "home" ? "away" : "home"];
  // N2-01 card: the model's score beside the chance (its margin and total
  // read as two scores); once final, the score with the model's under it.
  const ms = modelScore(g.model_spread, g.model_total);
  const right = scored
    ? `<span class="rt fin"><span class="score num">${esc(g.score[side])}</span>${
        ms ? `<span class="pred num">model ${esc(ms.text[side])}</span>` : ""}</span>`
    : `<span class="rt">${ms ? `<span class="ps num" aria-label="model's score ${esc(ms.text[side])}">${esc(ms.text[side])}<small>pts</small></span>` : ""}<span class="p">${
        p == null ? "—" : `${DESK.share(p, 1 - p)}<small>%</small>`}</span></span>`;
  const lead = side === "home" && !g.neutral ? `<span class="at">home</span>` : "";
  return `<div class="side ${side === "home" ? "r" : "b"}${picked ? " picked" : ""}${lost ? " lost" : ""}">
      <span class="mark"></span>
      <div class="who">${teamChip(code)}<span class="nm" title="${esc(full)}">${esc(name)}</span>${lead}</div>
      ${right}
      <div class="sub">${formLine(g[`${side}_form`])}</div>
    </div>`;
}

function marginText(g, m) {
  if (m == null) return "—";
  if (Math.abs(m) < 0.05) return "even";
  return m > 0 ? `${esc(g.home)} wins by ${Math.abs(m).toFixed(1)}` : `${esc(g.away)} wins by ${Math.abs(m).toFixed(1)}`;
}

function resultTag(g) {
  if (g.status !== "final" || !g.pick || !g.score) return "";
  const margin = g.score.home - g.score.away;
  if (margin === 0) return `<span class="tag flat">Tie</span>`;
  const won = (margin > 0 ? g.home : g.away) === g.pick;
  return won ? `<span class="tag good">${icon("check", 'style="width:13px;height:13px"')} Right</span>` : `<span class="tag bad">Wrong</span>`;
}

// ---------------------------------------------------------------- the card at a glance (N2-01)

// The model's home margin and total read as two scores, rounded - unless
// rounding would tie or flip a side the model has ahead by half a point or
// more, when they keep one decimal.
function modelScore(spread, total) {
  if (spread == null || total == null) return null;
  const h = (total + spread) / 2, a = (total - spread) / 2;
  const rh = Math.round(h), ra = Math.round(a);
  const keep = Math.abs(spread) >= 0.5 && Math.sign(rh - ra) !== Math.sign(spread);
  return { home: h, away: a, text: { home: keep ? h.toFixed(1) : String(rh), away: keep ? a.toFixed(1) : String(ra) } };
}

// How the model's side of the spread and the total went, graded as the
// engine grades the log (nfl_predict.grade): a push is neither.
function sideResult(g, kind) {
  if (g.status !== "final" || !g.score) return null;
  const margin = g.score.home - g.score.away;
  if (kind === "total") {
    const tp = g.total_pick;
    if (!tp || g.market_total == null) return null;
    const over = g.score.home + g.score.away - g.market_total;
    return over === 0 ? "push" : (over > 0) === (tp.side === "OVER");
  }
  const sp = g.spread_pick;
  if (!sp || g.market_spread == null) return null;
  const cover = margin - g.market_spread;
  return cover === 0 ? "push" : (cover > 0) === (sp.team === g.home);
}
const sideTag = (label, r) => (r == null ? "" : `<span class="tag ${r === true ? "good" : r === false ? "bad" : "flat"}">${label} ${r === true ? "✓" : r === false ? "✗" : "push"}</span>`);
const markOf = (r) => (r === true ? `<span class="tag good">✓</span>` : r === false ? `<span class="tag bad">✗</span>` : r === "push" ? `<span class="tag flat">push</span>` : "");
// A margin that rounds to nothing is "even", not "by 0.0".
const favBy = (g, m) => {
  if (m == null) return "—";
  const by = Math.abs(m).toFixed(1);
  return Number(by) === 0 ? "even" : `${esc(m > 0 ? g.home : g.away)} by ${by}`;
};
// The seasons the per-team backtest covers, from history.json.
const backYears = (sep = "–") => {
  const y = HISTORY && HISTORY.backtest_years;
  return Array.isArray(y) && y.length === 2 ? `${y[0]}${sep}${y[1]}` : "";
};

// Under the bar: the spread and the total, the market's beside the model's
// (and the final once there is one); the model's side only where its
// backtest gate is open, as in the opened game.
// The bet board on a game's front: what the market offers on the moneyline,
// the spread and the total, each side's price and what a $100 bet wins at
// it, our chance beside the moneyline, and our pick marked. The moneyline's
// price is the best on file (its book named); the spread's and the total's
// the typical price across the books. The model's own line sits under the
// spread and the total; their sides show only once their gate opened.
const winsOn100 = (o) => (o == null || !Number.isFinite(Number(o)) || Number(o) === 0 ? null
  : Number(o) > 0 ? Number(o) : 10000 / Math.abs(Number(o)));
const wins = (o) => { const w = winsOn100(o); return w == null ? "" : `<span class="bt-pay">$100 wins <b>$${Math.round(w)}</b></span>`; };
// A finished game's tile: opts.result true (this side paid on the final),
// false (it lost) or "push" (the stake back); undefined before the final.
function betTile(head, price, opts = {}) {
  const r = opts.result;
  const pick = `${opts.pick ? " bt-pick" : ""}${r === true ? " bt-won" : r === false ? " bt-lost" : r === "push" ? " bt-push" : ""}`;
  const w = winsOn100(price);
  const pay = price == null ? `<span class="bt-pay mini">no price on file</span>`
    : r === true && w != null ? `<span class="bt-pay">$100 won <b>$${Math.round(w)}</b></span>`
    : r === false ? `<span class="bt-pay">$100 lost</span>`
    : r === "push" ? `<span class="bt-pay">push: the $100 back</span>` : wins(price);
  const res = r === true ? `<span class="bt-res won">${icon("check")} Won</span>` : r === "push" ? `<span class="bt-res push">Push</span>` : "";
  const ours = !opts.pick ? "" : r == null ? `<span class="bt-tag">${icon("check")} our pick</span>`
    : `<span class="bt-tag ${r === true ? "won" : r === false ? "lost" : "push"}">our pick ${r === true ? "✓ won" : r === false ? "✗ lost" : "· push"}</span>`;
  return `<div class="bt${pick}"${opts.pick ? ` aria-label="Our pick"` : ""}>
      <div class="bt-top"><span class="bt-side">${head}</span><b class="bt-price">${price == null ? "—" : esc(odds(price))}</b></div>
      ${res}${pay}
      ${opts.sub ? `<span class="bt-sub">${opts.sub}</span>` : ""}${ours}</div>`;
}
// The model's spread or total side's past record at a gap like this one's
// (week.json line_record: the backtest's latest period, the largest gap
// bucket the pick's edge reaches), and the win rate the tile's price needs.
function lineRecord(rec, edge, price) {
  if (!rec) return "";
  const periods = Object.keys(rec).sort();
  const per = rec[periods[periods.length - 1]] || {};
  const gaps = Object.keys(per).map(Number).filter((x) => Number.isFinite(x) && Math.abs(edge || 0) >= x).sort((a, b) => a - b);
  const r = gaps.length ? per[String(gaps[gaps.length - 1])] || per[gaps[gaps.length - 1].toFixed(1)] : null;
  const o = Number(price);
  const need = Number.isFinite(o) && o !== 0 ? (o < 0 ? -o / (-o + 100) : 100 / (o + 100)) : null;
  if (!r || !r.bets) return need == null ? "" : `this price needs ${pct(need, 1)} to profit`;
  return `won ${pct(r.hit_rate, 1)} of ${tally(r.bets)} past bets (${esc(periods[periods.length - 1])})${need == null ? "" : ` · this price needs ${pct(need, 1)}`}`;
}
function betBoard(g, d) {
  const m = g.market || {};
  if (m.home_ml == null && m.spread == null && m.total == null && g.market_spread == null && g.market_total == null) return "";
  // A final: every tile graded on the score, at the line it shows.
  const s = g.status === "final" && g.score && g.score.home != null && g.score.away != null ? g.score : null;
  const grade = (x) => (s == null || x == null || !Number.isFinite(x) ? undefined : x === 0 ? "push" : x > 0);
  // The side the model's own line agrees with, on the spread and the total
  // (the owner's pick there), each with its past record beside it.
  const sp = g.spread_pick, tp = g.total_pick;
  const lr = d.line_record || {};
  const hp = g.home_prob;
  const ours = (team) => (hp == null ? "" : `ours ${pct(team === g.home ? hp : 1 - hp)}`);
  const mk = (team) => (g.market_prob == null ? "" : ` · market ${pct(team === g.home ? g.market_prob : 1 - g.market_prob)}`);
  const mlPrice = (team) => (team === g.home ? (m.best_home_ml ?? m.home_ml) : (m.best_away_ml ?? m.away_ml));
  const mlBook = (team) => (team === g.home ? m.best_home_book : m.best_away_book);
  const margin = (team) => (s == null ? null : team === g.home ? s.home - s.away : s.away - s.home);
  const mlTile = (team) => betTile(esc(team), mlPrice(team), { pick: g.pick === team, result: grade(margin(team)),
    sub: `${ours(team)}${mk(team)}${mlBook(team) ? `<br>best: ${esc(mlBook(team))}` : ""}` });
  const row = (label, note, a, h) => `<div class="bb-row"><div class="bb-k">${label}${note ? `<span class="mini">${note}</span>` : ""}</div><div class="bb-two">${a}${h}</div></div>`;
  const spreadPts = m.spread ?? g.market_spread, totalPts = m.total ?? g.market_total;
  const rows = [];
  if (m.home_ml != null || m.away_ml != null) rows.push(row("Moneyline", s ? `final: ${esc(g.away)} ${esc(s.away)}–${esc(s.home)} ${esc(g.home)}` : "to win the game",
    mlTile(g.away), mlTile(g.home)));
  if (spreadPts != null) {
    const awayLine = line(g.away, spreadPts), homeLine = line(g.home, -spreadPts);
    // spreadPts is the home side's expected margin: the away side gets it as its handicap.
    const covers = (team) => (s == null ? null : margin(team) + (team === g.home ? -spreadPts : spreadPts));
    const tile = (team, label, price) => { const on = !!sp && sp.team === team;
      return betTile(esc(label), price, { pick: on, result: grade(covers(team)), sub: on && !s ? lineRecord(lr.spread, sp.edge, price) : "" }); };
    rows.push(row("Spread", `model: ${favBy(g, g.model_spread)}${s ? ` · final: ${favBy(g, s.home - s.away)}` : ""}`,
      tile(g.away, awayLine, m.spread_price_away), tile(g.home, homeLine, m.spread_price_home)));
  }
  if (totalPts != null) {
    const side = tp && String(tp.side).toUpperCase();
    const over = s == null ? null : s.home + s.away - totalPts;
    const tile = (k, price) => { const on = side === k;
      return betTile(`${k === "OVER" ? "Over" : "Under"} ${esc(num(totalPts, 1))}`, price, { pick: on,
        result: grade(over == null ? null : k === "OVER" ? over : -over),
        sub: on && !s ? lineRecord(g.total_weather && lr.total_weather ? lr.total_weather : lr.total, tp.edge, price) : "" }); };
    const wxNote = g.total_weather && g.model_total_no_weather != null
      ? ` with the weather (${num(g.model_total_no_weather, 1)} without)` : "";
    rows.push(row("Total points", `model: ${num(g.model_total, 1)}${wxNote}${s ? ` · final: ${esc(s.home + s.away)}` : ""}`,
      tile("OVER", m.total_price_over), tile("UNDER", m.total_price_under)));
  }
  const books = Math.max(m.books || 0, m.spread_price_books || 0, m.total_price_books || 0);
  const lean = !((sp || tp) && (d.spread_enabled_at == null || d.total_enabled_at == null)) ? ""
    : s ? " On the spread and the total, our pick was the side the model's own line agreed with; the market is hard to beat there."
    : " On the spread and the total, our pick is the side the model's own line agrees with; its past record is under it, and the market is hard to beat there.";
  return `<div class="betboard" aria-label="What you can bet on and what it pays">
      <div class="bb-head"><span>${s ? "Bet board · how it paid" : "Bet board"}</span><span class="mini">${books ? `${tally(books)} books` : ""}${
        m.as_of ? ` · prices ${s ? "before kickoff, " : ""}${esc(localStamp(m.as_of))}` : ""}</span></div>
      ${rows.join("")}
      <div class="mini bb-foot">${s
        ? "Won: the side that paid on the final score, each graded at the line it shows; a push gives the stake back. The prices are the last ones on file before kickoff."
        : "Moneyline: the best price on file. Spread and total: the typical price across the books. Check your book's price before betting."}${lean}</div></div>`;
}

// The game-day weather (week.json weather, Open-Meteo): under a roof, or the
// latest forecast for the kickoff's hour and the two after - and which of
// the model's numbers read it (total_weather, td_weather), each with its
// pre-registered test's verdict (week.json weather_model).
function wxVerdict(d, k, many) {
  const v = ((d.weather_model || {})[k] || {}).verdict;
  return v === "PASS" ? (many ? "their tests passed" : "its test passed")
    : v === "FAIL" ? (many ? "not proven: their tests did not pass" : "not proven: its test did not pass") : "not measured yet";
}
function weatherRow(g, d) {
  const w = g.weather;
  if (!w) return "";
  const items = [];
  if (g.total_weather) items.push(["the model's total", "total"]);
  if (g.td_weather) items.push(["the touchdown chances", "td"]);
  const same = items.length > 1 && wxVerdict(d, items[0][1]) === wxVerdict(d, items[1][1]);
  const readsTxt = !items.length ? (g.status === "upcoming" ? "the model does not read it for this game" : "")
    : same ? `read by ${items[0][0]} and ${items[1][0]} (${esc(wxVerdict(d, items[0][1], true))})`
    : `read by ${items.map(([n, k]) => `${n} (${esc(wxVerdict(d, k))})`).join(" and ")}`;
  let v;
  if (w.roofed) {
    v = `Under a roof <span class="mini">${w.roof === "retractable" ? "a retractable roof, closed in bad weather" : "a dome"}: no weather on the field${readsTxt ? `<br>${readsTxt}` : ""}</span>`;
  } else if (w.missing) {
    v = `— <span class="mini">${esc(w.missing)}</span>`;
  } else {
    const rough = w.wind_mph >= 15 || w.precip_mm >= 1 || w.temp_f <= 32;
    v = `${rough ? `<span class="tag warn">Rough weather</span> ` : ""}<span class="nowrap">${esc(w.temp_f)}°F</span> · <span class="nowrap">wind ${num(w.wind_mph, 0)} mph</span> · <span class="nowrap">${
      w.precip_mm >= 0.1 ? `rain ${num(w.precip_mm, 1)} mm` : "dry"}</span> <span class="mini">${esc(w.source || "forecast")} for the first ${esc(w.window_hours)} hours, ${esc(localStamp(w.fetched_at))}${readsTxt ? `<br>${readsTxt}` : ""}</span>`;
  }
  return `<div class="qf"><span class="k">Weather</span><span class="v">${v}</span></div>`;
}

function quickFacts(g, d) {
  const fin = g.status === "final" && g.score;
  const sp = d.spread_enabled_at != null ? g.spread_pick : null;
  const tp = d.total_enabled_at != null ? g.total_pick : null;
  const spread = g.market_spread == null && g.model_spread == null ? "" : `<div class="qf"><span class="k">Spread</span><span class="v">${
    g.market_spread == null ? "" : `${esc(line(g.home, -g.market_spread))} <span class="mini">market</span> · `}model ${favBy(g, g.model_spread)}${
    sp ? ` · <b>side ${esc(line(sp.team, sp.line))}</b>` : ""}${fin ? ` · final ${favBy(g, g.score.home - g.score.away)}` : ""}</span></div>`;
  const total = g.market_total == null && g.model_total == null ? "" : `<div class="qf"><span class="k">Total</span><span class="v">${
    g.market_total == null ? "" : `${num(g.market_total, 1)} <span class="mini">market</span> · `}model ${num(g.model_total, 1)}${
    tp ? ` · <b>${esc(String(tp.side).toLowerCase())}</b>` : ""}${fin ? ` · final ${esc(g.score.home + g.score.away)}` : ""}</span></div>`;
  // Whose chance the pick is: the model alone and the market (its cut
  // removed), each for the picked side - where they disagree is the story.
  const side = (x) => (x == null || !g.pick ? null : g.pick === g.home ? x : 1 - x);
  const chance = g.pick && (g.model_prob != null || g.market_prob != null) ? `<div class="qf"><span class="k">Chance</span><span class="v">${esc(g.pick)} · model ${
    g.model_prob == null ? "—" : pct(side(g.model_prob), 1)} · market ${g.market_prob == null ? `<span class="mini">no price</span>` : pct(side(g.market_prob), 1)}</span></div>` : "";
  const m = g.market || {};
  const ml = m.home_ml == null ? "" : `<div class="qf"><span class="k">Moneyline</span><span class="v"><span class="nowrap">${esc(g.away)} ${esc(odds(m.away_ml))}</span> · <span class="nowrap">${esc(g.home)} ${esc(odds(m.home_ml))}</span>${
    m.best_away_ml != null && m.best_home_ml != null ? ` <span class="mini">best <span class="nowrap">${esc(g.away)} ${esc(odds(m.best_away_ml))}</span> · <span class="nowrap">${esc(g.home)} ${esc(odds(m.best_home_ml))}</span></span>` : ""}</span></div>`;
  // Every game shows the bet board in place of the three price rows; a
  // final's is graded: the side that paid on each bet, and our pick's result.
  const board = betBoard(g, d);
  const rows = board ? "" : `${ml}${spread}${total}`;
  const wx = weatherRow(g, d);
  return chance || ml || spread || total || fin || board || wx ? `<div class="quick">${chance}${finalPicks(g)}${scoreRow(g)}${rows}${wx}${firstTdRow(g, d)}</div>${board}` : "";
}
// A finished game: our pick, the market's favourite and the model alone,
// each graded on the final (the market's from its no-vig chance logged
// before kickoff; a tie or a coin-flip price grades nothing).
function sideOf(g, homeChance) {
  if (homeChance == null || homeChance === 0.5) return null;
  const team = homeChance > 0.5 ? g.home : g.away;
  const s = g.score;
  const won = s && s.home !== s.away ? (s.home > s.away) === (team === g.home) : null;
  return { team, chance: homeChance > 0.5 ? homeChance : 1 - homeChance, won };
}
function finalPicks(g) {
  if (!(g.status === "final" && g.score)) return "";
  const ours = g.pick ? { team: g.pick, chance: g.pick_prob, won: g.score.home === g.score.away ? null : (g.score.home > g.score.away) === (g.pick === g.home) } : null;
  const mk = sideOf(g, g.market_prob), md = sideOf(g, g.model_prob);
  const part = (label, x) => x ? `<span class="nowrap">${label} <b>${esc(x.team)}</b> ${x.chance != null ? pct(x.chance, 1) : ""} ${markOf(x.won)}</span>` : "";
  const items = [part("ours", ours), mk ? part("market", mk) : `<span class="mini">market: no price</span>`, part("model alone", md)].filter(Boolean);
  return `<div class="qf"><span class="k">Picks</span><span class="v">${items.join(" · ")}</span></div>`;
}
// Our predicted score beside the final, and how far off it was.
function scoreRow(g) {
  if (!(g.status === "final" && g.score)) return "";
  const ms = modelScore(g.model_spread, g.model_total);
  if (!ms) return `<div class="qf"><span class="k">Score</span><span class="v">final ${esc(g.away)} ${esc(g.score.away)}–${esc(g.score.home)} ${esc(g.home)} <span class="mini">· no model score was logged</span></span></div>`;
  const offT = Math.abs(g.model_total - (g.score.home + g.score.away)), offM = Math.abs(g.model_spread - (g.score.home - g.score.away));
  return `<div class="qf"><span class="k">Score</span><span class="v"><span class="nowrap">ours ${esc(g.away)} ${esc(ms.text.away)}–${esc(ms.text.home)} ${esc(g.home)}</span> · <span class="nowrap"><b>final ${esc(g.score.away)}–${esc(g.score.home)}</b></span>
    <div class="mini">off by ${num(offT, 1)} on the total, ${num(offM, 1)} on the margin</div></span></div>`;
}

// Which side scores the first touchdown (experiments/first_td_test.py): each
// side's chance and no touchdown, the likelier side first, and beside it how
// often the likelier side scored first in past games given a chance like
// this one. Every number is read from week.json (the game's first_td and the
// week's first_td record); a game without one says why.
function firstTdRow(g, d) {
  const f = g.first_td, r = d && d.first_td;
  if (!f || !r || !r.shipped) return "";
  const row = (v) => `<div class="qf"><span class="k">First TD</span><span class="v">${v}</span></div>`;
  if (f.home == null) return row(`<span class="mini">${esc(f.reason || "no chance for this game")}</span>`);
  const other = f.likelier === g.home ? g.away : g.home;
  const pOf = (t) => (t === g.home ? f.home : f.away);
  const bins = Array.isArray(r.likelier_bins) ? r.likelier_bins : [];
  const p = pOf(f.likelier);
  const b = bins.find((x, i) => x.games && p >= x.from && (p < x.to || i === bins.length - 1));
  const yrs = Array.isArray(r.judged) ? ` (${esc(r.judged[0])}–${esc(r.judged[1])})` : "";
  const span = b && (b.from > 0 && b.to < 1 ? `${pct(b.from)}–${pct(b.to)}` : b.to < 1 ? `under ${pct(b.to)}` : `${pct(b.from)} or more`);
  const rec = b ? `given ${span}, the likelier side scored first in ${pct(b.observed, 1)} of ${tally(b.games)} games${yrs}`
    : r.likelier ? `the likelier side scored first in ${pct(r.likelier.observed, 1)} of ${tally(r.likelier.games)} games${yrs}` : "";
  const graded = f.scored_first === undefined ? "" : f.scored_first == null ? ` · <span class="mini">${esc(f.scored_reason || "")}</span>`
    : ` · first: ${esc(f.scored_first === "none" ? "no TD" : f.scored_first)} ${markOf(f.likelier_scored)}`;
  return row(`<b class="nowrap">${esc(f.likelier)} ${pct(p)}</b> · <span class="nowrap">${esc(other)} ${pct(pOf(other))}</span> · <span class="nowrap">no TD ${pct(f.none, 1)}</span>${graded}
    <div class="mini">from ${esc(f.basis || r.basis || "")}${rec ? ` · ${rec}` : ""}</div>`);
}

// Each team's record this season against the closing spread and total, and
// who scored the first touchdown (week.json "trends", nfl_trends.py): history
// to read before betting, never an input to the pick. Rates leave pushes out.
const recOf = (r) => (!r ? "—" : `${r[0]}–${r[1]}${r[2] ? `–${r[2]}` : ""}`);
const rateOf = (r) => (!r || !(r[0] + r[1]) ? "" : ` <span class="mini">${pct(r[0] / (r[0] + r[1]))}</span>`);
const MARK = { W: "good", L: "bad", P: "flat", O: "flat", U: "flat", us: "good", them: "bad", none: "flat" };
const MARK_TXT = { us: "1st", them: "2nd", none: "none" };
const marks = (xs) => (xs || []).map((x) => (x == null ? `<span class="tag flat">?</span>`
  : `<span class="tag ${MARK[x] || "flat"}">${esc(MARK_TXT[x] || x)}</span>`)).join(" ");
function trendCol(team, b) {
  if (!b) return `<div><div class="eyebrow">${esc(team)}</div><div class="mini">No games played this season on file.</div></div>`;
  const a = b.ats, o = b.ou, f = b.first_td, on = f.us + f.them + f.none;
  const by = a.avg_by == null ? "" : ` · beat the line by ${a.avg_by > 0 ? "+" : ""}${a.avg_by.toFixed(1)} a game on average`;
  const gap = o.avg_total == null ? "" : ` · scored ${o.avg_total.toFixed(1)} a game together against a line of ${o.avg_line.toFixed(1)}`;
  const miss = (n, what) => (n ? ` · <span class="mini">${tally(n)} without ${what}</span>` : "");
  const log = (b.log || []).map((r) => `<li><span class="nowrap">Wk ${esc(r.week)} ${r.home ? "vs" : "@"} ${esc(r.opp)} ${esc(r.score[0])}–${esc(r.score[1])}</span>
      · <span class="nowrap">${r.line == null ? "no line" : `${esc(signed(-r.line, 1))} ${marks([r.cover])}`}</span>
      · <span class="nowrap">${r.total_line == null ? "no total" : `${esc(r.total)} vs ${esc(r.total_line)} ${marks([r.ou])}`}</span>
      · <span class="nowrap">first TD ${r.first_td == null ? `<span class="mini">not on file</span>` : marks([r.first_td])}</span></li>`).join("");
  return `<div><div class="eyebrow">${esc(team)} · ${tally(b.games)} games</div>
    <dl class="kv">
      <dt>Spread</dt><dd><b>${recOf(a.record)}</b>${rateOf(a.record)} covered${by}
        <div class="mini">home ${recOf(a.home)} · away ${recOf(a.away)} · favourite ${recOf(a.fav)} · underdog ${recOf(a.dog)}${miss(a.no_line, "a line")}</div>
        <div>last ${(a.recent || []).length}: ${marks(a.recent)}</div></dd>
      <dt>Total</dt><dd><b>over ${recOf(o.record)}</b>${rateOf(o.record)}${gap}
        <div class="mini">home ${recOf(o.home)} · away ${recOf(o.away)}${miss(o.no_line, "a total")}</div>
        <div>last ${(o.recent || []).length}: ${marks(o.recent)}</div></dd>
      <dt>First TD</dt><dd>${on ? `<b>scored first ${tally(f.us)} of ${tally(on)}</b> <span class="mini">${pct(f.us / on)}</span> · gave it up ${tally(f.them)}${f.none ? ` · none ${tally(f.none)}` : ""}` : "none on file"}${miss(f.not_on_file, "the play-by-play")}
        <div>last ${(f.recent || []).length}: ${marks(f.recent)}</div></dd>
    </dl>
    ${log ? `<details class="tdl5"><summary><span>Game by game</span><span class="more">Show</span></summary><ul class="tlog">${log}</ul></details>` : ""}</div>`;
}
function trendsSection(g, d) {
  const t = d && d.trends;
  if (!t || !t.teams) return "";
  const lg = t.league || {};
  const h = lg.home_first_td || [0, 0, 0], hn = h[0] + h[1] + h[2];
  const league = lg.games ? `<div class="mini">The league this season, ${tally(lg.games)} games: home sides covered ${recOf(lg.home_ats)}${rateOf(lg.home_ats)}, favourites ${recOf(lg.fav_ats)}${rateOf(lg.fav_ats)}, overs ${recOf(lg.ou)}${rateOf(lg.ou)}${hn ? `, the home side scored the first touchdown in ${pct(h[0] / hn)}` : ""}.</div>` : "";
  return `<div class="two">${trendCol(g.away, t.teams[g.away])}${trendCol(g.home, t.teams[g.home])}</div>
    ${league}<div class="mini"><b>${esc(t.note || "")}</b> Closing lines from nflverse; pushes are left out of the rates.</div>`;
}

// The season against the line on a game's front: both teams' spread, total
// and first-TD records with their rates, one tap from every team's board.
const rateTxt = (w, n) => (n ? `${pct(w / n)}` : "—");
function trendMini(g, d) {
  const t = d && d.trends && d.trends.teams;
  if (!t || (!t[g.away] && !t[g.home])) return "";
  const cell = (b, k) => {
    if (!b) return `<span class="n">—</span>`;
    if (k === "ftd") { const f = b.first_td, n = f.us + f.them + f.none;
      return `<span class="n">${n ? `${tally(f.us)}/${tally(n)} <span class="mini">${rateTxt(f.us, n)}</span>` : "—"}</span>`; }
    const r = (k === "ats" ? b.ats : b.ou).record;
    return `<span class="n">${recOf(r)} <span class="mini">${rateTxt(r[0], r[0] + r[1])}</span></span>`;
  };
  const a = t[g.away], h = t[g.home];
  const row = (label, k) => `<span class="k">${label}</span>${cell(a, k)}${cell(h, k)}`;
  return `<div class="tmini trmini" aria-label="This season against the line">
      <span class="k hd">This season against the line</span><span class="n hd">${esc(g.away)}</span><span class="n hd">${esc(g.home)}</span>
      ${row("Covered the spread", "ats")}${row("Went over the total", "ou")}${row("Scored the first TD", "ftd")}
      <button type="button" class="linkbtn trgo" data-trends-go="spread">Every team: spread, over/under, first TD</button></div>`;
}

// trends:begin - the Teams tab's boards: every team ranked by its rate against
// the closing spread, the total, or at scoring the first touchdown.
const TREND_MODES = [["spread", "Spread"], ["ou", "Over/under"], ["ftd", "First TD"]];
let TREND_MODE = (() => { try { return localStorage.getItem("yournfl-trend") || "spread"; } catch (e) { return "spread"; } })();
let TREND_WEEK = null;      // the week file the board was drawn from
function trendStat(b, mode) {
  if (mode === "ftd") {
    const f = b.first_td, n = f.us + f.them + f.none;
    return { w: f.us, n, head: `${tally(f.us)} of ${tally(n)}`, recent: f.recent,
      sub: `gave it up ${tally(f.them)}${f.none ? ` · no touchdown ${tally(f.none)}` : ""}${f.not_on_file ? ` · ${tally(f.not_on_file)} without the play-by-play` : ""}` };
  }
  if (mode === "ou") {
    const o = b.ou, r = o.record;
    return { w: r[0], n: r[0] + r[1], head: `over ${recOf(r)}`, recent: o.recent,
      sub: `home ${recOf(o.home)} · away ${recOf(o.away)}${o.avg_total == null ? "" : ` · ${num(o.avg_total, 1)} points a game against an average line of ${num(o.avg_line, 1)}`}` };
  }
  const a = b.ats, r = a.record;
  return { w: r[0], n: r[0] + r[1], head: recOf(r), recent: a.recent,
    sub: `home ${recOf(a.home)} · away ${recOf(a.away)} · favourite ${recOf(a.fav)} · underdog ${recOf(a.dog)}${a.avg_by == null ? "" : ` · ${signed(a.avg_by, 1)} against the line a game`}` };
}
function trendNext(team, wk) {
  const g = ((wk && wk.games) || []).find((x) => (x.home === team || x.away === team) && x.status !== "final");
  if (!g) return "";
  const home = g.home === team, opp = home ? g.away : g.home;
  const sp = g.market_spread, tot = g.market_total;
  const line = sp == null ? "no line yet" : `${signed(home ? -sp : sp, 1)}`;
  return `<div class="trnext">${esc(wk.label || "This week")}: ${home ? "vs" : "@"} ${esc(opp)} · ${line}${tot == null ? "" : ` · total ${num(tot, 1)}`}</div>`;
}
function trendsBoard(wk, mode) {
  const t = wk && wk.trends;
  if (!t || !t.teams) return `<div class="mini">The records against the line show after the next weekly run.</div>`;
  const items = Object.keys(t.teams).map((team) => ({ team, b: t.teams[team], s: trendStat(t.teams[team], mode) }))
    .filter((x) => x.b.games);
  const rate = (x) => (x.s.n ? x.s.w / x.s.n : -1);
  items.sort((x, y) => rate(y) - rate(x) || y.s.n - x.s.n || x.team.localeCompare(y.team));
  const W = items.reduce((a, x) => a + x.s.w, 0), N = items.reduce((a, x) => a + x.s.n, 0);
  const avg = N ? W / N : null;
  const what = { spread: "covered the spread", ou: "went over the total", ftd: "scored the first touchdown" }[mode];
  let placed = avg == null;
  const rows = items.map((x, i) => {
    const r = x.s.n ? x.s.w / x.s.n : null;
    let line = "";
    if (!placed && (r == null || r < avg)) { placed = true; line = `<div class="travg">League average ${pct(avg)}</div>`; }
    return `${line}<details class="trow"><summary>
        <span class="tr-n">${i + 1}</span>${teamChip(x.team)}
        <span class="tr-main"><span class="tr-top"><b>${x.s.head}</b><b class="tr-rate">${r == null ? "—" : pct(r)}</b></span>
          <span class="tbar" aria-hidden="true"><i style="width:${r == null ? 0 : Math.round(r * 100)}%"></i></span>
          <span class="tr-last" aria-label="The last ${(x.s.recent || []).length}, newest first">${marks(x.s.recent)}</span></span>
        <span class="chev">${icon("chevron")}</span></summary>
      <div class="tr-body"><div class="mini">${x.s.sub}</div>${trendNext(x.team, wk)}
        ${(x.b.log || []).length ? `<ul class="tlog">${x.b.log.map((g) => `<li><span class="nowrap">Wk ${esc(g.week)} ${g.home ? "vs" : "@"} ${esc(g.opp)} ${esc(g.score[0])}–${esc(g.score[1])}</span>
          · <span class="nowrap">${g.line == null ? "no line" : `${esc(signed(-g.line, 1))} ${marks([g.cover])}`}</span>
          · <span class="nowrap">${g.total_line == null ? "no total" : `${esc(g.total)} vs ${esc(g.total_line)} ${marks([g.ou])}`}</span>
          · <span class="nowrap">first TD ${g.first_td == null ? `<span class="mini">not on file</span>` : marks([g.first_td])}</span></li>`).join("")}</ul>` : ""}</div></details>`;
  }).join("") + (placed ? "" : `<div class="travg">League average ${pct(avg)}</div>`);
  const lg = t.league || {};
  const seg = `<div class="seg trseg" role="group" aria-label="Board">${TREND_MODES.map(([k, label]) =>
    `<button type="button" data-tmode="${k}" aria-pressed="${k === mode}">${label}</button>`).join("")}</div>`;
  const head = mode === "spread" && lg.games ? ` Home sides covered ${recOf(lg.home_ats)}${rateOf(lg.home_ats)}, favourites ${recOf(lg.fav_ats)}${rateOf(lg.fav_ats)}.` : "";
  return `${seg}<p class="mini trhead">Every team ranked by how often it ${what} this season, ${tally(lg.games || 0)} games through the last run.${head} Tap a team for its splits, this week's line and every game.</p>
    <div class="trlist">${rows}</div>
    <p class="mini"><b>${esc(t.note || "")}</b> Closing lines from nflverse; pushes are left out of the rates. The same tables, as a page: nfl/TRENDS.md in the code.</p>`;
}
function drawTrends() {
  const box = document.getElementById("trends-box");
  if (box) box.innerHTML = trendsBoard(TREND_WEEK, TREND_MODE);
}
document.addEventListener("click", (e) => {
  const m = e.target.closest && e.target.closest("[data-tmode]");
  if (m) {
    TREND_MODE = m.getAttribute("data-tmode");
    try { localStorage.setItem("yournfl-trend", TREND_MODE); } catch (err) { /* private mode */ }
    drawTrends();
    return;
  }
  const go = e.target.closest && e.target.closest("[data-trends-go]");
  if (go) {
    e.preventDefault();
    e.stopPropagation();
    TREND_MODE = go.getAttribute("data-trends-go") || TREND_MODE;
    if (TABS) TABS.show("teams", true);
    setTimeout(() => { drawTrends(); const c = document.getElementById("trends-card"); if (c) c.scrollIntoView({ block: "start" }); }, 0);
  }
}, true);
// trends:end

let HISTORY = null;     // history.json (N2-01): past cards, per-team records
const wl = (r) => (!r || !r[1] ? "—" : `${r[0]}–${r[1] - r[0]}`);

// Our record this season in each team's games - winner picks and the
// model's over/under side - right–wrong, from picks logged before kickoff.
function teamMini(g) {
  const t = (c) => HISTORY && HISTORY.teams && HISTORY.teams[c] && HISTORY.teams[c].live;
  const a = t(g.away), h = t(g.home);
  if (!a && !h) return "";
  const row = (label, k) => `<span class="k">${label}</span><span class="n">${esc(wl(a && a[k]))}</span><span class="n">${esc(wl(h && h[k]))}</span>`;
  return `<div class="tmini" aria-label="Our picks and the market favourite in their games this season, right–wrong">
      <span class="k hd">In their games this season, right–wrong</span><span class="n hd">${esc(g.away)}</span><span class="n hd">${esc(g.home)}</span>
      ${row("Winner picks", "winner")}${row("Market favourite", "market_winner")}${row("Over/under side", "total")}</div>`;
}

// A past week's card leaves out the team history: its records run to today,
// not to that game's kickoff.
function quickButtons(g, past = false) {
  const td = (g.away_td || []).length || (g.home_td || []).length;
  const hist = past ? "" : `<button type="button" class="qbtn" data-sheet="hist" data-g="${esc(g.game_id)}">${icon("chart")} Team history</button>`;
  return td || hist ? `<div class="qbtns">${td ? `<button type="button" class="qbtn" data-sheet="td" data-g="${esc(g.game_id)}">TD scorers</button>` : ""}${hist}</div>` : "";
}

function tdSheet(g, d) {
  DESK.sheet(`<h2>Touchdown chances</h2>
    <div class="mini">${esc(g.away)} at ${esc(g.home)} · each chance is for the player if he plays</div>
    <div class="two">${tdList(g.away, g.away_td, g.away_td_all, (g.td_meters || {}).away, true, tdCtx(g, "away"))}${
      tdList(g.home, g.home_td, g.home_td_all, (g.td_meters || {}).home, true, tdCtx(g, "home"))}</div>
    ${tdLegend(d.caveats)}`);
}

const pctOf = (r) => (!r || !r[1] ? "" : ` <span class="mini">${pct(r[0] / r[1])} of ${tally(r[1])}</span>`);
function teamHistory(code, form, season) {
  const t = (HISTORY && HISTORY.teams && HISTORY.teams[code]) || {};
  const live = t.live || {}, back = t.backtest || {};
  const ou = live.over_under_push;
  const row = (label, k) => `<tr><td>${label}</td><td class="n">${esc(wl(live[k]))}${pctOf(live[k])}</td><td class="n">${esc(wl(back[k]))}${pctOf(back[k])}</td></tr>`;
  return `<div class="panel"><div class="eyebrow">${teamChip(code)} our calls in ${esc(code)} games</div>
    <table class="tight hist"><thead><tr><th></th><th class="n">This season</th><th class="n">${esc(backYears() ? `${backYears()} backtest` : "Backtest")}</th></tr></thead><tbody>
      ${row("Winner picks", "winner")}${row("Over/under side", "total")}${row("Spread side", "spread")}</tbody></table>
    ${ou && ou[0] + ou[1] + ou[2] ? `<div class="mini">${esc(code)} games this season against the total when we logged: ${esc(ou[0])} over, ${esc(ou[1])} under${ou[2] ? `, ${esc(ou[2])} on it` : ""}.</div>` : ""}
    </div>${formDetail(code, form, season)}`;
}
function scoreMissLine() {
  const m = HISTORY && HISTORY.score_miss;
  if (!m || !m.games) return (m && m.missing_reason) ? `<p class="mini">${esc(m.missing_reason)}</p>` : "";
  return `<p class="mini">The model's score, ${esc(tally(m.games))} games this season: its total missed the final by ${num(m.model_total, 1)} points on average (the market's total by ${num(m.market_total, 1)}), its margin by ${num(m.model_margin, 1)} (the market's spread by ${num(m.market_margin, 1)}).</p>`;
}
function historySheet(g) {
  const split = HISTORY && HISTORY.split;
  DESK.sheet(`<h2>Team history</h2>
    <div class="mini">${esc(g.away)} at ${esc(g.home)} · right–wrong, from picks logged before kickoff; the backtest is the ${esc(backYears() ? `${backYears()} ` : "")}walk-forward on the Record tab</div>
    ${HISTORY ? teamHistory(g.away, g.away_form, g.season) + teamHistory(g.home, g.home_form, g.season)
      : `<div class="note">This copy of the app has no history file yet; the next run adds it.</div>`}
    ${split ? `<p class="mini">${esc(split.sentence || split.missing_reason || "")}</p>` : ""}
    ${scoreMissLine()}`);
}

// ---------------------------------------------------------------- past weeks (N2-01)

function pastCard(c) {
  const ms = modelScore(c.model_spread, c.model_total);
  const f = c.final;
  // Graded with no verdict: the final landed on the line (nfl_predict.grade).
  const res = (v) => (v != null ? v : f ? "push" : null);
  const tot = c.total_pick && c.market_total != null
    ? `O/U ${num(c.market_total, 1)}: model ${num(c.model_total, 1)}, ${esc(String(c.total_pick.side).toLowerCase())} ${markOf(res(c.total_correct))}` : "";
  const spr = c.spread_pick ? `Spread side ${esc(line(c.spread_pick.team, c.spread_pick.line))} ${markOf(res(c.spread_correct))}` : "";
  const win = c.pick ? `Pick <b>${esc(c.pick)}</b> <span class="num">${pct(c.pick_prob)}</span> ${markOf(c.correct)}` : "No pick";
  const mkt = c.market_pick ? `Market <b>${esc(c.market_pick)}</b> <span class="num">${pct(c.market_pick_prob)}</span> ${markOf(c.market_correct)}` : "Market: no price";
  const off = c.score_off ? `off by ${num(c.score_off.total, 1)} on the total, ${num(c.score_off.margin, 1)} on the margin` : "";
  return `<li class="pcard">
      <div class="pc-top"><span class="mini">${esc(c.kickoff ? dayKey(c.kickoff) : "")}</span>${c.tier ? `<span class="tag ${TIER_TONE[c.tier] || "flat"}">${esc(c.tier)}</span>` : ""}</div>
      <div class="pc-score"><span>${teamChip(c.away)}</span><span class="num big">${f ? esc(f.away) : "–"}</span><span class="dash">–</span><span class="num big">${f ? esc(f.home) : "–"}</span><span>${teamChip(c.home)}</span></div>
      <div class="pc-line mini">${ms ? `our score ${esc(ms.text.away)}–${esc(ms.text.home)}` : "no model score"}${f ? (off ? ` · ${off}` : "") : " · not graded yet"}</div>
      <div class="pc-calls">${[win, mkt, tot, spr].filter(Boolean).map((x) => `<span>${x}</span>`).join("")}</div>
    </li>`;
}
function pastWeek(w) {
  return `<ul class="pcards">${(w.games || []).map(pastCard).join("")}</ul>`;
}
// A past week as the app showed it: its archived week file (nfl_archive.py)
// drawn with the same full game card, the final beside each prediction.
// Without an archive - or offline, before it was ever opened - the
// summary cards from the pick log stand in, and say why.
const PAST = new Map();
function weekCalls(w) {
  const ours = [["Winner picks", w.winner], ["Market favourites", w.market_winner], ["Over/under side", w.total], ["Spread side", w.spread]]
    .filter(([, r]) => r && r[1]).map(([k, r]) => `${k} ${esc(wl(r))}`).join(" · ");
  if (!ours) return "";
  const same = w.same_as_market && w.same_as_market[1]
    ? `Our pick was the market's favourite in ${esc(w.same_as_market[0])} of ${esc(w.same_as_market[1])} games.` : "";
  const mv = w.model_vs_market;
  const split = mv && mv.games ? (mv.graded
    ? `Where the model alone and the market picked different sides (${esc(mv.graded)}): model right ${esc(mv.model_right)}, market right ${esc(mv.market_right)}.`
    : `The model alone and the market picked different sides in ${esc(mv.games)}, not graded yet.`) : mv ? "The model alone and the market picked the same side in every game." : "";
  const off = w.score_off ? `Our score was off by ${num(w.score_off.total, 1)} points on the total and ${num(w.score_off.margin, 1)} on the margin, on average over ${esc(w.score_off.games)} games.` : "";
  return [ours, [same, split].filter(Boolean).join(" "), off].filter(Boolean).map((x) => `<div>${x}</div>`).join("");
}
function pastDays(payload) {
  const byDay = new Map();
  for (const g of payload.games || []) {
    const k = dayKey(g.kickoff);
    if (!byDay.has(k)) byDay.set(k, []);
    byDay.get(k).push(g);
  }
  return [...byDay.entries()].map(([day, list]) => `<div class="day"><div class="eyebrow">${esc(day)}</div>
      <div class="matches">${list.map((g) => gameRow(g, payload)).join("")}</div></div>`).join("");
}
async function showPast(body, w) {
  const head = `<div class="mini pastcalls">${weekCalls(w) || "Not graded yet."}</div>`;
  if (!w.archive) {
    body.innerHTML = `${head}<div class="note">This week's full cards were not kept; here are its picks and finals.</div>${pastWeek(w)}`;
    return;
  }
  body.innerHTML = head + DESK.skeleton(2);
  let payload = PAST.get(w.archive);
  if (!payload) {
    try {
      payload = await load(w.archive.replace(/\.json$/, ""));
      payload.__past = true;
      PAST.set(w.archive, payload);
    } catch (e) {
      body.innerHTML = `${head}<div class="note">The full cards could not be loaded (${esc(e.message)}); here are its picks and finals.</div>${pastWeek(w)}`;
      return;
    }
  }
  if (body.getAttribute("data-showing") !== w.archive) return;
  body.innerHTML = `${head}<div class="days past">${pastDays(payload)}</div>`;
}
function pastWeeks(d) {
  const weeks = ((HISTORY && HISTORY.weeks) || []).filter((w) => !(w.season === d.season && w.week === d.week && (w.game_type || "REG") === (d.game_type || "REG")));
  if (!weeks.length) return "";
  const won = weeks.reduce((a, w) => [a[0] + w.winner[0], a[1] + w.winner[1]], [0, 0]);
  const chip = (w, i) => `<button type="button" class="wkchip" data-pastwk="${i}" aria-pressed="${i === 0}">${esc(weekName(w))}<span class="num">${esc(wl(w.winner))}</span></button>`;
  return `<div class="card" id="past-weeks"><details class="cardfold" id="past-weeks-fold">
      <summary><div class="cf-head"><h2>${icon("calendar")} Past weeks · ${esc(weeks.length)}</h2>${icon("chevron")}</div>
        <div class="take">${won[1] ? `Winner picks ${esc(wl(won))} so far. ` : ""}Each week's full prediction cards as they stood before kickoff, with the finals.</div></summary>
      <div class="cardfold-body"><div class="wkchips" role="group" aria-label="Pick a week">${weeks.map(chip).join("")}</div>
        <div data-pastbody></div>${scoreMissLine()}</div></details></div>`;
}
function wirePastWeeks(el, d) {
  const box = el.querySelector("#past-weeks");
  const go = el.querySelector("[data-gopast]");
  if (go) go.hidden = !box;
  if (!box) return;
  const weeks = HISTORY.weeks.filter((w) => !(w.season === d.season && w.week === d.week && (w.game_type || "REG") === (d.game_type || "REG")));
  const body = box.querySelector("[data-pastbody]");
  const show = (i) => {
    const w = weeks[i];
    body.setAttribute("data-showing", w.archive || `summary-${i}`);
    box.querySelectorAll("[data-pastwk]").forEach((x) => x.setAttribute("aria-pressed", String(Number(x.getAttribute("data-pastwk")) === i)));
    showPast(body, w);
  };
  // Drawn when the card first opens: a week's archive is a large file.
  const fold = box.querySelector("details");
  fold.addEventListener("toggle", () => { if (fold.open && !body.hasAttribute("data-showing")) show(0); });
  if (go) go.addEventListener("click", () => {
    fold.open = true;
    box.scrollIntoView({ block: "start", behavior: DESK.calm() ? "auto" : "smooth" });
  });
  box.querySelectorAll("[data-pastwk]").forEach((b) => b.addEventListener("click", () => show(Number(b.getAttribute("data-pastwk")))));
}

function qbText(qb) {
  if (!qb) return "—";
  // A starter listed Doubtful counts as out, like one listed Out (A1-01).
  const src = qb.replaced ? ` (starts for ${qb.replaced}, ${qb.replaced_why ? `${qb.replaced_why}${/Doubtful/.test(qb.replaced_why) ? ", counted as out" : ""}` : "ruled out"})`
    : qb.source === "last starter" ? " (assumed: last starter)" : qb.source === "projected" ? " (projected)" : "";
  const first = qb.starts === 0 ? " · first start" : qb.change ? " · new starter" : "";
  const hurt = qb.injury_status ? ` · <b>${esc(qb.injury_status)} on the injury report</b>` : "";
  return `<b>${esc(qb.name || qb.id)}</b>${esc(src)}<div class="mini">${signed(qb.rating, 2)}&nbsp;EPA/dropback${esc(first)}</div>${hurt}`;
}

function injuryList(code, list, total) {
  if (!list || !list.length) return `<div class="panel"><div class="eyebrow">${esc(code)} injuries</div><div class="mini">None listed out, doubtful or questionable.</div></div>`;
  const items = list.map((i) => `<li><span><b>${esc(i.name)}</b> <span class="mini">${esc(i.position)}${i.injury ? ` · ${esc(i.injury)}` : ""}</span></span>
    <span class="end st ${esc(String(i.status).toLowerCase())}">${esc(i.status)}</span></li>`).join("");
  const more = total > list.length ? `<div class="mini">+${total - list.length} more on the report</div>` : "";
  return `<div class="panel"><div class="eyebrow">${esc(code)} injuries</div><ul class="list">${items}</ul>${more}</div>`;
}

// ---------------------------------------------------------------- players

// Key players, touchdown chances and news - none of it moves the pick except
// the starting quarterback. Teammates listed Out or Doubtful do move the
// touchdown chances and yards (nfl_vacated).
const AVAIL_WORD = { out: "Out", doubtful: "Doubtful", questionable: "Questionable", active: "" };

// "Most valuable player" reads as the league award; this is the team's own.
function alertLine(a) {
  return `<div class="alert ${esc(a.status)}"><b>${esc(a.team)} ${esc(a.name)}</b>
    <span class="mini">${esc(a.position)} · ${esc(a.role === "most valuable player" ? "team's top player" : a.role)}</span> - ${esc(a.reason || AVAIL_WORD[a.status] || a.status)}</div>`;
}
// Numbers keep their units on the same line ("185&nbsp;rush"). Applied after
// esc, so the entity is not escaped.
const nb = (h) => h.replace(/(\d) /g, "$1&nbsp;").replace(/ yds\b/g, "&nbsp;yds");

function statusBadge(p) {
  return p.status && p.status !== "active"
    ? ` <span class="st ${esc(p.status)}">${esc(AVAIL_WORD[p.status] || p.status)}</span>` : "";
}

// Projected yards, if he plays: the middle of what his usage points to.
function projText(pr) {
  if (!pr) return "";
  const parts = [];
  if (pr.pass_yds != null) parts.push(`${Math.round(pr.pass_yds)} pass`);
  if (pr.rush_yds != null && pr.rush_yds >= 5) parts.push(`${Math.round(pr.rush_yds)} rush`);
  if (pr.rec_yds != null && pr.rec_yds >= 5) parts.push(`${Math.round(pr.rec_yds)} rec`);
  return parts.length ? `proj. ${parts.join(" · ")} yds` : "";
}

function leadersList(code, leaders) {
  if (!leaders || !Object.keys(leaders).length) return "";
  const li = ["passing", "rushing", "receiving"].filter((k) => leaders[k]).map((k) => {
    const l = leaders[k];
    const result = l.played === false ? ` <span class="st questionable">Did not play</span>`
      : l.actual != null
      ? ` <span class="st ${l.over ? "scored" : "questionable"}">${Math.round(l.actual)} (${l.over ? "over" : "under"})</span>` : "";
    return `<li><span class="num lead">${Math.round(l.yards)}</span>
      <span><b>${esc(l.name)}</b> <span class="mini">${esc(l.position)}</span>${statusBadge(l)}${result}<div class="mini">${esc(k)} yards</div></span></li>`;
  }).join("");
  return `<div class="panel"><div class="eyebrow">${esc(code)} · projected leaders</div><ul class="list">${li}</ul></div>`;
}

function keyPlayers(code, kp) {
  if (!kp) return "";
  const off = (kp.offense || []).map((p) => `<li><span class="rk num">${esc(p.rank)}</span>
    <span><b>${esc(p.name)}</b> <span class="mini">${esc(p.position)}</span>${statusBadge(p)}
    <div class="mini">${signed(p.value, 1)}&nbsp;EPA · ${nb(esc(p.line))}</div>${p.proj ? `<div class="mini">${nb(esc(projText(p.proj)))}</div>` : ""}</span></li>`).join("");
  const dfn = (kp.defense || []).map((p) => `<li><span class="rk num">D</span>
    <span><b>${esc(p.name)}</b> <span class="mini">${esc(p.position)}</span>${statusBadge(p)}
    <div class="mini">${nb(esc(p.line))}</div></span></li>`).join("");
  if (!off && !dfn) return "";
  return `<div class="panel"><div class="eyebrow">${esc(code)} · most valuable</div><ul class="list">${off}${dfn}</ul></div>`;
}

// ---------------------------------------------------------------- touchdown meters

// Two meters from the live record, for a player or a team: of the times he
// was in our top 3 (and played), how often he scored; of the times he played
// outside it, how often he did not. A meter with no games is a dash, never 0%.
const TD_METER = {
  top3: { label: "Top 3 → scored", key: "scored" },
  rest: { label: "Not top 3 → no TD", key: "no_td" },
};
function meterCell(m, kind) {
  const k = TD_METER[kind];
  const n = m && m.n ? m.n : 0;
  const rate = n ? (m.rate != null ? m.rate : m[k.key] / n) : null;
  const value = n ? `<span class="x">${esc(m[k.key])} of ${esc(n)}</span><span class="sep"> · </span><b>${pct(rate)}</b>` : "—";
  return `<div class="m"><span class="l">${k.label}</span>
    <span class="bar${n ? "" : " none"}" aria-hidden="true"><i style="width:${n ? Math.round(rate * 100) : 0}%"></i></span>
    <span class="v num">${value}</span></div>`;
}
const tdMeters = (ms, cls = "") => !ms ? ""
  : `<div class="tdm${cls ? ` ${cls}` : ""}">${meterCell(ms.top3, "top3")}${meterCell(ms.rest, "rest")}</div>`;

// Why a listed player has no chance beside him: his group was measured and
// the model's number for it was off (Record has the figures).
const UNPRICED = { "no history": "no NFL game yet, not priced" };
const unpricedWhy = (p) => UNPRICED[p.group] || "too little used to price";

// The books' anytime-TD price beside our chance (nfl_odds.td_price, logged
// with the pick): the consensus American odds, marked est. because it is
// the books' and not Stake's, over the chance it implies with the books'
// margin left in. Nothing when he has none - tdItem says why, or tdList
// once for a whole list missing them for one reason.
function tdOdds(p) {
  const o = p.price;
  if (!o || o.american == null) return "";
  return `<span class="end tdodds"><span class="nowrap"><span class="num">${esc(odds(o.american))}</span>${o.est ? EST : ""}</span>
    <span class="mini nowrap">books <span class="num">${pct(o.implied)}</span></span></span>`;
}
// Where that price came from, in plain view under his name (a tooltip is
// not seen on a phone): how many books quoted him - one book's price said in
// words, since it is not a consensus - the best price, marked est. as a
// ticket leg's is, and when it was seen, so a price bought days early shows
// its age.
function tdOddsFrom(p) {
  const o = p.price;
  if (!o || o.american == null) return "";
  const book = o.best_book ? ` (${esc(o.best_book)})` : "";
  const one = o.books === 1;
  const parts = [
    one ? `one book's price, not a consensus${book}` : o.books ? `${esc(o.books)} books` : "",
    !one && o.best_american != null ? `best <span class="num">${esc(odds(o.best_american))}</span>${o.est ? EST : ""}${book}` : "",
    o.as_of ? `seen ${esc(localStamp(o.as_of))}` : ""].filter(Boolean);
  return parts.length ? `<span class="tdfrom">odds: ${parts.join(" · ")}</span>` : "";
}
// Why a player has no odds beside him: the payload's reason, unless his
// whole list shares it and says it once (`shared`).
const noOddsWhy = (p, shared) => {
  const o = p.price;
  return o && o.american == null && o.missing && o.missing !== shared ? `no odds: ${esc(o.missing)}` : "";
};
function oddsShared(list) {
  const why = new Set(list.map((p) => (p.price && p.price.american == null ? p.price.missing || "" : null)));
  const [only] = why;
  return list.length && why.size === 1 && only ? only : null;
}

// His last games before this one, newest first, folded under his name -
// the date, the opponent (@ away, vs at a neutral site, and the team he
// played for when it was not this one), carries/targets with receptions,
// rushing + receiving yards and TDs - every figure the payload's
// (nfl_form.PlayerHistory, as of kickoff). Fewer games than the payload
// asked for say why in its own words; none is padded. A file written before
// the lists carried them shows nothing.
const TD_LAST_LEGEND = `Under each player, folded: his last games before this one, newest first, for any team,
  playoffs included - carries/targets (receptions under them), rushing + receiving yards and touchdowns.`;
function tdLast(p, ctx = {}) {
  const rows = p.last5;
  if (!Array.isArray(rows)) return "";
  const why = p.last5_reason ? esc(p.last5_reason) : "";
  if (!rows.length) return `<div class="tdl5 mini">Last games: ${why}</div>`;
  const body = rows.map((b) => {
    const year = ctx.season != null && b.season !== ctx.season ? `<span class="mini">${esc(String(b.date).slice(0, 4))}</span>` : "";
    const stage = b.game_type && b.game_type !== "REG" ? `<span class="mini">${esc(b.game_type)}</span>` : "";
    const other = b.team && ctx.code && b.team !== ctx.code ? `<span class="mini">for ${esc(b.team)}</span>` : "";
    const opp = b.opponent == null ? "—" : `${awayMark(b)}${esc(b.opponent)}`;
    return `<tr><td>${esc(shortDay(b.date))}${year}${stage}</td><td>${opp}${other}</td>
      <td class="n">${esc(b.carries)}/${esc(b.targets)}<span class="mini">${esc(b.receptions)} rec</span></td>
      <td class="n">${esc(b.yards)}</td><td class="n${b.scored ? " yes" : ""}">${esc(b.tds)}</td></tr>`;
  }).join("");
  const n = rows.length;
  return `<details class="tdl5"><summary><span>Last ${esc(n)} game${n === 1 ? "" : "s"}${why ? ` <span class="mini">· ${why}</span>` : ""}</span><span class="more">Show</span></summary>
    ${lazyBody(() => `<table class="tight l5"><thead><tr><th>Date</th><th>Opp</th><th class="n">Car/Tgt</th><th class="n">Yds</th><th class="n">TD</th></tr></thead>
    <tbody>${body}</tbody></table>`)}</details>`;
}
// A team's recent game with no box score on file yet is missing from every
// player's last games; the list says so once, from the payload.
function tdLastMissing(missing) {
  if (!missing || !missing.length) return "";
  const games = missing.map((b) => `${esc(shortDay(b.date))} ${awayMark(b)}${esc(b.opponent)}`).join(", ");
  return `<div class="mini tdnoodds">No box score on file yet for ${games}: each player's last games leave it out.</div>`;
}
const tdCtx = (g, side) => ({ code: g[side], season: g.season, missing: g[`${side}_td_last5_missing`], g: g.game_id });

function tdItem(p, shared = null, ctx = {}) {
  const result = p.played === false ? ` <span class="st questionable">Did not play</span>`
    : p.scored === true ? ` <span class="st scored">Scored</span>`
    : p.scored === false ? ` <span class="st questionable">No TD</span>` : "";
  const season = p.games_season ? `${esc(p.tds_season)} TD in ${esc(p.games_season)} games this season` : "";
  const why = p.prob == null ? unpricedWhy(p) : "";
  const note = [season, why, noOddsWhy(p, shared), tdOddsFrom(p)].filter(Boolean).join(" · ");
  const chance = p.prob == null ? `<span class="num lead dim" title="${esc(unpricedWhy(p))}">—</span>`
    : `<span class="num lead">${pct(p.prob)}</span>`;
  return `<li class="tdp">${chance}
    <span class="who">${tdStar(p, ctx)}<b>${esc(p.name)}</b> <span class="mini">${esc(p.position)}</span>${statusBadge(p)}${result}${note ? `<div class="mini">${note}</div>` : ""}</span>
    ${tdOdds(p)}${tdMeters(p.meters)}${tdLast(p, ctx)}</li>`;
}

const tdCount = (g) => ["away", "home"].reduce((n, s) => n + (g[`${s}_td_all`] || g[`${s}_td`] || []).length, 0);

const TD_LEGEND = `Top 3 → scored: of the games a player was in our top 3 and played, how many he scored in.
  Not top 3 → no TD: of the games he played outside it, how many he did not score in. From the live record,
  picks logged before kickoff; a dash means no such game yet.`;
// Beside each player, left to right: our chance, then the books' odds and
// the chance they imply - with the payload's note that the odds are not
// Stake's and the model was never measured against them (caveats.td_odds).
// A file written before the lists carried odds says so instead.
const TD_ODDS_LEGEND = `Left of each player, our chance if he plays; right, the books' anytime-TD odds,
  est., and the chance they imply.`;
const TD_ODDS_NONE = "This week's file was written before the touchdown lists carried the books' odds; the next run adds them.";
function tdLegend(c) {
  c = c || {};
  const body = [c.td, c.td_meters].filter(Boolean).map((t) => `<p style="margin:0">${esc(t)}</p>`).join("");
  const oddsNote = c.td_odds ? `<div class="mini tdlegend">${esc(TD_ODDS_LEGEND)} ${esc(c.td_odds)}</div>`
    : `<div class="mini tdlegend">${esc(TD_ODDS_NONE)}</div>`;
  return `<div class="mini tdlegend">${esc(TD_LEGEND)}</div>${oddsNote}<div class="mini tdlegend">${esc(TD_LAST_LEGEND)}</div>${fold(c.td_list || c.td, body)}`;
}

// One team's touchdown list: our top 3 first, then - folded, so the card
// stays short - everyone else a bettor can back to score.
function tdList(code, top, all, team, open = false, ctx = {}) {
  if (!top || !top.length) return "";
  const ids = new Set(top.map((p) => p.gsis_id));
  const rest = (all || []).filter((p) => !ids.has(p.gsis_id));
  // One reason for the whole list (no odds bought for this game yet) is said once, above it.
  const shared = oddsShared([...top, ...rest]);
  const item = (p) => tdItem(p, shared, ctx);
  const more = rest.length
    ? (open
      ? `<details class="tdmore"><summary><span>Everyone else you can bet on · ${rest.length}</span><span class="more">Show</span></summary>
        ${lazyBody(() => `<ul class="list">${rest.map(item).join("")}</ul>`)}</details>`
      : `<details class="tdmore"><summary><span>${rest.length} more you can bet on</span><span class="more">Show</span></summary>
        ${lazyBody(() => `<ul class="list">${rest.map(item).join("")}</ul>`)}</details>`)
    : all ? "" : `<div class="mini">Only our top 3 were logged for this game.</div>`;
  const teamLine = team ? `<div class="tdteam"><span class="mini">${esc(code)}, every game so far</span>${tdMeters(team)}</div>` : "";
  const oddsLine = shared ? `<div class="mini tdnoodds">Odds: ${esc(shared)}</div>` : "";
  return `<div class="panel"><div class="eyebrow">${esc(code)} · touchdown</div>${teamLine}${oddsLine}${tdLastMissing(ctx.missing)}
    <div class="tdhead mini">Our top 3</div><ul class="list">${top.map(item).join("")}</ul>${more}</div>`;
}

// The TD tab's search (H1-12): typing a player's name or a team code lists
// the matching players straight from the loaded lists, each as the usual
// row; those in games already started are grouped under them. No ranking.
function tdMatches(games, q, now = Date.now()) {
  const t = String(q || "").trim().toLowerCase();
  if (t.length < 2) return null;
  const hits = [];
  for (const g of games) {
    for (const side of ["away", "home"]) {
      const list = g[`${side}_td_all`] || g[`${side}_td`] || [];
      const shared = oddsShared(list);
      for (const p of list) {
        const team = String(g[side]).toLowerCase();
        if (team === t || String(p.name || "").toLowerCase().includes(t)) {
          hits.push({ p, g, side, shared, started: phase(g, now) !== "upcoming" });
        }
      }
    }
  }
  return hits;
}
function tdHitsHtml(hits) {
  if (hits == null) return "";
  if (!hits.length) return `<div class="empty">No listed player or team matches.</div>`;
  const row = (h) => tdItem(h.p, h.shared, tdCtx(h.g, h.side)).replace("<li", `<li data-hit="${esc(h.g.game_id)}"`);
  const group = (list) => list.map((h) => `<div class="mini tdhead">${esc(h.g[h.side])} · ${esc(h.g.away)} @ ${esc(h.g.home)} · ${esc(kickTime(h.g.kickoff))}</div><ul class="list">${row(h)}</ul>`).join("");
  const ahead = hits.filter((h) => !h.started), past = hits.filter((h) => h.started);
  return `<div class="panel">${group(ahead)}${past.length ? `<div class="eyebrow">In games already started · ${esc(past.length)}</div>${group(past)}` : ""}</div>`;
}
function wireTdSearch(el, games) {
  const btn = el.querySelector("[data-tdfind]"), box = el.querySelector(".tdsearch");
  if (!btn || !box) return;
  const input = box.querySelector("input"), out = box.querySelector("#td-hits");
  btn.addEventListener("click", () => {
    box.hidden = !box.hidden;
    btn.setAttribute("aria-expanded", String(!box.hidden));
    if (!box.hidden) input.focus();
  });
  input.addEventListener("input", () => { out.innerHTML = tdHitsHtml(tdMatches(games, input.value)); });
}

// A folded list drawn the first time it is opened (H1-19).
const LAZY = new Map();
let lazyN = 0;
function lazyBody(draw) {
  if (EAGER) return draw();
  const k = `z${++lazyN}`;
  LAZY.set(k, draw);
  return `<div data-lazy="${k}"></div>`;
}
document.addEventListener("toggle", (e) => {
  const d = e.target;
  if (!d || !d.open || !d.querySelector) return;
  const z = d.querySelector(":scope > [data-lazy]");
  const draw = z && LAZY.get(z.getAttribute("data-lazy"));
  if (!draw) return;
  LAZY.delete(z.getAttribute("data-lazy"));
  z.outerHTML = draw();
}, true);

// One line on the closed card: each team's likeliest scorer.
function tdPeek(g) {
  const first = (side) => (g[`${side}_td`] || [])[0];
  const parts = ["away", "home"].map((side) => {
    const p = first(side);
    return p ? `<span class="nowrap"><b>${esc(g[side])}</b> ${esc(p.name)} <span class="num">${p.prob == null ? "—" : pct(p.prob)}</span>${
      p.scored === true ? " ✓" : p.scored === false ? " ✗" : ""}</span>` : "";
  }).filter(Boolean);
  return parts.length ? `<div class="tdpeek mini"><span class="eyebrow" style="margin-right:4px">Likeliest TD</span>${parts.join(" · ")}</div>` : "";
}

function newsList(items) {
  if (!items || !items.length) return "";
  const li = items.map((n) => {
    const safe = /^https?:\/\//.test(n.link || "");
    const title = safe ? `<a href="${esc(n.link)}" target="_blank" rel="noopener noreferrer">${esc(n.title)}</a>` : esc(n.title);
    const who = (n.players || []).length ? ` · ${esc(n.players.join(", "))}` : "";
    return `<li><span>${title}<div class="mini">${esc(n.source)} · ${esc(DESK.ago(n.published))}${who}</div></span></li>`;
  }).join("");
  return `<div class="panel news"><div class="eyebrow">Player news · shown, not applied</div><ul class="list">${li}</ul></div>`;
}

// ---------------------------------------------------------------- same-game tickets
// C1-14: the keys this phone holds under `prefix` - what DESK.store does not
// list. Nothing when storage is off.
function storedKeys(prefix) {
  const out = [];
  try {
    const ls = window.localStorage;
    for (let i = 0; i < (Number(ls.length) || 0); i += 1) {
      const k = ls.key(i);
      if (k && k.startsWith(prefix)) out.push(k);
    }
  } catch (e) { /* private mode or storage off */ }
  return out;
}

// sgp:begin - the four same-game tickets of a game, in its detail and on the
// Parlays tab: v2's (nfl_sgp2) - only a confident game's, from the pick's side
// and the players the model rates very likely - with v1's (nfl_sgp, retired)
// kept and folded under them. Every number is read from week.json - its "sgp"
// block (v2's, v1's under sgp.v1) and each game's "tickets" and "tickets_v1" -
// and a number that is missing is shown with the payload's own reason.
// Nothing is typed here that the payload could say, so the rule and the app
// cannot drift apart. test_nfl_app.py renders this in node.

// The order the tickets read in, smallest first. The rule builds them in its
// own order (sgp.kinds), which the slot caveat states.
const SGP_SHOWN = ["small", "medium", "large", "rookie"];
function sgpOrder(kinds) {
  const k = kinds && kinds.length ? kinds : SGP_SHOWN;
  return [...SGP_SHOWN.filter((x) => k.includes(x)), ...k.filter((x) => !SGP_SHOWN.includes(x))];
}
const kindName = (k) => String(k).charAt(0).toUpperCase() + String(k).slice(1);
// Every price the tickets carry is the books' consensus, not Stake's.
const EST = ` <span class="est">est.</span>`;
const money = (x) => (x == null ? "—" : `$${Number(x).toFixed(2)}`);
// Rounded before the sign is taken, as signed() does.
const signedMoney = (x) => {
  if (x == null) return "—";
  const r = Number(Number(x).toFixed(2));
  return r === 0 ? money(0) : `${r > 0 ? "+" : "−"}${money(Math.abs(r))}`;
};
// The stake a meter or a ticket is priced at, as the payload gives it.
const stakeWord = (x) => (x == null ? "—" : `$${Number.isInteger(Number(x)) ? Number(x) : Number(x).toFixed(2)}`);
const dateOnly = (iso) => {
  const t = new Date(iso);
  return Number.isNaN(t.getTime()) ? String(iso || "") : t.toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" });
};
const tally = (n) => (n == null ? "—" : Number(n).toLocaleString());
// A decimal price as American odds: what nfl_sgp.decimal_from_american undoes.
const americanOf = (dec) => (dec == null || !(dec > 1) ? null : dec >= 2 ? (dec - 1) * 100 : -100 / (dec - 1));

// What the user types for Stake's quote: decimal as Stake shows it (4.50,
// or 4,50), or American with its sign (+450, -120, or a typographic minus;
// a comma there is a thousands separator). A bare number is read as
// decimal, and the reading is echoed back, so a price is never silently
// taken the other way.
const ODDS_HELP = "That is not a price: type the odds as Stake shows them - decimal, or American with its sign (+ or −).";
function parseOdds(text) {
  let t = String(text ?? "").trim().replace(/[\u2212\u2012\u2013\u2014]/g, "-").replace(/\s+/g, "");
  if (!t) return null;
  t = /^[+-]/.test(t) ? t.replace(/,/g, "") : t.replace(",", ".");
  if (/^[+-]\d+(\.\d+)?$/.test(t)) {
    const a = Number(t);
    if (Math.abs(a) < 100) return { error: ODDS_HELP };
    return { decimal: 1 + (a > 0 ? a / 100 : 100 / -a), american: a };
  }
  if (/^(\d+\.?\d*|\.\d+)$/.test(t)) {
    const d = Number(t);
    return d > 1 ? { decimal: d, american: americanOf(d) } : { error: ODDS_HELP };
  }
  return { error: ODDS_HELP };
}
// The amount, in dollars: a comma before groups of exactly three digits is
// a thousands separator, as in a dollar figure ("1,000", "$2,500.50"); any
// other single comma is a decimal point ("10,50"), as some keypads type it.
// Anything else is not an amount, and the box says so.
function parseStake(text) {
  let t = String(text ?? "").trim().replace(/^\$/, "").replace(/\s+/g, "");
  if (/^[1-9]\d{0,2}(,\d{3})+(\.\d*)?$/.test(t)) t = t.replace(/,/g, "");
  else if (/^\d*,\d*$/.test(t)) t = t.replace(",", ".");
  if (!/^(\d+\.?\d*|\.\d+)$/.test(t)) return null;
  const v = Number(t);
  return v > 0 && Number.isFinite(v) ? v : null;
}

// What the user typed for a ticket stays on this phone (localStorage, through
// DESK.store, which survives private mode) and is never sent anywhere. The
// key carries the ticket's legs: a slip rebuilt before kickoff starts empty.
const sgpId = (g, t) => [g.game_id, t.kind, t.version || "", (t.legs || []).map((l) => l.key).join("+")].join("|");
function sgpSaved(id) {
  try { return JSON.parse(DESK.store.get(`yournfl.sgp.${id}`) || "null"); } catch (e) { return null; }
}
const sgpSave = (id, v) => DESK.store.set(`yournfl.sgp.${id}`, JSON.stringify(v));

// C1-14: the quote journal. Each quote typed in a stake box is kept on this
// phone with what it was a quote for - the ticket's kind, its est. payout,
// the slip's shape, the game, its kickoff and when the odds were typed (the
// time the odds last changed, not the amount) - and is never sent
// anywhere. "My quotes" reads them back: per kind and per shape, how many,
// and the median of Stake's decimal price over the est. payout (the books'
// consensus prices multiplied together). Copy puts them on the clipboard,
// as the backup, and as the file C1-02's test reads.
const QUOTE_PREFIX = "yournfl.sgp.";
const QUOTE_MIN = 5;       // a kind or shape with fewer quotes shows its count, no median
const SHAPE_ORDER = ["TD(own)", "TD(other)", "TD", "WIN", "SPREAD", "OVER", "UNDER"];
// The slip's shape, as nfl_sgp3.shape: a TD on the result leg's team or the other.
function quoteShape(t) {
  const legs = (t && t.legs) || [];
  const res = legs.find((l) => l.kind === "WIN" || l.kind === "SPREAD");
  const team = res ? res.key.split(":")[1] : null;
  const rank = (p) => (SHAPE_ORDER.indexOf(p) < 0 ? 9 : SHAPE_ORDER.indexOf(p));
  return legs.map((l) => (l.kind === "TD" ? (team == null || !l.team ? "TD" : l.team === team ? "TD(own)" : "TD(other)")
    : l.kind === "TOTAL" ? l.key.split(":")[1] : l.kind)).sort((a, b) => rank(a) - rank(b)).join("+");
}
function quoteRecord(box, oddsText, stakeText, prev, now) {
  const at = (k) => box.getAttribute(k) || null;
  const est = at("data-est");
  return { odds: oddsText, stake: stakeText, kind: at("data-kind"), est_payout: est == null ? null : Number(est),
    shape: at("data-shape"), game_id: at("data-game"), version: at("data-version"), kickoff: at("data-kickoff"),
    pair: at("data-pair"), typed: prev.odds === oddsText && prev.typed ? prev.typed : now };
}
// Every saved quote that parses to a price, oldest first.
function quoteEntries() {
  const out = [];
  for (const k of storedKeys(QUOTE_PREFIX)) {
    let v = null;
    try { v = JSON.parse(DESK.store.get(k)); } catch (e) { continue; }
    const o = v && v.odds ? parseOdds(v.odds) : null;
    if (!o || o.error) continue;
    const id = k.slice(QUOTE_PREFIX.length);
    const [game, kind, version] = id.split("|");
    out.push({ id, game_id: v.game_id || game, kind: v.kind || kind, version: v.version || version || null,
      odds: v.odds, decimal: o.decimal, est_payout: v.est_payout > 1 ? v.est_payout : null, shape: v.shape || null,
      typed: v.typed || null, kickoff: v.kickoff || null, pair: v.pair || null });
  }
  return out.sort((a, b) => String(a.typed).localeCompare(String(b.typed)));
}
const medianOf = (xs) => {
  const a = [...xs].sort((x, y) => x - y), n = a.length;
  return !n ? null : n % 2 ? a[(n - 1) / 2] : (a[n / 2 - 1] + a[n / 2]) / 2;
};
// Per kind and per shape: the count, how many carry an est. payout, and -
// from QUOTE_MIN of those - the median of Stake's price over it.
function quoteSummary(entries) {
  const group = (key) => {
    const by = new Map();
    entries.forEach((e) => { const k = key(e) || "shape not saved"; by.set(k, [...(by.get(k) || []), e]); });
    return [...by].map(([k, es]) => {
      const r = es.filter((e) => e.est_payout != null).map((e) => e.decimal / e.est_payout);
      return { key: k, quotes: es.length, with_est: r.length, median: r.length >= QUOTE_MIN ? medianOf(r) : null };
    });
  };
  return { quotes: entries.length, kinds: group((e) => e.kind), shapes: group((e) => e.shape) };
}
// C1-02's pairs: a v3 slip's quote beside v2's MEDIUM quote of the same
// game, both typed before kickoff - one a game (as sgp3_medium_test.pairs).
function quotePairs(entries, version) {
  const byId = new Map(entries.map((e) => [e.id, e]));
  const before = (e) => !!(e.typed && e.kickoff) && Date.parse(e.typed) < Date.parse(e.kickoff);
  const games = new Set();
  entries.forEach((e) => {
    const e2 = byId.get(e.pair);
    if (e.version === version && e.kind === "medium" && e2 && e2.kind === "medium" && e2.game_id === e.game_id
        && before(e) && before(e2)) games.add(e.game_id);
  });
  return games.size;
}
function quotesBody(s) {
  const es = quoteEntries();
  const w = s && s.v3;
  const pairs = w && w.show ? `<p class="mini">v3 MEDIUM: <b class="num">${tally(quotePairs(es, w.version))}</b> of ${tally(w.min_pairs)} games with both quotes typed before kickoff.</p>` : "";
  if (!es.length) return `<p class="mini">No quotes yet. Type Stake's odds in a ticket's box: each quote is kept on this phone with the ticket's kind, the slip's shape, its est. payout and the date. Nothing is sent anywhere.</p>${pairs}`;
  const sm = quoteSummary(es);
  const rows = (gs, name) => gs.map((g) => `<li><span class="who"><b>${esc(name(g.key))}</b><span class="mini"> · <span class="num">${tally(g.quotes)}</span> ${g.quotes === 1 ? "quote" : "quotes"}${
    g.median == null ? ` · median from ${QUOTE_MIN} with an est. payout` : ""}</span></span>${
    g.median != null ? `<span class="end nowrap"><span class="mini">median</span> <b class="num">${num(g.median)}</b></span>` : ""}</li>`).join("");
  return `<p class="mini">Stake's quote over the est. payout (the books' prices multiplied): under 1 means Stake's builder pays less than the legs' prices together.</p>
    <h3>By kind</h3><ul class="list">${rows(sm.kinds, kindName)}</ul>
    <h3>By shape</h3><ul class="list">${rows(sm.shapes, (k) => k)}</ul>${pairs}
    <p><button type="button" class="btn small ghost" data-quotes-copy>Copy all ${tally(sm.quotes)} quotes</button> <span class="mini">Kept on this phone only; Copy is the backup.</span></p>`;
}
const quotesPanel = (s) => DESK.sub("My quotes: how Stake prices the slips", `<div data-quotes>${quotesBody(s)}</div>`);
document.addEventListener("click", (e) => {
  const b = e.target && e.target.closest && e.target.closest("[data-quotes-copy]");
  if (!b) return;
  const done = () => DESK.toast("Quotes copied");
  try { navigator.clipboard.writeText(JSON.stringify(quoteEntries(), null, 1)).then(done, () => DESK.toast("Could not copy")); } catch (err) { DESK.toast("Could not copy"); }
});

// C1-13: the replay's chance band for a ticket of `kind` at `chance` (the
// band kindRecord prints), and the top of its 95% Wilson interval.
function chanceBin(kind, chance, s) {
  const h = s && s.history;
  if (!h || !h.available || chance == null) return null;
  const bins = (((h.kinds || {})[kind] || {}).chance_bins) || [];
  return bins.find((b, i) => chance >= b.lo && (chance < b.hi || (i === bins.length - 1 && chance <= b.hi))) || null;
}
const wilsonHi = (p, n, z = 1.96) => (p + z * z / (2 * n) + z * Math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n);
const TOO_SHORT_MIN = 100;      // fewer replay tickets in the band: silent
// Said only one way: when even the band's most generous plausible hit rate
// is under the price's breakeven. Never the other way - that would read as
// an edge the replay does not show.
function tooShort(o, bin) {
  if (!o || o.error || !bin || bin.hit_rate == null || !(bin.tickets >= TOO_SHORT_MIN)) return "";
  const hi = wilsonHi(bin.hit_rate, bin.tickets);
  if (!(o.decimal * hi < 1)) return "";
  return `<span class="mini warn">Even the replay's most generous reading (up to ${pct(hi, 1)}) is under Stake's breakeven ${pct(1 / o.decimal, 1)}: this slip pays less than its measured hit rate is worth.</span>`;
}

// The exact return of the slip at the odds typed: the stake times Stake's
// decimal price. Exact because it is Stake's own quote, not an estimate.
function stakeResult(oddsText, stakeText, bin = null) {
  const o = parseOdds(oddsText);
  if (!o) return `<span class="mini">Type the odds Stake's bet builder quotes for this slip to see what it pays.</span>`;
  if (o.error) return `<span class="mini warn">${esc(o.error)}</span>`;
  const st = parseStake(stakeText);
  if (st == null) return `<span class="mini warn">Type an amount above zero.</span>`;
  const pays = st * o.decimal;
  return `<span>Pays <b class="num">${money(pays)}</b> · profit <b class="num">${signedMoney(pays - st)}</b> <span class="mini">exact</span></span>
    <span class="mini">${money(st)} at ${num(o.decimal)} decimal (${esc(odds(o.american, { bare: true }))}) · Stake's price implies ${pct(1 / o.decimal, 1)}</span>${tooShort(o, bin)}`;
}

// C1-01: the ticket's chance with same-game links - the pre-registered map
// per kind from week.json's sgp.links (nfl_sgp_links.py computes the same),
// applied to the product chance and the ticket's leg pairs. null when the
// map does not ship or has no numbers for the kind.
function linkedChance(t, s) {
  const L = s && s.links;
  const c = L && L.ships && L.clip && t && t.built && t.chance != null ? (L.coefficients || {})[t.kind] : null;
  if (!c) return null;
  const [lo, hi] = L.clip;
  const clip = (p) => Math.min(Math.max(p, lo), hi);
  const legs = t.legs || [];
  const tds = legs.filter((l) => String(l.key).startsWith("TD:"));
  if (tds.some((l) => !l.team)) return null;      // as nfl_sgp_links: no team, no linked chance
  const res = legs.find((l) => /^(WIN|SPREAD):/.test(l.key));
  const tot = legs.find((l) => /^TOTAL:/.test(l.key));
  const team = res ? res.key.split(":")[1] : null;
  const n = tds.length;
  const x = { n_over: tot && tot.key === "TOTAL:OVER" ? n : 0, n_under: tot && tot.key === "TOTAL:UNDER" ? n : 0,
    n_own: team ? tds.filter((l) => l.team === team).length : 0,
    n_other: team ? tds.filter((l) => l.team && l.team !== team).length : 0, n_tdtd: n * (n - 1) / 2 };
  const p = clip(t.chance);
  const z = c.a + c.b * Math.log(p / (1 - p)) + (L.pairs || Object.keys(x)).reduce((a, k) => a + c[k] * x[k], 0);
  return clip(1 / (1 + Math.exp(-z)));
}
function fairLine(t, s, fair) {
  const lc = linkedChance(t, s);
  if (lc == null) {
    const why = s && s.links && s.links.reason ? ` (${esc(s.links.reason)})` : "";
    return `<div class="mini">Fair odds at the product chance: <b class="num">${num(fair)}</b> (${esc(odds(americanOf(fair), { bare: true }))}). The chance assumes the legs are independent; legs in one game are not${why}. What you type stays on this phone.</div>`;
  }
  return `<div class="mini">Est. chance with same-game links: <b class="num">${pct(lc, 1)}</b>${EST} · fair odds <b class="num">${num(1 / lc)}</b> (${esc(odds(americanOf(1 / lc), { bare: true }))}). ${esc(s.links.words)} What you type stays on this phone.</div>`;
}

// C1-14: what a stake box's quote is for, kept with it in the journal.
const quoteAttrs = (g, t, pair) => `data-est="${t.est_payout ?? ""}" data-shape="${esc(quoteShape(t))}" data-game="${esc(g.game_id)}" data-version="${esc(t.version || "")}" data-kickoff="${esc(g.kickoff || "")}"${pair ? ` data-pair="${esc(pair)}"` : ""}`;

// C1-02: v3's MEDIUM where it differs from v2's - its slip and its own odds
// box, so Stake's two quotes for one game can be compared. Not a ticket:
// the payload's sgp.v3 says what decides it, and hides it once decided.
function shadowBox(g, t, s) {
  const v = t.shadow_v3, w = s && s.v3;
  if (t.kind !== "medium" || !v || !v.built || !w || !w.show) return "";
  const id = sgpId(g, v), saved = sgpSaved(id) || {};
  const amount = saved.stake != null ? saved.stake : (s.stake != null ? String(s.stake) : "");
  const lc = linkedChance(v, s);
  return `<div class="stakebox shadow3" data-sgp-id="${esc(id)}" data-kind="medium" data-chance="${v.chance ?? ""}" ${quoteAttrs(g, v, sgpId(g, t))}>
    <div class="mini"><b>The v3 slip for this game</b> (${esc(quoteShape(v))}): ${v.legs.map((l) => esc(l.label)).join(" · ")}</div>
    <div class="mini">Chance <b class="num">${pct(v.chance, 1)}</b> the product${lc != null ? ` · <b class="num">${pct(lc, 1)}</b>${EST} with same-game links` : ""} · ${
      v.est_payout != null ? `<b class="num">${num(v.est_payout)}</b> decimal${EST}` : `no est. payout: ${esc(v.est_payout_reason || "a leg has no price")}`}</div>
    <div class="sx">
      <label class="field"><span class="lab">Odds on Stake (v3 slip)</span><input type="text" autocomplete="off" autocapitalize="off" spellcheck="false" enterkeyhint="done" data-sgp-odds value="${esc(saved.odds || "")}"></label>
      <label class="field"><span class="lab">Amount ($)</span><input type="text" inputmode="decimal" autocomplete="off" enterkeyhint="done" data-sgp-stake value="${esc(amount)}"></label>
    </div>
    <div class="sx-out" data-sgp-out aria-live="polite">${stakeResult(saved.odds, amount, chanceBin("medium", v.chance, s))}</div>
    <div class="mini">${esc(w.text)}</div>
  </div>`;
}

function stakeBox(g, t, s) {
  const id = sgpId(g, t);
  const saved = sgpSaved(id) || {};
  const amount = saved.stake != null ? saved.stake : (s && s.stake != null ? String(s.stake) : "");
  const fair = t.chance ? 1 / t.chance : null;
  const bin = chanceBin(t.kind, t.chance, s);
  return `<div class="stakebox" data-sgp-id="${esc(id)}" data-kind="${esc(t.kind)}" data-chance="${t.chance ?? ""}" ${quoteAttrs(g, t)}>
    <div class="sx">
      <label class="field"><span class="lab">Odds on Stake</span><input type="text" autocomplete="off" autocapitalize="off" spellcheck="false" enterkeyhint="done" data-sgp-odds value="${esc(saved.odds || "")}"></label>
      <label class="field"><span class="lab">Amount ($)</span><input type="text" inputmode="decimal" autocomplete="off" enterkeyhint="done" data-sgp-stake value="${esc(amount)}"></label>
    </div>
    <div class="sx-out" data-sgp-out aria-live="polite">${stakeResult(saved.odds, amount, bin)}</div>
    ${fairLine(t, s, fair)}
  </div>${shadowBox(g, t, s)}`;
}

// One box per ticket, maybe drawn twice (the game's detail and the Parlays
// tab): typing in one saves it and redraws every box of the same ticket.
document.addEventListener("input", (e) => {
  const box = e.target && e.target.closest && e.target.closest(".stakebox");
  if (!box) return;
  const id = box.getAttribute("data-sgp-id");
  const oddsText = box.querySelector("[data-sgp-odds]").value;
  const stakeText = box.querySelector("[data-sgp-stake]").value;
  sgpSave(id, quoteRecord(box, oddsText, stakeText, sgpSaved(id) || {}, new Date().toISOString()));
  document.querySelectorAll("[data-quotes]").forEach((el) => { el.innerHTML = quotesBody(WEEK && WEEK.sgp); });
  document.querySelectorAll(".stakebox").forEach((b) => {
    if (b.getAttribute("data-sgp-id") !== id) return;
    if (b !== box) {
      b.querySelector("[data-sgp-odds]").value = oddsText;
      b.querySelector("[data-sgp-stake]").value = stakeText;
    }
    const chance = b.getAttribute("data-chance");
    const bin = chanceBin(b.getAttribute("data-kind"), chance === "" || chance == null ? null : Number(chance), WEEK && WEEK.sgp);
    b.querySelector("[data-sgp-out]").innerHTML = stakeResult(oddsText, stakeText, bin);
  });
});

// A1-05: each side's fair price - the books' middle price with their cut
// removed, read from week.json's market block (never the blended pick) -
// and a check of Stake's price against it. No verdict on input that cannot
// be compared: prices over a day old, another line, a quarterback on the
// report (it carries no time, so the prices may be from before it). A gap
// wider than FAIR_FAR is said as news, never as a price to take.
const FAIR_MAX_AGE_H = 24;
const FAIR_FAR = 0.04;
const impliedOf = (o) => (o < 0 ? -o / (-o + 100) : 100 / (o + 100));
// The first side's chance from a two-sided American price, the cut removed.
const noVig = (a, b) => (a == null || b == null ? null : impliedOf(a) / (impliedOf(a) + impliedOf(b)));
const booksWord = (n) => (n == null ? null : `${n} book${n === 1 ? "" : "s"}`);

function fairSides(g) {
  const m = g.market || {};
  const from = m.source === "the-odds-api" ? booksWord(m.books) || "books" : "the schedule's line";
  const hp = g.market_prob ?? null;
  const mlWhy = hp == null ? "no moneyline on file" : null;
  const sp = noVig(m.spread_price_home, m.spread_price_away);
  const spWhy = m.spread == null ? "no line" : sp == null ? m.spread_price_missing || "no price at the line" : null;
  const spFrom = booksWord(m.spread_price_books) || from;
  const to = noVig(m.total_price_over, m.total_price_under);
  const toWhy = m.total == null ? "no line" : to == null ? m.total_price_missing || "no price at the line" : null;
  const toFrom = booksWord(m.total_price_books) || from;
  // A spread is the home side's expected margin: the away side gives or
  // takes it as is, the home side the other way.
  return [
    { key: "ml-away", market: "Moneyline", label: g.away, chance: hp == null ? null : 1 - hp, why: mlWhy, from },
    { key: "ml-home", market: "Moneyline", label: g.home, chance: hp, why: mlWhy, from },
    { key: "sp-away", market: "Spread", label: line(g.away, m.spread), line: m.spread, chance: sp == null ? null : 1 - sp, why: spWhy, from: spFrom },
    { key: "sp-home", market: "Spread", label: line(g.home, m.spread == null ? null : -m.spread), line: m.spread == null ? null : -m.spread, chance: sp, why: spWhy, from: spFrom },
    { key: "to-over", market: "Total", label: `Over ${num(m.total, 1)}`, line: m.total, chance: to, why: toWhy, from: toFrom, total: true },
    { key: "to-under", market: "Total", label: `Under ${num(m.total, 1)}`, line: m.total, chance: to == null ? null : 1 - to, why: toWhy, from: toFrom, total: true },
  ];
}

// Stake's line as typed for the chosen side: "+8", "8", "−7.5", "39.5". A
// spread typed without a sign takes the side's own sign.
function typedLine(text, side) {
  const t = String(text ?? "").trim().replace(/[\u2212\u2012\u2013\u2014]/g, "-").replace(",", ".").replace(/\s+/g, "");
  if (!t) return null;
  if (/^pk$/i.test(t)) return 0;
  if (!/^[+-]?(\d+\.?\d*|\.\d+)$/.test(t)) return NaN;
  const v = Number(t);
  return side.total || /^[+-]/.test(t) || side.line == null ? v : Math.sign(side.line || 1) * v;
}

const fairSaved = (id) => { try { return JSON.parse(DESK.store.get(`yournfl.fair.${id}`) || "null") || {}; } catch (e) { return {}; } };
const fairSave = (id, v) => DESK.store.set(`yournfl.fair.${id}`, JSON.stringify(v));

function fairCheck(g, saved, now = Date.now()) {
  const m = g.market || {};
  const side = fairSides(g).find((s) => s.key === saved.side);
  if (!side) return `<span class="mini">Choose a side, then type Stake's price to compare it with the books'.</span>`;
  if (side.chance == null) return `<span class="mini warn">No fair price for ${esc(side.label)}: ${esc(side.why)}.</span>`;
  const at = m.as_of ? new Date(m.as_of).getTime() : NaN;
  if (Number.isNaN(at)) return `<span class="mini warn">The books' prices carry no time, so they cannot be checked against: no verdict.</span>`;
  if ((now - at) / 36e5 > FAIR_MAX_AGE_H) return `<span class="mini warn">The books' prices are from ${esc(localStamp(m.as_of))}, over a day old: no verdict.</span>`;
  const qb = ["away", "home"].map((k) => g[`${k}_qb`]).find((q) => q && (q.injury_status || q.replaced));
  if (qb) return `<span class="mini warn">${esc(qb.name || "A quarterback")} is ${qb.replaced ? "replaced" : `listed ${esc(qb.injury_status)}`}, and the report carries no time, so the prices may be from before it: no verdict.</span>`;
  if (side.market !== "Moneyline") {
    const typed = typedLine(saved.line, side);
    if (typed == null) return `<span class="mini">Type Stake's line for ${esc(side.label)}.</span>`;
    if (Number.isNaN(typed)) return `<span class="mini warn">That is not a line: type it as Stake shows it, like +3.5 or 44.5.</span>`;
    if (Math.abs(typed - side.line) > 1e-9) return `<span class="mini warn">A different line is a different price: the books priced ${esc(side.label)}. No verdict.</span>`;
  }
  const o = parseOdds(saved.odds);
  if (!o) return `<span class="mini">Type Stake's price for ${esc(side.label)}.</span>`;
  if (o.error) return `<span class="mini warn">${esc(o.error)}</span>`;
  const q = 1 / o.decimal;
  if (Math.abs(q - side.chance) > FAIR_FAR) {
    return `<span class="warn">Stake is far from the books (${pct(q, 1)} against ${pct(side.chance, 1)}); news may have come out since ${esc(localStamp(m.as_of))}.</span>`;
  }
  const r = o.decimal * side.chance - 1;
  return `<span>Stake's price is <b class="num">${pct(Math.abs(r), 1)}</b> ${r >= 0 ? "above" : "below"} the books' fair price <span class="mini">est.</span></span>
    <span class="mini">Stake implies ${pct(q, 1)}; the books, with their cut removed, ${pct(side.chance, 1)}.</span>`;
}

const FAIR_GAMES = new Map();
function fairPanel(g) {
  const m = g.market || {};
  const sides = fairSides(g);
  FAIR_GAMES.set(g.game_id, g);
  const rows = ["Moneyline", "Spread", "Total"].map((mk) => {
    const ss = sides.filter((x) => x.market === mk);
    const body = ss[0].chance == null ? `<span class="mini">${esc(ss[0].why)}</span>`
      : ss.map((x) => `<div class="nowrap">${esc(x.label)} <b class="num">${pct(x.chance, 1)}</b> <span class="mini">(${esc(odds(americanOf(1 / x.chance), { dec: 1 / x.chance, inner: true }))})</span></div>`).join("")
        + `<div class="mini">${esc(ss[0].from)}</div>`;
    return `<dt>${mk}</dt><dd>${body}</dd>`;
  }).join("");
  const priced = sides.filter((x) => x.chance != null);
  const saved = fairSaved(g.game_id);
  if (!priced.some((x) => x.key === saved.side)) saved.side = g.pick === g.home ? "ml-home" : g.pick === g.away ? "ml-away" : (priced[0] || {}).key;
  const box = !priced.length ? "" : `<div class="fairbox" data-fair-game="${esc(g.game_id)}">
      <label class="field"><span class="lab">Side</span><select data-fair-side>${priced.map((x) =>
        `<option value="${x.key}"${x.key === saved.side ? " selected" : ""}>${esc(x.market)}: ${esc(x.label)}</option>`).join("")}</select></label>
      <div class="sx">
        <label class="field"><span class="lab">Stake's line</span><input type="text" inputmode="decimal" autocomplete="off" enterkeyhint="next" placeholder="e.g. +4.5" data-fair-line value="${esc(saved.line || "")}"></label>
        <label class="field"><span class="lab">Stake's price</span><input type="text" autocomplete="off" autocapitalize="off" spellcheck="false" enterkeyhint="done" data-fair-odds value="${esc(saved.odds || "")}"></label>
      </div>
      <div class="sx-out" data-fair-out aria-live="polite">${fairCheck(g, saved)}</div>
    </div>`;
  return `<dl class="kv">${rows}</dl>${box}
    <div class="mini">Fair: each side's chance from the books' middle price with their cut removed${m.as_of ? `, fetched ${esc(localStamp(m.as_of))}` : ""} - not our pick. The market is hard to beat: this compares prices, it does not choose a side. What you type stays on this phone.</div>`;
}

// One box per game: what is typed is saved on the phone and the verdict redrawn.
function fairInput(e) {
  const box = e.target && e.target.closest && e.target.closest(".fairbox");
  if (!box) return;
  const id = box.getAttribute("data-fair-game");
  const v = { side: box.querySelector("[data-fair-side]").value, line: box.querySelector("[data-fair-line]").value,
    odds: box.querySelector("[data-fair-odds]").value };
  fairSave(id, v);
  const g = FAIR_GAMES.get(id);
  if (g) box.querySelector("[data-fair-out]").innerHTML = fairCheck(g, v);
}
document.addEventListener("input", fairInput);
document.addEventListener("change", fairInput);

const SGP_RESULT = { won: ["good", "Won"], lost: ["bad", "Lost"], void: ["flat", "Void"] };
const resultChip = (r) => (SGP_RESULT[r] ? ` <span class="tag ${SGP_RESULT[r][0]}">${SGP_RESULT[r][1]}</span>` : "");

// C1-08: a touchdown leg's player as the game's injury report lists him
// (week.json's injury_status, every listed player by gsis id), a fact
// shown on the leg, never a change to its chance.
const legStatus = (g, leg) => (leg.kind === "TD" && leg.gsis_id && g && g.injury_status ? g.injury_status[leg.gsis_id] || null : null);

function legItem(leg, result, status) {
  const who = leg.kind === "TD"
    ? `<b>${esc(leg.name)}</b> <span class="mini">${esc([leg.position, leg.team].filter(Boolean).join(" · "))} · anytime TD</span>${leg.rookie ? ` <span class="tag accent">Rookie</span>` : ""}${
      status ? ` <span class="st ${esc(String(status).toLowerCase())}" data-leg-status>${esc(status)}</span>` : ""}`
    : leg.kind === "WIN" ? `<b>${esc(leg.label)}</b>`
    : `<b>${leg.kind === "SPREAD" ? esc(line(leg.team, leg.line)) : esc(leg.label)}</b> <span class="mini">${esc(String(leg.kind).toLowerCase())}</span>`;
  const notes = [];
  if (leg.kind === "TD") notes.push("chance if he plays");
  if (leg.decimal == null) notes.push(`no price: ${esc(leg.price_missing || "none on file")}`);
  if (leg.kind === "TD" && leg.best_american != null) {
    notes.push(`best ${esc(odds(leg.best_american))}${leg.est ? EST : ""}${leg.best_book ? ` (${esc(leg.best_book)})` : ""}${leg.books ? ` of ${esc(leg.books)} books` : ""}`);
  }
  if (leg.kind === "TD" && leg.price_as_of) notes.push(`priced ${esc(localStamp(leg.price_as_of))}`);
  // A TD leg's price also says the chance the books' price implies (margin
  // left in), as the touchdown lists do beside each scorer.
  const price = leg.decimal != null
    ? `<span class="num">${esc(odds(leg.american, { bare: true }))}</span><span class="dec"><span class="mini num"> ${num(leg.decimal)}</span>${leg.est ? EST : ""}</span>${
      leg.kind === "TD" && leg.implied != null ? `<span class="mini nowrap">books ${pct(leg.implied)}</span>` : ""}`
    : `<span class="mini">no price</span>`;
  return `<li><span class="num lead">${pct(leg.chance)}</span>
    <span class="who">${who}${resultChip(result)}${notes.length ? `<div class="mini">${notes.join(" · ")}</div>` : ""}</span>
    <span class="end">${price}</span></li>`;
}

// The kind's measured record beside a ticket's product chance: over the
// history's widest span, and in the chance bin the ticket falls in.
function widestPeriod(periods) {
  const all = Object.entries(periods || {});
  return all.reduce((best, p) => (!best || (p[1][1] - p[1][0]) > (best[1][1] - best[1][0]) ? p : best), null);
}
const spanLabel = (lohi) => (!lohi ? "" : lohi[0] === lohi[1] ? String(lohi[0]) : `${lohi[0]}-${lohi[1]}`);
// A chance bin's edge exactly, in as few decimals as show it: 2.5%, not a
// rounded 3% that a ticket at 2.6% would contradict.
function edgePct(x) {
  if (x == null) return pct(x);
  let d = 0;
  while (d < 3 && Math.abs(Number((x * 100).toFixed(d)) - x * 100) > 1e-9) d += 1;
  return pct(x, d);
}
function kindRecord(kind, chance, s) {
  const h = s && s.history;
  if (!h) return "";
  if (!h.available) return `<div class="mini">Measured hit rate: none yet - ${esc(h.reason)}</div>`;
  const span = widestPeriod(h.periods);
  const k = (h.kinds || {})[kind] || {};
  const m = span && (k.meters || {})[span[0]];
  if (!m) return "";
  if (m.hit_rate == null) return `<div class="mini">Measured hit rate: ${esc(m.hit_rate_reason)}</div>`;
  const bins = k.chance_bins || [];
  const bin = chance == null ? null : bins.find((b, i) => chance >= b.lo && (chance < b.hi || (i === bins.length - 1 && chance <= b.hi)));
  return `<div class="mini">${esc(kindName(kind))} tickets hit <b>${pct(m.hit_rate, 1)}</b> of ${tally(m.won + m.lost)} in the ${esc(spanLabel(span[1]))} replay, where their product said ${pct(m.mean_chance, 1)}${
    bin ? `; at a product of ${edgePct(bin.lo)}-${edgePct(bin.hi)} they hit ${pct(bin.hit_rate, 1)} of ${tally(bin.tickets)}` : ""}.</div>`;
}

// C1-20: before staking - folded, every number from week.json's sgp block.
// The chance of a losing run of RUNS[i] or more in a row in the next
// STREAK_NEXT tickets of one kind, each hitting at the kind's replay rate,
// is computed exactly (runChance). No stake size, no budget input.
const STREAK_NEXT = 20;
const STREAK_RUNS = [5, 10];
function runChance(p, n, run) {
  let at = new Array(run).fill(0), hit = 0;     // at[r]: no run yet, the last r lost
  at[0] = 1;
  for (let i = 0; i < n; i++) {
    const next = new Array(run).fill(0);
    for (let r = 0; r < run; r++) {
      if (!at[r]) continue;
      next[0] += at[r] * p;
      if (r + 1 >= run) hit += at[r] * (1 - p); else next[r + 1] += at[r] * (1 - p);
    }
    at = next;
  }
  return hit;
}

// C1-11: when to place the bet - the payload's sentence (the pre-registered
// drift check's verdict with its numbers, or how many games it waits for).
function priceTiming(s) {
  const p = s && s.price_timing;
  return p && p.text ? `<p class="mini">${esc(p.text)}</p>` : "";
}

function stakingPanel(s) {
  const h = s && s.history;
  if (!h) return "";
  const c = s.caveats || {};
  const kelly = `<p>No edge is established, so the Kelly stake - the textbook size for a wager with an edge - is zero: any stake is entertainment.${c.edge_v2 ? ` ${esc(c.edge_v2)}` : ""}</p>`;
  const o = h.available ? h.overlap : null;
  const m = o && o.medium_when_small_lost, a = o && o.any_won;
  const overlap = !h.available ? `<p class="mini">How a game's tickets overlap: ${esc(h.reason)}.</p>`
    : !o ? `<p class="mini">How a game's tickets overlap: not on file yet - the replay on file was written before it was kept, and the next replay adds it.</p>`
    : `<p>A game's tickets share legs: MEDIUM is SMALL plus one more. In the replay MEDIUM won ${tally(m.medium_won)} of the ${tally(m.small_lost)} games where SMALL lost${
        m.small_lost ? ` (${pct(m.medium_won / m.small_lost, 2)})` : ""}. At least one of a game's tickets won in ${a.games ? pct(a.won / a.games, 1) : "—"} of ${tally(a.games)} games${
        a.independent != null ? `, where as many independent tickets at the same hit rates would give ${pct(a.independent, 1)}` : ""}.</p>`;
  const span = h.available ? widestPeriod(h.periods) : null;
  const runs = span ? sgpOrder(h.kinds).map((k) => {
    const mt = (((h.kinds || {})[k] || {}).meters || {})[span[0]];
    if (!mt) return "";
    if (mt.hit_rate == null) return `<li>${esc(kindName(k))}: ${esc(mt.hit_rate_reason || "no hit rate")}</li>`;
    return `<li><b>${esc(kindName(k))}</b> <span class="mini">hit ${pct(mt.hit_rate, 1)} in the ${esc(spanLabel(span[1]))} replay</span><br>${
      STREAK_RUNS.map((r) => `${r}+ losses in a row: <b class="num">${pct(runChance(mt.hit_rate, STREAK_NEXT, r), 0)}</b>`).join(" · ")}</li>`;
  }).join("") : "";
  const streaks = runs ? `<p>The chance of a losing run somewhere in the next ${STREAK_NEXT} tickets of one kind, if each hits at its replay rate:</p><ul class="plain">${runs}</ul>` : "";
  return DESK.sub("Before staking: no edge, shared legs, losing runs", `<div class="staking">${kelly}${overlap}${streaks}${priceTiming(s)}</div>`);
}

function ticketCard(g, t, s) {
  const n = (s && s.legs && s.legs[t.kind]) || (t.legs || []).length;
  const rule = ((s && s.caveats && s.caveats.tickets) || {})[t.kind];
  const top = `<div class="tkt-head">${ticketStar(g, t)}<b>${esc(kindName(t.kind))}</b><span class="mini">${esc(n)} legs</span>${resultChip(t.result)}</div>`;
  // An unbuilt ticket is its name and why: the slot's words are in the rule's fold.
  if (!t.built) return `<div class="tkt off" data-kind="${esc(t.kind)}">${top}<div class="mini"><b>Not built:</b> ${esc(t.reason)}</div></div>`;
  const head = `${top}${rule ? `<div class="mini">${esc(rule)}</div>` : ""}`;
  const results = t.leg_results || {};
  const stake = s && s.stake;
  const est = t.est_payout != null && stake != null
    ? `${esc(stakeWord(stake))} returns <b class="num">${money(stake * t.est_payout)}</b>${EST} <span class="mini">at ${num(t.est_payout)} decimal (${esc(odds(americanOf(t.est_payout), { bare: true }))}), the product of the legs' prices</span>`
    : `<span class="mini">${t.est_payout != null ? `${num(t.est_payout)} decimal${EST}` : `no est. payout: ${esc(t.est_payout_reason)}`}</span>`;
  const paid = t.result === "won" && t.payout != null && stake != null
    ? `<div class="mini">Graded: returned ${money(stake * t.payout)}${EST} on the legs that stood</div>`
    : t.result === "void" ? `<div class="mini">Graded: every leg voided, stake back</div>` : "";
  // A v2 ticket logged with other bars than the rule holds now says so.
  const bars = t.confident != null && s && s.confident != null && (t.confident !== s.confident || t.td_floor !== s.td_floor)
    ? `<div class="mini">Built with the bars ${barPct(t.confident)} and ${barPct(t.td_floor)}; the rule now holds ${barPct(s.confident)} and ${barPct(s.td_floor)}.</div>` : "";
  return `<div class="tkt" data-kind="${esc(t.kind)}">${head}
    <ul class="list legs">${t.legs.map((leg) => legItem(leg, results[leg.key], legStatus(g, leg))).join("")}</ul>
    <div class="tkt-row"><span class="k">Chance</span><span><b class="num">${pct(t.chance, 1)}</b> <span class="mini">the product of the legs' chances</span>${kindRecord(t.kind, t.chance, s)}</span></div>
    <div class="tkt-row"><span class="k">Payout</span><span>${est}${paid}</span></div>
    ${t.version && s && s.version && t.version !== s.version ? `<div class="mini">Built by rule ${esc(t.version)}; this week's rule is ${esc(s.version)}.</div>` : ""}
    ${bars}
    ${stakeBox(g, t, s)}
  </div>`;
}

const byKind = (tickets, s) => {
  const order = sgpOrder(s && s.kinds);
  return [...tickets].sort((a, b) => order.indexOf(a.kind) - order.indexOf(b.kind));
};
// A game whose tickets the payload sums up in one reason - not a confident
// game, or none logged - says it once instead of drawing four empty tickets.
const ticketsOnce = (g) => !!g.tickets_reason && !(g.tickets || []).some((t) => t.built);
// Whether a game has ticket cards to draw: its v2 tickets, or v1's kept ones.
const ticketsDrawn = (g) => !!((!ticketsOnce(g) && (g.tickets || []).length) || (g.tickets_v1 || []).length);
// A v2 game cleared the rule's bar (each v2 ticket logs whether it did); a
// ticket from before v2 has no such flag, and a built one stands in for it.
const confidentGame = (g) => (g.tickets || []).some((t) => t.confident_game || (t.confident_game == null && t.built));
// The Parlays tab's order: confident games with a ticket built, then
// confident games with none, then the rest - each in kickoff order.
const ticketRank = (g) => (confidentGame(g) ? ((g.tickets || []).some((t) => t.built) ? 0 : 1) : 2);

// The pick a game's v2 tickets ride and the two bars they were built with:
// what a confident game and a very likely scorer mean here.
function pickLine(tickets) {
  const t = (tickets || []).find((x) => x.pick);
  if (!t) return "";
  return `<div class="mini sgppick">Pick <b>${esc(t.pick)}</b> <span class="num">${pct(t.pick_prob, 1)}</span>${
    t.confident != null ? ` · confident from ${barPct(t.confident)}` : ""}${t.td_floor != null ? ` · TD legs from ${barPct(t.td_floor)}` : ""}</div>`;
}

// The v1 tickets logged before v1 was retired: kept as they were logged,
// graded by v1's own rule, and read beside v1's own meters (sgp.v1).
function v1Tickets(g, s) {
  const t = g.tickets_v1 || [];
  if (!t.length) return "";
  const v1 = (s && s.v1) || null;
  const note = v1 && v1.retired_note ? `<div class="mini">${esc(v1.retired_note)}</div>` : "";
  return DESK.sub(`v1 (retired) · ${t.filter((x) => x.built).length} of ${t.length} built`,
    `${note}<div class="tkts">${byKind(t, v1).map((x) => ticketCard(g, x, v1)).join("")}</div>`);
}

// A game's tickets in reading order - or the payload's one reason for all
// of them, said once - and, folded under them, v1's tickets for the game.
function ticketsHtml(g, s) {
  const t = g.tickets || [];
  const live = ticketsOnce(g) ? `<div class="mini">${esc(g.tickets_reason)}</div>${pickLine(t)}`
    : t.length ? `${pickLine(t)}<div class="tkts">${byKind(t, s).map((x) => ticketCard(g, x, s)).join("")}</div>` : "";
  return `${live}${v1Tickets(g, s)}`;
}

// The rule's own words: which games get tickets and from which legs (v2's
// narrowing), how each leg's chance and price are read, how the slots are
// filled, what v1 leaves out.
const LEG_SHOWN = ["WIN", "SPREAD", "TOTAL", "TD"];
const RULE_SHOWN = [["games", "Games"], ["result", "Result legs"], ["td", "TD legs"], ["small", "Small"],
  ["total", "Total"], ["chosen", "The two numbers"]];
function sgpRules(s, shown = []) {
  const c = (s && s.caveats) || {};
  const r = c.rules || {};
  const narrowing = [...RULE_SHOWN.filter(([k]) => r[k]), ...Object.keys(r).filter((k) => !RULE_SHOWN.some(([x]) => x === k)).map((k) => [k, k])]
    .map(([k, label]) => `<dt><b>${esc(label)}</b></dt><dd>${esc(r[k])}</dd>`).join("");
  const legKinds = Object.keys(c.legs || {});
  const legs = [...LEG_SHOWN.filter((k) => legKinds.includes(k)), ...legKinds.filter((k) => !LEG_SHOWN.includes(k))]
    .map((k) => `<dt><b>${esc(k)}</b></dt><dd>${esc(c.legs[k])}</dd>`).join("");
  const tickets = sgpOrder(s && s.kinds).filter((k) => (c.tickets || {})[k])
    .map((k) => `<dt><b>${esc(kindName(k))}</b></dt><dd>${esc(c.tickets[k])}</dd>`).join("");
  const body = ["slots", "chance", "est", "est_erratum", "prices", "exact", "rookie", "not_in_v1"].filter((k) => c[k] && !shown.includes(k))
    .map((k) => c[k])
    .map((x) => `<p style="margin:0">${esc(x)}</p>`).join("");
  return fold(`How the tickets are built${s && s.version ? ` (rule ${s.version})` : ""}: ${narrowing ? "the games, " : ""}the legs, the slots, the chance and the price.`,
    `${narrowing ? `<dl class="gloss">${narrowing}</dl>` : ""}${tickets ? `<dl class="gloss">${tickets}</dl>` : ""}${legs ? `<dl class="gloss">${legs}</dl>` : ""}${body}`);
}

// The game's detail: its tickets, the no-edge lines and the est. caveat
// (with the correction found after the rule was fixed) beside them - and the
// backtest's known bias, since each card quotes the backtest's hit rate for
// its kind and the bias is said wherever a meter is. A game with only a
// reason shows the reason alone.
function sgpSection(g, d) {
  const s = d && d.sgp;
  const body = ticketsHtml(g, s);
  if (!body || !ticketsDrawn(g)) return body;
  const c = (s && s.caveats) || {};
  return `${body}${c.edge ? `<div class="note">${esc(c.edge)}</div>` : ""}${c.edge_v2 ? `<div class="mini">${esc(c.edge_v2)}</div>` : ""}${c.bias ? `<div class="mini">${esc(c.bias)}</div>` : ""}${c.est ? `<div class="mini">${esc(c.est)}</div>` : ""}${c.est_erratum ? `<div class="mini">${esc(c.est_erratum)}</div>` : ""}${sgpRules(s, ["est", "est_erratum"])}`;
}
const sgpTitle = (g) => {
  const t = g.tickets || [];
  const built = t.filter((x) => x.built).length;
  const v1 = (g.tickets_v1 || []).length;
  return ["Parlays", t.length ? (built ? `${built} of ${t.length} built` : "none built") : "", v1 ? "v1 retired" : ""]
    .filter(Boolean).join(" · ");
};

// One kind's meter: won of built, the hit rate beside the product chance,
// the share of games it was built in (the history's coverage), and the
// return at the stake per ticket - or each one's reason.
function sgpMeter(m, estimated, cov = null) {
  if (!m) return `<div class="mini">—</div>`;
  const extra = [m.lost ? `${tally(m.lost)} lost` : "", m.void ? `${tally(m.void)} void` : "",
    m.pending ? `${tally(m.pending)} to grade` : ""].filter(Boolean).join(" · ");
  const bar = m.hit_rate == null ? `<span class="bar none" aria-hidden="true"></span>`
    : `<span class="bar" aria-hidden="true"><i style="width:${Math.round(m.hit_rate * 100)}%"></i>${
      m.mean_chance != null ? `<s style="left:${Math.round(m.mean_chance * 100)}%"></s>` : ""}</span>`;
  const hit = m.hit_rate != null
    ? `hit <b>${pct(m.hit_rate, 1)}</b> <span class="mini">· product said ${pct(m.mean_chance, 1)}</span>`
    : `<span class="mini">hit rate: ${esc(m.hit_rate_reason)}</span>`;
  const covered = cov && cov.share != null
    ? `<span class="mini">built in ${pct(cov.share, 1)} of ${tally(cov.games)} games</span>` : "";
  const roi = m.roi != null
    ? `profit <b class="num">${signedMoney(m.profit)}</b> · ROI <b class="num">${signed(m.roi * 100, 1)}%</b>${estimated ? EST : ""}${
      m.roi_note ? ` <span class="mini">· ${esc(m.roi_note)}</span>` : ""}`
    : `<span class="mini">no return: ${esc(m.roi_reason)}</span>`;
  const why = Object.entries(m.not_built_why || {}).map(([w, n]) => `${esc(w)} (${tally(n)})`).join("; ");
  return `<div class="sgpm-v"><span><b class="num">${tally(m.won)}</b> won of <b class="num">${tally(m.tickets)}</b> built${extra ? ` <span class="mini">· ${extra}</span>` : ""}</span>
    ${bar}<span>${hit}</span>${covered}
    <span>${esc(stakeWord(m.stake))} a ticket: ${roi}</span>
    ${m.not_built ? `<span class="mini">Not built ${tally(m.not_built)}: ${why}</span>` : ""}</div>`;
}

const sameSpan = (a, b) => !!(a && b) && a[0] === b[0] && a[1] === b[1];
// Which seasons chose v2's two numbers and which measure them untouched -
// the payload's own lists (nfl_sgp2.marks), else DEV chose and CONFIRM is untouched.
const spanMark = (lohi, s) => {
  const g = (s && s.grids) || {};
  if (Array.isArray(g.chose) || Array.isArray(g.untouched)) {
    return (g.chose || []).some((x) => sameSpan(lohi, x)) ? "chose the pair"
      : (g.untouched || []).some((x) => sameSpan(lohi, x)) ? "untouched" : "";
  }
  return sameSpan(lohi, g.dev) ? "chose the pair" : sameSpan(lohi, g.confirm) ? "untouched" : "";
};

// Every period of the history for one kind, and its product chance against
// how often it hit.
function sgpPeriods(h, kind, s) {
  const k = (h.kinds || {})[kind] || {};
  const cov = k.coverage || null;
  const whole = (widestPeriod(h.periods) || [])[0];
  const spans = Object.entries(h.periods || {}).sort((a, b) => (a[0] === whole) - (b[0] === whole) || a[1][0] - b[1][0] || a[1][1] - b[1][1]);
  const rows = spans.map(([name, lohi]) => {
    const m = (k.meters || {})[name];
    if (!m) return "";
    const mark = spanMark(lohi, s);
    return `<tr><td class="nowrap">${esc(spanLabel(lohi))}${mark ? `<div class="mini">${esc(mark)}</div>` : ""}</td><td class="n">${tally(m.tickets)}</td>${
      cov ? `<td class="n">${pct(cov[name], 1)}</td>` : ""}<td class="n">${tally(m.won)}</td>
      <td class="n">${pct(m.hit_rate, 1)}</td><td class="n">${pct(m.mean_chance, 1)}</td><td class="n">${m.roi == null ? "—" : `${signed(m.roi * 100, 1)}%`}</td></tr>`;
  }).join("");
  const reasons = [...new Set(spans.map(([name]) => ((k.meters || {})[name] || {}).roi_reason).filter(Boolean))];
  // SMALL's pick's-team clause was motivated by seasons the "untouched"
  // ones overlap: said under SMALL's table, where that row is.
  const untouched = kind === "small" && spans.some(([, lohi]) => spanMark(lohi, s) === "untouched")
    ? ((s && s.caveats) || {}).untouched || ((h.chosen || {}).untouched) : null;
  const bins = (k.chance_bins || []).map((b) => `<tr><td class="n">${edgePct(b.lo)}-${edgePct(b.hi)}</td><td class="n">${tally(b.tickets)}</td>
    <td class="n">${pct(b.mean_chance, 1)}</td><td class="n">${pct(b.hit_rate, 1)}</td></tr>`).join("");
  return `${rows ? `<div class="scroll"><table class="tight"><thead><tr><th>Seasons</th><th class="n">Built</th>${cov ? `<th class="n">Of games</th>` : ""}<th class="n">Won</th><th class="n">Hit</th><th class="n">Said</th><th class="n">ROI</th></tr></thead><tbody>${rows}</tbody></table></div>` : ""}
    ${reasons.length ? `<div class="mini">ROI: ${reasons.map(esc).join("; ")}.</div>` : ""}
    ${untouched ? `<div class="mini sgpuntouched">${esc(untouched)}</div>` : ""}
    ${bins ? `<div class="eyebrow" style="margin-top:4px">Product chance against hits, ${esc(spanLabel((widestPeriod(h.periods) || [])[1]))}</div>
      <div class="scroll"><table class="tight"><thead><tr><th class="n">Product</th><th class="n">Tickets</th><th class="n">Said</th><th class="n">Hit</th></tr></thead><tbody>${bins}</tbody></table></div>` : ""}`;
}

// One version's four meters - each kind on its own, the history replay and
// this season live: v2's on top of the Parlays tab, v1's folded under them.
function meterPanels(s) {
  const h = s.history || {}, live = s.live || {};
  const span = h.available ? widestPeriod(h.periods) : null;
  const games = span ? (h.games || {})[span[0]] : null;
  const conf = span && h.confident_games ? h.confident_games[span[0]] : null;
  const left = Object.entries(h.left_out || {}).map(([w, n]) => `${esc(w)} (${tally(n)})`).join("; ");
  const histHead = h.available
    ? `<div class="mini">History: the backtest replay of ${tally(games)} games${conf != null ? `, ${tally(conf)} of them confident` : ""}, ${esc(spanLabel(span && span[1]))}, through the games of ${esc(dateOnly(h.through))} · replayed ${esc(DESK.ago(h.generated))}${left ? ` · left out: ${left}` : ""}.</div>`
    : `<div class="note">No history yet: ${esc(h.reason)}.</div>`;
  const liveHead = `<div class="mini">Live: ${tally(live.games)} games' tickets logged before kickoff${live.first_kickoff ? ` since ${esc(localStamp(live.first_kickoff))}` : ""}${
    live.confident_games != null ? `, ${tally(live.confident_games)} of them confident` : ""}, ${tally(live.graded_games)} graded.</div>`;
  const panels = sgpOrder(s.kinds).map((kind) => {
    const k = (h.kinds || {})[kind] || {};
    const hm = span ? (k.meters || {})[span[0]] : null;
    const cov = span && k.coverage ? { share: k.coverage[span[0]], games } : null;
    const lm = (live.kinds || {})[kind];
    return `<div class="panel sgpm" data-kind="${esc(kind)}"><div class="eyebrow">${esc(kindName(kind))} · ${esc((s.legs || {})[kind] ?? "—")} legs</div>
      <div class="sgpm-l">History, ${esc(h.available ? spanLabel(span && span[1]) : "none yet")}</div>
      ${h.available ? sgpMeter(hm, false, cov) : `<div class="mini">${esc(h.reason)}</div>`}
      <div class="sgpm-l">Live${live.first_kickoff ? ` since ${esc(dateOnly(live.first_kickoff))}` : ""}</div>
      ${sgpMeter(lm, true)}
      ${DESK.expectedRange(lm && lm.expected_range, false, "won")}
      ${h.available ? DESK.sub("Every period", sgpPeriods(h, kind, s)) : ""}
    </div>`;
  }).join("");
  const ranges = DESK.expectedRangeCaveat(sgpOrder(s.kinds).map((kind) => ((live.kinds || {})[kind] || {}).expected_range));
  return `${histHead}${liveHead}<div class="two">${panels}</div>${ranges}`;
}

// What the meters are, and what the history read: folded to its first line.
function meterNotes(s) {
  const h = s.history || {}, c = s.caveats || {};
  const inputs = Object.entries(h.inputs || {}).map(([k, v]) => `<dt><b>${esc(k)}</b></dt><dd>${esc(v)}</dd>`).join("");
  const g = h.td_groups || {};
  const groups = g.note ? `${g.note}${g.tickets != null ? ` - here ${tally(g.changed)} of ${tally(g.tickets)} built tickets${(g.shipped || []).length ? `; groups given a chance: ${g.shipped.join(", ")}` : ""}` : ""}.` : "";
  const more = [c.live, c.roi_priced, c.est_erratum, groups].filter(Boolean).map((x) => `<p style="margin:0">${esc(x)}</p>`).join("")
    + (inputs ? `<dl class="gloss">${inputs}</dl>` : "");
  return fold(c.meters || "", more);
}

// A payload sentence opening a line: its first letter raised, unless it
// opens on a rule's name ("v1's four tickets").
const cap = (x) => {
  const t = String(x || "");
  return /^v\d/.test(t) ? t : t.charAt(0).toUpperCase() + t.slice(1);
};

// v2's two numbers as the payload states them: the bars, the rule's own
// sentence on how they were chosen, the DEV figures that chose them, and
// v2's own no-edge words - narrowing trades payout for hit rate.
function sgpChosen(s) {
  if (s.confident == null || s.td_floor == null) return "";
  const c = s.caveats || {};
  const r = c.rules || {};
  const h = s.history || {};
  const ch = h.available ? h.chosen || null : null;
  const dev = ch && ch.dev && ch.dev.small;
  // A pair a test chose (nfl_sgp2.PAIR_TEST): the pair it replaced, on the same games, beside it.
  const old = ch && ch.test && ch.test.replaced_cell && ch.test.replaced_cell.small;
  const replaced = old
    ? ` The pair it replaced, ${barPct(ch.test.replaced[0])} · ${barPct(ch.test.replaced[1])}, on the same games: built in ${pct(old.coverage, 1)} and hit ${pct(old.hit_rate, 1)} (${tally(old.won)} of ${tally(old.won + old.lost)}).`
    : "";
  const figs = dev
    ? `On ${esc(spanLabel(ch.on))}, ${esc(kindName("small"))} was built in ${pct(dev.coverage, 1)} of ${tally(ch.dev.games)} games and hit ${pct(dev.hit_rate, 1)} (${tally(dev.won)} of ${tally(dev.won + dev.lost)}); ${tally(ch.cleared)} of ${tally(ch.pairs)} pairs built it in ${pct(ch.coverage_min)} or more of them.${replaced}`
    : "";
  const again = ch && ch.reproduced === false
    ? `<div class="note warnbox">Replayed on the history on file, the objective would not choose this pair again; the rule keeps it as registered.</div>` : "";
  // Found after the rule was fixed, both in the payload's own words: the
  // rule's claim that hit rate always rises with the bars, against DEV's
  // grid, and what "untouched" covers.
  const rises = ch && ch.rises && ch.rises.note ? `<div class="mini sgprises">${esc(ch.rises.note)}</div>` : "";
  const untouched = c.untouched || (ch && ch.untouched);
  return `<div class="panel sgpchosen"><div class="eyebrow">How confident, how likely${s.chosen_on ? ` · chosen ${esc(dateOnly(s.chosen_on))}` : ""}</div>
    <div>Tickets only where the pick's chance is <b class="num">${barPct(s.confident)}</b> or more; TD legs only at <b class="num">${barPct(s.td_floor)}</b> or more${
      s.rookie_floor != null ? ` (the rookie's at ${barPct(s.rookie_floor)})` : ""}.</div>
    ${r.chosen ? `<div class="mini">${esc(cap(r.chosen))}.</div>` : ""}${untouched ? `<div class="mini sgpuntouched">${esc(untouched)}</div>` : ""}${figs ? `<div class="mini">${figs}</div>` : ""}${rises}${again}
    ${c.edge_v2 ? `<div class="mini">${esc(c.edge_v2)}</div>` : ""}</div>`;
}

// Every pair of the grid, per period - report-only: only DEV's figures
// chose, and only by the objective - and what the rule reports beside v2:
// SMALL with the game's best scorer, and v1's tickets on the same games.
function sgpGrid(s) {
  const h = s.history || {};
  const grid = h.grid;
  if (!h.available || !grid || !(grid.rows || []).length) return "";
  const whole = (widestPeriod(h.periods) || [])[0];
  const spans = Object.entries(h.periods || {}).filter(([n]) => n !== whole).sort((a, b) => a[1][0] - b[1][0] || a[1][1] - b[1][1]);
  const g = s.grids || {};
  const dev = (spans.find(([, lohi]) => sameSpan(lohi, g.dev)) || [])[0];
  const v2m = (kind, n) => ((((h.kinds || {})[kind] || {}).meters || {})[n]) || null;
  const head = spans.map(([, lohi]) => `<th class="n">${esc(spanLabel(lohi))}</th>`).join("");
  const rows = grid.rows.map((r) => {
    const chosen = r.confident === s.confident && r.td_floor === s.td_floor;
    const cells = spans.map(([n]) => {
      const sm = ((r.periods || {})[n] || {}).small;
      if (!sm) return `<td class="n">—</td>`;
      const under = n === dev && g.coverage_min != null && sm.coverage != null && sm.coverage < g.coverage_min;
      return `<td class="n${under ? " dim" : ""}">${pct(sm.hit_rate, 1)}<div class="mini">in ${pct(sm.coverage, 0)}</div></td>`;
    }).join("");
    const mark = [chosen ? "chosen" : "", r.off_grid ? "off the grid" : ""].filter(Boolean).join(" · ");
    return `<tr${chosen ? ` class="chosen"` : ""}><td class="nowrap">${barPct(r.confident)} · ${barPct(r.td_floor)}${mark ? `<div class="mini">${mark}</div>` : ""}</td>${cells}</tr>`;
  }).join("");
  const legend = `<div class="mini">Each pair: how confident a game must be · the TD chance a player needs. Each cell: ${esc(kindName("small"))}'s hit rate, and the share of games it was built in${
    dev && g.coverage_min != null ? `; greyed where ${esc(spanLabel(g.dev))} built it in under ${pct(g.coverage_min)} of them` : ""}.</div>`;
  const alt = h.alt_small;
  const altRows = alt && alt.periods ? spans.map(([n, lohi]) => {
    const a = alt.periods[n];
    if (!a || !a.meter) return "";
    const mine = v2m("small", n);
    return `<tr><td class="nowrap">${esc(spanLabel(lohi))}</td><td class="n">${pct(mine && mine.hit_rate, 1)}</td><td class="n">${pct(a.meter.hit_rate, 1)}</td><td class="n">${tally(a.differs)}</td></tr>`;
  }).join("") : "";
  const altHtml = altRows ? `<div class="eyebrow" style="margin-top:8px">${esc(kindName("small"))} the other way · report-only</div>
    ${alt.rule ? `<div class="mini">${esc(cap(alt.rule))}.</div>` : ""}${alt.untouched || (s.caveats || {}).untouched ? `<div class="mini sgpuntouched">${esc(alt.untouched || s.caveats.untouched)}</div>` : ""}
    <div class="scroll"><table class="tight"><thead><tr><th>Seasons</th><th class="n">v2</th><th class="n">That way</th><th class="n">Differ</th></tr></thead><tbody>${altRows}</tbody></table></div>` : "";
  const same = h.v1_same_games;
  const sameRows = same && same.kinds ? sgpOrder(s.kinds).map((kind) => {
    const v1k = same.kinds[kind] || {};
    return `<tr><td>${esc(kindName(kind))}</td>${spans.map(([n]) => {
      const mine = v2m(kind, n), v1m = v1k[n];
      return `<td class="n">${pct(mine && mine.hit_rate, 1)}<div class="mini">v1 ${pct(v1m && v1m.hit_rate, 1)}</div></td>`;
    }).join("")}</tr>`;
  }).join("") : "";
  const sameHtml = sameRows ? `<div class="eyebrow" style="margin-top:8px">v1 on the same games · report-only</div>
    ${same.note ? `<div class="mini">${esc(cap(same.note))}. Each cell: v2's hit rate, v1's under it.</div>` : ""}
    <div class="scroll"><table class="tight"><thead><tr><th>Kind</th>${head}</tr></thead><tbody>${sameRows}</tbody></table></div>` : "";
  return DESK.sub("Every pair of the grid, and v2 beside v1 · report-only",
    `${grid.note ? `<div class="mini">${esc(cap(grid.note))}.</div>` : ""}${legend}
    <div class="scroll"><table class="tight sgpgrid"><thead><tr><th>Pair</th>${head}</tr></thead><tbody>${rows}</tbody></table></div>${altHtml}${sameHtml}`);
}

// v1, retired: its meters as they were, folded under v2's.
function sgpV1(s) {
  const v1 = s.v1;
  if (!v1) return "";
  const c = v1.caveats || {};
  return DESK.sub(`v1 (retired) · how its tickets have done`,
    `${v1.retired_note ? `<div class="note">${esc(v1.retired_note)}</div>` : ""}${meterPanels(v1)}${
      c.bias ? `<div class="mini">${esc(c.bias)}</div>` : ""}${meterNotes(v1)}`);
}

// The four meters, the two numbers and how they were chosen, the grid, and v1.
function sgpMeters(d) {
  const s = d.sgp;
  if (!s) return `<div class="card"><h2>How each kind has done</h2>
    <div class="note">This week's file was written before the same-game tickets existed, so it has none; the next run adds them.</div></div>`;
  return `<div class="card" id="sgp-meters"><details class="cardfold"><summary><div class="cf-head"><h2>How each kind has done</h2>${icon("chevron")}</div>
    <div class="take">Every ticket kind's backtest and live record, and how its two numbers were chosen. Each ticket above already shows its own kind's record.</div></summary>
    <div class="cardfold-body">
    ${meterPanels(s)}
    ${sgpChosen(s)}
    ${meterNotes(s)}
    ${sgpGrid(s)}
    ${sgpV1(s)}
  </div></details></div>`;
}
// sgp:end

// A band's measured record, in the data's own figures: "picks in this band
// won 82.0% of 573 backtest picks" (week.json tiers; the period is in
// caveats.tiers). Nothing typed: a refit moves it.
function bandSaid(tier, d, named = true) {
  const t = ((d && d.tiers) || {})[tier];
  const head = named ? `${tier}: ` : "";
  if (!t || t.hit_rate == null) return `${head}no measured record in this file`;
  return `${head}picks in this band won ${pct(t.hit_rate, 1)} of ${tally(t.picks)} backtest picks`;
}

function gameRow(g, d) {
  const p = g.home_prob;
  const bar = p == null
    ? `<div class="probbar none"><i style="flex:1"></i></div>`
    : `<div class="probbar${g.pick ? " has-pick" : ""}" role="img" aria-label="${esc(g.away)} ${pct(1 - p)}, ${esc(g.home)} ${pct(p)}"><i class="b${g.pick === g.away ? " pk" : ""}" style="flex:${1 - p}"></i><i class="r${g.pick === g.home ? " pk" : ""}" style="flex:${p}"></i></div>`;
  const ph = phase(g);
  const statusWord = STATUS_WORD[ph] || "";
  const status = statusWord
    ? `<span class="badge ${ph === "final" ? "" : "live"}">${esc(statusWord)}</span>` : "";
  const extra = [g.neutral ? "Neutral site" : "", g.div_game ? "Division" : ""].filter(Boolean)
    .map((x) => `<span class="badge">${esc(x)}</span>`).join("");

  // Chips for the band and for trouble only. News and the injury report sit
  // in the opened game: every game has both, so a chip said nothing.
  const tags = [];
  if (g.tier) tags.push(`<span class="tag ${TIER_TONE[g.tier] || "flat"}" aria-label="${esc(bandSaid(g.tier, d))}">${esc(g.tier)}</span>`);
  const m = g.market || {};
  const pickOdds = g.pick === g.home ? m.home_ml : g.pick === g.away ? m.away_ml : null;
  for (const side of ["away", "home"]) {
    const qb = g[`${side}_qb`];
    if (qb && qb.injury_status) tags.push(`<span class="tag warn">${esc(g[side])} QB ${esc(qb.injury_status)}</span>`);
    if (qb && qb.replaced) tags.push(`<span class="tag warn">${esc(g[side])} backup QB</span>`);
  }
  // A top player out is said by his alert line on the card itself (every
  // alert now shows there), so he needs no chip as well.
  const injured = (g.home_injuries_total ?? (g.home_injuries || []).length)
    + (g.away_injuries_total ?? (g.away_injuries || []).length);
  tags.push(resultTag(g));

  const pickLine = g.pick
    ? `<span class="pick">${icon("check")}<span class="sr">Pick: </span>${esc(g.pick)}${
        pickOdds != null ? `<span class="odds num">${esc(odds(pickOdds))}</span>` : ""}</span>${tags.join("")}`
    : `<span class="mini">${esc(g.no_pick_reason || "No pick.")}</span>${tags.join("")}`;

  // The model's side on the spread or total is shown only once its backtest
  // gate opened (week.json's spread_enabled_at / total_enabled_at): below
  // the 52.4% that -110 needs it would read as a lean that is not there.
  // The market's and the model's numbers stay either way.
  const sp = d.spread_enabled_at != null ? g.spread_pick : null;
  const tp = d.total_enabled_at != null ? g.total_pick : null;
  const kv = [
    ["Pick", g.pick ? `<b>${esc(g.pick)}</b> <span class="num">${pct(g.pick_prob, 1)}</span> <span class="mini">${g.market_prob == null ? "model alone - no market price" : "model and market blended"}</span>` : "—"],
    ["Band", g.tier ? `${esc(g.tier)} <span class="mini">${esc(bandSaid(g.tier, d, false))}</span>` : "—"],
    ["Model alone", g.model_prob == null ? "—" : `${esc(g.away)} ${pct(1 - g.model_prob, 1)} · ${esc(g.home)} ${pct(g.model_prob, 1)}`],
    ["Market", g.market_prob == null ? "—" : `${esc(g.away)} ${pct(1 - g.market_prob, 1)} · ${esc(g.home)} ${pct(g.market_prob, 1)} <span class="mini">bookmaker's cut removed, ${esc(m.source === "the-odds-api" ? `${m.books ?? "?"} books` : "schedule line")}</span>`],
    ["Moneyline", m.home_ml == null ? "—" : `<span class="nowrap">${esc(g.away)} ${esc(odds(m.away_ml))}</span> · <span class="nowrap">${esc(g.home)} ${esc(odds(m.home_ml))}</span>`
      + (m.best_away_ml != null && m.best_home_ml != null ? ` <span class="mini">best <span class="nowrap">${esc(g.away)} ${esc(odds(m.best_away_ml))}${
        m.best_away_book ? ` (${esc(m.best_away_book)})` : ""}</span> · <span class="nowrap">${esc(g.home)} ${esc(odds(m.best_home_ml))}${
        m.best_home_book ? ` (${esc(m.best_home_book)})` : ""}</span></span>` : "")],
    ["Spread", (g.market_spread == null ? (g.model_spread == null ? "—" : `model: ${marginText(g, g.model_spread)}`)
      : `${esc(line(g.home, -g.market_spread))} <span class="mini">market</span> · model: ${marginText(g, g.model_spread)}`)
      + (m.opening_spread != null && m.opening_spread !== g.market_spread ? ` <span class="mini nowrap">first priced ${esc(line(g.home, -m.opening_spread))}</span>` : "")
      + (sp ? `<div class="mini">Model's side: ${esc(line(sp.team, sp.line))}, ${num(sp.edge, 1)}&nbsp;pts off the line</div>` : "")],
    ["Total", (g.market_total == null ? (g.model_total == null ? "—" : `model ${num(g.model_total, 1)}`)
      : `${num(g.market_total, 1)} <span class="mini">market</span> · model ${num(g.model_total, 1)}`)
      + (m.opening_total != null && m.opening_total !== g.market_total ? ` <span class="mini nowrap">first priced ${num(m.opening_total, 1)}</span>` : "")
      + (tp ? `<div class="mini">Model's side: ${esc(String(tp.side).toLowerCase())}</div>` : "")],
    ["Rest", `${esc(g.away)} ${g.away_rest == null ? "—" : Math.round(g.away_rest) + " days"} · ${esc(g.home)} ${g.home_rest == null ? "—" : Math.round(g.home_rest) + " days"}`],
    ["Elo", `${esc(g.away)} ${num(g.elo && g.elo.away, 0)} · ${esc(g.home)} ${num(g.elo && g.elo.home, 0)}`],
    ["Venue", `${esc(g.stadium || "—")}${g.roof ? ` · ${esc(g.roof)}` : ""}`],
  ];
  // F1-20: every price shown with its age, or why there is none. The
  // schedule's posted line keeps no time: "unchanged since" is when we first
  // saw it as it is, so it is at least that old.
  if (m.as_of) kv.push(["Prices", esc(localStamp(m.as_of))]);
  else if (m.source === "nflverse") kv.push(["Prices", m.seen_since
    ? `the schedule's posted line, unchanged since we first saw it ${esc(localStamp(m.seen_since))} <span class="mini">- at least that old</span>`
    : `the schedule's posted line: <span class="mini">${esc(m.age_reason || "no time kept")}</span>`]);
  if (g.logged_at) kv.push(["Logged", `${esc(localStamp(g.logged_at))} <span class="mini">before kickoff</span>`]);

  const qbAlert = ["away", "home"].some((s) => g[`${s}_qb`] && g[`${s}_qb`].injury_status)
    ? `<div class="note warnbox">${esc(d.caveats.qb)}</div>` : "";

  // The pick first: who, how sure, the prices. How the number is built is
  // one tap away; the reference sections below are folded to their titles.
  const LEAD = ["Pick", "Band", "Moneyline", "Spread", "Total"];
  const rows = (l) => l.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${v}</dd>`).join("");
  const pickPanel = `<div class="panel"><div class="eyebrow">The pick</div>
      <dl class="kv">${rows(kv.filter(([k]) => LEAD.includes(k)))}</dl>
      <details class="fold"><summary><span class="clip">How the number is built: model alone, market, Elo, rest, venue, when priced</span><span class="more">Show</span></summary>
        <div class="fold-body" style="padding-left:14px"><dl class="kv">${rows(kv.filter(([k]) => !LEAD.includes(k)))}</dl>
        ${d.caveats && d.caveats.lines ? `<div class="mini">${esc(d.caveats.lines)}</div>` : ""}</div></details>
    </div>`;
  const kp = keyPlayers(g.away, g.away_players) + keyPlayers(g.home, g.home_players);
  const forms = formDetail(g.away, g.away_form, g.season) + formDetail(g.home, g.home_form, g.season);
  const detail = () => `
      ${openAllBar(d.__past ? "" : pickStar(g))}
      ${pickPanel}
      ${phase(g) === "upcoming" ? DESK.sub("Fair prices · check Stake's price", fairPanel(g)) : ""}
      <div class="panel"><div class="eyebrow">Quarterbacks</div>
        <dl class="kv"><dt>${esc(g.away)}</dt><dd>${qbText(g.away_qb)}</dd><dt>${esc(g.home)}</dt><dd>${qbText(g.home_qb)}</dd></dl></div>
      ${qbAlert}
      ${DESK.sub(`Injury report · ${injured ? `${injured} listed` : "none listed"} · the pick reads only the quarterback; touchdown chances and yards count who is Out or Doubtful`,
        `<div class="two">${injuryList(g.away, g.away_injuries, g.away_injuries_total)}${injuryList(g.home, g.home_injuries, g.home_injuries_total)}</div>`)}
      ${DESK.sub(`Player news · ${(g.news || []).length} · shown, not applied`, newsList(g.news))}
      ${DESK.sub("Most valuable players", kp && `<div class="two">${kp}</div>`)}
      ${DESK.sub(`Touchdown chances${tdCount(g) ? ` · ${tdCount(g)} players` : ""}`, (g.away_td || g.home_td) && `<div class="two">${
        tdList(g.away, g.away_td, g.away_td_all, (g.td_meters || {}).away, false, tdCtx(g, "away"))}${
        tdList(g.home, g.home_td, g.home_td_all, (g.td_meters || {}).home, false, tdCtx(g, "home"))}</div>
        ${tdLegend(d.caveats)}`)}
      ${DESK.sub("Projected yards", (g.away_leaders || g.home_leaders) && `<div class="two">${leadersList(g.away, g.away_leaders)}${leadersList(g.home, g.home_leaders)}</div>
        <div class="mini">${esc((d.caveats && d.caveats.props) || "")}</div>`)}
      ${DESK.sub(esc(sgpTitle(g)), sgpSection(g, d))}
      ${DESK.sub("Last 5 games", forms && `<div class="two">${forms}</div>`)}
      ${DESK.sub("Betting history · spread, total, first TD", trendsSection(g, d))}
      ${DESK.closer(`${g.away} at ${g.home}`)}`;
  DETAILS.set(g.game_id, detail);
  CARD_SRC.set(g.game_id, { g, d });
  const cd = ph === "upcoming" ? `<span class="cd" data-cd>${esc(countdown(g.kickoff))}</span>` : "";

  return `<details class="match" data-status="${esc(ph)}" data-game="${esc(g.game_id)}" data-kick="${esc(g.kickoff)}"${
    g.status === "final" ? " data-final" : ""} data-name="${esc(`${g.away} @ ${g.home}`)}">
    <summary>
      <div class="match-top"><span class="when">${esc(kickTime(g.kickoff))}</span>${cd}<span data-st>${status}</span>${extra}<span class="dot" hidden aria-label="Changed since your last look"></span><span class="chev">${icon("chevron")}</span></div>
      <div class="sides">${teamRow(g, "away")}${teamRow(g, "home")}</div>
      ${bar}
      <div class="pickline">${pickLine}${ph === "final" ? ["total", "spread"].map((k) => sideTag(k === "total" ? "O/U side" : "Spread side", sideResult(g, k))).join("") : ""}</div>
      ${quickFacts(g, d)}
      ${d.__past ? "" : teamMini(g)}
      ${d.__past ? "" : trendMini(g, d)}
      ${tdPeek(g)}
      ${quickButtons(g, d.__past)}
      ${(g.alerts || []).map(alertLine).join("")}
    </summary>
    <div class="detail" data-detail>${EAGER ? detail() : ""}</div>
  </details>`;
}

// The opened game's sections are drawn the first time it opens (H1-19): the
// week builds tens of thousands of elements otherwise, most never seen. A
// test sets window.__YOURNFL_EAGER__ to draw everything at once.
const DETAILS = new Map();
const CARD_SRC = new Map();      // game_id -> {g, d}: the game and the week file it came from
function fillDetail(m) {
  const box = m && m.querySelector(":scope > [data-detail]");
  if (!box || box.childElementCount) return;
  const draw = DETAILS.get(m.getAttribute("data-game"));
  if (draw) box.innerHTML = draw();
  setFolds(box, OPEN_ALL);
}

// Every section of an opened game, open at once (the default) or folded to
// its title, as the owner last chose on this phone.
let OPEN_ALL = (() => { try { return localStorage.getItem("yournfl-open-all") !== "0"; } catch (e) { return true; } })();
const openAllBar = (star = "") => `<div class="openall">${star ? `<span class="starpick">${star} <span class="mini">Star the pick</span></span>` : ""}<button type="button" class="linkbtn" data-openall>${
  OPEN_ALL ? "Fold every section" : "Open every section"}</button></div>`;
function setFolds(box, open) {
  if (box) box.querySelectorAll("details.fold").forEach((f) => { f.open = open; });
}
document.addEventListener("click", (e) => {
  const b = e.target.closest && e.target.closest("[data-openall]");
  if (!b) return;
  e.preventDefault();
  OPEN_ALL = !OPEN_ALL;
  try { localStorage.setItem("yournfl-open-all", OPEN_ALL ? "1" : "0"); } catch (err) { /* private mode */ }
  document.querySelectorAll("details.match[open] > [data-detail]").forEach((box) => setFolds(box, OPEN_ALL));
  document.querySelectorAll("[data-openall]").forEach((x) => { x.textContent = OPEN_ALL ? "Fold every section" : "Open every section"; });
});

// Regular-season weeks 17-18 only (caveats.rest, from the engine): teams may
// rest starters and nothing the model reads can see it. Said once above each
// list, with when the prices of the games still to play were fetched.
function restNote(d) {
  const text = d.caveats && d.caveats.rest;
  if (!text) return "";
  const times = (d.games || []).filter((g) => phase(g) === "upcoming")
    .map((g) => (g.market || {}).as_of).filter(Boolean).sort();
  const first = times[0], last = times[times.length - 1];
  const when = !times.length ? "No prices fetched yet for the games still to play."
    : first === last ? `Prices are from ${localStamp(first)}.`
    : `Prices are from ${localStamp(first)} to ${localStamp(last)}.`;
  return `<div class="note warnbox rest">${esc(text)} ${esc(when)}</div>`;
}

function upsetCard(games, d) {
  const open = games.filter((g) => phase(g) === "upcoming" && g.pick && g.pick_prob != null)
    .sort((a, b) => a.pick_prob - b.pick_prob).slice(0, 6);
  if (!open.length) return "";
  const items = open.map((g) => {
    const opp = g.pick === g.home ? g.away : g.home;
    const wrong = 1 - g.pick_prob;
    return `<li><span><b>${esc(g.pick)}</b> <span class="mini">over ${esc(opp)}</span></span>
      <span class="num ${wrong >= 0.4 ? "warn" : "flat"}">${pct(wrong)}</span>
      <span class="meter ${wrong >= 0.4 ? "" : "flat"}" aria-hidden="true"><i style="width:${Math.round(wrong * 100)}%"></i></span></li>`;
  }).join("");
  // How well the chances held up, band by band, in the file's own figures.
  const bands = Object.entries((d && d.tiers) || {}).filter(([, t]) => t && t.mean_prob != null && t.hit_rate != null)
    .sort((x, y) => y[1].mean_prob - x[1].mean_prob)
    .map(([k, t]) => `${k} said ${pct(t.mean_prob, 1)}, won ${pct(t.hit_rate, 1)} of ${tally(t.picks)} picks`);
  const said = bands.length ? `Said against won, by band: ${bands.join("; ")}.` : "This file carries no band record.";
  return `<div class="card"><h2>Upset watch</h2>
    <div class="mini">Chance each pick is wrong, most doubtful first.</div>
    <ul class="rank">${items}</ul>
    ${fold(said, d && d.caveats && d.caveats.tiers ? `<p style="margin:0">${esc(d.caveats.tiers)}</p>` : "")}</div>`;
}

// The Method tab's sentence on betting against the price (H1-16): the file's
// own value_off caveat, which names the period; never a typed result.
function valueOffSentence(d) {
  if (!d) return "No game is labelled a bet. The measured record of betting against the price could not be loaded.";
  const c = d.caveats || {};
  if (c.value_off) return c.value_off;
  return d.value_enabled_at != null
    ? `Backing the model where it disagreed with the price passed its backtest from a ${pct(d.value_enabled_at)} edge; Record shows the live result.`
    : "No game is labelled a bet.";
}

// ---------------------------------------------------------------- the shortlist
// H1-01: a star on a game's pick (in the opened game), on a scorer and on a
// ticket puts it in one list for the week, opened from the star pill on
// Week, TD and Parlays. Spread and total picks have no star: they are not
// labelled bets (the caveats say why). Stars belong to one week; another
// week's are cleared, and the list says so once. With phone storage blocked
// they last while the page is open.
const STAR_KEY = "yournfl.stars";
let STARS = null;
const weekKey = (d) => (d ? `${d.season}-${d.game_type || "REG"}-${String(d.week).padStart(2, "0")}` : "");
function starsWrite(st) { STARS = st; DESK.store.set(STAR_KEY, JSON.stringify(st)); }
function stars(d = WEEK) {
  let st = STARS;
  if (!st) { try { st = JSON.parse(DESK.store.get(STAR_KEY) || "null"); } catch (e) { st = null; } }
  if (!st || typeof st !== "object" || !Array.isArray(st.items)) st = { week: weekKey(d), label: d && d.label, items: [] };
  if (d && st.week !== weekKey(d)) {
    st = { week: weekKey(d), label: d.label, items: [], cleared: st.items.length ? (st.label || st.week) : st.cleared || null };
    starsWrite(st);
  }
  STARS = st;
  return st;
}
const starred = (id) => stars().items.some((x) => x.id === id);
const liveGame = (id) => !!(WEEK && (WEEK.games || []).some((x) => x.game_id === id && phase(x) === "upcoming"));
function starBtn(id, what) {
  const on = starred(id);
  return `<button type="button" class="star" data-star="${esc(id)}" aria-pressed="${on}" aria-label="${on ? "Remove" : "Star"} ${esc(what)}">${on ? "★" : "☆"}</button>`;
}
const pickStar = (g) => (g.pick && g.pick_prob != null && liveGame(g.game_id) ? starBtn(`pick:${g.game_id}`, `the ${g.pick} pick`) : "");
const tdStar = (p, ctx) => (ctx.g && p.prob != null && liveGame(ctx.g) ? starBtn(`td:${ctx.g}:${p.gsis_id || p.name}`, p.name) : "");
const ticketStar = (g, t) => (t.built && liveGame(g.game_id) ? starBtn(`tkt:${g.game_id}:${t.kind}`, `the ${kindName(t.kind)} ticket`) : "");
function findScorer(g, pid) {
  for (const side of ["away", "home"]) {
    for (const k of [`${side}_td`, `${side}_td_all`]) {
      const p = (g[k] || []).find((x) => (x.gsis_id || x.name) === pid);
      if (p) return { p, code: g[side] };
    }
  }
  return null;
}
// What a star points at in this week's file, and its chance now.
function starTarget(id, d = WEEK) {
  const [type, gid, ...rest] = String(id).split(":");
  const g = ((d && d.games) || []).find((x) => x.game_id === gid);
  if (!g) return { type, g: null };
  if (type === "pick") return { type, g, chance: g.pick_prob };
  if (type === "td") { const f = findScorer(g, rest.join(":")); return f ? { type, g, p: f.p, code: f.code, chance: f.p.prob } : { type, g }; }
  if (type === "tkt") { const t = (g.tickets || []).find((x) => x.kind === rest[0] && x.built); return t ? { type, g, t, chance: t.chance, sig: sgpId(g, t) } : { type, g }; }
  return { type, g: null };
}
function toggleStar(id) {
  const st = stars();
  const i = st.items.findIndex((x) => x.id === id);
  if (i >= 0) st.items.splice(i, 1);
  else {
    const t = starTarget(id);
    if (!t.g) return;
    st.items.push({ id, at: t.chance ?? null, sig: t.sig || null });
  }
  starsWrite(st);
  const on = i < 0;
  [...document.querySelectorAll("[data-star]")].filter((b) => b.getAttribute("data-star") === id).forEach((b) => {
    b.setAttribute("aria-pressed", String(on));
    b.textContent = on ? "★" : "☆";
    b.setAttribute("aria-label", b.getAttribute("aria-label").replace(/^(Star|Remove) /, on ? "Remove " : "Star "));
  });
  starPills();
}
const starPill = () => `<button type="button" class="starpill" data-stars hidden></button>`;
function starPills() {
  const st = stars();
  const n = st.items.length;
  document.querySelectorAll("[data-stars]").forEach((b) => {
    b.hidden = !n && !st.cleared;
    b.textContent = `★ ${n}`;
    b.setAttribute("aria-label", `Your shortlist: ${n} starred`);
  });
}
const nowThen = (now, at) => now == null ? `<span class="mini">no chance now</span>`
  : `<b class="num">${pct(now, 1)}</b>${at != null && pct(at, 1) !== pct(now, 1) ? ` <span class="mini">(${pct(at, 1)} when starred)</span>` : ""}`;
function starRow(item) {
  const t = starTarget(item.id);
  const un = starBtn(item.id, "this");
  if (!t.g) return `<li class="starrow">${un}<span class="mini">No longer in this week's file.</span></li>`;
  const g = t.g;
  const ph = phase(g);
  const when = `<span class="mini">${teamChip(g.away)} at ${teamChip(g.home)} · ${esc(kickTime(g.kickoff))}${STATUS_WORD[ph] ? ` · ${esc(STATUS_WORD[ph])}` : ""}</span>`;
  if (t.type === "pick") {
    const m = g.market || {};
    const side = g.pick === g.home ? "home" : "away";
    const price = m[`${side}_ml`] != null ? `${odds(m[`${side}_ml`])}${m[`best_${side}_ml`] != null ? ` <span class="mini">best ${odds(m[`best_${side}_ml`])}</span>` : ""}` : `<span class="mini">no price</span>`;
    return `<li class="starrow">${un}<div><b>${teamChip(g.pick)} to win</b> ${resultTag(g)}<div>${nowThen(t.chance, item.at)} · ${price}</div>${when}</div></li>`;
  }
  if (t.type === "td") {
    if (!t.p) return `<li class="starrow">${un}<div><span class="mini">This scorer is no longer on this week's list.</span>${when}</div></li>`;
    const p = t.p;
    const res = p.scored === true ? ` <span class="st scored">Scored</span>` : p.scored === false ? ` <span class="st questionable">No TD</span>` : "";
    return `<li class="starrow">${un}<div><b>${esc(p.name)}</b> <span class="mini">${esc(t.code)} ${esc(p.position)}</span>${statusBadge(p)}${res}
      <div>${nowThen(t.chance, item.at)} to score · ${tdOdds(p)}</div>${when}</div></li>`;
  }
  if (!t.t) return `<li class="starrow">${un}<div><span class="mini">This ticket is not built this week any more.</span>${when}</div></li>`;
  const rebuilt = item.sig && t.sig !== item.sig ? `<div class="note warnbox">Rebuilt since you starred it: these are the new legs.</div>` : "";
  // The row's star stands for the ticket's own, which is left out here.
  const card = ticketCard(g, t.t, WEEK.sgp).replace(/<button type="button" class="star"[^>]*>[★☆]<\/button>/, "");
  return `<li class="starrow tk">${un}<div><b>${esc(kindName(t.t.kind))} ticket</b> ${nowThen(t.chance, item.at)}<div>${when}</div>${rebuilt}${card}</div></li>`;
}
function starSheet() {
  const st = stars();
  const games = new Map(((WEEK && WEEK.games) || []).map((g) => [g.game_id, g]));
  const kick = (it) => { const g = games.get(String(it.id).split(":")[1]); return g ? g.kickoff || "" : "~"; };
  const order = { pick: 0, td: 1, tkt: 2 };
  const items = [...st.items].sort((a, b) => kick(a).localeCompare(kick(b)) || order[a.id.split(":")[0]] - order[b.id.split(":")[0]]);
  const edge = WEEK && WEEK.sgp && WEEK.sgp.caveats && WEEK.sgp.caveats.edge;
  const cleared = st.cleared ? `<div class="note">Your stars from ${esc(st.cleared)} were cleared: this is a new week.</div>` : "";
  DESK.sheet(`<h2>★ Your shortlist</h2>
    <div class="note"><p style="margin:0">${esc(valueOffSentence(WEEK))}</p>${edge ? `<p style="margin:6px 0 0">${esc(edge)}</p>` : ""}</div>
    ${cleared}
    ${items.length ? `<ul class="list starlist">${items.map(starRow).join("")}</ul>`
      : `<div class="empty">Nothing starred. Tap ☆ on a pick in an opened game, on a scorer or on a ticket.</div>`}`);
  if (st.cleared) { st.cleared = null; starsWrite(st); starPills(); }
}
document.addEventListener("click", (e) => {
  const b = e.target.closest && e.target.closest("[data-star],[data-stars]");
  if (!b) return;
  e.preventDefault();
  e.stopPropagation();
  if (b.hasAttribute("data-stars")) { starSheet(); return; }
  toggleStar(b.getAttribute("data-star"));
  // In the shortlist, an unstarred row goes.
  const row = b.closest(".starrow");
  if (row && b.getAttribute("aria-pressed") === "false") row.remove();
}, true);

// ---------------------------------------------------------------- the live week
// live:begin

// "Next kickoff: HOU @ PHI in 2d 4h", by the phone's clock (H1-05).
function nextKick(games, now = Date.now()) {
  const next = (games || []).filter((g) => g.status !== "final" && Date.parse(g.kickoff) > now)
    .sort((a, b) => Date.parse(a.kickoff) - Date.parse(b.kickoff))[0];
  return next ? `Next kickoff: <b>${esc(next.away)} @ ${esc(next.home)}</b> ${esc(countdown(next.kickoff, now))}` : "";
}

// "Since your last look" (H1-08): a small snapshot of each game is kept on
// the phone; when a newer file for the same week arrives, one line says what
// changed - player status first, then the market's line moves. "Got it"
// takes the new snapshot. A new week, or no snapshot, says nothing.
const SNAP_KEY = "yournfl.snap";
function snapOf(d) {
  const games = {};
  for (const g of d.games || []) {
    games[g.game_id] = {
      name: `${g.away} @ ${g.home}`, pick: g.pick || null,
      qb: ["away", "home"].map((s) => { const q = g[`${s}_qb`]; return q ? `${q.name || ""}|${q.injury_status || ""}|${q.replaced ? "backup" : ""}` : ""; }),
      alerts: (g.alerts || []).map((a) => `${a.team} ${a.name}: ${AVAIL_WORD[a.status] || a.status}`).sort(),
      spread: g.market_spread ?? null, total: g.market_total ?? null,
    };
  }
  return { season: d.season, week: d.week, generated: d.generated || null, at: new Date().toISOString(), games };
}
function readSnap() {
  try { return JSON.parse(DESK.store.get(SNAP_KEY) || "null"); } catch (e) { return null; }
}
function changesSince(old, d) {
  const now = snapOf(d);
  const status = [], moves = [], ids = new Set();
  for (const [id, g] of Object.entries(now.games)) {
    const o = (old.games || {})[id];
    if (!o) continue;
    const qbWord = (x) => { const [n, st, b] = String(x).split("|"); return [n, st, b].filter(Boolean).join(" "); };
    g.qb.forEach((q, i) => { if (o.qb && o.qb[i] !== q) { status.push(`${g.name}: QB now ${qbWord(q) || "unknown"}`); ids.add(id); } });
    for (const a of g.alerts) if (!(o.alerts || []).includes(a)) { status.push(`${g.name}: ${a}`); ids.add(id); }
    if (o.pick && g.pick && o.pick !== g.pick) { status.push(`${g.name}: pick now ${g.pick}`); ids.add(id); }
    if (o.spread != null && g.spread != null && o.spread !== g.spread) { moves.push(`${g.name}: spread moved ${num(o.spread, 1)} → ${num(g.spread, 1)}`); ids.add(id); }
    if (o.total != null && g.total != null && o.total !== g.total) { moves.push(`${g.name}: total moved ${num(o.total, 1)} → ${num(g.total, 1)}`); ids.add(id); }
  }
  return { status, moves, ids };
}
function sinceLine(d) {
  const old = readSnap();
  const sameWeek = old && old.season === d.season && old.week === d.week;
  if (!sameWeek || !old.generated || old.generated === d.generated) {
    if (!sameWeek || !old) DESK.store.set(SNAP_KEY, JSON.stringify(snapOf(d)));
    return "";
  }
  const c = changesSince(old, d);
  if (!c.status.length && !c.moves.length) { DESK.store.set(SNAP_KEY, JSON.stringify(snapOf(d))); return ""; }
  const n = (k, one, many) => (k ? `${k} ${k === 1 ? one : many}` : "");
  const head = [n(c.status.length, "player-status change", "player-status changes"), n(c.moves.length, "line move", "line moves")]
    .filter(Boolean).join(", ");
  const list = [...c.status.map((x) => `<li>${esc(x)}</li>`), ...c.moves.map((x) => `<li class="mv">${esc(x)} <span class="mini">(the market moving)</span></li>`)].join("");
  return `<div class="since" id="since"><details><summary><span class="sd" aria-hidden="true"></span><span>Since your last look (${esc(localStamp(old.at))}): ${esc(head)}</span><span class="more">Show</span></summary>
    <ul class="plain">${list}</ul></details><button type="button" class="btn small ghost" data-gotit>Got it</button></div>`;
}
function markChanges(el, d) {
  const box = el.querySelector("#since");
  if (!box) return;
  const old = readSnap();
  const c = old ? changesSince(old, d) : { ids: new Set() };
  el.querySelectorAll("details.match").forEach((m) => { const dot = m.querySelector(".dot"); if (dot) dot.hidden = !c.ids.has(m.getAttribute("data-game")); });
  box.querySelector("[data-gotit]").addEventListener("click", () => {
    DESK.store.set(SNAP_KEY, JSON.stringify(snapOf(d)));
    box.remove();
    el.querySelectorAll("details.match .dot").forEach((x) => { x.hidden = true; });
  });
}

// An opened game: its sections drawn on first open, and while it is scrolled
// through, the day heading that sticks at the top names it, with a close
// (H1-09). Wired once per view; a refresh redraws inside it.
function wireMatches(el) {
  if (el.__wired) return;
  el.__wired = true;
  el.addEventListener("toggle", (e) => {
    const m = e.target;
    if (m && m.matches && m.matches("details.match") && m.open) fillDetail(m);
  }, true);
  let queued = false;
  window.addEventListener("scroll", () => {
    if (queued || el.hidden) return;
    queued = true;
    requestAnimationFrame(() => { queued = false; nameHeads(el); });
  }, { passive: true });
  el.addEventListener("click", (e) => {
    const q = e.target.closest("[data-sheet]");
    if (q) {
      e.preventDefault();
      e.stopPropagation();
      const src = CARD_SRC.get(q.getAttribute("data-g"));
      if (!src) return;
      if (q.getAttribute("data-sheet") === "td") tdSheet(src.g, src.d); else historySheet(src.g);
      return;
    }
    const t = e.target.closest("[data-jump],[data-closegame]");
    if (!t) return;
    const id = t.getAttribute("data-jump") || t.getAttribute("data-closegame");
    const m = [...el.querySelectorAll("details.match")].find((x) => x.getAttribute("data-game") === id);
    if (!m) return;
    if (t.hasAttribute("data-closegame")) m.open = false;
    m.scrollIntoView({ block: "start", behavior: DESK.calm() ? "auto" : "smooth" });
  });
}
// A game named in the address (?game=<id>, from a YourMulti leg; I1-14):
// opened, drawn and brought into view; one no longer in the week says so.
function openGame(el, id) {
  const m = [...el.querySelectorAll("details.match")].find((x) => x.getAttribute("data-game") === id);
  if (!m) { DESK.toast("That game is not in this week's file."); return; }
  const fold = m.closest("details.cardfold");
  if (fold) fold.open = true;
  m.open = true;
  fillDetail(m);
  m.scrollIntoView({ block: "start" });
}

function nameHeads(el) {
  for (const h of el.querySelectorAll("[data-head]")) {
    const day = h.closest("[data-day]");
    const hb = h.getBoundingClientRect();
    const m = [...day.querySelectorAll("details.match[open]")].find((x) => {
      const r = x.getBoundingClientRect();
      return r.top < hb.top && r.bottom > hb.bottom + 40;
    });
    const want = m ? m.getAttribute("data-game") : "";
    if ((h.getAttribute("data-on") || "") === want) continue;
    h.setAttribute("data-on", want);
    h.innerHTML = m
      ? `<button type="button" class="hg" data-jump="${esc(want)}">${esc(m.getAttribute("data-name"))}</button><button type="button" class="hx" data-closegame="${esc(want)}" aria-label="Close ${esc(m.getAttribute("data-name"))}">${icon("close")}</button>`
      : `<span class="hd">${esc(h.getAttribute("data-head"))}</span>`;
  }
}

// Every minute, and when the app comes back to the screen: countdowns,
// "Kicked off" badges, the filter counts and the next kickoff follow the
// phone's clock. Nothing is hidden or moved - a filter applies on its next
// tap - so a card being read, or a stake being typed, stays put.
function tick() {
  const now = Date.now();
  for (const m of document.querySelectorAll("details.match[data-kick]")) {
    const ph = m.hasAttribute("data-final") ? "final" : Date.parse(m.getAttribute("data-kick")) <= now ? "started" : "upcoming";
    if (m.getAttribute("data-status") !== ph) {
      m.setAttribute("data-status", ph);
      const st = m.querySelector("[data-st]");
      if (st) st.innerHTML = STATUS_WORD[ph] ? `<span class="badge ${ph === "final" ? "" : "live"}">${esc(STATUS_WORD[ph])}</span>` : "";
    }
    const cd = m.querySelector("[data-cd]");
    if (cd) { if (ph === "upcoming") cd.textContent = countdown(m.getAttribute("data-kick"), now); else cd.remove(); }
  }
  if (WEEK) {
    const games = WEEK.games || [];
    for (const c of document.querySelectorAll("#view-week [data-count]")) {
      const k = c.getAttribute("data-count");
      if (k !== "all") c.textContent = String(games.filter((g) => phase(g, now) === k).length);
    }
    const nx = document.querySelector("#view-week [data-next]");
    if (nx) nx.innerHTML = nextKick(games, now);
  }
  fresh(now);
}

// The freshness bar (H1-07), under the app bar, shown only when it matters:
// games have kicked off since the file was made, or the phone is showing
// its saved copy. It never guesses when the next run lands.
let OFFLINE = null;
function fresh(now = Date.now()) {
  const bar = $("fresh");
  if (!bar) return;
  const parts = [];
  const offline = OFFLINE || (typeof navigator !== "undefined" && navigator.onLine === false ? { at: null } : null);
  if (offline) parts.push(`No connection: this is the copy saved on this phone${offline.at ? `, fetched ${localStamp(offline.at)}` : ""}`);
  if (WEEK && WEEK.generated) {
    const made = Date.parse(WEEK.generated);
    const since = (WEEK.games || []).filter((g) => g.status !== "final" && Date.parse(g.kickoff) > made && Date.parse(g.kickoff) <= now).length;
    const seen = (WEEK.games || []).map((g) => (g.market || {}).as_of).filter(Boolean).sort().pop();
    if (since || offline) parts.push(`Picks made ${localStamp(WEEK.generated)}${seen ? ` · prices seen ${localStamp(seen)}` : ""}${
      since ? ` · ${since} ${since === 1 ? "game" : "games"} kicked off since` : ""}`);
  }
  const timed = parts.length > (offline ? 1 : 0);
  // F1-16: an input past its limit with a game inside two days, named.
  const stale = WEEK ? DESK.staleLine(WEEK.sources, (WEEK.games || []).filter((g) => g.status === "upcoming").map((g) => g.kickoff), now) : "";
  if (stale) parts.push(stale);
  bar.hidden = !parts.length;
  bar.innerHTML = parts.length ? `<b>${esc(parts.join(" · "))}</b>${timed ? " <span>Injuries, inactive lists and scores after that time are not in this file.</span>" : ""}${
    offline ? `<button type="button" class="btn small ghost" data-retry-fresh>${icon("refresh")} Try again</button>` : ""}` : "";
  if (!bar.__wired) { bar.__wired = true; bar.addEventListener("click", (e) => { if (e.target.closest("[data-retry-fresh]")) refreshInPlace(); }); }
}

// Refresh in place (H1-07): the data again, the open game and the scroll
// kept. The offline page carries its data inside it, so it reloads.
let TABS = null;
async function refreshInPlace() {
  if (window.__YOURNFL_DATA__ || !TABS) { location.reload(); return; }
  const names = ["week", "td", "parlays", "teams", "record", "method"];
  const cur = names.find((n) => $(`view-${n}`) && !$(`view-${n}`).hidden) || "week";
  const openIds = [...document.querySelectorAll(`#view-${cur} details.match[open]`)].map((m) => m.getAttribute("data-game"));
  const y = window.scrollY;
  WEEK = null; OFFLINE = null; HISTORY = null;
  for (const n of names) if (n !== cur) TABS.restart(n);
  await BOOT[cur]();
  for (const m of document.querySelectorAll(`#view-${cur} details.match`)) {
    if (openIds.includes(m.getAttribute("data-game"))) { m.open = true; fillDetail(m); }
  }
  window.scrollTo({ top: y });
  DESK.toast(OFFLINE ? "Still offline: showing the saved copy." : "Up to date.");
}
// live:end

let WEEK = null;
// The header's second line: when the picks were made and how far the data runs.
function stamp() {
  const s = $("stamp");
  if (!s || !WEEK) return;
  const made = WEEK.generated ? DESK.ago(WEEK.generated) : "";
  s.textContent = made ? `Updated ${made}` : "Pick Desk";
}

// The quick view (the owner's): one day, and/or only the high-confidence
// picks - the Strong and Solid tiers, each with its measured record - with
// the games still to play sorted by the best moneyline on file for the
// picked side, the biggest payout first.
const QKEY = "yournfl-quick";
const HIGH_TIERS = new Set(["STRONG", "SOLID"]);
const TIER_WORD = { STRONG: "Strong", SOLID: "Solid", LEAN: "Lean", "TOSS-UP": "Toss-up" };
const isHigh = (g) => !!g.pick && HIGH_TIERS.has(g.tier);
// The pick's best moneyline on file and its book, as American odds and decimal.
function payOf(g) {
  const m = g.market || {};
  const home = g.pick === g.home;
  const ml = home ? (m.best_home_ml ?? m.home_ml) : (m.best_away_ml ?? m.away_ml);
  if (ml == null) return null;
  const dec = ml > 0 ? 1 + ml / 100 : 1 + 100 / Math.abs(ml);
  return { ml, dec, book: home ? (m.best_home_ml != null ? m.best_home_book : null) : (m.best_away_ml != null ? m.best_away_book : null) };
}
function quickWeek(games, d, q) {
  const live = games.filter((g) => DESK.dayOf(g.kickoff) !== "past");
  const counts = { all: null, high: 0 };
  for (const k of ["today", "tomorrow", "week"]) counts[k] = live.filter((g) => DESK.inDay(k, g.kickoff)).length;
  const inWindow = live.filter((g) => DESK.inDay(q.day, g.kickoff));
  counts.high = inWindow.filter(isHigh).length;
  const rec = d.upset_record || null;
  const dogs = inWindow.filter((g) => phase(g) === "upcoming").map((g) => dogOf(g, rec)).filter(Boolean);
  counts.dog = dogs.length;
  const bar = DESK.quickBar(q, counts);
  if (!DESK.quickOn(q)) return { bar, html: null };
  const dayWord = { all: "From today on", today: "Today", tomorrow: "Tomorrow", week: "The next 7 days" }[q.day];
  const tierRec = (t) => (d.tiers || {})[t];
  let html;
  if (q.dog) {
    const list = DESK.byPayout(dogs, (x) => x.dec);
    const rank = (x, i) => `<div class="qrank"><span class="n">${i + 1}</span>
        <span>${esc(x.team)} · ours ${pct(x.chance)}${x.market != null ? ` · market ${pct(x.market)}` : ""}${
        x.model != null ? ` · model alone ${pct(x.model)}` : ""}</span>
        <span>· pays <b>${esc(odds(x.ml, { bare: true }))}</b> <span class="mini">(${esc(x.dec.toFixed(2))}${x.book ? `, best: ${esc(x.book)}` : ""})</span></span></div>`;
    html = list.length ? `<div class="eyebrow">${esc(dayWord)} · underdogs, biggest payout first</div>
        <div class="quicklist">${list.map((x, i) => `<div>${rank(x, i)}<div class="matches">${gameRow(x.g, d)}</div></div>`).join("")}</div>`
      : `<div class="empty">No priced underdog that clears the bar ${q.day === "all" ? "to come this week" : esc(dayWord.toLowerCase())}.</div>`;
  } else if (q.high) {
    const list = inWindow.filter(isHigh);
    const open = DESK.byPayout(list.filter((g) => phase(g) === "upcoming"), (g) => (payOf(g) || {}).dec ?? null);
    const rest = list.filter((g) => phase(g) !== "upcoming");
    const rank = (g, i) => {
      const pay = payOf(g);
      const rec = tierRec(g.tier);
      return `<div class="qrank"><span class="n">${i + 1}</span>
        <span>${esc(g.pick)} · ${esc(TIER_WORD[g.tier] || g.tier)} ${pct(g.pick_prob)}</span>
        <span>· ${pay ? `pays <b>${esc(odds(pay.ml, { bare: true }))}</b> <span class="mini">(${esc(pay.dec.toFixed(2))}${pay.book ? `, best: ${esc(pay.book)}` : ""})</span>` : `<span class="mini">no price on file</span>`}</span>${
        rec && rec.picks ? `<span class="mini">· the tier was right ${pct(rec.hit_rate)} of ${esc(rec.picks.toLocaleString())} past picks</span>` : ""}</div>`;
    };
    html = `${open.length ? `<div class="eyebrow">${esc(dayWord)} · still to play, biggest payout first</div>
        <div class="quicklist">${open.map((g, i) => `<div>${rank(g, i)}<div class="matches">${gameRow(g, d)}</div></div>`).join("")}</div>` : ""}
      ${rest.length ? `<div class="eyebrow" style="margin-top:14px">${esc(dayWord)} · kicked off or final</div>
        <div class="matches">${rest.map((g) => gameRow(g, d)).join("")}</div>` : ""}
      ${list.length ? "" : `<div class="empty">No Strong or Solid pick ${q.day === "all" ? "to come this week" : esc(dayWord.toLowerCase())}.</div>`}`;
  } else {
    const inDays = new Map();
    for (const g of inWindow) {
      const k = dayKey(g.kickoff);
      if (!inDays.has(k)) inDays.set(k, []);
      inDays.get(k).push(g);
    }
    html = inWindow.length ? `<div class="days">${[...inDays.entries()].map(([day, list]) =>
      `<div class="day" data-day><div class="eyebrow sticky-head"><span class="hd">${esc(day)}</span></div>
        <div class="matches">${list.map((g) => gameRow(g, d)).join("")}</div></div>`).join("")}</div>`
      : `<div class="empty">No games ${esc(dayWord.toLowerCase())}.</div>`;
  }
  const note = `<p class="mini quicknote">${q.dog ? esc(DESK.upsetNote(rec)) : ""}${q.high
    ? "High confidence: the Strong and Solid tiers, the model's surest. A bigger payout means the market rates the pick less likely: it is not a better bet by itself, and the market is hard to beat."
    : ""} <button type="button" class="qclear" data-qclear>Show the whole week</button></p>`;
  return { bar, html: note + html };
}
// An upset: the side the market pays well on, at its best moneyline on
// file, that our chance (the one the card shows) gives a decent shot.
function dogOf(g, rec) {
  const rule = DESK.upsetRule(rec);
  const m = g.market || {};
  const decOf = (ml) => (ml == null ? null : ml > 0 ? 1 + ml / 100 : 1 + 100 / Math.abs(ml));
  const sides = [
    { team: g.home, ml: m.best_home_ml ?? m.home_ml, book: m.best_home_ml != null ? m.best_home_book : null,
      chance: g.home_prob, market: g.market_prob, model: g.model_prob },
    { team: g.away, ml: m.best_away_ml ?? m.away_ml, book: m.best_away_ml != null ? m.best_away_book : null,
      chance: g.home_prob == null ? null : 1 - g.home_prob, market: g.market_prob == null ? null : 1 - g.market_prob,
      model: g.model_prob == null ? null : 1 - g.model_prob },
  ].map((x) => ({ ...x, g, dec: decOf(x.ml) })).filter((x) => DESK.isUpset(x.dec, x.chance, rule));
  return sides[0] || null;
}
let WEEK_REUSE = false;
document.addEventListener("click", (e) => {
  if (DESK.quickClick(e, QKEY) && WEEK) { WEEK_REUSE = true; BOOT.week(); }
});

const BOOT = {
  async week() {
    const el = $("view-week");
    let d;
    // The quick view's buttons redraw from the file already loaded.
    const reuse = WEEK_REUSE;
    WEEK_REUSE = false;
    if (reuse && WEEK) d = WEEK;
    else {
      el.innerHTML = DESK.skeleton(4);
      try { d = await load("week"); } catch (e) { return fail(el, e, "the week", () => BOOT.week()); }
      WEEK = d;
      // history.json (N2-01) is optional: an older saved copy has none.
      try { HISTORY = await load("history"); } catch (e) { HISTORY = null; }
    }
    stamp();
    DETAILS.clear();
    const games = d.games || [];
    const predicted = games.filter((g) => g.pick).length;
    const count = (s) => games.filter((g) => phase(g) === s).length;
    const finals = count("final"), live = count("started"), upcoming = count("upcoming");
    // Every game keeps its full card in its day, finished ones too: the
    // owner wants the complete prediction beside the result, not a summary
    // (this replaces H1-04's fold). The filter narrows to one state.
    const done = games.filter((g) => phase(g) === "final");
    const byDay = new Map();
    for (const g of games) {
      const k = dayKey(g.kickoff);
      if (!byDay.has(k)) byDay.set(k, []);
      byDay.get(k).push(g);
    }
    const days = [...byDay.entries()].map(([day, list]) =>
      `<div class="day" data-day><div class="eyebrow sticky-head" data-head="${esc(day)}"><span class="hd">${esc(day)}</span></div>
        <div class="matches">${list.map((g) => gameRow(g, d)).join("")}</div></div>`).join("");
    const right = done.filter((g) => g.pick && g.score && g.score.home !== g.score.away
      && ((g.score.home > g.score.away ? g.home : g.away) === g.pick)).length;
    const graded = done.filter((g) => g.pick && g.score && g.score.home !== g.score.away).length;
    const results = done.length ? `${graded ? `${esc(right)} of ${esc(graded)} picks right so far` : "no pick graded yet"}` : "";
    // A filter only when the week has games in more than one state.
    const states = [["all", "All", games.length], ["upcoming", "Upcoming", upcoming],
      ["started", "Kicked off", live], ["final", "Final", finals]].filter(([k, , n]) => k === "all" || n);
    const seg = states.length > 2
      ? `<div class="seg" role="group" aria-label="Show games">${states.map(([k, label, n]) =>
          `<button type="button" data-filter="${k}" aria-pressed="${k === "all"}">${label} <span class="num" data-count="${k}">${n}</span></button>`).join("")}</div>` : "";
    const qv = quickWeek(games, d, DESK.quickGet(QKEY));
    const notes = ["tiers", "value_off", "lines", "players", "news", "injuries"]
      .filter((k) => d.caveats && d.caveats[k])
      .map((k) => `<p style="margin:0">${esc(d.caveats[k])}</p>`).join("");
    el.innerHTML = `
      ${DESK.banner()}
      <div class="hero">
        <div class="eyebrow">${esc(d.season)} season</div>
        <h1>${esc(d.label)}${starPill()}</h1>
        <div class="facts">${[`${games.length} games`, `${predicted} picks`, finals ? `${finals} final` : "", results,
          d.data_through ? `results to ${esc(shortDate(d.data_through))}` : "",
          (d.byes || []).length ? `Bye: ${d.byes.map(esc).join(", ")}` : ""].filter(Boolean).join(" · ")}</div>
        <div class="nextko" data-next>${nextKick(games)}</div>
        ${HISTORY && (HISTORY.weeks || []).length > 1 ? `<div class="qbtns" style="margin-top:10px"><button type="button" class="qbtn" data-gopast>${icon("calendar")} Past weeks</button></div>` : ""}
      </div>
      ${sinceLine(d)}
      ${fold(d.caveats && d.caveats.model)}
      ${restNote(d)}
      ${qv.bar}
      ${qv.html != null ? qv.html : `${seg}
      ${games.length ? `<div class="days" id="week-days">${days}</div>` : `<div class="empty">No games this week.</div>`}`}
      ${pastWeeks(d)}
      ${upsetCard(games, d)}
      <details class="fold"><summary><span class="ic">${icon("info")}</span><span class="clip"><b>Reading the week.</b>
        ${esc(FORM_LEGEND)}</span><span class="more">More</span></summary>
        <div class="fold-body">${legend(d.tiers)}${notes}</div></details>`;
    starPills();
    el.querySelectorAll("[data-filter]").forEach((b) => b.addEventListener("click", () => {
      const k = b.getAttribute("data-filter");
      el.querySelectorAll("[data-filter]").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      el.querySelectorAll("#week-days details.match").forEach((m) => { m.hidden = k !== "all" && m.getAttribute("data-status") !== k; });
      el.querySelectorAll("#week-days [data-day]").forEach((day) => {
        day.hidden = ![...day.querySelectorAll("details.match")].some((m) => !m.hidden);
      });
    }));
    wireMatches(el);
    wirePastWeeks(el, d);
    markChanges(el, d);
    tick();
    const want = new URLSearchParams(location.search).get("game");
    if (want) openGame(el, want);
  },

  // Every player a bettor can back to score, for every game of the week,
  // with his chance and his two meters; the live record's meters on top.
  async td() {
    const el = $("view-td");
    el.innerHTML = DESK.skeleton(3);
    let d, perf = null;
    try { d = WEEK || await load("week"); } catch (e) { return fail(el, e, "the week", () => BOOT.td()); }
    try { perf = await load("performance"); } catch (e) { perf = null; }
    const m = perf && perf.td_meters;
    const games = (d.games || []).filter((g) => g.away_td || g.home_td);
    const upcoming = games.filter((g) => phase(g) === "upcoming").length;
    const cards = games.map((g) => {
      const ph = phase(g);
      const tm = g.td_meters || {};
      const score = ph === "upcoming" || !g.score ? "" : ` · <span class="num">${esc(g.score.away)}-${esc(g.score.home)}</span>`;
      return `<div class="card tdgame" data-status="${esc(ph)}">
        <div class="match-top"><span class="when">${esc(kickTime(g.kickoff))}</span>${STATUS_WORD[ph] ? `<span class="badge ${ph === "final" ? "" : "live"}">${esc(STATUS_WORD[ph])}</span>` : ""}</div>
        <h2 style="margin:4px 0 8px">${teamChip(g.away)} <span class="mini">at</span> ${teamChip(g.home)}${score}</h2>
        <div class="two">${tdList(g.away, g.away_td, g.away_td_all, tm.away, true, tdCtx(g, "away"))}${
          tdList(g.home, g.home_td, g.home_td_all, tm.home, true, tdCtx(g, "home"))}</div>
      </div>`;
    }).join("");
    const filter = `<div class="tdbar"><div class="seg" role="group" aria-label="Show games">${[["upcoming", "Still to play", upcoming], ["all", "All", games.length]]
      .map(([k, label, n]) => `<button type="button" data-tdf="${k}" aria-pressed="${k === (upcoming ? "upcoming" : "all")}">${label} <span class="num">${n}</span></button>`).join("")}</div>
      <button type="button" class="iconbtn tdfind" data-tdfind aria-label="Find a player or team" aria-expanded="false">${icon("search")}</button></div>
      <div class="tdsearch" hidden><div class="field"><label for="td-q">Player or team</label><input id="td-q" type="search" autocomplete="off" placeholder="e.g. Chase, or KC"></div>
        <div id="td-hits"></div></div>`;
    const o = m && m.overall;
    el.innerHTML = `
      <div class="hero"><div class="eyebrow">${esc(d.season)} season · ${esc(d.label)}</div><h1>Touchdowns${starPill()}</h1>
        <p class="lede">Every player you can bet on to score a rushing or receiving touchdown, his chance if he plays, and how our touchdown picks have done.</p></div>
      ${o ? `<div class="card"><h2>Our touchdown picks, live</h2>${tdMeters(o, "big")}
        <div class="mini">${esc(TD_LEGEND)}</div>
        <button type="button" class="linkbtn" data-goto-record>Every team and week on Record</button></div>` : ""}
      ${restNote(d)}
      ${filter}
      ${cards || `<div class="empty">No touchdown lists this week yet.</div>`}
      ${tdLegend(d.caveats)}`;
    const show = (k) => {
      el.querySelectorAll("[data-tdf]").forEach((b) => b.setAttribute("aria-pressed", String(b.getAttribute("data-tdf") === k)));
      el.querySelectorAll(".tdgame").forEach((c) => { c.hidden = k === "upcoming" && c.getAttribute("data-status") !== "upcoming"; });
    };
    show(upcoming ? "upcoming" : "all");
    el.querySelectorAll("[data-tdf]").forEach((b) => b.addEventListener("click", () => show(b.getAttribute("data-tdf"))));
    starPills();
    wireTdSearch(el, games);
    const go = el.querySelector("[data-goto-record]");
    if (go) go.addEventListener("click", () => document.getElementById("tab-record").click());
  },

  // Every game's same-game tickets, the kinds' meters on top: the confident
  // games' first, then the others the payload drew tickets for (v1's kept
  // ones), in kickoff order; a game with only a reason is one line of the
  // list under them. Each number missing says the payload's reason.
  async parlays() {
    const el = $("view-parlays");
    el.innerHTML = DESK.skeleton(3);
    let d;
    try { d = WEEK || await load("week"); } catch (e) { return fail(el, e, "the week", () => BOOT.parlays()); }
    const s = d.sgp;
    const c = (s && s.caveats) || {};
    const games = (d.games || []).filter((g) => g.tickets || g.tickets_reason || (g.tickets_v1 || []).length);
    const upcoming = games.filter((g) => phase(g) === "upcoming").length;
    const full = games.filter(ticketsDrawn).sort((a, b) => ticketRank(a) - ticketRank(b));
    const brief = games.filter((g) => !ticketsDrawn(g));
    const confident = games.filter(confidentGame).length;
    const when = (g, ph) => `<span class="when">${esc(kickTime(g.kickoff))}</span>${STATUS_WORD[ph] ? `<span class="badge ${ph === "final" ? "" : "live"}">${esc(STATUS_WORD[ph])}</span>` : ""}`;
    const cards = full.map((g) => {
      const ph = phase(g);
      const score = ph === "upcoming" || !g.score ? "" : ` · <span class="num">${esc(g.score.away)}-${esc(g.score.home)}</span>`;
      return `<div class="card sgpgame" data-status="${esc(ph)}">
        <div class="match-top">${when(g, ph)}${s && s.confident != null && confidentGame(g) ? `<span class="tag good">Confident</span>` : ""}</div>
        <h2 style="margin:4px 0 2px">${teamChip(g.away)} <span class="mini">at</span> ${teamChip(g.home)}${score}</h2>
        ${ticketsHtml(g, s)}
      </div>`;
    }).join("");
    const rows = brief.map((g) => {
      const ph = phase(g);
      const t = (g.tickets || []).find((x) => x.pick);
      const pick = t ? [t.pick, t.pick_prob] : [g.pick, g.pick_prob];
      return `<li class="sgpgame" data-status="${esc(ph)}"><span class="who"><b>${esc(g.away)}</b> <span class="mini">at</span> <b>${esc(g.home)}</b>
          <span class="mini nowrap">${esc(kickTime(g.kickoff))}${STATUS_WORD[ph] ? ` · ${esc(STATUS_WORD[ph])}` : ""}</span>
          ${g.tickets_reason ? `<div class="mini">${esc(g.tickets_reason)}</div>` : ""}</span>
        ${pick[0] && pick[1] != null ? `<span class="end nowrap"><span class="mini">pick</span> <b>${esc(pick[0])}</b> <span class="num">${pct(pick[1], 1)}</span></span>` : ""}</li>`;
    }).join("");
    const others = rows ? `<div class="card sgpothers"><h2>No tickets</h2><ul class="list">${rows}</ul></div>` : "";
    const filter = games.length ? `<div class="seg" role="group" aria-label="Show games">${[["upcoming", "Still to play", upcoming], ["all", "All", games.length]]
      .map(([k, label, n]) => `<button type="button" data-sgpf="${k}" aria-pressed="${k === (upcoming ? "upcoming" : "all")}">${label} <span class="num">${n}</span></button>`).join("")}</div>` : "";
    const kinds = s ? sgpOrder(s.kinds) : [];
    const lede = s && s.confident != null
      ? `Same-game tickets only in confident games - the pick's chance ${esc(barPct(s.confident))} or more - from the pick's side and the players the model rates most likely to score: ${
        esc(kinds.map(kindName).join(", "))}, built before kickoff, every leg from that one game. ${esc(confident)} of ${esc(games.length)} games here are confident.`
      : `${kinds.length ? `${esc(kinds.length)} same-game tickets a game - ${esc(kinds.map(kindName).join(", "))} - ` : "Same-game tickets "}built before kickoff from the engine's own chances, every leg from that one game, and how each kind has done.`;
    el.innerHTML = `
      <div class="hero"><div class="eyebrow">${esc(d.season)} season · ${esc(d.label)}</div><h1>Parlays${starPill()}</h1>
        <p class="lede">${lede}</p></div>
      ${c.edge ? `<div class="note warnbox">${esc(c.edge)}</div>` : ""}
      ${c.bias ? `<div class="note warnbox">${esc(c.bias)}</div>` : ""}
      ${restNote(d)}
      ${stakingPanel(s)}
      ${quotesPanel(s)}
      ${filter}
      ${cards}${others}
      ${cards || others ? "" : `<div class="empty">${s ? "No tickets this week yet." : "No tickets in this week's file."}</div>`}
      ${sgpMeters(d)}
      ${c.est ? `<div class="mini">${esc(c.est)}</div>` : ""}
      ${c.est_erratum ? `<div class="mini">${esc(c.est_erratum)}</div>` : ""}
      ${c.exact ? `<div class="mini">${esc(c.exact)}</div>` : ""}
      ${s ? sgpRules(s, ["est", "exact"]) : ""}`;
    starPills();
    const show = (k) => {
      el.querySelectorAll("[data-sgpf]").forEach((b) => b.setAttribute("aria-pressed", String(b.getAttribute("data-sgpf") === k)));
      el.querySelectorAll(".sgpgame").forEach((x) => { x.hidden = k === "upcoming" && x.getAttribute("data-status") !== "upcoming"; });
      el.querySelectorAll(".sgpothers").forEach((x) => { x.hidden = ![...x.querySelectorAll(".sgpgame")].some((r) => !r.hidden); });
    };
    show(upcoming ? "upcoming" : "all");
    el.querySelectorAll("[data-sgpf]").forEach((b) => b.addEventListener("click", () => show(b.getAttribute("data-sgpf"))));
  },

  async teams() {
    const el = $("view-teams");
    el.innerHTML = DESK.skeleton(3);
    let d;
    try { d = await load("teams"); } catch (e) { return fail(el, e, "the teams", () => BOOT.teams()); }
    const teams = d.teams || [];
    // The most valuable player sits under the team chip, so every row is the
    // same height and the table fits a phone.
    const rows = teams.map((t) => {
      const r = t.record || {};
      const mvp = ((t.key_players || {}).offense || [])[0];
      return `<tr><td class="n">${esc(t.rank)}</td>
        <td><span style="display:inline-flex;align-items:center;gap:7px"><button class="teambtn" type="button" data-td-team="${esc(t.team)}" aria-label="${esc(t.name || t.team)}: touchdown picks">${teamChip(t.team)}</button><span class="mini num nowrap">${esc(r.wins ?? 0)}-${esc(r.losses ?? 0)}${r.ties ? `-${esc(r.ties)}` : ""}</span></span>
          <div class="mini mvp">${mvp ? `${esc(mvp.name)} ${esc(mvp.position)}` : "—"}</div></td>
        <td class="n">${num(t.elo, 0)}</td><td class="n">${signed(t.net_epa, 2)}</td></tr>`;
    }).join("");
    // A native picker shows about 114px of text on a phone: the nickname
    // fits, "SF · San Francisco 49ers" does not. Grouped by division.
    const nick = (t) => String(t.name || t.team).split(" ").slice(-1)[0];
    const opt = (t) => `<option value="${esc(t.team)}">${esc(nick(t))}</option>`;
    const divs = [...new Set(teams.map((t) => t.division).filter(Boolean))].sort();
    const options = divs.map((dv) => `<optgroup label="${esc(dv)}">${teams.filter((t) => t.division === dv)
      .sort((x, y) => nick(x).localeCompare(nick(y))).map(opt).join("")}</optgroup>`).join("")
      + teams.filter((t) => !t.division).map(opt).join("");
    try { TREND_WEEK = WEEK || await load("week"); } catch (e) { TREND_WEEK = null; }
    el.innerHTML = `
      <div class="hero"><div class="eyebrow">${esc(d.season)} season</div><h1>Teams</h1>
        <p class="lede">Against the spread, the total and the first touchdown, then ranked by Elo.</p></div>
      <div class="card" id="trends-card"><h2>Against the line</h2><div id="trends-box">${trendsBoard(TREND_WEEK, TREND_MODE)}</div></div>
      <div class="card"><h2>Compare</h2>
        <div class="pickers pair">
          <div class="field b"><label for="cmp-a">First team</label><select id="cmp-a">${options}</select></div>
          <div class="field r"><label for="cmp-b">Second team</label><select id="cmp-b">${options}</select></div>
        </div>
        <div id="cmp-out"></div>
      </div>
      <div class="card"><h2>Power ratings</h2>
        <div class="scroll"><table>
          <thead><tr><th class="n">#</th><th>Team · most valuable</th><th class="n">Elo</th><th class="n">Net EPA</th></tr></thead>
          <tbody>${rows}</tbody></table></div>
        ${fold("Net EPA is expected points added per play on offence minus the same allowed on defence, weighted toward recent games. The name under each team is its most valuable player: the one whose plays added the most expected points this season. Tap a team for its touchdown picks' live record.")}
      </div>`;
    // A team's sheet reads the record's file, fetched the first time one opens.
    let perf = null;
    el.addEventListener("click", async (e) => {
      const btn = e.target.closest("[data-td-team]");
      if (!btn) return;
      try { perf = perf || await load("performance"); } catch (err) { DESK.toast("Could not load the record."); return; }
      if (perf.td_meters) tdTeamSheet(perf.td_meters, btn.getAttribute("data-td-team"));
    });
    const a = $("cmp-a"), b = $("cmp-b");
    if (teams.length > 1) { a.value = teams[0].team; b.value = teams[1].team; }
    const render = () => renderCompare(teams, a.value, b.value, d.elo_scale || {});
    a.addEventListener("change", render);
    b.addEventListener("change", render);
    render();
  },

  async record() {
    const el = $("view-record");
    el.innerHTML = DESK.skeleton(2);
    let d;
    try { d = await load("performance"); } catch (e) { return fail(el, e, "the record", () => BOOT.record()); }
    el.innerHTML = renderRecord(d);
    wireTdRecord(el, d.td_meters);
  },

  async method() {
    const el = $("view-method");
    el.innerHTML = METHOD_HTML;
    // The one result-dependent sentence comes from the week's file.
    let d = null;
    try { d = WEEK || await load("week"); } catch (e) { d = null; }
    const li = el.querySelector("[data-value-off]");
    if (!li) return;
    li.textContent = valueOffSentence(d);
  },
};

// ---------------------------------------------------------------- teams

// Elo alone, on a neutral field: the transparent number anyone can check.
// It is NOT the model's pick, which also reads quarterbacks, efficiency,
// rest and the market.
function eloChance(a, b) { return 1 / (1 + Math.pow(10, -(a - b) / 400)); }

const TAPE = [
  ["Record", (t) => { const r = t.record || {}; return `${r.wins ?? 0}-${r.losses ?? 0}${r.ties ? `-${r.ties}` : ""}`; }, null, (v) => v],
  ["Elo", (t) => t.elo, "high", (v) => num(v, 0)],
  ["Net EPA/play", (t) => t.net_epa, "high", (v) => signed(v, 3)],
  ["Offence EPA/play", (t) => t.off_epa, "high", (v) => signed(v, 3)],
  ["Defence EPA/play allowed", (t) => t.def_epa, "low", (v) => signed(v, 3)],
  ["Points scored", (t) => t.points_for, "high", (v) => num(v, 1)],
  ["Points allowed", (t) => t.points_against, "low", (v) => num(v, 1)],
  ["Quarterback", (t) => (t.qb ? { name: t.qb, starts: t.qb_starts } : null), null,
    (v) => (v ? `${esc(v.name)}${v.starts != null ? `<div class="mini">${esc(v.starts)} starts</div>` : ""}` : "—"), true],
  ["QB EPA/dropback", (t) => t.qb_rating, "high", (v) => signed(v, 3)],
];

// A team's last five as circles alone, under its badge: the record has its
// own row, and both will not fit half a phone's width.
function lastFive(t, align) {
  const dots = (t.last5 || []).map((b) =>
    `<span class="res ${RESULT_CLASS[b.result] || "t"}" title="${esc(gameTip(b))}" aria-hidden="true">${esc(b.code)}</span>`).join("");
  return dots ? `<div class="last5" style="margin-top:6px;justify-content:${align}">${dots}</div>${saidFive(t.last5)}` : "";
}

function renderCompare(teams, codeA, codeB, scale) {
  const out = $("cmp-out");
  const A = teams.find((t) => t.team === codeA), B = teams.find((t) => t.team === codeB);
  if (!A || !B) { out.innerHTML = ""; return; }
  if (A.team === B.team) { out.innerHTML = `<div class="mini">Pick two different teams.</div>`; return; }
  // The better value is tinted in its side's colour: the first team is the
  // blue field on the left.
  const rows = TAPE.map(([lab, get, better, fmt, html]) => {
    const va = get(A), vb = get(B);
    let wa = "", wb = "";
    if (better && va != null && vb != null && va !== vb) {
      const aWins = better === "high" ? va > vb : va < vb;
      wa = aWins ? " win b" : ""; wb = aWins ? "" : " win r";
    }
    const n = html ? "" : " num";
    const show = (v) => (html ? fmt(v) : esc(fmt(v)));
    return `<div class="l${n}${wa}">${show(va)}</div><div class="lab">${esc(lab)}</div><div class="r2${n}${wb}">${show(vb)}</div>`;
  }).join("");
  const p = A.elo != null && B.elo != null ? eloChance(A.elo, B.elo) : null;
  const pts = p == null ? null : (A.elo - B.elo) * (scale.points_per_elo || 0.04);
  out.innerHTML = `
    ${p == null ? `<div class="probbar none"><i style="flex:1"></i></div>`
      : `<div class="probbar" style="margin:4px 0 2px" role="img" aria-label="Elo alone: ${esc(A.team)} ${pct(p)}, ${esc(B.team)} ${pct(1 - p)}"><i class="b" style="flex:${p}"></i><i class="r" style="flex:${1 - p}"></i></div>`}
    <div class="tape-head"><div class="l">${teamChip(A.team)}<div class="mini">${esc(A.division || "")}</div>${lastFive(A, "flex-end")}</div>
      <div class="r2">${teamChip(B.team)}<div class="mini">${esc(B.division || "")}</div>${lastFive(B, "flex-start")}</div></div>
    <div class="tape">${rows}</div>
    <div class="note">On a neutral field, Elo alone gives <b>${esc(A.team)} ${pct(p)}</b>
      (${pts == null ? "—" : pts >= 0 ? `${esc(A.team)} by ${pts.toFixed(1)}` : `${esc(B.team)} by ${(-pts).toFixed(1)}`}).
      Home field is worth about ${num((scale.hfa || 0) * (scale.points_per_elo || 0.04), 1)} points more.
      This is the Elo rating only - not the model's pick, which also reads quarterbacks, efficiency, rest and the market.</div>
    ${DESK.sub("Most valuable players", (keyPlayers(A.team, A.key_players) + keyPlayers(B.team, B.key_players))
      && `<div class="two">${keyPlayers(A.team, A.key_players)}${keyPlayers(B.team, B.key_players)}</div>`)}
    ${A.td_meters || B.td_meters ? `<div class="two" style="margin-top:10px">${[A, B].map((t) =>
      `<div class="panel"><div class="eyebrow">${esc(t.team)} · touchdown picks, live</div>${tdMeters(t.td_meters)}</div>`).join("")}</div>
      <div class="mini">${esc(TD_LEGEND)} Record has every team and its players.</div>` : ""}`;
}

// ---------------------------------------------------------------- record

function roiCell(r) {
  if (!r || r.roi == null) return `<td class="n">—</td>`;
  return `<td class="n ${r.roi >= 0 ? "gain" : "loss"}">${signed(r.roi * 100, 1)}%<span class="mini">${esc(r.bets)} bets</span></td>`;
}

// A1-19: the pick against the closing market on the same games, the reading
// ("a tie" when the interval holds zero) chosen by the engine's code.
function vsMarketLine(r, period) {
  const v = r && r.vs_market;
  if (!v || v.word == null || v.lo == null || v.hi == null) return "";
  const sgn = (x) => (x > 0 ? "+" : x < 0 ? "−" : "") + Math.abs(x).toFixed(4);
  const side = r.same_side_as_market != null ? ` It backed the market's favourite in ${pct(r.same_side_as_market, 0)} of them.` : "";
  return `<div class="mini">Pick against the closing market, ${esc(period)}: ${esc(v.word)}. Log loss ${sgn(v.diff)} per game
    (${pct(v.level, 0)} interval ${sgn(v.lo)} to ${sgn(v.hi)}, clustered by week; ${esc(v.games)} games).${side}</div>`;
}

function seasonChart(rows) {
  if (!rows || rows.length < 2) return "";
  const W = 640, H = 220, L = 64, R = 12, T = 14, B = 38;
  const lo = 0.5, hi = 0.8;
  const x = (i) => L + (i * (W - L - R)) / (rows.length - 1);
  const y = (v) => T + (1 - (Math.min(hi, Math.max(lo, v)) - lo) / (hi - lo)) * (H - T - B);
  const path = (key) => rows.map((r, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(r[key]).toFixed(1)}`).join("");
  const grid = [0.5, 0.6, 0.7, 0.8].map((v) =>
    `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" stroke="var(--line-soft)"/>
     <text x="${L - 6}" y="${y(v) + 6}" font-size="17" text-anchor="end" fill="var(--ink-3)">${Math.round(v * 100)}%</text>`).join("");
  // The last label ends at the edge rather than centring past it.
  const last = rows.length - 1;
  const labels = rows.map((r, i) => (i === last || (i % 3 === 0 && last - i >= 2))
    ? `<text x="${x(i)}" y="${H - 8}" font-size="17" text-anchor="${i === last ? "end" : i === 0 ? "start" : "middle"}" fill="var(--ink-3)">${esc(String(r.season))}</text>` : "").join("");
  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Accuracy by season, model blend against the market favourite">
    ${grid}${labels}
    <path d="${path("market_accuracy")}" fill="none" stroke="var(--ink-3)" stroke-width="3" stroke-dasharray="4 3"/>
    <path d="${path("accuracy")}" fill="none" stroke="var(--blue)" stroke-width="3.6" stroke-linejoin="round"/>
  </svg>
  <div class="legend"><span><i style="background:var(--blue)"></i>Pick (blend)</span>
    <span><i style="background:var(--ink-3)"></i>Market favourite</span></div>`;
}

// A filled ring for one share: how much of the circle the hit rate covers.
function ring(share, colour = "var(--gain)") {
  if (share == null) return "";
  const r = 32, c = 2 * Math.PI * r, on = Math.max(0, Math.min(1, share)) * c;
  return `<svg class="ring" viewBox="0 0 76 76" aria-hidden="true">
    <circle cx="38" cy="38" r="${r}" fill="none" stroke="var(--line)" stroke-width="8"/>
    <circle cx="38" cy="38" r="${r}" fill="none" stroke="${colour}" stroke-width="8" stroke-linecap="round"
      stroke-dasharray="${on.toFixed(1)} ${c.toFixed(1)}" transform="rotate(-90 38 38)"/></svg>`;
}

function renderRecord(d) {
  const b = d.backtest || {};
  // The two periods are the file's own; an older file without "periods"
  // has them as its table keys ("2006-2015"), earliest first.
  const keys = [...new Set(JSON.stringify(b).match(/"\d{4}-\d{4}"/g) || [])].map((k) => k.slice(1, -1)).sort();
  const per = b.periods;
  const dev = per ? `${per.dev[0]}-${per.dev[1]}` : keys[0] || "earlier period";
  const conf = per ? `${per.confirm[0]}-${per.confirm[1]}` : keys[keys.length - 1] || "later period";
  const t = d.track_record || {};
  const W = b.winner || {};
  // The measured answer leads: how often the pick was right over a decade
  // of games it had not seen, beside the betting favourite. The live record
  // is a small sample and says so.
  const bl = (W.blend || {})[conf] || {};
  const tiles = `
    <div class="tiles">
      <div class="tile hero-tile">${ring(bl.accuracy)}
        <div><div class="k">Picks right, ${esc(conf)}</div><div class="v">${pct(bl.accuracy, 1)}</div>
        <div class="s">of ${bl.games == null ? "—" : bl.games.toLocaleString()} games, each season predicted only from the ones before · betting favourite ${pct(bl.market_accuracy, 1)}</div></div></div>
      <div class="tile"><div class="k">Live so far</div><div class="v">${t.graded ? `${esc(t.correct)}-${esc(t.graded - t.correct)}` : "—"}</div>
        <div class="s">${t.graded ? `${pct(t.accuracy, 1)} · ${esc(t.pending ?? 0)} still to play · logged before kickoff, a small sample` : "no graded picks yet"}</div></div>
      <div class="tile"><div class="k">Against the spread</div><div class="v">${esc((t.ats || {}).correct ?? 0)}-${esc(((t.ats || {}).picks ?? 0) - ((t.ats || {}).correct ?? 0))}</div>
        <div class="s">model's side, live</div></div>
      <div class="tile"><div class="k">Over / under</div><div class="v">${esc((t.totals || {}).correct ?? 0)}-${esc(((t.totals || {}).picks ?? 0) - ((t.totals || {}).correct ?? 0))}</div>
        <div class="s">model's side of the total, live</div></div>
      <div class="tile"><div class="k">Touchdowns</div><div class="v">${esc((t.td || {}).scored ?? 0)}/${esc((t.td || {}).picks ?? 0)}</div>
        <div class="s">touchdown picks that scored</div></div>
    </div>`;
  // G1-16: the live picks beside the market's own on the same games.
  const vsHtml = DESK.vsMarket(t.vs_market, "games", "weeks");
  const vsCard = vsHtml ? `<div class="card"><h2>Live: ours and the market's</h2>${vsHtml}</div>` : "";
  // F1-14: the quarterback logged before kickoff against the one who started.
  const qc = t.qb_check;
  const qbCard = qc && qc.team_games ? `<div class="card"><h2>Starting quarterback</h2>
    <div class="mini">The quarterback a pick was last logged with did not start in ${esc(qc.wrong)} of ${esc(qc.team_games)}
      team-games (${pct(qc.share, 1)}).${qc.no_logged_id ? ` ${esc(qc.no_logged_id)} more had no quarterback id logged.` : ""}</div>
    ${(qc.games || []).length ? fold(`${(qc.games || []).map((g) => `${g.team}: logged ${g.logged}, ${g.started} started`).join("; ")}.`) : ""}</div>` : "";
  const liveNote = t.graded ? "" : `<div class="note">No graded picks yet: the live record starts with the first games
    picked before kickoff, and grows every week. The tables below are the walk-forward backtest.</div>`;

  const wrow = (key, label) => {
    const r = W[key] || {};
    const a = r[dev] || {}, c = r[conf] || {};
    return `<tr><td>${esc(label)}</td><td class="n">${pct(a.accuracy, 1)}</td><td class="n">${pct(c.accuracy, 1)}</td>
      <td class="n">${num(c.log_loss, 4)}</td></tr>`;
  };
  const mkt = (W.blend || {})[conf] || {}, mktDev = (W.blend || {})[dev] || {};
  const winners = `<div class="card"><h2>Picking winners</h2>
    <div class="scroll"><table><thead><tr><th></th><th class="n">${esc(dev)}</th><th class="n">${esc(conf)}</th><th class="n">Log loss</th></tr></thead>
    <tbody>${wrow("elo", "Elo alone")}${wrow("model", "Model alone")}${wrow("blend", "Pick (blend)")}
    <tr><td>Market favourite</td><td class="n">${pct(mktDev.market_accuracy, 1)}</td><td class="n">${pct(mkt.market_accuracy, 1)}</td>
      <td class="n">${num(mkt.market_log_loss, 4)}</td></tr></tbody></table></div>
    ${vsMarketLine((W.blend || {})[conf], conf)}
    ${seasonChart(b.by_season)}
    ${fold(`Every season predicted by models fitted only on the seasons before it. ${dev} is where choices were made; ${conf} was left untouched to judge them. Lower log loss is better; 0.693 is a coin toss.${
      t.log_loss != null ? ` Live so far: ${num(t.log_loss, 3)} over ${t.graded} games.` : ""}`)}</div>`;

  const tiers = (b.tiers || {})[conf] || {};
  const tierRows = ["STRONG", "SOLID", "LEAN", "TOSS-UP"].map((k) => {
    const r = tiers[k] || {};
    // A1-19: the hit rate's interval under it, when the backtest has one.
    const band = r.lo != null && r.hi != null ? `<div class="band-ci">${pct(r.lo, 0)}–${pct(r.hi, 0)}</div>` : "";
    return `<tr><td><span class="tag ${TIER_TONE[k] || "flat"}">${esc(k)}</span></td><td class="n">${esc(r.picks ?? "—")}</td><td class="n">${pct(r.hit_rate, 1)}${band}</td><td class="n">${pct(r.mean_prob, 1)}</td></tr>`;
  }).join("");
  const tierLevel = Object.values(tiers).map((r) => r && r.level).find((x) => x != null);
  const tierCard = `<div class="card"><h2>Confidence bands</h2>
    <div class="scroll"><table><thead><tr><th>Band</th><th class="n">Picks</th><th class="n">Won</th><th class="n">Said</th></tr></thead>
    <tbody>${tierRows}</tbody></table></div>
    <div class="mini">${esc(conf)}. "Said" is the average probability the pick was given; "won" is how often it won${
      tierLevel != null ? `, with its ${pct(tierLevel, 0)} interval under it` : ""}.
      Close together means the percentages can be taken at face value.</div></div>`;

  const v = b.value || {};
  const vrows = Object.entries(v.edges || {}).map(([edge, r]) =>
    `<tr><td class="n">${pct(Number(edge))}</td>${roiCell(r[dev])}${roiCell(r[conf])}</tr>`).join("");
  // The specialist cards fold to a title and what each found; the table is
  // one tap away. A takeaway whose inputs are missing is left out.
  // The takeaway is worded from the table itself: "lost money at every
  // edge" only when every later-period return is below zero.
  const later = Object.values(v.edges || {}).map((r) => (r || {})[conf]).filter((x) => x && x.roi != null);
  const valueCard = DESK.cardFold("Betting the disagreements", v.enabled_at == null
      ? (later.length && later.every((x) => x.roi < 0)
        ? "It lost money in the later period at every edge, so no game is ever labelled a bet."
        : "No edge made money in both periods, so no game is ever labelled a bet.")
      : `Profitable in both periods from a ${esc(pct(v.enabled_at))} edge.`,
    `<div class="scroll"><table><thead><tr><th class="n">Edge</th><th class="n">${esc(dev)}</th><th class="n">${esc(conf)}</th></tr></thead>
    <tbody>${vrows}</tbody></table></div>
    <div class="mini">One unit at the closing moneyline on every side the model alone rated at least this far above
      the market with the bookmaker's cut removed (return per bet, bets beside).</div>`);

  const lineRows = (rep) => Object.entries(((rep || {})[conf]) || {}).sort(([a], [b2]) => parseFloat(a) - parseFloat(b2)).map(([edge, r]) => {
    const a = ((rep || {})[dev] || {})[edge] || {};
    return `<tr><td class="n">${esc(edge)}+</td><td class="n">${pct(a.hit_rate, 1)}<span class="mini">${esc(a.bets ?? "")} bets</span></td>
      <td class="n">${pct(r.hit_rate, 1)}<span class="mini">${esc(r.bets ?? "")} bets</span></td></tr>`;
  }).join("");
  const s0 = (((b.spread || {})[conf]) || {})["0"], t0 = (((b.total || {})[conf]) || {})["0"];
  const linesCard = DESK.cardFold("Spread and total", s0 && t0
      ? `Taking the model's side won ${pct(s0.hit_rate, 1)} against the spread and ${pct(t0.hit_rate, 1)} on totals in ${esc(conf)}; at ${esc(odds(-110))} it takes 52.4%.` : "",
    `<div class="eyebrow">Model side against the closing spread</div>
    <div class="scroll"><table><thead><tr><th class="n">Gap (pts)</th><th class="n">${esc(dev)}</th><th class="n">${esc(conf)}</th></tr></thead>
    <tbody>${lineRows(b.spread)}</tbody></table></div>
    <div class="eyebrow">Model side against the closing total</div>
    <div class="scroll"><table><thead><tr><th class="n">Gap (pts)</th><th class="n">${esc(dev)}</th><th class="n">${esc(conf)}</th></tr></thead>
    <tbody>${lineRows(b.total)}</tbody></table></div>
    <div class="mini">Pushes left out. At ${esc(odds(-110))} on both sides it takes 52.4% to break even.</div>`);

  const cal = (b.calibration || []).map((r) =>
    `<tr><td class="n">${pct(r.lo)}-${pct(r.hi)}</td><td class="n">${esc(r.games)}</td><td class="n">${pct(r.predicted, 1)}</td><td class="n">${pct(r.observed, 1)}</td></tr>`).join("");
  const td = d.td || {};
  const tdPeriods = Object.keys(td).filter((k) => /^20/.test(k));
  const tdRows = tdPeriods.map((k) => {
    const r = td[k] || {}, top = ((r.top_pick || {})[td.model]) || {}, t3 = r.top3 || {};
    return `<tr><td class="nowrap">${esc(k.replace(/^(\d{4})-\d\d(\d\d)$/, "$1–$2"))}</td><td class="n">${pct(top.hit_rate, 1)}<span class="mini">said ${pct(top.mean_prob, 1)}</span></td>
      <td class="n">${pct(t3.any_hit_rate ?? t3.any_scored, 1)}</td><td class="n">${num((r.log_loss || {})[td.model], 3)}<span class="mini">base ${num((r.log_loss || {}).base, 3)}</span></td></tr>`;
  }).join("");
  const tdCal = ((td[tdPeriods[tdPeriods.length - 1]] || {}).calibration || []).map((b) =>
    `<tr><td class="n">${pct(b.lo)}-${pct(b.hi)}</td><td class="n">${esc(b.rows)}</td><td class="n">${pct(b.predicted, 1)}</td><td class="n">${pct(b.observed, 1)}</td></tr>`).join("");
  const lp = tdPeriods[tdPeriods.length - 1];
  const tdTop = (((td[lp] || {}).top_pick) || {})[td.model] || {};
  const tdCard = tdRows ? DESK.cardFold("Touchdown scorers", tdTop.hit_rate != null
      ? `Each team's most likely scorer scored ${pct(tdTop.hit_rate, 1)} of the time in ${esc(lp)} (it said ${pct(tdTop.mean_prob, 1)}).` : "",
    `<div class="scroll"><table><thead><tr><th>Period</th><th class="n">Top pick</th><th class="n">Any of top 3</th><th class="n">Log loss</th></tr></thead>
    <tbody>${tdRows}</tbody></table></div>
    <div class="mini">"Top pick" is each team's most likely scorer in each game; "any of top 3" is how often at least one of
      the three shown scored. Lower log loss is better; "base" is guessing each position's average rate.</div>
    ${tdCal ? `<div class="scroll"><table><thead><tr><th class="n">Said</th><th class="n">Players</th><th class="n">Avg said</th><th class="n">Scored</th></tr></thead><tbody>${tdCal}</tbody></table></div>` : ""}
    ${tdGroups(td, lp)}
    ${(t.td || {}).picks ? `<div class="mini">Live: ${esc(t.td.scored)} of ${esc(t.td.picks)} touchdown picks scored.</div>` : ""}`) : "";
  const props = d.props || {};
  const propPeriods = Object.keys(props).filter((k) => /^20/.test(k));
  const STAT_WORD = { pass: "Passing", rush: "Rushing", rec: "Receiving" };
  const propRows = propPeriods.map((k) => `<tr class="grp"><td colspan="4">${esc(k)}</td></tr>` + ["pass", "rush", "rec"].map((stat) => {
    const r = (props[k] || {})[stat] || {}, mae = r.mae || {}, over = r.over || {}, m = (props.model || {})[stat];
    return `<tr><td>${esc(STAT_WORD[stat])}</td>
      <td class="n">${num(mae[m], 1)}</td><td class="n">${num(mae.mean, 1)}</td><td class="n">${pct(over[m], 1)}</td></tr>`;
  }).join("")).join("");
  const pl = propPeriods[propPeriods.length - 1];
  const miss = (stat) => { const r = ((props[pl] || {})[stat]) || {}; return (r.mae || {})[(props.model || {})[stat]]; };
  const [mp, mr, mc] = ["pass", "rush", "rec"].map(miss);
  const propCard = propRows ? DESK.cardFold("Yardage projections", mp != null && mr != null && mc != null
      ? `Off by ${num(mp, 0)} passing, ${num(mr, 0)} rushing and ${num(mc, 0)} receiving yards on average in ${esc(pl)}.` : "",
    `<div class="scroll"><table><thead><tr><th>Stat</th><th class="n">Off by</th><th class="n">Own avg off by</th><th class="n">Went over</th></tr></thead>
    <tbody>${propRows}</tbody></table></div>
    <div class="mini">"Off by" is the average miss in yards; "own avg" is the miss from simply using the player's
      recent average. A middle projection should be beaten about half the time.</div>
    ${(t.yards || {}).picks ? `<div class="mini">Live: ${esc(t.yards.over)} of ${esc(t.yards.picks)} projected leaders went over.</div>` : ""}`) : "";
  const calCard = cal ? DESK.cardFold("Calibration", `${esc(conf)}: the chance the pick gave the home side, against how often the home side won.`,
    `<div class="scroll"><table><thead><tr><th class="n">Home win %</th><th class="n">Games</th><th class="n">Said</th><th class="n">Happened</th></tr></thead>
    <tbody>${cal}</tbody></table></div>`) : "";

  const tdLive = tdRecordCard(d.td_meters, (d.caveats || {}).td_meters);
  const tdBooks = tdBooksCard(d.td_vs_books);
  const weeks = (t.by_week || []).slice(-8).reverse().map((w) =>
    `<li><span><b>${esc(w.season)} week ${esc(w.week)}</b></span>
      <span class="num ${w.correct / w.picks >= 0.5 ? "good" : "warn"}">${esc(w.correct)}-${esc(w.picks - w.correct)}</span></li>`).join("");
  const weekCard = weeks ? `<div class="card"><h2>Live, week by week</h2><ul class="rank">${weeks}</ul>
    <div class="mini">Picks logged before each kickoff, graded against the final score.</div></div>` : "";

  return `<div class="hero"><div class="eyebrow">Measured, not claimed</div><h1>Track record</h1>
      <p class="lede">Live picks are graded against final scores; the backtest replays every season since ${esc(per.dev[0])}.</p></div>
    ${tiles}${DESK.expectedRange(t.expected_range)}${liveNote}${vsCard}${qbCard}${winners}${tierCard}${weekCard}${tdLive}${tdBooks}${valueCard}${linesCard}${tdCard}${propCard}${calCard}`;
}

// Which players carry a chance: each usage group, what the model said and
// what happened in the later period, and whether that earns it a number.
const GROUP_WORD = { "no history": "No NFL game", "under 0.5": "Under 0.5", "0.5-1": "0.5 to 1", "1-3": "1 to 3", "3+": "3 or more" };
function tdGroups(td, period) {
  const g = td.by_usage || {}, rows = g[period] || {};
  const before = Object.keys(g).find((k) => /^20/.test(k) && k !== period);
  const early = (before && g[before]) || {};
  const then = (k, key) => early[k] && early[k][key] != null ? `<span class="mini">${pct(early[k][key], 1)}</span>` : "";
  const names = Object.keys(GROUP_WORD).filter((k) => rows[k]);
  if (!names.length) return "";
  const tr = names.map((k) => {
    const r = rows[k], ok = (g.ships || {})[k];
    return `<tr><td>${esc(GROUP_WORD[k])}<span class="mini" style="display:block">${esc((r.rows || 0).toLocaleString())} player-games</span></td>
      <td class="n">${pct(r.predicted, 1)}${then(k, "predicted")}</td><td class="n">${pct(r.observed, 1)}${then(k, "observed")}</td>
      <td class="n">${ok ? `<span class="tag good">Shown</span>` : `<span class="tag flat">Dash</span>`}</td></tr>`;
  }).join("");
  return `<div class="eyebrow" style="margin-top:6px">Which players get a chance</div>
    <div class="scroll"><table class="tight"><thead><tr><th>Carries + targets</th><th class="n">Said</th><th class="n">Scored</th><th class="n">Chance</th></tr></thead><tbody>${tr}</tbody></table></div>
    <div class="mini">Weighted carries plus targets a game before kickoff, ${esc(period)}${before ? ` (small figures: ${esc(before)})` : ""}. A group's chance is shown only when measured as good enough: ${esc(g.rule || "well calibrated in both periods")}.
      The rest are listed with a dash: you can still back them, but the model's number for them is not good enough to print.</div>`;
}

// The touchdown picks' live record: both meters overall, week by week, and
// for every team - a team opens to its players.
const TD_SORTS = [["sample", "Games"], ["top3", "Top 3"], ["rest", "Not top 3"], ["team", "A-Z"]];
function tdTeamRows(teams, by) {
  const rate = (m) => (m && m.n ? m.rate : -1);
  const sorted = [...(teams || [])].sort((a, b) =>
    by === "team" ? a.team.localeCompare(b.team)
      : by === "top3" ? rate(b.top3) - rate(a.top3) || b.top3.n - a.top3.n
      : by === "rest" ? rate(b.rest) - rate(a.rest) || b.rest.n - a.rest.n
      : (b.top3.n + b.rest.n) - (a.top3.n + a.rest.n) || a.team.localeCompare(b.team));
  const cell = (m, key) => !m || !m.n ? `<td class="n">—</td>`
    : `<td class="n"><b>${pct(m.rate)}</b><span class="mini">${esc(m[key])} of ${esc(m.n)}</span>
        <span class="bar" aria-hidden="true"><i style="width:${Math.round(m.rate * 100)}%"></i></span></td>`;
  return sorted.map((t) => `<tr><td><button class="teambtn" type="button" data-td-team="${esc(t.team)}" aria-label="${esc(t.name || t.team)}: players">${teamChip(t.team)}</button></td>
    ${cell(t.top3, "scored")}${cell(t.rest, "no_td")}</tr>`).join("");
}

// Our touchdown chance against the books' anytime-TD price, both logged
// before kickoff (nfl_export.td_vs_books): how often each group scored,
// what we said, what the price said and the flat-stake return, est.
const TD_BOOKS_ROWS = [["top3", "Our top 3"], ["all", "Every priced player"], ["above_book", "Ours above the books'"]];
function tdBooksCard(b) {
  if (!b || !b.groups) return "";
  const weeks = b.weeks || [];
  const span = weeks.length
    ? `${esc(weeks[0].season)} week ${esc(weeks[0].week)}${weeks.length > 1 ? ` to week ${esc(weeks[weeks.length - 1].week)}` : ""} (${esc(weeks.length)} week${weeks.length === 1 ? "" : "s"})`
    : "";
  const ret = (x) => (x == null ? "—" : `${signed(x * 100)}%`);
  const rows = TD_BOOKS_ROWS.map(([k, label]) => {
    const g = b.groups[k] || {};
    if (!g.n) return `<tr><td>${label}</td><td class="n" colspan="5"><span class="mini">none graded yet</span></td></tr>`;
    const iv = g.roi_low == null ? `<span class="mini">no interval: one game</span>`
      : `<span class="mini">${ret(g.roi_low)} to ${ret(g.roi_high)}</span>`;
    return `<tr><td>${label}<span class="mini" style="display:block">${esc(g.n)} picks, ${esc(g.games)} games</span></td>
      <td class="n">${pct(g.rate)}<span class="mini">${esc(g.scored)} scored</span></td>
      <td class="n">${pct(g.ours)}</td><td class="n">${pct(g.books)}</td>
      <td class="n"><b class="num">${ret(g.roi)}</b>${EST}${iv}</td></tr>`;
  }).join("");
  const none = TD_BOOKS_ROWS.every(([k]) => !(b.groups[k] || {}).n);
  return `<div class="card" id="td-books"><h2>Touchdown picks against the books</h2>
    ${none ? `<div class="mini">No graded touchdown pick with a price yet.</div>` : `
    ${span ? `<div class="mini">Logged before kickoff, ${span}.</div>` : ""}
    <div class="scroll"><table class="tight"><thead><tr><th>Picks</th><th class="n">Scored</th><th class="n">We said</th><th class="n">Books said</th><th class="n">Return</th></tr></thead>
      <tbody>${rows}</tbody></table></div>`}
    ${fold(b.definition)}
  </div>`;
}

function tdRecordCard(m, definition) {
  if (!m || !m.overall) return "";
  const o = m.overall;
  if (!o.top3.n && !o.rest.n) return `<div class="card"><h2>Touchdown picks, live</h2>
    <div class="mini">No graded touchdown picks yet.</div></div>`;
  const snapsWeeks = (m.by_week || []).filter((w) => (w.rest_from || []).includes("snaps"));
  // A week can mix games logged with the whole list and games logged with
  // only the top 3 (re-logged before kickoff once the list was): say which.
  const wk = (m.by_week || []).slice().reverse().map((w) => {
    const from = w.rest_from || [];
    const rebuilt = !from.includes("snaps") ? ""
      : ` <span class="mini">· not top 3 ${from.includes("list") ? "rebuilt from snaps in some games" : "rebuilt from snaps"}<sup>*</sup></span>`;
    return `<li class="tdp"><span class="who"><b>${esc(w.season)} week ${esc(w.week)}</b>${rebuilt}</span>${tdMeters(w)}</li>`;
  }).join("");
  const sorts = `<div class="seg" role="group" aria-label="Order teams by">${TD_SORTS.map(([k, label]) =>
    `<button type="button" data-td-sort="${k}" aria-pressed="${k === "sample"}">${label}</button>`).join("")}</div>`;
  return `<div class="card" id="td-live"><h2>Touchdown picks, live</h2>
    ${tdMeters(o, "big")}
    <div class="mini">${esc(TD_LEGEND)}</div>
    <div class="eyebrow" style="margin-top:6px">Every team</div>
    ${sorts}
    <div class="scroll"><table class="tdteams"><thead><tr><th>Team</th><th class="n">Top 3 → scored</th><th class="n">Not top 3 → no TD</th></tr></thead>
      <tbody data-td-rows>${tdTeamRows(m.teams, "sample")}</tbody></table></div>
    <div class="mini">Tap a team for its players.</div>
    ${DESK.sub("Week by week", `<ul class="list">${wk}</ul>
      ${snapsWeeks.length ? `<div class="mini"><sup>*</sup> Games logged with only our top 3, before the whole list was: "not top 3" is rebuilt from the snap counts - every other player of the team who took an offensive snap at QB, RB, FB, WR or TE, his touchdowns from the box score.</div>` : ""}`)}
    ${fold(definition)}
    ${m.pending ? `<div class="mini">${esc(m.pending)} team-games wait for their snap counts before "not top 3" counts them.</div>` : ""}
  </div>`;
}

// A team's sheet: its two meters, then every player we have a record for -
// his games for this team only, so the players add up to the team (a player
// who moved teams carries by_team; one who did not, just his team).
function tdTeamSheet(m, code) {
  const t = (m.teams || []).find((x) => x.team === code);
  const players = (m.players || [])
    .map((p) => (p.by_team ? (p.by_team[code] ? { ...p, ...p.by_team[code], moved: true } : null) : p.team === code ? p : null))
    .filter(Boolean)
    .sort((a, b) => b.top3.n - a.top3.n || b.rest.n - a.rest.n || String(a.name).localeCompare(String(b.name)));
  const items = players.map((p) => {
    const other = p.moved ? Object.keys(p.by_team).filter((k) => k !== code) : [];
    const note = other.length ? `<div class="mini">His games for ${esc(code)}; also counted for ${other.map(esc).join(", ")}</div>` : "";
    return `<li class="tdp"><span class="who"><b>${esc(p.name)}</b> <span class="mini">${esc(p.position || "")}</span>${note}</span>${tdMeters(p)}</li>`;
  }).join("");
  DESK.sheet(`<h2>${teamChip(code)} ${esc((t && t.name) || code)}</h2>
    <div class="eyebrow" style="margin:12px 0 6px">Touchdown picks, live</div>
    ${tdMeters(t || null, "big")}
    <div class="eyebrow" style="margin:14px 0 2px">Players · ${players.length}</div>
    ${items ? `<ul class="list">${items}</ul>` : `<div class="mini">No graded games yet.</div>`}
    <p class="mini">${esc(TD_LEGEND)}</p>`);
}

function wireTdRecord(el, m) {
  if (!m) return;
  el.querySelectorAll("[data-td-sort]").forEach((b) => b.addEventListener("click", () => {
    el.querySelectorAll("[data-td-sort]").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    el.querySelector("[data-td-rows]").innerHTML = tdTeamRows(m.teams, b.getAttribute("data-td-sort"));
  }));
  el.addEventListener("click", (e) => {
    const b = e.target.closest("[data-td-team]");
    if (b) tdTeamSheet(m, b.getAttribute("data-td-team"));
  });
}

// ---------------------------------------------------------------- method

// One legend for every chip and term, on the Method tab and in the week's
// "Reading the week" fold. Band rates come from the data when it has them,
// never hand-copied.
function legend(tiers) {
  const rate = (k) => pct(((tiers || {})[k] || {}).hit_rate);
  return `<dl class="gloss">
    <dt><b class="num">59%</b></dt><dd>Each team's chance: the model blended with the market, or the model alone when there is no price.</dd>
    <dt><span class="pickline"><span class="pick">${icon("check")}CHI<span class="odds num">−157</span></span></span></dt>
      <dd>The pick and its price. −150 means stake 150 to win 100; +120 means stake 100 to win 120.</dd>
    <dt><span class="tag good">SOLID</span></dt><dd>How sure the pick is${tiers
      ? `; picks in each band won STRONG ${rate("STRONG")}, SOLID ${rate("SOLID")}, LEAN ${rate("LEAN")}, TOSS-UP ${rate("TOSS-UP")} of backtest games`
      : "; Record shows how often each band has won"}.</dd>
    <dt><span class="tag warn">NE QB Questionable</span></dt><dd>The starting quarterback is uncertain or replaced.</dd>
    <dt><span class="tag bad">top player Out</span></dt><dd>A key player is out. The pick does not read it; his teammates' touchdown chances and yards count him when the injury report lists him Out or Doubtful.</dd>
    <dt><span class="last5"><span class="res w">7</span><span class="res l">3</span></span></dt><dd>The last five games, newest first; the number is the margin.</dd>
    <dt><b>Elo</b></dt><dd>A rating that moves after every game by how surprising the result was.</dd>
    <dt><b>EPA</b></dt><dd>Expected points added per play: what a play was worth above an average one.</dd>
    <dt><b>Against the spread</b></dt><dd>Whether the side covered the bookmaker's handicap.</dd>
    <dt><b>Log loss</b></dt><dd>How far the chances were from what happened; lower is better, 0.693 is a coin toss.</dd>
    <dt><b>Top 3 → scored</b></dt><dd>Of the games a player was in our three most likely touchdown scorers and played, how many he scored in.</dd>
    <dt><b>Not top 3 → no TD</b></dt><dd>Of the games he played outside that top 3, how many he did not score in. Both from the live record; a dash means no such game yet.</dd>
  </dl>`;
}

const METHOD_HTML = `
  <div class="hero"><div class="eyebrow">What this is</div><h1>How it works</h1></div>
  <div class="card"><h2>Reading a pick</h2>${legend(null)}</div>
  <div class="card"><h2>Three numbers, one pick</h2>
    <ul class="plain">
      <li><b>Elo</b> - every team's rating moves after each game by how surprising the result was,
        more for a blowout, and is pulled part-way back to average every offseason.</li>
      <li><b>The model</b> - a logistic regression on Elo, offensive and defensive efficiency
        (expected points added per play, weighted toward recent games), the starting quarterback's own
        efficiency per dropback, rest, bye weeks, short weeks, travel across time zones, division games
        and neutral sites.</li>
      <li><b>The pick</b> - the model blended with the betting market's no-vig moneyline and its spread,
        with the weights learned from how they did on earlier seasons. The market is very good in the NFL,
        so the pick leans on it heavily.</li>
    </ul></div>
  <div class="card"><h2>Players</h2>
    <ul class="plain">
      <li><b>Most valuable</b> - expected points added this season on offence; sacks, takeaways and passes
        defended on defence. A key player out or doubtful is flagged at the top of the game.</li>
      <li><b>Touchdowns</b> - each player's chance of a rushing or receiving touchdown if he plays, from his
        recent carries, targets and snaps and his team's expected points. Every active QB, RB, FB, WR and TE is
        listed, our top 3 first; a player the model cannot price well - little used, or with no NFL game - has a
        dash instead of a chance. Beside each player and team, two meters: how often our top 3 scored, and how
        often everyone outside it did not.</li>
      <li><b>Yards</b> - the middle of what his recent usage and the game point to, if he plays.</li>
      <li>Touchdowns and yards are measured on past seasons - see Record - and logged before kickoff,
        then graded; a player who did not play is left out, since both were "if he plays". The
        most-valuable list describes this season so far.</li>
    </ul></div>
  <div class="card"><h2>Same-game tickets</h2>
    <ul class="plain">
      <li><b>The tickets</b> - every confident game still to come gets same-game parlays, every leg from that one
        game, built by a rule fixed before any ticket was built or measured: result legs only on the pick's side,
        touchdown legs only for the players the model rates very likely to score, and each slot takes the likeliest
        leg the rule allows. Any other game shows why it has none. How confident a game must be and how likely a
        scorer must be were chosen on the history's earlier seasons, and are measured untouched on the seasons after
        those. The Parlays tab shows the rule in its own words, how its two numbers were chosen and how each kind
        has done; the first version's tickets, now retired, stay beside it and are still graded.</li>
      <li><b>The chance</b> - the product of the legs' chances: what the ticket would hit if its legs were
        independent. Legs in one game are not, so the history measures how often each kind actually landed.</li>
      <li><b>The price</b> - every price shown is the books' consensus single price, marked est.; Stake's bet
        builder prices legs that go together below it, can price legs that pull against each other above it, and
        has its own single prices, so the est. payout is an estimate, not a bound. Type the odds Stake quotes into a
        ticket's box for the exact payout. What you type stays on your phone and is never sent anywhere.</li>
      <li><b>The odds beside each scorer</b> - every touchdown candidate shows the books' anytime-TD odds,
        est., and the chance they imply beside ours, or why there are none. They are not Stake's, and the model
        has never been measured against them, so a gap between the two is not an edge.</li>
    </ul></div>
  <div class="card"><h2>Every number is point-in-time</h2>
    <ul class="plain">
      <li>Each game's features are read before kickoff and the games are replayed in kickoff order, so no
        prediction ever sees a result that was not final.</li>
      <li>Each season is predicted by models fitted only on the seasons before it - the same procedure for
        the backtest and for this week.</li>
      <li>A pick is logged before kickoff and frozen when the game starts; the live record grades only those.</li>
    </ul></div>
  <div class="card"><h2>What it does not do</h2>
    <ul class="plain">
      <li>Injuries other than the quarterback do not move the pick. Touchdown chances and yards count the
        carries and targets of teammates listed Out or Doubtful, measured before it was switched on. Players
        on injured reserve are not on the report and are not counted. Nothing soft moves a number until it
        has been measured to.</li>
      <li>Weather: the schedule records it only after the game, so the forecast for each game in the open is
        stored before kickoff (Open-Meteo). Only the game total and the touchdown chances read it; each card
        shows the forecast and the verdict of the test that measured it. The winner, the spread and the yards
        do not read the weather.</li>
      <li data-value-off>No game is labelled a bet.</li>
    </ul></div>
  <div class="note">Data: nflverse (schedules and closing lines, team and quarterback statistics, injury reports).
    Prices: the-odds-api when a key is set, otherwise the schedule's posted lines. For entertainment and
    analysis - not betting advice.</div>`;

// ---------------------------------------------------------------- start

DESK.init({
  key: "yournfl",
  name: "YourNFL",
  icon: "icons/icon-192.png",
  siblings: [{ name: "YourMMA", href: "../../app/", blurb: "The MMA fight desk" },
    { name: "YourSoccer", href: "../../soccer/app/", blurb: "Soccer picks" },
    { name: "YourMulti", href: "../../parlays/app/", blurb: "Same-day parlays" }],
  stamp: () => (WEEK && WEEK.generated ? `Picks updated ${DESK.ago(WEEK.generated)}` : "Fetch the latest picks"),
  onReload: () => refreshInPlace(),
});
TABS = DESK.tabs(["week", "td", "parlays", "teams", "record", "method"], BOOT, "yournfl.tab", "week");
setInterval(() => { stamp(); tick(); }, 60000);
document.addEventListener("visibilitychange", () => { if (!document.hidden) { stamp(); tick(); } });
window.addEventListener("online", () => fresh());
// A tap on the "Updated" stamp refreshes in place instead of following the brand link.
$("stamp") && $("stamp").addEventListener("click", (e) => { if (!WEEK) return; e.preventDefault(); e.stopPropagation(); refreshInPlace(); });
window.addEventListener("offline", () => fresh());
