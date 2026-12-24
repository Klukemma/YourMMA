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
