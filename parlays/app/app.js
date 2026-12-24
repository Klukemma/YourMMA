// YourMulti: same-day parlays from the three apps' picks - UFC, NFL and
// soccer - every leg played that day (US Eastern), for today and the next
// days with tickets, each kind with its own record. Tickets v2 (four a day:
// the likeliest, an underdog drawn by lot, a mixed ticket with an
// over/under, spread, total or method leg, and on UFC days a props ticket)
// lead; v1's two (the likeliest and the underdog, top-five soccer, winners
// only) are kept beside them, labelled v1. The engine
// (parlays/engine/build_sameday.py) writes data/sameday.json; this only
// draws it, and still reads an older file - one ticket a day, or v1's two.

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
const esc = DESK.esc;
const icon = DESK.icon;
// A finite number, or null: a missing number stays missing, never 0.
const num = (x) => (typeof x === "number" && Number.isFinite(x) ? x : null);
const pct = (x, d = 0) => (num(x) == null ? "—" : `${(x * 100).toFixed(d)}%`);
const chance = (x) => (num(x) == null ? "—" : x < 0.1 ? pct(x, 1) : pct(x));
const mult = (m) => (m == null ? "—" : `x${Number(m).toFixed(2)}`);
const signed = (x, d = 0) => {
  if (num(x) == null) return "—";
  const r = Number(Number(x).toFixed(d));
  return r === 0 ? (0).toFixed(d) : `${r > 0 ? "+" : "−"}${Math.abs(r).toFixed(d)}`;
};
// A return as signed whole percent points, "—" when missing (never 0).
const pc = (x) => (num(x) == null ? "—" : `${signed(x * 100)}%`);
// An interval beside a number, or nothing when either end is missing.
const iv = (lo, hi) => (num(lo) != null && num(hi) != null ? ` (${pc(lo)} to ${pc(hi)})` : "");
// American odds through the shared formatter: the decimal beside them
// when the phone asks for it (I1-04).
const odds = (a, opt) => DESK.odds(a, opt);
// A decimal price as American odds, so the price band's "+100 to +300" is
// read from the rule, not typed beside it.
const american = (d) => (num(d) == null || d <= 1 ? null : d >= 2 ? Math.round((d - 1) * 100) : Math.round(-100 / (d - 1)));
// Kickoffs are stored in UTC; the phone shows its own time zone.
const kickTime = (iso) => {
  const t = new Date(iso);
  return Number.isNaN(t.getTime()) ? "" : t.toLocaleString(undefined, { weekday: "short", hour: "numeric", minute: "2-digit" });
};
// A ticket's day is an Eastern calendar date (YYYY-MM-DD), named as such.
const dayName = (d) => {
  const t = new Date(`${d}T12:00:00Z`);
  return Number.isNaN(t.getTime()) ? (d || "") : t.toLocaleDateString(undefined, { weekday: "long", month: "short", day: "numeric", timeZone: "UTC" });
};
// "August 2016" from a YYYY-MM-DD date: where a period starts is read from
// the data, so a re-run backtest never leaves a stale date on the page.
const monthYear = (d) => {
  const t = new Date(`${d}T12:00:00Z`);
  return Number.isNaN(t.getTime()) ? "" : t.toLocaleDateString(undefined, { month: "long", year: "numeric", timeZone: "UTC" });
};
// Reader text from the data, escaped, with a break point inside every long
// token (a file path, a date range). WHY: one unbreakable word wider than a
// 320px card runs past its border, and with the fallback font scrolls the
// whole page sideways; the shared sheet has no rule that breaks it and the
// page may not add styles of its own. Entities (&amp;) are never split.
const brk = (s) => esc(s).replace(/\S{18,}/g, (w) => w
  .replace(/([\/_.\-=:;,)])(?=[^\s<])/g, "$1<wbr>")
  .replace(/[^\s<>\/_.\-=:;,)&]{16}(?=[^\s<>&;])/g, "$&<wbr>"));
const fold = (text, extra = "") => !text ? "" : `<details class="fold">
    <summary><span class="ic">${icon("info")}</span><span class="clip">${brk(text)}</span><span class="more">More</span></summary>
    ${extra ? `<div class="fold-body">${extra}</div>` : ""}</details>`;

// The first of these keys a record carries as a number. The underdog's
// measured block is written by the backtest, separately; read defensively,
// and a number it does not carry is shown as missing.
const first = (s, keys) => {
  if (!s || typeof s !== "object") return null;
  for (const k of keys) if (num(s[k]) != null) return s[k];
  return null;
};
// The price-implied return of the same tickets: their legs' no-vig chances
// multiplied, times the payout, less 1 - what the prices expected.
const implied = (s) => first(s, ["implied_roi", "price_implied_roi", "roi_implied", "market_implied_roi", "ev_market", "ev_prop"]);

// Why a number or a ticket is missing: one true sentence per cause, the
// same wherever it shows.
const WHY = {
  // sameday.json from before the underdog ticket: no `days`, no underdog,
  // no price-implied returns. The backtest HAS been run; the file is old.
  old: "This data file was written before the underdog ticket; the next run of the page's builder adds it.",
  noBacktest: "Not measured yet: the backtest of these tickets has not been run, so no record is shown.",
  noDog: "No underdog record in this data file.",
  noLikeliest: "No likeliest-ticket record in this data file.",
  notLoaded: "The data file has not loaded yet.",
  // sameday.json from before tickets v2: v1's two tickets only.
  noV2: "This data file was written before tickets v2; the next run of the page's builder adds them.",
};

// The ticket kinds: v2's four lead, v1's two are kept beside them.
const KINDS_V1 = ["likeliest", "underdog"];
const KINDS_V2 = ["likeliest_v2", "underdog_v2", "mixed", "props"];
// The kinds whose ticket is drawn by lot (one leg drawn, the rest filled).
const LOTTERIES = ["underdog", "underdog_v2", "props"];

// The data's shape, read once when it loads. `absent` is what a number the
// file does not carry is shown as: in an older file, the reason it is not
// there; in a current one, plainly that the backtest on file did not write it.
let SHAPE = null;
function shapeOf(d) {
  const old = !Array.isArray(d.days);
  const m = d.measured && typeof d.measured === "object" ? d.measured : null;
  const lk = !m ? null : m.likeliest && typeof m.likeliest === "object" ? m.likeliest : m.rule ? m : null;
  const dog = !old && m && m.underdog && typeof m.underdog === "object" ? m.underdog : null;
  const why = m && typeof m.underdog_missing_reason === "string" && m.underdog_missing_reason;
  // Tickets v2's measured blocks, one per kind, each None until the
  // backtest writes it - and then the reason, from the file.
  const mv = d.measured_v2 && typeof d.measured_v2 === "object" ? d.measured_v2 : null;
  const v2 = mv && mv.kinds && typeof mv.kinds === "object" ? mv.kinds : {};
  const v2why = mv && mv.missing_reason && typeof mv.missing_reason === "object" ? mv.missing_reason : {};
  return {
    old, lk, dog,
    lkWhy: lk ? null : m ? WHY.noLikeliest : WHY.noBacktest,
    dogWhy: dog ? null : old ? WHY.old : !m ? WHY.noBacktest : why || WHY.noDog,
    absent: old ? "not in this data file, written before the underdog ticket" : "not in this data file",
    // how many simulation draws: the measured block's, else the rule's
    draws: num(dog && dog.rule && dog.rule.sim_salts) || num(d.rule && d.rule.dog && d.rule.dog.sim_salts),
    hasV2: !!mv,
    v2: Object.fromEntries(KINDS_V2.map((k) => [k, v2[k] && typeof v2[k] === "object" ? v2[k] : null])),
    v2Why: Object.fromEntries(KINDS_V2.map((k) => [k, v2[k] && typeof v2[k] === "object" ? null
      : (typeof v2why[k] === "string" && v2why[k]) || (old ? WHY.old : mv ? WHY.noBacktest : WHY.noV2)])),
  };
}
// Before the data has loaded (the Method tab opened first), nothing is
// "not measured": it is not read yet, and the tab redraws once it is.
const S = () => SHAPE || { old: false, lk: null, dog: null, lkWhy: WHY.notLoaded, dogWhy: WHY.notLoaded, absent: "not loaded yet", draws: null,
  hasV2: false, v2: {}, v2Why: Object.fromEntries(KINDS_V2.map((k) => [k, WHY.notLoaded])) };
const drawsName = () => (S().draws ? `the ${S().draws.toLocaleString()} draws` : "the simulation draws");
const byPrices = (s) => (implied(s) == null ? `by the prices: ${S().absent}` : `by the prices ${pc(implied(s))}`);
// What the prices expect a ticket to return, in words computed from the
// number: a "loses" typed by hand would be a verdict nobody measured.
const expects = (x) => (num(x) == null ? null : x <= -0.005 ? `loses about ${pct(-x)}` : x >= 0.005 ? `gains about ${pct(x)}` : "about breaks even");

async function load(name) {
  const res = await fetch(`data/${name}.json`, { cache: "no-cache" });
  if (!res.ok) throw new Error(`${name}.json — ${res.status}`);
  // A copy the phone saved, served because the network failed or hung, says so.
  const saved = DESK.fetched(`data/${name}.json`, res);
  if (saved !== undefined) DESK.savedBar(saved);
  return res.json();
}

function fail(el, error, what, retry) {
  el.innerHTML = `<div class="note err"><b>Could not load ${esc(what)}.</b> Check the connection and try again.${
    retry ? `<div style="margin-top:10px"><button class="btn small ghost" type="button" data-retry>${icon("refresh")} Try again</button></div>` : ""}</div>
    ${fold(`${error.message}. The runner writes this file; to build it locally, run python parlays/engine/build_sameday.py.`)}`;
  const b = el.querySelector("[data-retry]");
  if (b) b.addEventListener("click", () => retry());
}

let DATA = null;
let DATA_PROMISE = null;
const data = () => (DATA_PROMISE = DATA_PROMISE || load("sameday").then((d) => { DATA = d; SHAPE = shapeOf(d); stamp(); DESK.staleBar(d.sources, d.next_starts); return d; })
  .catch((e) => { DATA_PROMISE = null; throw e; }));

function stamp() {
  const s = $("stamp");
  if (!s || !DATA) return;
  s.textContent = DATA.generated ? `Updated ${DESK.ago(DATA.generated)}` : "Same-day parlays";
}

// The days in the shape the engine writes now; an older sameday.json (one
// ticket a day, no underdog) still reads, and its underdog panel says why
// it is not there rather than leaving the day with one ticket unexplained.
const ABSENT = { status: "absent", legs: [], missing_reason: WHY.old };
const daysOf = (d) => (Array.isArray(d.days) ? d.days
  : (d.tickets || []).map((t, i) => ({ day: t.day, today: i === 0, likeliest: t, underdog: ABSENT, cannot_both_win: false })));

// What a ticket is now: still buildable, locked at its first start, or settled.
const STATUS = {
  open: ["Open", "Rebuilt at the latest prices until its first leg starts."],
  locked: ["Locked", "Its first leg has started: this ticket stays as it is until it settles."],
  pending: ["Locked", "Its first leg has started: this ticket stays as it is until it settles."],
  won: ["Won", ""], lost: ["Lost", ""], void: ["Void", "Every leg was void; the stake comes back."],
};
const OUTCOME = { won: "won", lost: "lost", void: "void" };
// The lottery, in one plain line (sameday.py's DOG and LOTTERY). Only each
// underdog's lot number u is fixed; its score also takes its chance, and the
// price band and the fill take the prices and the other events, so until the
// ticket locks a moved price can change which underdog is drawn.
const LOTTERY = () => `One underdog drawn by lot - likelier ones a little more often - plus favourites to ${bandX(RULE().band)}. Each underdog's lot number is fixed for the day; until the ticket locks, a price move can still change which underdog is drawn.`;
// What a ticket's two chances mean, on screen under them (I1-10): a phone
// never shows a tooltip.
const TICKET_DEF = "Chance: every leg landing, each pick's chance multiplied. Market: the same from the prices, the bookmaker's cut removed.";
const TICKET_DEF_EST = "Chance, est.: every leg landing, each pick's chance multiplied - a prop's from the estimator's share of its corner's wins. Market, est.: the same from the prices with the bookmaker's cut removed - a prop's from the estimator, since no book prices it.";
const NAME = { likeliest: "Likeliest ticket", underdog: "Underdog ticket", likeliest_v2: "Likeliest ticket",
  underdog_v2: "Underdog ticket", mixed: "Mixed ticket", props: "Props ticket" };
// v1's tickets are labelled v1 wherever they show beside v2's.
const kindName = (kind) => `${NAME[kind] || kind}${KINDS_V1.includes(kind) ? " (v1)" : ""}`;
const RULE = () => (DATA && DATA.rule) || {};
// A band as the rule has it ("3-5x"), read from the data, never typed.
const bandX = (b) => (Array.isArray(b) && b.length === 2 ? `${b[0]}-${b[1]}x` : "the band");

// One plain line per kind on how it is built (sameday.py's TICKETS v2),
// every number read from the rule in the data file.
function howBuilt(kind) {
  const r = RULE(), v = r.v2 || {};
  const band = bandX(r.band), legs = num(r.max_legs) ? `, 1 to ${r.max_legs} legs` : "";
  return {
    likeliest_v2: `The likeliest combination of the day's winner picks - UFC, NFL and soccer from every league in the app - paying ${band}${legs}.`,
    underdog_v2: LOTTERY(),
    mixed: `The likeliest ${band} ticket that holds at least one over/under, spread, total or method leg.`,
    props: `One UFC method prop drawn by lot - likelier ones more often - plus favourites, searched to ${bandX(v.props_live_band)} at the estimated prices.`,
    likeliest: `The likeliest combination of the day's winner picks paying ${band}, soccer from Europe's top five leagues only.`,
    underdog: LOTTERY(),
  }[kind] || "";
}

// An estimated price (a UFC prop: no book on the feeds prices one) says so,
// with the error it was measured to miss real props of its kind by - and
// on what: that error is the estimator's test table (an earlier fit tested
// on later real props), not the live fit's, which no real prop can check.
// The years are read from the estimator's own file (rule.v2.method_error).
function estNote(l) {
  if (!l.estimated) return "";
  if (num(l.error_pct) == null) return "estimated price; its measured error is not in this data file";
  const e = (RULE().v2 || {}).method_error;
  const when = e && e.test && e.fit
    ? ` on ${e.test} props (a ${e.fit} fit${e.frozen ? `; the live fit, ${e.frozen}, has no real prop${e.last_real ? ` after ${e.last_real}` : ""} to be checked on` : ""})`
    : " (which fit, on which props: not in this data file)";
  return `estimated price, measured to miss real props of its kind by a median ${Math.round(l.error_pct)}%${when}`;
}
// Whose price a leg is at, where it is not the usual one: a spread or total
// at the books' consensus, or at the schedule's own pair when no fresh
// consensus was on file; a prop's estimate, which moneyline pair it read.
const sourceNote = (l) => ((l.bet === "SPREAD" || l.bet === "TOTAL") && l.price_source ? ` · priced at the ${esc(l.price_source)}`
  : l.estimated && l.moneyline_source ? ` · its moneyline: ${esc(l.moneyline_source)}` : "");
// Every leg says whose price it is and when it was fetched (I1-19): the
// source app's own time, or that none was recorded. Older files without
// the time say so too.
function priceLine(l) {
  const src = l.price_source || "price source not recorded";
  const at = l.price_at ? kickTime(l.price_at) : "";
  return `${src.charAt(0).toUpperCase()}${src.slice(1)} · ${at ? `fetched ${at}` : "price time not recorded"}`;
}
const EST_TICKET = "Its multiplier, chance and market chance are estimates: a prop on it is priced by the estimator, not a book. A real book may pay less, or more - check before betting.";

// Where a leg's pick lives in its own app (I1-14), from its event key:
// UFC:<date>:<red>:<blue>, NFL:<game id>, Soccer:<match id>. Only on the
// served site (a saved file has no neighbouring apps).
function pickHref(l) {
  const k = String(l.key || "");
  if (!k || !/^https?:/.test(location.protocol)) return "";
  const [sport, ...rest] = k.split(":");
  if (sport === "NFL" && rest.length) return `../../nfl/app/?tab=week&game=${encodeURIComponent(rest.join(":"))}`;
  if (sport === "Soccer" && rest.length) return `../../soccer/app/?tab=matches&match=${encodeURIComponent(rest.join(":"))}`;
  if (sport === "UFC" && rest.length >= 3) return `../../app/?tab=card&bout=${encodeURIComponent(`${rest[1]}|${rest.slice(2).join(":")}`)}`;
  return "";
}
const legLink = (l) => { const h = pickHref(l); return h ? ` <a class="seepick" href="${esc(h)}">See the pick ›</a>` : ""; };

const legRow = (l, live = false) => `<li><span><span class="tag">${esc(l.sport)}</span>${l.market ? ` <span class="tag flat">${esc(l.market)}</span>` : ""}${
    l.dog ? ` <span class="tag accent">Underdog</span>` : ""}
    <b>${esc(l.label || l.pick)}</b> <span class="mini">${esc(l.event)}</span><br>
    <span class="mini">${esc(kickTime(l.kickoff))}${l.outcome && OUTCOME[l.outcome] ? ` · ${OUTCOME[l.outcome]}${
      l.outcome === "void" && l.void_reason ? ` (${esc(l.void_reason)})` : ""}` : ""} · ${esc(l.reason)}${
      l.estimated ? sourceNote(l) : ""}${l.estimated ? ` · ${esc(estNote(l))}` : ""}</span>
    ${l.estimated ? "" : `<span class="mini priced">${esc(priceLine(l))}</span>`}${live ? legLink(l) : ""}</span>
    <span class="end num">${l.estimated ? `<span class="mini">est.</span> ` : ""}${odds(l.american)}<br><span class="mini">${pct(l.p)}</span></span></li>`;

// `labelV1`: v1's tickets are labelled v1 beside v2's; in a file from
// before v2 they are the only tickets and keep their own names.
function ticketPanel(t, kind, today, labelV1 = true) {
  if (!t) return "";
  const name = labelV1 ? kindName(kind) : NAME[kind];
  const v2 = KINDS_V2.includes(kind);
  const how = v2 ? howBuilt(kind) : "";
  if (!t.legs || !t.legs.length) {
    const tag = t.status === "absent" ? "Not in this file" : "None";
    return `<div class="panel"><div class="eyebrow">${esc(name)} · <span class="tag flat">${tag}</span></div>
      ${how && t.status !== "absent" ? `<div class="mini">${esc(how)}</div>` : ""}
      <div class="mini">${brk(t.missing_reason || "No ticket for this day.")}</div></div>`;
  }
  const [word, line] = STATUS[t.status] || [t.status, ""];
  const settled = t.status === "won" || t.status === "lost" || t.status === "void";
  const dog = kind === "underdog" || kind === "underdog_v2";
  // a prop on the ticket: its price, its chance and its market chance are
  // all the estimator's, so every figure built from them is marked est.
  const est = !!t.estimated;
  return `<div class="panel">
      <div class="eyebrow">${esc(name)} · ${esc((t.sports || []).join(" + "))} · ${t.legs.length} leg${t.legs.length === 1 ? "" : "s"} ·
        <span class="tag${t.status === "lost" ? " warn" : ""}">${esc(word)}</span></div>
      ${how || dog ? `<div class="mini">${esc(how || LOTTERY())}</div>` : ""}
      <div class="stat3">
        <div><div class="k">${est ? "Pays, est." : "Pays"}</div><div class="v">${mult(t.multiplier)}</div></div>
        <div><div class="k">${est ? "Chance, est." : "Chance"}</div><div class="v">${chance(t.p)}</div></div>
        <div><div class="k">${est ? "Market, est." : "Market"}</div><div class="v">${chance(t.p_market)}</div></div>
      </div>
      <div class="mini">${esc(est ? TICKET_DEF_EST : TICKET_DEF)}</div>
      ${t.estimated ? `<div class="alert doubtful">${esc(EST_TICKET)}</div>` : ""}
      ${dog && t.lands_1_in ? `<div class="mini num">Lands about 1 in ${esc(String(t.lands_1_in))} by the prices.</div>` : ""}
      <ul class="list">${t.legs.map((l) => legRow(l, !settled)).join("")}</ul>
      ${dog && t.only_one ? `<div class="mini">Only one underdog fit ${today ? "today" : "on this day"}.</div>` : ""}
      ${kind === "props" && t.only_one ? `<div class="mini">Only one prop fit ${today ? "today" : "on this day"}.</div>` : ""}
      ${dog && t.price_note ? `<div class="alert doubtful">${brk(t.price_note)}</div>` : ""}
      ${settled && t.profit != null ? `<div class="mini num">Paid ${mult(t.paid)}${t.estimated ? " (at the estimated prices)" : ""} · ${signed(t.profit, 2)} units on 1</div>` : ""}
      ${line ? `<div class="mini">${esc(line)}</div>` : ""}
    </div>`;
}

// Whether a day carries tickets v2 (a file from before them has v1's only).
const hasV2 = (x) => !!x && KINDS_V2.some((k) => x[k] && typeof x[k] === "object");
const SHORT = { likeliest: "Likeliest", underdog: "Underdog", likeliest_v2: "Likeliest", underdog_v2: "Underdog", mixed: "Mixed", props: "Props" };
const takeOf = (x) => (hasV2(x) ? KINDS_V2 : KINDS_V1).filter((k) => x[k])
  .map((k) => `${SHORT[k]} ${x[k].legs && x[k].legs.length ? `${mult(x[k].multiplier)}${x[k].estimated ? " est." : ""}`
    : x[k].status === "absent" ? "not in this file" : "none"}`).join(" · ");

// The legs a day could not offer, by market, each count with its reason
// (the builder counts them): a missing price is shown missing, and why.
const MARKET_OF = { OU25: "Over/under 2.5", SPREAD: "Spread", TOTAL: "Total", METHOD: "Method props" };
const UNIT_OF = { OU25: ["match", "matches"], SPREAD: ["game", "games"], TOTAL: ["game", "games"], METHOD: ["prop", "props"] };
function notOffered(missing) {
  const xs = Object.entries(missing && typeof missing === "object" ? missing : {})
    .filter(([, per]) => per && typeof per === "object" && Object.keys(per).length);
  if (!xs.length) return null;
  const count = (per) => Object.values(per).reduce((a, n) => a + (num(n) || 0), 0);
  const unit = (bet, n) => (UNIT_OF[bet] || ["leg", "legs"])[n === 1 ? 0 : 1];
  const head = `Not offered this day: ${xs.map(([bet, per]) => `${MARKET_OF[bet] || bet} on ${count(per)} ${unit(bet, count(per))}`).join("; ")}.`;
  const body = xs.flatMap(([bet, per]) => Object.entries(per).map(([why, n]) => `${MARKET_OF[bet] || bet}, ${n} ${unit(bet, n)}: ${why}.`));
  return { head, body };
}

const v1Body = (x) => `${ticketPanel(x.likeliest, "likeliest", x.today, hasV2(x))}${ticketPanel(x.underdog, "underdog", x.today, hasV2(x))}
    ${x.cannot_both_win ? `<div class="alert doubtful"><b>These two cannot both win.</b> The underdog is the other side of a leg on the likeliest ticket.</div>` : ""}`;

// A day still in play (before today ET, a locked ticket not yet settled) is
// titled so: it is the ticket a reader saw that evening, not today's. With
// tickets v2 on file, the day's four (the props ticket on a UFC day) lead and
// v1's two sit folded beneath them, labelled v1.
function dayCard(x, open) {
  const title = x.today ? `Today · ${dayName(x.day)}` : x.in_play ? `In play · ${dayName(x.day)}` : dayName(x.day);
  let body = v1Body(x);
  if (hasV2(x)) {
    const off = notOffered(x.missing);
    body = `${KINDS_V2.map((k) => ticketPanel(x[k], k, x.today)).join("")}
      ${x.v2_cannot_both_win ? `<div class="alert doubtful"><b>The likeliest and the underdog ticket cannot both win.</b> The underdog is the other side of a leg on the likeliest ticket.</div>` : ""}
      ${off ? fold(off.head, off.body.map((b) => `<p style="margin:0">${brk(b)}</p>`).join("")) : ""}
      ${DESK.sub("v1 tickets, the earlier rules", v1Body(x))}`;
  }
  if (open) return `<div class="card"><h2>${esc(title)}</h2>${body}</div>`;
  return DESK.cardFold(esc(title), esc(takeOf(x)), body);
}

// A record's numbers in words: tickets, wins, return with its interval, and
// beside it what the prices expected of the same tickets.
const recordBody = (s) => `${s.tickets.toLocaleString()} ticket${s.tickets === 1 ? "" : "s"}, ${(s.wins || 0).toLocaleString()} won (${pct(s.hit_rate)}), ${
  pc(s.roi)} a ticket${iv(s.roi_low, s.roi_high)}; ${byPrices(s)}`;
function recordLine(s, label) {
  if (!s || typeof s !== "object") return `${label}: ${S().absent}`;
  if (!s.tickets) return `${label}: no tickets`;
  return `${label}: ${recordBody(s)}`;
}

const yearsLabel = (p) => (Array.isArray(p) && p.length === 2 ? `${String(p[0]).slice(0, 4)}-${String(p[1]).slice(0, 4)}` : "");
const PERIODS = [["last_3_years", "Last 3 years"], ["first", "First years"], ["all", "All"]];
// A period's length in days, from its own dates, or null.
const spanDays = (p) => {
  if (!Array.isArray(p) || p.length !== 2) return null;
  const d = (new Date(`${p[1]}T12:00:00Z`) - new Date(`${p[0]}T12:00:00Z`)) / 864e5;
  return Number.isFinite(d) ? d : null;
};
// "Last 3 years" only when the period is three years long: a kind whose
// history ends early (the props ticket's) has a shorter last period, named
// by its own months - never "3 years" for 16 months.
const periodLabel = (k, periods) => {
  const [, label] = PERIODS.find(([p]) => p === k) || [k, k];
  const p = (periods || {})[k];
  const d = k === "last_3_years" ? spanDays(p) : null;
  if (d != null && Math.abs(d - 3 * 365.25) > 31) {
    return `Last period, ${String(p[0]).slice(0, 7)} to ${String(p[1]).slice(0, 7)} (its history ends there)`;
  }
  return `${label}${p ? `, ${yearsLabel(p)}` : ""}`;
};
const notMeasured = (why) => `<div><span class="tag warn">Not measured yet</span></div>${why ? `<div class="mini">${brk(why)}</div>` : ""}`;
const lines = (xs) => xs.map((l) => `<div class="mini num">${esc(l)}</div>`).join("");

// The rank of the live draw among the simulation draws, counted - never a
// word for it (lucky, unlucky) typed by hand.
const rankText = (s) => {
  const rk = (s && s.live_rank) || {};
  if (num(rk.roi_below) == null || !num(rk.of)) return "";
  return `the live draw did better than ${rk.roi_below.toLocaleString()} of ${rk.of.toLocaleString()}${
    num(rk.roi_equal) ? `, level with ${rk.roi_equal.toLocaleString()}` : ""}`;
};

// A lottery's record over one period, always as a pair: the live draw (the
// one ticket a day the page shows) and, on the next line, the mean over the
// simulation draws of the SAME games and period, each with what the prices
// expected. WHY: the live draw is one draw of a thousand (v1's, measured to
// 2026-08-08, ranked above 992 of them), so its record alone would read a
// lucky lot as the rule's worth.
function drawLines(live, salts, label) {
  const out = [!live || typeof live !== "object" ? `${label}, at the live draw: ${S().absent}`
    : !live.tickets ? `${label}, at the live draw: no tickets` : `${label}, at the live draw: ${recordBody(live)}`];
  const rk = rankText(salts);
  out.push(!salts || num(salts.roi) == null
    ? `Over ${drawsName()}: ${S().absent}.`
    : `Over ${num(salts.salts) ? `the ${salts.salts.toLocaleString()} draws` : drawsName()}, the mean: ${pc(salts.roi)} a ticket${
      iv(salts.roi_low, salts.roi_high)}; ${byPrices(salts)}${rk ? `; ${rk}` : ""}.`);
  return out;
}

// The underdog ticket minus the likeliest on the days both exist: at the
// live draw, over the draws, and by the prices - never the live draw alone.
function pairedLines(s, label) {
  if (!s || typeof s !== "object" || !s.days) return [`${label}: ${S().absent}`];
  const at = num(s.roi_diff) == null ? `at the live draw: ${S().absent}` : `at the live draw ${pc(s.roi_diff)} a ticket${iv(s.roi_diff_low, s.roi_diff_high)}`;
  const over = num(s.salts_roi_diff) == null ? `over ${drawsName()}: ${S().absent}`
    : `over ${drawsName()} ${pc(s.salts_roi_diff)}${iv(s.salts_roi_diff_low, s.salts_roi_diff_high)}`;
  const prices = num(s.implied_roi_diff) == null ? `by the prices: ${S().absent}` : `by the prices ${pc(s.implied_roi_diff)}`;
  return [`${label}, ${s.days.toLocaleString()} days, the underdog ticket minus the likeliest: ${at};`, `${over}; ${prices}.`];
}

// Both tickets held, 1 unit on each: the same three readings.
function bothLines(s, label) {
  if (!s || typeof s !== "object" || !s.days) return [`${label}: ${S().absent}`];
  const at = num(s.roi) == null ? `at the live draw: ${S().absent}` : `at the live draw ${pc(s.roi)} a unit${iv(s.roi_low, s.roi_high)}`;
  const over = num(s.salts_roi) == null ? `over ${drawsName()}: ${S().absent}`
    : `over ${drawsName()} ${pc(s.salts_roi)}${iv(s.salts_roi_low, s.salts_roi_high)}`;
  return [`${label}, ${s.days.toLocaleString()} days, 1 unit on each: ${at};`, `${over}; ${byPrices(s)}.`,
  `Both won on ${(s.both_won || 0).toLocaleString()} days; on ${(s.cannot_both_win || 0).toLocaleString()} they could not both win.`];
}

// The lottery minus the market-only lottery: a mean over the draws only (no
// live-draw figure is computed for it).
const lotteryMinus = (s) => (!s || num(s.roi_diff) == null ? `The lottery minus this: ${S().absent}.`
  : `The lottery minus this, over ${drawsName()}: ${pc(s.roi_diff)} a ticket${iv(s.roi_diff_low, s.roi_diff_high)}.`);

// The report-only rows beside the lottery: none of them can replace it in v1.
// Each shows every period, as the headline does.
const REPORT = [
  ["gap", "Largest model gap first", "The underdog the model rates furthest above the market, no draw. In soccer that gap is the recalibration curve, not a model opinion - never a sign of value.",
    (r, k, per) => [recordLine(r[k], periodLabel(k, per))]],
  ["likeliest_dog", "Likeliest underdog first", "The underdog with the highest chance, no draw.",
    (r, k, per) => [recordLine(r[k], periodLabel(k, per))]],
  ["market_only", "Market-only lottery", "The same draw with the market's chances alone: what the ticket would be with no model.",
    (r, k, per) => [...drawLines(r.live && r.live[k], r.salts && r.salts[k], periodLabel(k, per)), lotteryMinus(r.paired_with_lottery && r.paired_with_lottery[k])]],
  ["paired", "Beside the likeliest ticket", "The two on the days both exist, paired by day.",
    (r, k, per) => pairedLines(r[k], periodLabel(k, per))],
  ["both", "Both tickets held", "1 unit on each, on the days both exist.",
    (r, k, per) => bothLines(r[k], periodLabel(k, per))],
];

const reportRow = ([, label, note, rows], r, per) => `<li><span><b>${esc(label)}</b><br><span class="mini">${esc(note)}</span>${
  (r && typeof r === "object" ? PERIODS.flatMap(([k]) => rows(r, k, per)) : [S().absent])
    .map((l) => `<br><span class="mini num">${esc(l)}</span>`).join("")}</span></li>`;

// The lottery's own mean over the draws, per period, beside its live draw:
// the two orders with no draw are compared with both, never the live one alone.
function lotteryAgainst(dog) {
  const live = dog.live || {}, salts = dog.salts || {};
  const list = (src) => PERIODS.filter(([k]) => src[k] && num(src[k].roi) != null)
    .map(([k, label]) => `${label.toLowerCase()} ${pc(src[k].roi)}`).join(", ");
  const over = list(salts), at = list(live);
  return `The largest-gap and likeliest-underdog orders have no draw. The lottery beside them, a ticket: over ${drawsName()}${
    over ? ` ${over}` : `: ${S().absent}`}; at the live draw${at ? ` ${at}` : `: ${S().absent}`}.`;
}

// The underdog's descriptive splits, titled. The ticket splits are of the
// live draw's tickets (the backtest splits no other draw); the single-bet
// split is every underdog, drawn or not.
const DOG_SPLITS = {
  by_sport: "Underdog ticket by the underdog's sport, at the live draw", by_price: "Underdog ticket by the underdog's price, at the live draw",
  by_year: "Underdog ticket by year, at the live draw", by_legs: "Underdog ticket by legs, at the live draw",
  dogs_by_price: "Every market underdog as a single bet, by price",
};

// ---------------------------------------------------------------- tickets v2: records

// How often a kind builds a ticket - the point of v2 - from the measured
// record when it carries it; nothing when it does not.
function activityLine(s) {
  if (!s || typeof s !== "object") return null;
  if (num(s.days_with_ticket) != null && num(s.days)) {
    return `A ticket on ${s.days_with_ticket.toLocaleString()} of ${s.days.toLocaleString()} days (${pct(s.days_with_ticket / s.days)}).`;
  }
  if (num(s.share_days) != null) return `A ticket on ${pct(s.share_days)} of days.`;
  if (num(s.tickets_per_day) != null) return `${s.tickets_per_day.toFixed(2)} tickets a day.`;
  return null;
}

// A v2 kind's measured record, per period: the headline (a lottery's live
// draw beside the mean over its simulation draws; the props ticket "as
// live": chosen at the estimated price, paid at the real props), each with
// what the prices expected. null when the kind is not measured - the
// caller shows why. `brief` (the Today tab): the last 3 years and all, the
// headline only, how often it builds over all; the Record tab shows the rest.
// How much the draw alone moves a lottery's record over the same games: the
// 5th to 95th of its simulation draws, when the file carries them.
const spreadLine = (s) => {
  const sp = (s && s.spread && s.spread.roi) || {};
  return num(sp.p5) != null && num(sp.p95) != null
    ? [`5th to 95th draw - how much the draw alone moves it, same games: ${pc(sp.p5)} to ${pc(sp.p95)}${num(sp.p50) == null ? "" : `, middle ${pc(sp.p50)}`}.`]
    : [];
};

function v2Lines(kind, brief = false) {
  const m = S().v2[kind];
  if (!m || !m.headline || typeof m.headline !== "object") return null;
  const per = m.periods || {}, head = m.headline;
  const props = kind === "props", lot = LOTTERIES.includes(kind);
  const obj = (x) => (x && typeof x === "object" ? x : {});
  // a lottery's every reading - the headline, as priced, without the extra
  // leagues - sits beside its mean over the draws, never at the live draw alone
  const read = (rec, salts, label) => (lot ? drawLines(rec, salts, label) : [recordLine(rec, label)]);
  const salts = obj(m.salts);
  const out = [];
  if (brief) {
    for (const [k] of PERIODS.filter(([p]) => head[p] && p !== "first")) {
      out.push(...read(head[k], salts[k], `${periodLabel(k, per)}${props ? ", as live" : ""}`));
    }
    // the props headline's comparison row: as priced on the same days
    const same = props && m.as_priced_same_days && m.as_priced_same_days.all;
    if (same) out.push(...read(same, obj(m.as_priced_same_days_salts).all, `${periodLabel("all", per)}, as priced on the same days`));
    const act = activityLine(head.all);
    if (act) out.push(act);
    return out;
  }
  for (const [k] of PERIODS.filter(([p]) => head[p])) {
    const label = `${periodLabel(k, per)}${props ? ", as live (chosen at the estimate, paid at the real props)" : ""}`;
    out.push(...read(head[k], salts[k], label));
    if (lot) out.push(...spreadLine(salts[k]));
    const act = activityLine(head[k]);
    if (act) out.push(act);
  }
  // Beside the props headline: as priced on the SAME days (the days a prop
  // was estimated - the row to compare it with), then as priced on every day
  // with props (which holds days no estimate exists for), then the same
  // lottery with its draw weighted by the real book's split (an input live
  // never has). Each with its draws' mean, when the file carries it.
  const beside = props ? [
    ["as_priced_same_days", "as priced on the same days (chosen and paid at the real props, on the days a prop was estimated)"],
    ["as_priced", m.as_priced_same_days ? "as priced on every day with props (chosen and paid at the real props)" : "as priced (chosen and paid at the real props)"],
    ["book_split", "as live, the draw weighted by the real book's split (an input live never has)"],
  ] : [];
  for (const [key, what] of beside) {
    const rd = m[key] && typeof m[key] === "object" ? m[key] : null;
    if (!rd) continue;
    for (const [k] of PERIODS.filter(([p]) => rd[p])) out.push(...read(rd[k], obj(m[`${key}_salts`])[k], `${periodLabel(k, per)}, ${what}`));
  }
  const wx = m.without_extra && typeof m.without_extra === "object" ? m.without_extra : null;
  if (wx && wx.all) out.push(...read(wx.all, obj(m.without_extra_salts).all, "Without the extra leagues (their history is priced at the close), all"));
  const mo = m.market_only && typeof m.market_only === "object" ? m.market_only : null;
  if (mo && mo.all) out.push(recordLine(mo.all, "Market only (no model), all"));
  return out;
}

// How active the four kinds are together, measured, beside v1's two - the
// reason v2 exists - or nothing until the backtest says.
// The props ticket's history can end before the others' (no prop prices
// after it): its last day, when it does, read from the periods.
function propsEnd() {
  const end = (k) => { const p = S().v2[k] && S().v2[k].periods && S().v2[k].periods.all; return Array.isArray(p) && p.length === 2 ? String(p[1]) : null; };
  const pe = end("props");
  const others = ["likeliest_v2", "underdog_v2", "mixed"].map(end).filter(Boolean);
  return pe && others.some((x) => x > pe) ? pe : null;
}
function activitySummary() {
  const a = DATA && DATA.measured_v2 && DATA.measured_v2.activity;
  const v = a && a.v2 && a.v2.all, w = a && a.v1 && a.v1.all;
  if (!v || num(v.tickets_per_day) == null) return null;
  const pe = propsEnd();
  return `Measured, every day of the backtest: ${v.tickets_per_day.toFixed(2)} tickets a day${
    num(v.share_of_days) != null ? `, a ticket on ${pct(v.share_of_days)} of days` : ""}${
    pe ? ` (the props ticket counted to ${pe} only, where its history ends)` : ""}${
    w && num(w.tickets_per_day) != null ? `; v1's two kinds ${w.tickets_per_day.toFixed(2)} a day` : ""}.`;
}

// The live record of one kind, in one line, with what the prices expected
// of the same tickets; a props ticket's is at the estimated prices.
function liveLine(r) {
  if (!r || typeof r !== "object") return "Live: no record of this ticket in this data file.";
  if (!r.settled) return `Live: no ticket settled yet${r.pending ? ` (${r.pending} waiting on results)` : ""}.`;
  return `Live: ${r.settled} settled, ${r.won} won, ${signed(r.units, 2)} units, ${pc(r.roi)} a ticket; ${byPrices(r)}${
    num(r.estimated) ? `; ${r.estimated} of them paid at estimated prop prices, so these figures are estimates too` : ""}.`;
}

// A props ticket is searched at ESTIMATED prices, so "pays 3-5x" holds by
// those prices only: how often the real price paid the band in the
// backtest is read from the measured record (real_in_band), or said missing.
function propsRealBand() {
  const h = S().v2.props && S().v2.props.headline && S().v2.props.headline.all;
  const x = h ? num(h.real_in_band) : null;
  const band = bandX(RULE().band);
  return x == null ? `how often its real price paid ${band} in the backtest: ${S().v2Why.props ? "not measured yet" : S().absent}`
    : `at the real prices, ${pct(x)} of the backtest's props tickets paid ${band}`;
}

// The live band was chosen on the estimator's test cards, so the share of
// props tickets whose real price paid the band is partly in-sample in those
// years: the share in them and before them, read from the measured record.
function propsBandYears() {
  const by = S().v2.props && S().v2.props.real_in_band_by_years;
  if (!by || typeof by !== "object") return "";
  if (typeof by.missing === "string") return `${by.missing[0].toUpperCase()}${by.missing.slice(1)}.`;
  const [lo, hi] = Array.isArray(by.band_chosen_on) ? by.band_chosen_on.map((x) => String(x).slice(0, 4)) : [];
  if (!lo || !hi) return "";
  const f = (x) => (!x || num(x.real_in_band) == null ? `missing (no ticket)` : `${pct(x.real_in_band)} of ${(x.tickets || 0).toLocaleString()}`);
  return `The band was chosen on the estimator's ${lo}-${hi} test cards, so the share is partly in-sample there: ${
    f(by.in_choice_years)} tickets in ${lo}-${hi}, ${f(by.before_choice_years)} before ${lo}.`;
}

// What the prices expect of each v2 kind over the backtest's tickets,
// computed - "" until at least one is measured (each card says why).
function pricesSentenceV2() {
  const xs = KINDS_V2.map((k) => {
    const m = S().v2[k], all = m && m.headline && m.headline.all;
    return [k, all ? implied(all) : null];
  }).filter(([, x]) => x != null);
  if (!xs.length) return "";
  return `By the prices, over the backtest's tickets: ${xs.map(([k, x]) => `the ${NAME[k].toLowerCase()} ${expects(x)}`).join("; ")} of the stake on average.`;
}

// What the prices expect of each ticket, from the backtest's tickets over
// all its days - computed, so it can never disagree with the Record tab.
// `need`: return "" unless at least one of the two is there (the Today note
// is a summary; each missing figure is shown with its reason where it sits).
function pricesSentence(need = false) {
  const { lk, dog, lkWhy, dogWhy, absent } = S();
  const lx = lk && lk.rule && lk.rule.all ? implied(lk.rule.all) : null;
  const dx = dog && dog.live && dog.live.all ? implied(dog.live.all) : null;
  if (lx != null && dx != null) {
    return `By the prices, over the backtest's tickets, the likeliest ticket ${expects(lx)} and the underdog ticket ${expects(dx)} of the stake on average.`;
  }
  if (need && lx == null && dx == null) return "";
  const why = (w) => String(w || absent).replace(/\.$/, "").replace(/^[A-Z](?=[a-z ])/, (c) => c.toLowerCase());
  const part = (name, x, w) => (x != null ? `the ${name} ${expects(x)} of the stake on average` : `for the ${name} it is missing (${why(w)})`);
  return `By the prices, over the backtest's tickets: ${part("likeliest ticket", lx, lk ? absent : lkWhy)}; ${
    part("underdog ticket", dx, dog ? absent : dogWhy)}.`;
}

// The page calls the lottery's seed "the draw". The backtest's caveats
// define their "salt" (the live draw is the lottery with the live salt, its
// seed); were the word used with no definition on file, it is mapped here,
// at display only. No caveat is ever dropped.
function caveatsOf(list, all = list) {
  const cs = (Array.isArray(list) ? list : []).filter((c) => typeof c === "string" && c);
  // decided on every caveat in the file, so v2's and v1's lists (shown apart)
  // use the same word
  const every = (Array.isArray(all) ? all : []).filter((c) => typeof c === "string");
  if (every.concat(cs).some((c) => /\bsalt\b/i.test(c) && /\bseed\b/i.test(c))) return cs;
  return cs.map((c) => c.replace(/\b([Tt])he live salt\b/g, "$1he live draw").replace(/\bsimulation salts\b/g, "simulation draws")
    .replace(/\bsalts\b/g, "draws").replace(/\bsalt\b/g, "draw"));
}

const BOOT = {
  async today() {
    const el = $("view-today");
    el.innerHTML = DESK.skeleton(3);
    let d;
    try { d = await data(); } catch (e) { return fail(el, e, "today's tickets", () => BOOT.today()); }
    const { lk, dog, lkWhy, dogWhy, v2Why } = S();
    const days = daysOf(d);
    const band = (d.rule && Array.isArray(d.rule.band) && d.rule.band) || [3, 5];
    const v2 = days.some(hasV2);
    // Today, any day still in play and the next day with a ticket open;
    // later days folded to their payouts.
    const kinds = v2 ? KINDS_V2 : KINDS_V1;
    const next = days.find((x) => !x.today && !x.past && kinds.some((k) => x[k] && x[k].legs && x[k].legs.length));
    const per = (dog && dog.periods) || {};
    const recs = d.records || {};
    const v1 = `
      <div class="mini"><b>Likeliest ticket${v2 ? " (v1)" : ""}</b></div>
      ${lk ? lines([recordLine(lk.rule && lk.rule.last_3_years, "Last 3 years"), recordLine(lk.rule && lk.rule.all, `All, ${yearsLabel(lk.periods && lk.periods.all)}`)])
        : notMeasured(lkWhy)}
      <div class="mini"><b>Underdog ticket${v2 ? " (v1)" : ""}</b>, at the live draw and over the other draws</div>
      ${dog ? lines(["last_3_years", "all"].flatMap((k) => drawLines(dog.live && dog.live[k], dog.salts && dog.salts[k], periodLabel(k, per))))
        : notMeasured(dogWhy)}`;
    // Each v2 kind: its backtest (or why there is none yet) and its live
    // record, both beside what the prices expected.
    const v2rec = KINDS_V2.map((k) => {
      const xs = v2Lines(k, true);
      return `<div class="mini"><b>${esc(NAME[k])}</b></div>${xs ? lines(xs) : notMeasured(v2Why[k])}${lines([liveLine(recs[k])])}`;
    }).join("");
    const act = activitySummary();
    const measured = v2 ? `${act ? lines([act]) : ""}${v2rec}<div class="eyebrow">v1, the earlier rules</div>
      <div class="mini">${brk(pricesSentence(true) || "")}</div>${v1}` : v1;
    const cs = caveatsOf(d.caveats);
    // v2's caveats lead (the market-is-hard-to-beat one is the fold's
    // summary), v1's folded beneath under v1's label; an older file has one list
    const cs2 = caveatsOf(d.caveats_v2, d.caveats), cs1 = caveatsOf(d.caveats_v1, d.caveats);
    const para = (c) => `<p style="margin:0">${brk(c)}</p>`;
    const cav = v2 && cs2.length
      ? fold(cs2[0], cs2.slice(1).map(para).join("") + DESK.sub("v1, the earlier rules: their caveats", cs1.map(para).join("")))
      : fold(cs[0], cs.slice(1).map(para).join(""));
    const lead = v2
      ? `Up to four tickets a day, each paying ${band[0]}-${band[1]}x by its prices - a props ticket by estimated prices
        (${esc(propsRealBand())}): the likeliest, an underdog drawn by lot, a mixed ticket
        holding an over/under, spread, total or method leg, and on a UFC day a props ticket. None is a bet expected to profit:
        every leg pays the bookmaker's margin, a prop most of all. ${brk(pricesSentenceV2())}`
      : `Two tickets a day: the likeliest one from the day's picks paying
        ${band[0]}-${band[1]}x, and an underdog ticket - the market's underdog, usually against the app's pick, plus favourites -
        for a bigger payout. Neither is a bet expected to profit: every leg pays the bookmaker's margin. ${brk(pricesSentence(true))}`;
    // a file from before tickets v2 shows v1's two as before - and says why v2's are not there
    const noV2 = !v2 && !S().hasV2 ? `<div class="note">${brk(WHY.noV2)}</div>` : "";
    el.innerHTML = `
      ${DESK.banner()}
      <div class="note"><b>The market is hard to beat.</b> ${lead}</div>
      ${noV2}
      ${days.map((x) => dayCard(x, x.today || x.in_play || x === next)).join("") || `<div class="card"><div class="mini">No ticket yet.</div></div>`}
      <div class="card"><h2>What tickets like these returned</h2>${measured}
        ${cav}</div>`;
  },

  async record() {
    const el = $("view-record");
    el.innerHTML = DESK.skeleton(3);
    let d;
    try { d = await data(); } catch (e) { return fail(el, e, "the record", () => BOOT.record()); }
    const { old, lk, dog, lkWhy, dogWhy, v2Why } = S();
    const recs = d.records || { likeliest: d.record || {} };
    const v2 = daysOf(d).some(hasV2) || KINDS_V2.some((k) => recs[k]);
    const liveBlock = (kind) => {
      const r = recs[kind];
      const head = `<div class="panel"><div class="eyebrow">${esc(v2 ? kindName(kind) : NAME[kind])}</div>`;
      if (!r || typeof r !== "object") return `${head}<div class="mini">${brk(kind === "underdog" && old ? WHY.old : `No live record of this ticket in this data file.`)}</div></div>`;
      // The underdog's live tickets are its live draw; no other draw is
      // graded live, so the mean over the draws is the backtest's, below.
      const drawNote = LOTTERIES.includes(kind) ? `<div class="mini">At the live draw: only the ticket shown is logged and graded, so over the other draws there is no live record; the backtest's is below.</div>` : "";
      const est = num(r.estimated) ? " (est.)" : "";
      const estNote_ = est ? `<div class="mini">${esc(`${r.estimated} of these tickets paid at estimated prop prices: their multipliers, units and by-the-prices return are estimates too (marked est.).`)}</div>` : "";
      return `${head}${r.settled
        ? `<div class="stat3">
            <div><div class="k">Settled</div><div class="v">${r.settled}</div></div>
            <div><div class="k">Won</div><div class="v">${r.won}</div></div>
            <div><div class="k">${num(r.estimated) ? "Units, est." : "Units"}</div><div class="v">${signed(r.units, 2)}</div></div></div>
           <div class="mini num">${esc(`${pc(r.roi)} a ticket${est}; ${byPrices(r)}${est}`)}</div>${drawNote}${estNote_}
           <ul class="list">${(r.last || []).slice().reverse().map((t) => `<li><span>${esc(dayName(t.day))}<br>
             <span class="mini">${esc((t.sports || []).join(" + "))}</span></span>
             <span class="end num">${mult(t.multiplier)}${t.estimated ? ` <span class="mini">est.</span>` : ""}<br><span class="mini">${esc(t.status)}</span></span></li>`).join("")}</ul>`
        : `<div class="mini">No ticket has settled yet${r.pending ? ` (${r.pending} waiting on results)` : ""}.</div>`}</div>`;
    };
    const rows = lk ? [["The rule", lk.rule], ["Market only (no model)", lk.market_only]].map(([name, s]) => `
        <li><span><b>${esc(name)}</b><br><span class="mini">${esc(recordLine(s && s.all, yearsLabel(lk.periods && lk.periods.all) || "All"))}</span><br>
          <span class="mini">${esc(recordLine(s && s.last_3_years, "last 3 years"))}</span></span></li>`).join("") : "";
    const mm = lk && lk.multipliers && lk.multipliers.all;
    const salts = (dog && dog.salts) || {};
    const per = (dog && dog.periods) || {};
    const since = monthYear(per.all && per.all[0]);
    // Each period: the live draw, the mean over the draws, the prices, the
    // live draw's rank and the draws' spread, all in one row.
    const periodRows = dog ? PERIODS.filter(([k]) => (dog.live || {})[k] || salts[k]).map(([k]) => {
      const s = salts[k] || {};
      const sp = (s.spread && s.spread.roi) || {};
      const xs = drawLines((dog.live || {})[k], salts[k], periodLabel(k, per));
      if (num(sp.p5) != null && num(sp.p95) != null) {
        xs.push(`5th to 95th draw - how much the draw alone moves it, same games: ${pc(sp.p5)} to ${pc(sp.p95)}${num(sp.p50) == null ? "" : `, middle ${pc(sp.p50)}`}.`);
      }
      return `<li><span>${xs.map((x, i) => `${i ? "<br>" : ""}<span class="mini num">${esc(x)}</span>`).join("")}</span></li>`;
    }).join("") : "";
    // Tickets v2's backtest, kind by kind: each headline beside what the
    // prices expected, or why it is not measured yet.
    const v2Card = !v2 ? "" : `<div class="card"><h2>Backtest: tickets v2</h2>
        <div class="mini">Each kind measured on its own, point in time, at the prices history carries; fixed before any of
          its results was computed, and shipped whatever this shows.</div>
        ${KINDS_V2.map((k) => {
          const xs = v2Lines(k);
          return `<div class="panel"><div class="eyebrow">${esc(NAME[k])}</div>${xs ? lines(xs) : notMeasured(v2Why[k])}</div>`;
        }).join("")}</div>`;
    el.innerHTML = `
      <div class="note"><b>The market is hard to beat.</b> Each ticket is logged before its first leg starts and graded
        from each sport's own results; every kind is kept apart, each on its own days.</div>
      <div class="card"><h2>Live record</h2>${v2 ? KINDS_V2.map(liveBlock).join("") : ""}${liveBlock("likeliest")}${liveBlock("underdog")}</div>
      ${v2Card}
      <div class="card"><h2>Backtest${v2 ? " v1" : ""}: the likeliest ticket</h2>
        ${lk ? `<div class="mini">One ticket a day, point in time, at the prices on file; the market-only
          control picks by the market's chances alone and says whether the models add anything.</div>
          <ul class="list">${rows}</ul>
          <div class="mini num">Typical payout ${mult(mm && mm.median)} (from ${mult(mm && mm.min)} to ${mult(mm && mm.max)})</div>`
          : notMeasured(lkWhy)}
      </div>
      <div class="card"><h2>Backtest${v2 ? " v1" : ""}: the underdog ticket</h2>
        ${dog ? `<div class="mini">The headline is the live draw - the one this page makes - on every day${since ? ` since ${esc(since)}` : ""},
          point in time. Beside it, always, the mean over ${esc(drawsName())} of the same games and what the prices expected:
          the live draw is one draw of many. It ships beside the likeliest ticket whatever this shows.</div>
          <div class="mini">A spread over draws is not a confidence interval: the games and results are the same, only the lot changes.</div>
          <ul class="list">${periodRows}</ul>
          <div class="eyebrow">Report only</div>
          <div class="mini">For comparison. None of these can replace the lottery in this version of the rule.</div>
          <div class="mini num">${esc(lotteryAgainst(dog))}</div>
          <ul class="list">${REPORT.map((r) => reportRow(r, (dog.report_only || {})[r[0]], per)).join("")}</ul>
          ${dog.missing ? `<div class="mini">Missing: ${brk(typeof dog.missing === "string" ? dog.missing : JSON.stringify(dog.missing))}.</div>` : ""}`
          : notMeasured(dogWhy)}
      </div>`;
  },

  async splits() {
    const el = $("view-splits");
    el.innerHTML = DESK.skeleton(3);
    let d;
    try { d = await data(); } catch (e) { return fail(el, e, "the splits", () => BOOT.splits()); }
    const { lk, dog, lkWhy, dogWhy } = S();
    const sp = lk && lk.splits;
    const v2 = daysOf(d).some(hasV2);
    // `said` names whose chance the expected hit rate is: the likeliest's legs
    // are the apps' picks; an underdog is the market's, rarely an app's pick.
    // A split the backtest gives no price-implied return says so once, on
    // its card, rather than "missing" on every row.
    const block = (title, rows, note, o = {}) => {
      if (!rows || typeof rows !== "object") return "";
      const xs = Object.entries(rows).filter(([, s]) => s && s.tickets);
      const priced = xs.some(([, s]) => implied(s) != null);
      const unit = (n) => `${n.toLocaleString()} ${o.unit || "ticket"}${n === 1 ? "" : "s"}`;
      return `<div class="card"><h2>${esc(title)}</h2>${note ? `<div class="mini">${esc(note)}</div>` : ""}
      ${xs.length && !priced ? `<div class="mini">${esc(`By the prices: ${S().absent} for these splits.`)}</div>` : ""}
      <ul class="list">${xs.map(([k, s]) => `<li><span><b>${esc(k)}</b><br>
        <span class="mini">${esc(`${o.at || ""}${unit(s.tickets)}, ${(s.wins || 0).toLocaleString()} won (${pct(s.hit_rate)}${
          num(s.expected_hit_rate) != null ? `; ${o.said || "the picks said"} ${pct(s.expected_hit_rate)}` : ""})${priced ? `; ${byPrices(s)}` : ""}`)}</span></span>
        <span class="end num">${pc(s.roi)}<br><span class="mini">${pc(s.roi_low)} to ${pc(s.roi_high)}</span></span></li>`).join("")}</ul></div>`;
    };
    const ds = dog && dog.splits;
    const live = (dog && dog.live && dog.live.all) || {}, mean = (dog && dog.salts && dog.salts.all) || {};
    const desc = "Descriptive: none of these can move the price band, the floor, the weight or the sports in this version.";
    const dogYrs = v2 && yearsLabel(dog && dog.periods && dog.periods.all) ? `${yearsLabel(dog.periods.all)}. ` : "";
    const drawNote = `${dogYrs}At the live draw - the one ticket a day the page shows. Over ${drawsName()}: not measured by split (the backtest splits the live draw only); over all days the draws averaged ${
      pc(mean.roi)} a ticket, the live draw ${pc(live.roi)}. ${desc}`;
    const dogBlocks = ds && typeof ds === "object" ? Object.entries(ds).filter(([, rows]) => rows && typeof rows === "object")
      .map(([k, rows]) => (k === "dogs_by_price"
        ? block(DOG_SPLITS[k], rows, `Every underdog of every event, in and out of the price band, each as a single bet at its price: no draw, and not tickets. ${desc}`,
          { unit: "bet", said: "the apps' chances said" })
        : block(DOG_SPLITS[k] || `Underdog ticket ${k.replace(/_/g, " ")}, at the live draw`, rows, drawNote,
          { said: "the apps' chances said", at: "At the live draw: " }))).join("")
      : `<div class="card"><h2>The underdog ticket</h2>${notMeasured(dogWhy)}</div>`;
    const years = (lk && lk.periods && lk.periods.all) || (dog && dog.periods && dog.periods.all);
    // Tickets v2's splits (by leg type, by sport...), as the measurement
    // writes them: a table of records, or one level of tables under a name.
    // A table of legs (the backtest's legs_by_bet, legs_by_sport): each group's
    // legs as single bets at their prices, beside what the prices expected.
    const isLegTable = (rows) => rows && typeof rows === "object" && Object.values(rows).some((r) => r && typeof r === "object" && "legs" in r);
    const legBlock = (title, rows) => {
      const xs = Object.entries(rows).filter(([, r]) => r && typeof r === "object" && r.legs);
      return `<div class="card"><h2>${esc(title)}</h2><div class="mini">Each leg the tickets held, as a single bet at its price. Descriptive.</div>
        <ul class="list">${xs.map(([k, r]) => `<li><span><b>${esc(MARKET_OF[k] || k)}</b><br><span class="mini">${esc(
          `${r.legs.toLocaleString()} legs, ${(r.won || 0).toLocaleString()} won (${pct(r.hit_rate)}; their chances said ${pct(r.mean_p)}, the prices ${pct(r.mean_p_market)}); ${
            num(r.single_implied_roi) == null ? `by the prices: ${S().absent}` : `by the prices ${pc(r.single_implied_roi)}`}`)}</span></span>
          <span class="end num">${pc(r.single_roi)}<br><span class="mini">a bet</span></span></li>`).join("")}</ul></div>`;
    };
    const isTable = (rows) => rows && typeof rows === "object" && Object.values(rows).some((r) => r && typeof r === "object" && "tickets" in r);
    const v2Blocks = !v2 ? "" : KINDS_V2.map((k) => {
      const m2 = S().v2[k];
      const sp2 = m2 && m2.splits;
      if (!sp2 || typeof sp2 !== "object") return `<div class="card"><h2>${esc(NAME[k])}</h2>${notMeasured(S().v2Why[k] || `No splits of this ticket in this data file.`)}</div>`;
      // each kind's splits over its own years (the props ticket's history ends early)
      const yrs = yearsLabel(m2.periods && m2.periods.all);
      const desc2 = `${yrs ? `${yrs}. ` : ""}Descriptive: none of these can move a rule in this version.`;
      // a lottery's splits are of its live draw only (the backtest splits no
      // other draw): said so, with the mean over the draws beside it, as v1's
      const lot = LOTTERIES.includes(k);
      const lv = (m2.headline && m2.headline.all) || {}, mn = (m2.salts && m2.salts.all) || {};
      const note = lot ? `At the live draw - the one ticket a day the page shows. Over ${drawsName()}: not measured by split; over all days the draws averaged ${
        pc(mn.roi)} a ticket, the live draw ${pc(lv.roi)}. ${desc2}` : desc2;
      const tables = Object.entries(sp2).flatMap(([name, rows]) => (isTable(rows) ? [[name, rows]]
        : rows && typeof rows === "object" ? Object.entries(rows).filter(([, r]) => isTable(r)).map(([sub, r]) => [`${name} ${sub}`, r]) : []));
      const legTables = Object.entries(sp2).filter(([, rows]) => isLegTable(rows));
      // "their chances said": a v2 ticket's legs are not all the apps' picks
      // (an underdog, an over/under at the market's chance, a prop's share)
      return tables.map(([name, rows]) => block(`${NAME[k]} ${name.replace(/_/g, " ")}${lot ? ", at the live draw" : ""}`, rows, note,
        lot ? { at: "At the live draw: ", said: "their chances said" } : { said: "their chances said" })).join("")
        + legTables.map(([name, rows]) => legBlock(`${NAME[k]}: its ${name.replace(/_/g, " ")}${lot ? ", at the live draw" : ""}`, rows)).join("")
        || `<div class="card"><h2>${esc(NAME[k])}</h2><div class="mini">No splits of this ticket in this data file.</div></div>`;
    }).join("");
    const t1 = (x) => (v2 ? `v1 likeliest ticket, ${x}` : `${x[0].toUpperCase()}${x.slice(1)}`);
    const lkYears = lk && lk.periods && lk.periods.all;
    const v1Yrs = v2 && yearsLabel(lkYears) ? `${yearsLabel(lkYears)}.` : "";
    // with v2 on the page each card says its own years (they differ by kind)
    const span = v2 ? ", each card over its own years" : years ? `, ${esc(yearsLabel(years))}` : "";
    el.innerHTML = `<div class="note"><b>The market is hard to beat.</b> Splits of the same backtests${span}. Small groups swing widely:
        an interval that spans zero is no evidence of anything.</div>
      ${v2Blocks}
      ${sp ? `${block(t1("by sports on the ticket"), sp.by_mix, v1Yrs)}
      ${block(t1("by weekday"), sp.by_weekday, `${v1Yrs ? `${v1Yrs} ` : ""}The day in US Eastern time.`)}
      ${block(t1("by year"), sp.by_year, v1Yrs)}` : `<div class="card"><h2>The likeliest ticket${v2 ? " (v1)" : ""}</h2>${notMeasured(lkWhy)}</div>`}
      ${dogBlocks}`;
  },

  method() {
    // Opened first, the tab has no data yet: draw the rule now, and again
    // with the measured figures once the file is read.
    if (!DATA) data().then(() => BOOT.method(), () => {});
    const r = (DATA && DATA.rule) || { band: [3, 5], max_legs: 6, pool: 12, min_p: 0.5 };
    const g = r.dog || { price: [2, 4], floor: 0.2, sim_salts: 1000, version: 1 };
    const { lk, dog, dogWhy } = S();
    const since = monthYear(lk && lk.periods && lk.periods.all && lk.periods.all[0]);
    const lo = american(g.price[0]), hi = american(g.price[1]);
    // Tickets v2, from the rule in the data file (sameday.py's TICKETS v2).
    const v = r.v2;
    const pp = v && Array.isArray(v.props_price) ? v.props_price : null;
    const v2Card = !v ? "" : `<div class="card"><h2>Tickets v2</h2>
      <ul class="plain">
        <li><b>Why.</b> Asked for: more tickets, and more kinds of bet than who wins. Up to four tickets a day, each
          ${bandX(r.band)} by its prices (a props ticket by estimated prices), every leg played that day, one leg per game,
          fight or match.</li>
        <li><b>The legs.</b> Each app's winner pick (soccer from every league in the app); soccer over or under 2.5 goals at
          the average posted price, the side the market favours, in the leagues whose over 2.5 the app ships from the market;
          NFL spreads and totals, the side the market favours at the consensus price at the consensus line - or, where no
          fresh consensus is on file, at the schedule's posted price at its own line, and the leg says which (a push is void);
          and UFC method props, each corner by KO/TKO, by submission or by decision.</li>
        <li><b>A prop's price is an estimate.</b> No book on the feeds prices a method prop, so each is priced by a
          market-only estimator, frozen before use and shown with the median error it was measured to miss real props by.
          A ticket holding one shows its multiplier as an estimate; its record is at the estimated prices.</li>
        <li><b>Likeliest:</b> ${esc(howBuilt("likeliest_v2"))}</li>
        <li><b>Underdog:</b> the v1 underdog rule with its own lot numbers, the underdogs and the fill from every league.</li>
        <li><b>Mixed:</b> ${esc(howBuilt("mixed"))} Up to ${esc(String(v.mixed_pool_other))} of the day's other-market legs
          are tried, each at least a ${pct(r.min_p)} chance but a prop.</li>
        <li><b>Props</b>, on a UFC day: ${esc(howBuilt("props"))}${pp ? ` A prop counts if its estimated price is
          ${Number(pp[0]).toFixed(2)}-${Number(pp[1]).toFixed(2)}.` : ""} The search band was chosen on real prop prices, to
          land the real price in ${bandX(r.band)}: ${esc(propsRealBand())}. ${esc(propsBandYears())}</li>
        <li><b>Locked, logged and graded on its own</b>, each kind at its own first start: over/under on the goals, spreads
          and totals on the score, a prop only when that corner wins that way (void with no winner, or if the bout is off).</li>
        <li><b>Fixed before it was measured</b>, and shipped whatever its record shows. None is presented as an edge.</li>
      </ul></div>`;
    // a file from before tickets v2 (it carries no v2 rule) says why they are missing
    const noV2 = !v && DATA ? `<div class="note">${brk(WHY.noV2)}</div>` : "";
    $("view-method").innerHTML = `${v2Card}${noV2}<div class="card"><h2>${v ? "v1: the likeliest ticket" : "The likeliest ticket"}</h2>
      <ul class="plain">
        <li><b>One ticket a day</b>, every leg played that day - the US Eastern calendar day of each game's start.</li>
        <li><b>Legs</b> are the three apps' own picks: the UFC fight desk's pick, the NFL pick, the soccer pick
          (Europe's top five leagues), each at least a ${pct(r.min_p)} chance, each with a price on file. One leg per event.</li>
        <li><b>The ticket</b> is, among the day's ${r.pool} likeliest picks, the combination of 1 to ${r.max_legs} legs
          paying ${r.band[0]}-${r.band[1]}x with the highest chance that every leg lands.</li>
        <li><b>Locked at its first start.</b> Until its first leg starts the ticket is rebuilt at the latest prices;
          from then on it stays as it is, and it is graded as it was shown.</li>
        <li><b>Fixed before it was measured.</b> The rule was written down, then backtested on every day${since ? ` since ${esc(since)}` : ""},
          beside a market-only control.</li>
      </ul></div>
      <div class="card"><h2>${v ? "v1: the underdog ticket" : "The underdog ticket"}</h2>
      <ul class="plain">
        <li><b>Why.</b> The likeliest ticket is favourites by construction. This one takes an underdog - for variety and a
          bigger payout, never as the better bet: a draw cannot create an edge.</li>
        <li><b>The underdog</b> of each event is the side the market rates under 50%, its bookmaker's cut removed - in soccer
          the less likely team, never the draw. It is the market's underdog, usually against the app's pick, though it may be
          the app's own pick. It counts if it is priced ${Number(g.price[0]).toFixed(2)}-${Number(g.price[1]).toFixed(2)}${
          lo != null && hi != null ? ` (${odds(lo, { bare: true })} to ${odds(hi, { bare: true })})` : ""} and its chance is at least ${pct(g.floor)}.</li>
        <li><b>The lot.</b> Each underdog gets a lottery number from the day and the event, fixed for the day; the draw favours
          likelier underdogs a little (a 45% one comes up about 1.5 times as often as a 30% one), so it is close to an even draw.
          The order of any two underdogs depends only on their own lot numbers and chances, not on what else is on the day;
          a moved price, or a favourite gone from the fill, can still change the one drawn until the ticket locks.</li>
        <li><b>The fill.</b> With the underdog fixed, the likeliest favourites from other events that bring the ticket to
          ${r.band[0]}-${r.band[1]}x, 2 to ${r.max_legs} legs in all. If an underdog cannot be filled, the next one drawn is
          tried; if none can, there is no underdog ticket that day.</li>
        <li><b>Priced at a typical book.</b> The underdog leg is priced at the median across books where the files carry it
          (UFC), the consensus line (NFL) or the average price (soccer). A UFC underdog priced at the best of books is
          flagged: one book may pay less.</li>
        <li><b>Shipped whatever it shows.</b> Version ${esc(String(g.version))} was fixed before any of its results. It is measured
          at the live draw - the lottery as it runs live, with its one fixed seed${g.salt ? ` (its salt, ${esc(g.salt)})` : ""} - and
          over ${(num(g.sim_salts) || 1000).toLocaleString()} other draws of the same games, each with another seed, beside
          report-only comparisons; none of them can replace it. A change would be a new version, judged only on tickets logged after it.</li>
        <li><b>Locked, logged and graded on its own</b>, like the likeliest ticket: at its own first start, with its own record.</li>
      </ul>
      ${dog ? "" : `<div class="mini">${brk(dogWhy)}</div>`}</div>
      <div class="card"><h2>What they do not do</h2>
      <ul class="plain">
        <li>They do not promise a profit: the market is hard to beat, and a parlay pays the bookmaker's margin on every leg.
          ${brk(v ? `${pricesSentenceV2() || `Tickets v2, by the prices: ${S().v2Why.likeliest_v2 || S().absent}`} v1, the earlier rules: ${pricesSentence().replace(/^By/, "by")}` : pricesSentence())}</li>
        <li>They do not read news the three apps do not read. Check every leg and price before betting.</li>
        <li>No ticket on a day where nothing fits: a day with one NFL game and no soccer often has none. The page then shows
          the next days with tickets, up to ${r.window_days || 7} days ahead.</li>
      </ul></div>
      <div class="note">For entertainment and analysis - not betting advice.</div>`;
  },
};

// ---------------------------------------------------------------- start

DESK.init({
  key: "yourparlays",
  name: "YourMulti",
  icon: "icons/icon-192.png",
  siblings: [{ name: "YourMMA", href: "../../app/", blurb: "The MMA fight desk" },
    { name: "YourNFL", href: "../../nfl/app/", blurb: "The NFL pick desk" },
    { name: "YourSoccer", href: "../../soccer/app/", blurb: "The soccer pick desk" }],
  stamp: () => (DATA && DATA.generated ? `Updated ${DESK.ago(DATA.generated)}` : "Fetch the latest tickets"),
  onReload: () => location.reload(),
});
DESK.tabs(["today", "record", "splits", "method"], BOOT, "yourparlays.tab", "today");
setInterval(stamp, 60000);
