// YourMMA on a phone.
//
// Everything here is read from data/*.json, which the engine writes. The one
// thing computed in the browser is the head-to-head matchup on the Compare
// tab, and that runs through matchup.js - a checked port of engine/matchup.py,
// not a second opinion.
//
// The rule the whole project runs on applies to the rendering too: a missing
// number is shown as missing. Never a zero, never a dash that could be read as
// "even", and never a probability the engine did not produce.

import { makeMatchup, makeForm } from "./matchup.js";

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
// Rounded before the sign is taken: -0.004 is "0.00", not "−0.00".
const signed = (x, d = 1) => {
  if (x == null) return "—";
  const r = Number(Number(x).toFixed(d));
  return r === 0 ? (0).toFixed(d) : `${r > 0 ? "+" : "−"}${Math.abs(r).toFixed(d)}`;
};
const num = (x, d = 2) => (x == null ? "—" : x.toFixed(d));
// Round the whole duration first: rounding only the seconds printed 599.6 s
// as "9:60".
const clock = (s) => {
  if (s == null) return "—";
  const t = Math.round(s);
  return `${Math.floor(t / 60)}:${String(t % 60).padStart(2, "0")}`;
};
const esc = (s) =>
  String(s ?? "").replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
// American odds through the shared formatter: the decimal beside them
// when the phone asks for it (I1-04).
const odds = (o, opt) => DESK.odds(o, opt);
const icon = DESK.icon;
// A card date ("2026-10-24") as the poster prints it. Read as UTC so a phone
// west of Greenwich does not move the fight to the day before.
const longDate = (d) => {
  const t = new Date(`${d}T12:00:00Z`);
  return Number.isNaN(t.getTime()) ? (d || "") : t.toLocaleDateString(undefined,
    { weekday: "long", day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });
};
const shortDate = (d) => {
  const t = new Date(`${d}T12:00:00Z`);
  return Number.isNaN(t.getTime()) ? (d || "") : t.toLocaleDateString(undefined, { day: "numeric", month: "short", timeZone: "UTC" });
};
const surname = (n) => {
  const parts = String(n || "").split(" ");
  const last = parts[parts.length - 1];
  return /^(jr\.?|sr\.?|ii|iii|iv)$/i.test(last) && parts.length > 2 ? parts.slice(-2).join(" ") : last;
};

// Two ways in. Served from a directory, this fetches data/<name>.json. Built
// as the standalone file, the data is already on the page and there is nothing
// to fetch - which matters because a phone opening a file:// page is not
// allowed to fetch its own neighbours, so the served build simply cannot work
// offline and the standalone one cannot use fetch at all.
async function load(name) {
  const embedded = window.__YOURMMA_DATA__;
  if (embedded && embedded[name]) return embedded[name];
  const res = await fetch(`data/${name}.json`, { cache: "no-cache" });
  if (!res.ok) throw new Error(`${name}.json — ${res.status}`);
  // A copy the phone saved, served because the network failed or hung, says so.
  const saved = DESK.fetched(`data/${name}.json`, res);
  if (saved !== undefined) DESK.savedBar(saved);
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
    ${fold(`${error.message}. This page reads files the engine writes into app/data/; to build them locally, run python3 engine/build_app_data.py.`)}`;
  const b = el.querySelector("[data-retry]");
  if (b) b.addEventListener("click", () => retry());
}

/* ------------------------------------------------------------------ card */

/* --------------------------------------------------- the second layer */
// A separate model, fitted only on bets that had already settled, guessing
// whether each pick is wrong. Above DOUBT_FLAG it is saying the pick is more
// likely wrong than right; below DOUBT_CLEAR it is as close to a vote of
// confidence as this project is willing to print.
const DOUBT_FLAG = 0.5;
const DOUBT_CLEAR = 0.4;
const doubtTone = (p) => (p >= DOUBT_FLAG ? "warn" : p <= DOUBT_CLEAR ? "good" : "flat");

function doubtCard(fights, caveat) {
  const scored = fights.filter((f) => f.p_fail != null);
  const unscored = fights.length - scored.length;
  if (!scored.length) {
    return `<div class="note"><b>No second-layer check on this card.</b>
      Most of what it reads is the gap between this model and the market, so
      it cannot run on fights nobody has priced.</div>`;
  }
  const ranked = [...scored].sort((a, b) => b.p_fail - a.p_fail);
  const flagged = ranked.filter((f) => f.p_fail >= DOUBT_FLAG);

  const row = (f) => `<li>
      <span><button type="button" class="linkbtn inline" data-open-bout="${esc(f.red)}|${esc(f.blue)}"><b>${esc(f.pick)}</b></button> <span class="mini">over ${esc(f.pick === f.red ? f.blue : f.red)}</span></span>
      <span class="num ${doubtTone(f.p_fail)}">${Math.round(f.p_fail * 100)}%</span>
      <span class="meter ${doubtTone(f.p_fail)}" aria-hidden="true"><i style="width:${Math.round(f.p_fail * 100)}%"></i></span>
    </li>`;

  return `<div class="card">
    <h2>Most likely to be wrong</h2>
    <div class="mini">A second model's chance that each pick loses, most doubtful first.</div>
    <ul class="rank">${ranked.slice(0, 5).map(row).join("")}</ul>
    ${ranked.length > 5 ? `<details class="fold"><summary><span class="clip">The other ${ranked.length - 5}</span><span class="more">Show</span></summary>
      <div class="fold-body" style="padding-left:14px"><ul class="rank">${ranked.slice(5).map(row).join("")}</ul></div></details>` : ""}
    <div class="mini">${flagged.length
      ? `<b>${flagged.length} flagged</b> — rated more likely wrong than right.`
      : `<b>Nothing flagged.</b> No pick on this card is rated more likely wrong than right.`}${
      unscored ? ` ${unscored} not scored — no price to read.` : ""}</div>
    ${caveat ? fold(caveat) : ""}
  </div>`;
}

// A labelled slice of a KO/SUB/DEC bar. Below 7% there is no room for the
// label and printing it anyway overflows the slice into its neighbour.
const segment = (cls, v, label) =>
  !v ? "" : v > 0.07
    ? `<i class="${cls}" style="flex:${v}">${label} ${Math.round(v * 100)}</i>`
    : `<i class="${cls}" style="flex:${v}"></i>`;

// Fight-week news the scout gathered before the bell (engine/fight_intel.py).
// SHOWN, NEVER APPLIED: every soft factor the engine has measured - short
// notice, a recent withdrawal, a known injury, a missed weight - is inside
// the noise, so none of it moves the number above it. It is here so a reader
// knows what the model cannot see.
const KIND_LABEL = {
  injury: "Injury", short_notice: "Short notice", hard_weight_cut: "Hard weight cut",
  missed_weight: "Missed weight", new_camp: "New camp", layoff_return: "Back from a layoff",
  personal: "Personal", opponent_switch: "Opponent changed", motivation: "Motivation",
  confidence: "Confidence", other: "Note",
};
// News that could change the fight itself gets the gold chip.
const SERIOUS = new Set(["injury", "short_notice", "missed_weight", "opponent_switch"]);
const sourceHost = (u) => {
  try { return new URL(u).hostname.replace(/^www\./, ""); } catch { return "source"; }
};
function newsBlock(news) {
  if (!news.length) return "";
  const items = news.map((o) => {
    const safe = /^https?:\/\//.test(o.source || "");
    const link = safe
      ? ` <a href="${esc(o.source)}" target="_blank" rel="noopener noreferrer">${esc(sourceHost(o.source))}</a>`
      : "";
    return `<li><span><b>${esc(o.fighter)}</b> · ${esc(KIND_LABEL[o.kind] || o.kind)}${
      o.confidence && o.confidence !== "reported" ? ` (${esc(o.confidence)})` : ""}${
      o.replaced_opponent ? ` · originally ${esc(o.replaced_opponent)}` : ""}
      <div class="mini">${esc(o.note)}${link}</div></span></li>`;
  }).join("");
  return `<div class="panel news">
      <div class="eyebrow">Fight-week news · shown, not applied</div>
      <ul class="list">${items}</ul>
    </div>`;
}

// A fighter's pro record and last five results beside the name, newest on
// the left: a filled teal circle is a win, an orange ring a loss, a grey
// circle a draw or no contest,
// and the two letters say how it ended - K1 knockout in round 1, S2
// submission in round 2, DC decision, DQ, NC. From Sherdog (the whole pro
// career), or the UFC archive alone when Sherdog has nothing (marked UFC).
// A record matched by name only - a debutant with no UFC bout to check it
// against - is marked with an asterisk. Not a model input.
const RESULT_WORD = { W: "Win", L: "Loss", D: "Draw", NC: "No contest" };
const FORM_LEGEND = `Under each name: pro record, then the last five fights, newest
  first - a filled teal circle a win, an orange ring a loss, a grey circle a draw or no contest. K1 is a
  knockout in round 1, S2 a submission in round 2, DC a decision, DQ a
  disqualification, NC a no contest. * means the Sherdog record was matched by
  name only, so it could be a namesake's; UFC means UFC bouts only. Open a fight
  for each opponent and date. Not a model input.`;
// One legend for every chip and term, on the Method tab and in the card's
// "Reading the card" fold. It defines words; it never copies a measured
// number, which would go stale silently.
const LEGEND = `<dl class="gloss">
  <dt><b class="num">52%</b></dt><dd>Each fighter's chance to win: the model blended with the betting market.</dd>
  <dt><span class="pickline"><span class="pick">${icon("check")}Evloev<span class="odds num">−105</span></span></span></dt>
    <dd>The pick and its price. −150 means stake 150 to win 100; +120 means stake 100 to win 120.</dd>
  <dt><span class="factline">Doubt 28%</span></dt><dd>A second model's chance the pick loses, fitted only on bets that had settled. At 50% or more it becomes a gold chip.</dd>
  <dt><span class="tag flat">News 4</span></dt><dd>Fight-week news the scout found, with sources: shown, not applied. Gold for an injury, short notice, a missed weight or a new opponent.</dd>
  <dt><span class="factline">Finish 61%</span></dt><dd>The model's call on whether the fight ends early or goes the distance.</dd>
  <dt><span class="last5"><span class="res w">DC</span><span class="res l">K1</span></span></dt><dd>The last five fights, newest first; open a fight for opponents and dates.</dd>
  <dt><b>Market</b></dt><dd>The betting price turned into a chance, with the bookmaker's cut removed.</dd>
  <dt><b>Edge</b></dt><dd>The model alone minus the market: the model's opinion, not betting value.</dd>
  <dt><b>Market only</b></dt><dd>A bout the model refused, with the market's chances instead: not a pick, never graded, never in a parlay.</dd>
  <dt><b>Walk-forward</b></dt><dd>Judged only on fights after the ones the model learned from.</dd>
  <dt><b>AUC</b></dt><dd>How often the winner is rated above the loser; 0.50 is a coin toss.</dd>
  <dt><b>Return</b></dt><dd>Profit per unit staked, one unit a bet.</dd>
</dl>`;
const fightTip = (b) => `${RESULT_WORD[b.result] || b.result} · ${b.method || b.code}${
  b.opponent ? ` · vs ${b.opponent}` : ""}${b.date ? ` · ${b.date}` : ""}${b.event ? ` · ${b.event}` : ""}`;
function formLine(form) {
  // An absent key means the card predates records: show nothing. An explicit
  // null means none was found: say so.
  if (form === undefined) return "";
  if (!form || !form.record) return `<span class="rec none">no record found</span>`;
  const r = form.record;
  const text = `${r.wins}-${r.losses}${r.draws ? `-${r.draws}` : ""}${r.nc ? ` (${r.nc} NC)` : ""}`;
  const marks = `${form.source === "ufc" ? ` <i class="src" title="UFC bouts only - no pro record found">UFC</i>` : ""}${
    form.verified === false ? `<i class="src" title="Sherdog record matched by name only">*</i>` : ""}`;
  // The dots are hidden from a screen reader, which hears one short line
  // instead; the opened bout lists each fight in full.
  const dots = (form.last5 || []).map((b) =>
    `<span class="res ${esc(String(b.result).toLowerCase())}" title="${esc(fightTip(b))}" aria-hidden="true">${esc(b.code)}</span>`).join("");
  const said = (form.last5 || []).length
    ? `<span class="sr">, last ${form.last5.length}: ${esc(form.last5.map((b) => RESULT_WORD[b.result] || b.result).join(", "))}</span>` : "";
  return `<span class="rec num">${esc(text)}${marks}</span><span class="last5">${dots}</span>${said}`;
}
// The same five fights as text, in the opened bout: a phone shows no
// tooltips, so this is where the opponent, date and event can be read.
function formDetail(name, form) {
  if (!form || !form.last5 || !form.last5.length) return "";
  return `<div class="panel"><div class="eyebrow">${esc(name)} · last ${form.last5.length}</div>
    <ul class="list">${form.last5.map((b) =>
      `<li><span class="res ${esc(String(b.result).toLowerCase())}" aria-hidden="true">${esc(b.code)}</span>
        <span>${esc(RESULT_WORD[b.result] || b.result)} · ${esc(b.method || b.code)}${
          b.opponent ? ` · vs ${esc(b.opponent)}` : ""}<span class="mini"><br>${esc(b.date || "")}${
          b.event ? ` · ${esc(b.event)}` : ""}</span></span></li>`).join("")}</ul></div>`;
}

// One corner: its colour, the name over the record and last five, and that
// corner's own chance on the right.
function side(corner, name, record, share, picked) {
  return `<div class="side ${corner}${picked ? " picked" : ""}">
      <span class="mark"></span>
      <div class="who"><span class="nm">${esc(name)}</span></div>
      <span class="p">${share == null ? "—" : `${DESK.share(share, 1 - share)}<small>%</small>`}</span>
      <div class="sub">${record}</div>
    </div>`;
}

// Once the card is over (I1-06): the graded summary from performance.json
// (track_record.by_event, the row for this card's date), each pick tagged
// won / lost / void. Null before the card or when the record is unreadable.
let GRADED = null;
const pairKey = (a, b) => [a, b].map((x) => String(x || "").trim().toLowerCase()).sort().join("|");
function cardOver(d, perf, today = new Date()) {
  const date = d.event && d.event.date;
  if (!date) return null;
  const local = `${today.getFullYear()}-${String(today.getMonth() + 1).padStart(2, "0")}-${String(today.getDate()).padStart(2, "0")}`;
  const row = ((perf && perf.track_record && perf.track_record.by_event) || []).find((r) => r.date === date);
  if (row) {
    const results = new Map((row.bouts || []).map((b) => [pairKey(b.red, b.blue), b]));
    return { graded: row.graded, correct: row.correct, void: row.void || 0, results };
  }
  return date < local ? { graded: null } : null;
}
function overLine(o) {
  if (!o) return "";
  const head = o.graded == null ? "Card over · results not graded yet"
    : `Card over · ${o.correct} of ${o.graded} picks right${o.void ? ` · ${o.void} void` : ""}`;
  return `<div class="over"><b>${esc(head)}</b> <span class="mini">The next card appears here once it is predicted.</span></div>`;
}
const RESULT_TAG = { won: ["good", "Won"], lost: ["bad", "Lost"], void: ["flat", "Void"] };

// "Compare these two" (I1-08): hidden until the fighter list has loaded and
// both names are in it, then one tap opens Compare with the pair chosen.
const compareLink = (f) => f.red && f.blue
  ? `<button type="button" class="linkbtn" data-compare="${esc(f.red)}|${esc(f.blue)}" hidden>Compare these two ›</button>` : "";
async function showCompareLinks() {
  let n;
  try { n = await load("names"); } catch (e) { return; }
  const known = new Set(Object.values(n.names || {}));
  document.querySelectorAll("[data-compare]").forEach((b) => {
    b.hidden = !b.getAttribute("data-compare").split("|").every((x) => known.has(x));
  });
}
// The chosen pair lives in the page address (?tab=compare&red=..&blue=..),
// so a reload keeps it.
function pairToUrl(red, blue) {
  try {
    const q = new URLSearchParams(location.search);
    q.set("tab", "compare");
    if (red) q.set("red", red); else q.delete("red");
    if (blue) q.set("blue", blue); else q.delete("blue");
    history.replaceState(null, "", `${location.pathname}?${q}`);
  } catch (e) { /* a saved file may refuse */ }
}
let applyPair = null;
// Open one bout and bring it into view (I1-14): from a YourMulti leg
// (?bout=<red>|<blue>) or a "Most likely to be wrong" row. A bout no longer
// on the card says so.
function openBout(pair, fromLink = false) {
  const m = [...document.querySelectorAll("#view-card details.match")].find((x) => x.getAttribute("data-bout") === pair);
  if (!m) { DESK.toast(fromLink ? "That bout is not on the current card." : "That bout is not on the card."); return; }
  m.open = true;
  m.scrollIntoView({ block: "start", behavior: fromLink || DESK.calm() ? "auto" : "smooth" });
}
document.addEventListener("click", (e) => {
  const b = e.target.closest && e.target.closest("[data-open-bout]");
  if (b) openBout(b.getAttribute("data-open-bout"));
});
document.addEventListener("click", (e) => {
  const b = e.target.closest && e.target.closest("[data-compare]");
  if (!b || !TABS) return;
  const [red, blue] = b.getAttribute("data-compare").split("|");
  pairToUrl(red, blue);
  TABS.show("compare", false);
  if (applyPair) applyPair(red, blue);
  window.scrollTo({ top: 0 });
});

// D1-12: how a finish would arrive - P(KO/TKO | it ends early) - and whose
// split it is. The engine's finish_split is the method estimator's when the
// bout's legs were estimated (its registered test beat the model's split on
// 2021-2024 finishes), else the model's own; an older card without the field
// falls back to the model's three-way chances. {share, label} or null.
function finishSplit(f) {
  const s = f && f.finish_split;
  if (s && s.ko != null) return { share: s.ko, label: s.source || "" };
  const mp = f && f.method_probs;
  return mp && (mp["KO/TKO"] + mp.Submission) > 0
    ? { share: mp["KO/TKO"] / (mp["KO/TKO"] + mp.Submission), label: "the model's own split" } : null;
}

// D1-11: the round chart built from the finish bar, so the two agree - the
// rounds sum to the bar's finish chance and the last bar is the distance.
// Empty when the engine wrote none (an older card, or no finish student);
// the simulation panel then keeps its own chart.
function roundChartHtml(f) {
  const c = f && f.round_chart;
  if (!c || !Array.isArray(c.by_round) || !c.by_round.length || c.distance == null) return "";
  const bars = [...c.by_round.map((v, i) => [v, `R${i + 1}`]), [c.distance, "Dist"]];
  const peak = Math.max(...bars.map(([v]) => v || 0), 0.0001);
  const words = bars.map(([v, k]) => `${k === "Dist" ? "distance" : k} ${pct(v)}`).join(" · ");
  return `<div class="eyebrow" style="margin-top:4px">Finish by round${c.source ? ` · ${esc(c.source)}` : ""}</div>
    <div class="rounds" role="img" aria-label="${esc(words)}">${bars.map(([v, k]) =>
      `<div><b style="height:${Math.max(3, ((v || 0) / peak) * 36)}px"></b><span>${k}</span></div>`).join("")}</div>
    <div class="mini">${esc(words)}</div>`;
}

function boutRow(f, i) {
  const p = f.win_prob;
  const news = Array.isArray(f.intel) ? f.intel : [];
  const redPicked = f.pick === f.red;
  // The bar is the corners, which is what the sport actually calls them.
  const redShare = p == null ? null : (redPicked ? p : 1 - p);
  const sim = f.simulation;

  const bar = redShare == null
    ? `<div class="probbar none"><i style="flex:1"></i></div>`
    : `<div class="probbar${f.pick != null ? " has-pick" : ""}" role="img" aria-label="${esc(f.red)} ${pct(redShare)}, ${esc(f.blue)} ${pct(1 - redShare)}">
         <i class="r${f.pick != null && redPicked ? " pk" : ""}" style="flex:${redShare}"></i>
         <i class="b${f.pick != null && !redPicked ? " pk" : ""}" style="flex:${1 - redShare}"></i>
       </div>`;

  const badges = [];
  // By the bout's place on the card, not its place in this list: a refused
  // main event would otherwise hand its badge to the next fight.
  const place = f.number ?? i + 1;
  if (place === 1) badges.push(`<span class="badge accent">Main event</span>`);
  else if (place === 2) badges.push(`<span class="badge">Co-main</span>`);
  if (f.title_fight) badges.push(`<span class="badge gold">Title</span>`);
  if (f.rounds_scheduled === 5) badges.push(`<span class="badge">5 rounds</span>`);

  // Chips only for trouble: a pick the second layer doubts, and news. The
  // engine's bet labels (LEAN, RISKY, "Parlay STRONG") are a hand-weighted
  // score nothing has measured, so they are not shown as if they meant
  // something. Everything else is one quiet line of facts.
  const tags = [];
  const graded = GRADED && GRADED.results && GRADED.results.get(pairKey(f.red, f.blue));
  if (graded && RESULT_TAG[graded.result]) {
    const [tone, word] = RESULT_TAG[graded.result];
    tags.push(`<span class="tag ${tone}">${graded.result === "won" ? icon("check", 'style="width:13px;height:13px"') + " " : ""}${word}</span>`);
  }
  if (f.p_fail != null && f.p_fail >= DOUBT_FLAG)
    tags.push(`<span class="tag warn num" title="A second model's chance this pick loses">Doubt ${Math.round(f.p_fail * 100)}%</span>`);
  if (news.length)
    tags.push(`<span class="tag ${news.some((o) => SERIOUS.has(o.kind)) ? "warn" : "flat"}" title="Fight-week news - shown, not applied">News ${news.length}</span>`);
  // The call worth making, rather than the three-way word that reads
  // "Decision" on fights the model thinks are more likely to end early.
  const fin = f.p_finish != null ? f.p_finish
    : f.method_probs ? f.method_probs["KO/TKO"] + f.method_probs.Submission : null;
  const facts = [];
  if (fin != null) facts.push(fin >= 0.5 ? `Finish ${Math.round(fin * 100)}%` : `Goes the distance ${Math.round((1 - fin) * 100)}%`);
  // The second layer below its flag: "the model thinks it is right about
  // this" is information too. A pick it could not score gets nothing.
  if (f.p_fail != null && f.p_fail < DOUBT_FLAG) facts.push(`Doubt ${Math.round(f.p_fail * 100)}%`);
  const pickChip = f.pick == null ? `<span class="mini">No pick</span>`
    : `<span class="pick">${icon("check")}<span class="sr">Pick: </span>${esc(surname(f.pick))}${
        f.odds != null ? `<span class="odds num">${odds(f.odds)}</span>` : ""}</span>`;
  const chev = `<span class="chev">${icon("chevron")}</span>`;

  // The model's own method view, as a distribution. Its top class alone is
  // right 47.2% of the time where always saying "Decision" is right 49.4%,
  // so the single word is the least defensible thing it produces; the shape
  // is what it is worth. Shown beside the simulator's, because the two are
  // different machinery on the same fight and where they disagree that is
  // worth seeing rather than hiding behind whichever one the summary picked.
  const mp = f.method_probs;
  // FINISH OR DISTANCE FIRST, then how the finish arrives.
  //
  // The three-way top class is right 47.2% of the time where saying
  // "Decision" every time is right 49.4%, and it lands on Decision 54% of the
  // time against a real 49.4% - not because the model leans that way (it puts
  // 66% of its mass on finishes) but because a decision is one bucket and a
  // finish is two. KO .27 / SUB .24 / DEC .49 is more likely than not to end
  // early and prints "Decision".
  //
  // As a binary the same numbers are 57.7% accurate, AUC 0.606. So the binary
  // leads and the KO/SUB split is reported underneath it, as a split of the
  // finish rather than as a third competitor to it.
  const pFin = f.p_finish != null ? f.p_finish
    : mp ? mp["KO/TKO"] + mp.Submission : null;
  const split = finishSplit(f), koShare = split ? split.share : null;

  const methodModel = pFin == null ? "" : `
    <div class="panel">
      <div class="eyebrow">Model: finish or distance</div>
      <div class="method" role="img"
           aria-label="finish ${pct(pFin)}, goes to decision ${pct(1 - pFin)}">
        ${segment("ko", pFin, "FINISH")}${segment("dc", 1 - pFin, "DISTANCE")}
      </div>
      <div class="mini">
        <b>${pFin >= 0.5 ? "Finish" : "Goes the distance"} ${pct(Math.max(pFin, 1 - pFin))}</b>${
          koShare == null ? "" : ` · if it ends early, KO ${pct(koShare)} / submission ${pct(1 - koShare)}${
            split.label ? ` (${esc(split.label)})` : ""}`}
      </div>
      ${f.p_finish_raw != null && Math.abs(f.p_finish_raw - pFin) > 0.02
        ? `<div class="mini">Calibrated from ${pct(f.p_finish_raw)}: the model
             ranks fights well and prices them high, and this is the
             correction measured on fights it had not seen.</div>` : ""}
      ${roundChartHtml(f)}
    </div>`;

  // Where the pick comes from: the model alone, the market, and the blend
  // the card shows. Only what the engine wrote.
  const other = redPicked ? f.blue : f.red;
  const pickPanel = `<div class="panel">
      <div class="eyebrow">The pick</div>
      <dl class="kv">
        <dt>Pick</dt><dd>${f.pick == null ? `<span class="mini">No pick: no probability for this bout</span>`
          : `<b>${esc(f.pick)}</b> <span class="num">${pct(p, 1)}</span> <span class="mini">over ${esc(other)}</span>`}</dd>
        ${f.win_prob_model != null ? `<dt>Model alone</dt><dd><span class="num">${pct(f.win_prob_model, 1)}</span>${
          f.win_prob_model < 0.5 ? ` <span class="mini">the model alone would pick ${esc(other)}; the market carries the pick</span>` : ""}</dd>` : ""}
        <dt>Market</dt><dd>${f.market_prob == null ? `<span class="mini">no price</span>`
          : `<span class="num">${pct(f.market_prob, 1)}</span> <span class="mini">the price (${esc(odds(f.odds, { inner: true }))}) with the bookmaker's cut removed</span>`}</dd>
        ${f.model_minus_market != null ? `<dt>Edge</dt><dd><span class="num">${signed(f.model_minus_market * 100, 1)}&nbsp;pts</span> <span class="mini">model alone minus market: the model's opinion, not betting value</span></dd>` : ""}
        ${f.p_fail != null ? `<dt>Doubt</dt><dd><span class="num">${pct(f.p_fail)}</span> <span class="mini">a second model's chance this pick loses; flagged at ${pct(DOUBT_FLAG)}</span></dd>` : ""}
      </dl>
      ${f.model_minus_market != null && CARD ? fold(CARD.caveats.edge) : ""}
    </div>`;

  const forms = formDetail(f.red, f.red_form) + formDetail(f.blue, f.blue_form);
  const lastFive = DESK.sub("Last 5 fights · opponents and dates", forms && `<div class="two">${forms}</div>`);
  const closeBtn = DESK.closer(`${f.red} vs ${f.blue}`);
  let detail = "";
  if (sim) {
    const ko = sim.ko ?? 0, sb = sim.sub ?? 0, dc = sim.decision ?? 0;
    const peak = Math.max(...(sim.finish_by_round || [0]), 0.0001);
    const rounds = (sim.finish_by_round || [])
      .map((v, i) => `<div><b style="height:${Math.max(3, (v / peak) * 36)}px"></b>
         <span>R${i + 1}</span></div>`).join("");
    const assumed = (sim.assumed || []).length
      ? `<div class="mini">Assumed from the league average: ${esc(sim.assumed.join(", "))}.
         Those rates were not measured for these fighters.</div>` : "";
    // The simulation leads with how the fight ends. Its winner is the weaker
    // of the two winner-pickers, so it is a line, not a headline - and where
    // it names the other fighter, its caveat sits right there.
    const simPick = sim.red_win == null || sim.blue_win == null ? null : sim.red_win >= sim.blue_win ? f.red : f.blue;
    const disagrees = simPick != null && f.pick != null && simPick !== f.pick;
    detail = `
      <div class="detail">${openAllBar()}
        ${pickPanel}
        ${newsBlock(news)}
        ${methodModel}
        <div class="panel">
          <div class="eyebrow">Simulated ${(sim.simulations || 0).toLocaleString()} times · how it ends</div>
          <div class="method" role="img"
               aria-label="KO ${pct(ko)}, submission ${pct(sb)}, decision ${pct(dc)}, draw ${pct(sim.draw, 1)}">
            ${segment("ko", ko, "KO")}${segment("sb", sb, "SUB")}${segment("dc", dc, "DEC")}${segment("dr", sim.draw, "DRAW")}
          </div>
          <div class="mini">KO ${pct(ko)} · Submission ${pct(sb)} · Decision ${pct(dc)} · Draw ${pct(sim.draw, 1)} · lasts ${clock(sim.mean_seconds)} on average</div>
          <div class="mini">Simulated winner: ${esc(surname(f.red))} ${pct(sim.red_win, 1)} · ${esc(surname(f.blue))} ${pct(sim.blue_win, 1)}${disagrees ? " - <b>not the pick</b>" : ""}</div>
          ${disagrees && CARD ? fold(CARD.caveats.simulation) : ""}
          ${rounds && !f.round_chart ? `<div class="eyebrow" style="margin-top:4px">Finish by round</div>
            <div class="rounds">${rounds}</div>` : ""}
          ${assumed}
        </div>
        ${lastFive}
        ${compareLink(f)}${closeBtn}
      </div>`;
  } else {
    detail = `<div class="detail">${openAllBar()}${pickPanel}${newsBlock(news)}${methodModel}
      <div class="note">No simulation: too much of these fighters' record is unmeasured, so the
      only honest answer is nothing.</div>
      ${lastFive}
      ${compareLink(f)}${closeBtn}</div>`;
  }

  return `<details class="match" data-bout="${esc(f.red)}|${esc(f.blue)}">
    <summary>
      ${badges.length ? `<div class="match-top">${badges.join("")}${chev}</div>` : ""}
      <div class="sides">
        ${side("r", f.red, formLine(f.red_form), redShare, redPicked && f.pick != null)}
        ${side("b", f.blue, formLine(f.blue_form), redShare == null ? null : 1 - redShare, !redPicked && f.pick != null)}
      </div>
      ${bar}
      <div class="pickline">${pickChip}${tags.join("")}${badges.length ? "" : chev}</div>
      ${facts.length ? `<div class="factline num">${facts.join(" · ")}</div>` : ""}
      ${changedLine(f)}
    </summary>
    ${detail}
  </details>`;
}

// F1-11: the fight-week check (engine/check_card.py) found this bout changed
// since the card was typed - a fighter listed against someone else, or the
// bout gone from the bookmakers' event list on two checks. Said on the row
// itself, so it is seen without opening it.
function changedLine(f) {
  const ch = Array.isArray(f.changed_since_prediction) ? f.changed_since_prediction : [];
  if (!ch.length) return "";
  const day = (t) => (t ? String(t).slice(0, 10) : "");
  const say = (c) => c.what === "new_opponent"
    ? `${esc(surname(c.fighter || ""))} is now listed against ${esc(c.opponent || "someone else")} (${esc(c.source || "")}, ${esc(day(c.since))})`
    : `missing from the bookmakers' event list since ${esc(day(c.since))}`;
  return `<div class="factline"><span class="warn">Changed since the prediction:</span> ${ch.map(say).join("; ")}. The pick is for the bout as typed.</div>`;
}

/* ------------------------------------------------------- three parlays */
// One ticket a band - about 5x, about 10x, 50-100x - built by the engine with
// the function its backtest scored, so the record under each ticket is what
// tickets like it actually returned. Everything here is read from card.json:
// a ticket the card cannot honestly make is shown as missing, with the
// engine's reason, never replaced by a weaker one.
const chance = (x) => (x == null ? "—" : x < 0.1 ? pct(x, 1) : pct(x));
const mult = (m) => (m == null ? "—" : `x${m.toFixed(m < 10 ? 2 : 1)}`);

// The retired fixed-size parlays' caveat still holds, so it stays wherever it
// shows - said as what it is, since those parlays are no longer on the card.
const OLD_PARLAYS = "The fixed 2-, 3- and 4-leg parlays this card used to show: ";
const oldParlays = (t) => {
  const s = String(t || "");
  if (!s || s.startsWith(OLD_PARLAYS)) return s;
  return OLD_PARLAYS + (/^[A-Z][a-z]/.test(s) ? s[0].toLowerCase() + s.slice(1) : s);
};

// A ticket's target as a phrase, from the engine's own label: "~5x" reads
// "about 5x", "50-100x" reads "50–100x". Never typed here, so a band the
// engine moves is the band the sentence names.
const targetWords = (t) => String(t || "").replace(/^~\s*/, "about ").replace(/(\d)-(\d)/g, "$1–$2");
function listWords(words) {
  const w = words.filter(Boolean);
  const s = w.length < 2 ? (w[0] || "") : `${w.slice(0, -1).join(", ")} and ${w[w.length - 1]}`;
  return s ? s[0].toUpperCase() + s.slice(1) : "";
}

// "3-yr" for the backtest's window, from its own dates.
function windowLabel(periods) {
  const w = periods && periods.window;
  if (!w || !w[0] || !w[1]) return "Backtest";
  const y = Math.round((new Date(`${w[1]}T12:00:00Z`) - new Date(`${w[0]}T12:00:00Z`)) / 315576e5);
  return Number.isFinite(y) && y > 0 ? `${y}-yr` : "Backtest";
}

// "3-yr: 41 tickets, 6 won, ROI −12% (−45% to +30%)".
function ticketRecord(s, label) {
  if (!s) return `${label}: not measured`;
  if (!s.tickets) return `${label}: no ticket was built`;
  const iv = s.roi_low != null && s.roi_high != null
    ? ` (${signed(s.roi_low * 100, 0)}% to ${signed(s.roi_high * 100, 0)}%)` : "";
  return `${label}: ${s.tickets.toLocaleString()} tickets, ${s.wins} won${
    s.roi == null ? "" : `, ROI ${signed(s.roi * 100, 0)}%${iv}`}`;
}

const legRow = (l) => `<li><span><b>${esc(l.pick)}</b> <span class="mini">over ${esc(l.opponent)}${
    l.side === "underdog" ? " · underdog" : ""}</span><br><span class="mini">${esc(l.reason)}</span></span>
    <span class="end num">${odds(l.odds)}<br><span class="mini">${pct(l.prob)}</span></span></li>`;

function ticketPanel(t) {
  const m = t.measured;
  const record = m == null ? `<div><span class="tag warn">Not measured yet</span></div>`
    : `<div class="mini num">${esc(ticketRecord(m.window, windowLabel(m.periods)))}</div>`;
  const head = `<div class="eyebrow">${esc(t.label)} · ${esc(t.target)}</div>`;
  if (t.multiplier == null) {
    return `<div class="panel">${head}
      <div class="mini">${esc(t.missing_reason || "No ticket on this card.")}</div>${record}</div>`;
  }
  return `<div class="panel">${head}
    <div class="stat3">
      <div><div class="k">Pays</div><div class="v">${mult(t.multiplier)}</div></div>
      <div><div class="k">Chance</div><div class="v">${chance(t.prob)}</div></div>
      <div><div class="k">Market</div><div class="v">${chance(t.market_prob)}</div></div>
    </div>
    <div class="mini">Chance: every leg landing, each leg's blended chance (model and market) multiplied. Market: the same from the prices, the bookmaker's cut removed.</div>
    <ul class="list">${(t.legs || []).map(legRow).join("")}</ul>
    <div class="mini">${esc(t.blurb)}</div>
    ${record}
  </div>`;
}

function parlayTickets(d) {
  const cav = d.caveats || {};
  const old = oldParlays(cav.parlay);
  const more = [old, ...(cav.parlay_profiles_notes || [])].filter(Boolean)
    .map((t) => `<p style="margin:0">${esc(t)}</p>`).join("");
  const list = Array.isArray(d.parlay_profiles) ? d.parlay_profiles : null;
  // Empty: the engine could not even read the bands on this run. Missing: a
  // card written before the tickets existed. Either way it is said, not blank.
  if (!list || !list.length) {
    return `<div class="card"><h2>Three parlays</h2>
      <div class="mini">The tickets could not be built on this run.${list ? ""
        : " This card was written before they existed; the next engine run builds them."}</div>
      ${fold(cav.parlay_profiles || old, cav.parlay_profiles ? more : "")}</div>`;
  }
  const targets = listWords(list.map((t) => targetWords(t.target)));
  return `<div class="card">
    <h2>Three parlays</h2>
    <div class="mini">${targets ? esc(targets) : "Tickets"} from this card's priced fights, each with
      what tickets like it returned.</div>
    <div class="note"><b>The market is hard to beat.</b> Each ticket is the likeliest combination
      that reaches its payout, not a bet expected to profit: every leg pays the bookmaker's margin.</div>
    ${list.map(ticketPanel).join("")}
    ${fold(cav.parlay_profiles || old, more)}
  </div>`;
}

// A refused bout's market chances: the betting price with the bookmaker's cut
// removed, from the engine (skipped_market), labelled as the market's and
// never the model's - no pick, no bar, no grading, no parlay. A card written
// before the engine exported it says so; a bout with no usable price shows
// the engine's reason.
function marketOnly(s) {
  const m = s.market;
  if (m === undefined) {
    return `<div class="mini">No market chance on this card: it was written before refused bouts
      carried one; the next engine run adds it.</div>`;
  }
  if (!m) return "";
  const head = `<div class="mini"><b>${esc(m.label || "Market only.")}</b></div>`;
  if (m.red_prob == null || m.blue_prob == null) {
    return `${head}<div class="mini">No market chance: ${esc(m.missing_reason || "no price on file")}.</div>`;
  }
  const row = (name, p, o, book) => `<dt>${esc(name)}</dt><dd><span class="num">${pct(p, 1)}</span>
      <span class="mini">market, from ${esc(odds(o))}${book ? ` at ${esc(book)}` : ""}</span></dd>`;
  return `${head}
    <dl class="kv">${row(s.red, m.red_prob, m.red_odds, m.red_book)}${row(s.blue, m.blue_prob, m.blue_odds, m.blue_book)}</dl>
    <div class="mini">The market's number, not a model pick: never graded, never in a parlay.${
      m.seen ? ` Price seen ${esc(DESK.ago(m.seen))}.` : ""}</div>`;
}

const BOOT = {};
let CARD = null;
// P1-02: the Card tab holds two promotions. UFC is the stats model's card;
// PFL is the results model's (app/data/pfl.json). The choice is kept in the
// address (?league=pfl) and, per phone, in storage.
let LEAGUE = (() => {
  try {
    const q = new URLSearchParams(location.search).get("league");
    if (q === "pfl" || q === "ufc") return q;
    return localStorage.getItem("yourmma-league") === "pfl" ? "pfl" : "ufc";
  } catch (e) { return "ufc"; }
})();
const leagueSwitch = () => `<div class="seg league" role="group" aria-label="Promotion">
    <button type="button" data-league="ufc" aria-pressed="${LEAGUE === "ufc"}">UFC</button>
    <button type="button" data-league="pfl" aria-pressed="${LEAGUE === "pfl"}">PFL</button></div>`;
document.addEventListener("click", (e) => {
  const b = e.target.closest && e.target.closest("[data-league]");
  if (!b) return;
  const want = b.getAttribute("data-league");
  if (want === LEAGUE) return;
  LEAGUE = want;
  try { localStorage.setItem("yourmma-league", want); } catch (err) { /* private mode */ }
  try {
    const q = new URLSearchParams(location.search);
    if (want === "pfl") q.set("league", "pfl"); else q.delete("league");
    q.delete("bout");
    history.replaceState(null, "", `${location.pathname}${q.toString() ? `?${q}` : ""}`);
  } catch (err) { /* a saved file may refuse */ }
  BOOT.card();
});

// The quick view (the owner's): one day, and/or only the high-confidence
// picks, across UFC and PFL whatever the switch holds; with high confidence
// on, the bouts still to fight sort by the pick's price on file, the biggest
// payout first. The card's bet labels are not measured, so high confidence
// is a chance (the engine's, from performance.json) with its own record.
const QKEY = "yourmma-quick";
async function quickData() {
  const get = async (name) => { try { return await load(name); } catch (e) { return null; } };
  return { card: CARD || (CARD = await get("card")), pfl: PFLD || (PFLD = await get("pfl")),
    perf: PERF || (PERF = await get("performance")) };
}
const highOf = (perf) => ((perf && perf.track_record) || {}).high_confidence || null;
function quickItems({ card, pfl }) {
  const items = [];
  const ev = (card && card.event) || {};
  const when = ev.first_start || (ev.date ? `${ev.date}T12:00:00` : null);
  for (const f of (card && card.fights) || []) {
    items.push({ promo: "UFC", f, when, event: ev.name, chance: f.pick == null ? null : f.win_prob, dec: f.decimal ?? null });
  }
  if (pfl && pfl.event && pfl.chances_shown !== false) {
    for (const b of pfl.bouts || []) {
      items.push({ promo: "PFL", b, when: `${b.date || pfl.event.date}T12:00:00`, event: pfl.event.name,
        chance: b.pick == null || b.p_a == null ? null : Math.max(b.p_a, 1 - b.p_a), dec: null });
    }
  }
  return items;
}
function quickMma(data, q) {
  const hc = highOf(data.perf);
  const isHigh = (x) => hc && x.chance != null && x.chance >= hc.at_least;
  const live = quickItems(data).filter((x) => DESK.dayOf(x.when) !== "past");
  const counts = { all: null, high: 0 };
  for (const k of ["today", "tomorrow", "week"]) counts[k] = live.filter((x) => DESK.inDay(k, x.when)).length;
  const inWindow = live.filter((x) => DESK.inDay(q.day, x.when));
  counts.high = inWindow.filter(isHigh).length;
  const urec = ((data.perf && data.perf.track_record) || {}).upset_record || null;
  const dogs = inWindow.map((x) => dogOf(x, urec)).filter(Boolean);
  counts.dog = dogs.length;
  const bar = DESK.quickBar(q, counts);
  if (!DESK.quickOn(q)) return { bar, html: null };
  const dayWord = { all: "From today on", today: "Today", tomorrow: "Tomorrow", week: "The next 7 days" }[q.day];
  const row = (x, i) => x.f ? boutRow(x.f, i) : pflBout(x.b, i);
  const record = hc ? `Picks at ${pct(hc.at_least)} or more were right ${esc(hc.right)} of ${esc(hc.bouts)} ${esc(hc.scope)}${
    hc.small_sample ? ": a small sample, so read it loosely" : ""}.` : "No high-confidence record on file yet.";
  let html;
  if (q.dog) {
    const list = DESK.byPayout(dogs, (x) => x.dec);
    const rank = (x, i) => `<div class="qrank"><span class="n">${i + 1}</span><span>${esc(x.who)} · ours ${pct(x.chance)}${
        x.market != null ? ` · market ${pct(x.market)}` : ""}</span>
        <span>· pays <b>${esc(odds(x.odds, { bare: true }))}</b> <span class="mini">(${esc(x.dec.toFixed(2))})</span></span>
        <span class="mini">· ${esc(x.item.promo)}: ${esc(x.item.event || "")}</span></div>`;
    html = list.length ? `<div class="eyebrow">${esc(dayWord)} · underdogs, biggest payout first</div>
        <div class="quicklist">${list.map((x, i) => `<div>${rank(x, i)}<div class="matches">${row(x.item, i)}</div></div>`).join("")}</div>`
      : `<div class="empty">No priced underdog that clears the bar ${q.day === "all" ? "on a card still to come" : esc(dayWord.toLowerCase())}.</div>`;
  } else if (q.high) {
    const list = inWindow.filter(isHigh);
    const open = DESK.byPayout(list, (x) => x.dec);
    const rank = (x, i) => {
      const who = x.f ? x.f.pick : x.b.pick;
      const price = x.f && x.f.odds != null ? `pays <b>${esc(odds(x.f.odds, { bare: true }))}</b> <span class="mini">(${esc(Number(x.dec).toFixed(2))}${x.f.book ? `, ${esc(x.f.book)}` : ""})</span>`
        : `<span class="mini">${x.promo === "PFL" ? "results model, no prices" : "no price on file"}</span>`;
      return `<div class="qrank"><span class="n">${i + 1}</span><span>${esc(who)} · ${pct(x.chance)}</span><span>· ${price}</span>
        <span class="mini">· ${esc(x.promo)}: ${esc(x.event || "")}</span></div>`;
    };
    html = list.length ? `<div class="eyebrow">${esc(dayWord)} · biggest payout first</div>
        <div class="quicklist">${open.map((x, i) => `<div>${rank(x, i)}<div class="matches">${row(x, i)}</div></div>`).join("")}</div>`
      : `<div class="empty">No pick at ${hc ? pct(hc.at_least) : "the high-confidence level"} or more ${q.day === "all" ? "on a card still to come" : esc(dayWord.toLowerCase())}.</div>`;
  } else {
    const groups = new Map();
    for (const x of inWindow) {
      const k = `${x.promo}: ${x.event || ""}`;
      if (!groups.has(k)) groups.set(k, []);
      groups.get(k).push(x);
    }
    html = inWindow.length ? [...groups.entries()].map(([k, list]) => `<div class="eyebrow">${esc(k)} · ${esc(longDate(list[0].when.slice(0, 10)))}</div>
        <div class="matches">${list.map(row).join("")}</div>`).join("")
      : `<div class="empty">No card ${esc(dayWord.toLowerCase())}. A UFC card appears once the weekly run posts it; a PFL card once its bouts are announced.</div>`;
  }
  const note = `<p class="mini quicknote">UFC and PFL together. ${q.dog ? esc(DESK.upsetNote(urec)) : ""}${q.high
    ? `High confidence: picks the model gives ${hc ? pct(hc.at_least) : "a high chance"} or more. ${record} A bigger payout means the market rates the pick less likely: it is not a better bet by itself, and the market is hard to beat.`
    : ""} <button type="button" class="qclear" data-qclear>Back to the card</button></p>`;
  return { bar, html: note + html };
}
// An upset: the UFC corner the market pays well on (its price on file)
// that our chance gives a decent shot - the pick or the other corner.
// PFL bouts have no prices, so none is an upset here.
function dogOf(x, rec) {
  const f = x.f;
  if (!f || f.pick == null || f.win_prob == null) return null;
  const rule = DESK.upsetRule(rec);
  const other = f.pick === f.red ? f.blue : f.red;
  const sides = [
    { who: f.pick, odds: f.odds, dec: f.decimal ?? null, chance: f.win_prob, market: f.market_prob ?? null },
    { who: other, odds: f.odds_other, dec: f.decimal_other ?? null, chance: 1 - f.win_prob,
      market: f.market_prob == null ? null : 1 - f.market_prob },
  ].filter((s) => s.odds != null && DESK.isUpset(s.dec, s.chance, rule));
  return sides.length ? { ...sides[0], item: x } : null;
}
async function quickCard(el, q) {
  el.innerHTML = DESK.skeleton(3);
  const data = await quickData();
  GRADED = data.card ? cardOver(data.card, data.perf) : null;
  const qv = quickMma(data, q);
  el.innerHTML = `${DESK.banner()}
    <div class="hero"><div class="eyebrow">Quick view</div><h1>Fights</h1></div>
    ${qv.bar}${qv.html}`;
  showCompareLinks();
}
document.addEventListener("click", (e) => {
  if (DESK.quickClick(e, QKEY)) BOOT.card();
});

BOOT.card = async () => {
  const q = DESK.quickGet(QKEY);
  if (DESK.quickOn(q)) return quickCard($("view-card"), q);
  if (LEAGUE === "pfl") return pflCard();
  const el = $("view-card");
  el.innerHTML = leagueSwitch() + DESK.skeleton(4);
  let d;
  try { d = await load("card"); }
  catch (e) { return fail(el, e, "the card", () => BOOT.card()); }
  CARD = d;
  stamp();
  // F1-16: an input past its limit with the card inside two days, named.
  const ev = d.event || {};
  DESK.staleBar(d.sources, [ev.first_start || (ev.date ? `${ev.date}T23:59:59Z` : null)].filter(Boolean));
  let perf = null;
  try { perf = await load("performance"); } catch (e) { perf = null; }
  PERF = perf;
  GRADED = cardOver(d, perf);

  const priced = d.fights.filter((f) => f.odds != null).length;
  // A refused bout keeps both fighters' records: for a UFC debutant the pro
  // record is all there is to go on, and the model has nothing to add.
  const skipRow = (s) => s.red && s.blue
    ? `<div class="panel">
         <div class="sides">
           ${side("r", s.red, formLine(s.red_form), null, false)}
           ${side("b", s.blue, formLine(s.blue_form), null, false)}
         </div>
         <div class="mini">${esc(s.reason)}</div>
         ${marketOnly(s)}
       </div>`
    : `<div class="mini">${esc(s.fight)} — ${esc(s.reason)}</div>`;
  const skipped = d.skipped?.length
    ? `<div class="card"><h2>Not predicted</h2>
        <div class="mini">${d.skipped.length} of ${d.fights.length + d.skipped.length} fights: the model
          refuses a fighter it cannot measure rather than guessing.</div>
        ${d.skipped.map(skipRow).join("")}
        ${d.skipped.some((s) => s.market) ? fold(d.caveats.market_only) : ""}
       </div>` : "";

  const about = [d.caveats.intel, d.caveats.simulation].filter(Boolean)
    .map((t) => `<p style="margin:0">${esc(t)}</p>`).join("");

  const qbar = quickMma(await quickData(), DESK.quickGet(QKEY)).bar;
  el.innerHTML = `
    ${leagueSwitch()}
    ${DESK.banner()}
    ${qbar}
    <div class="hero">
      <div class="eyebrow">${esc(longDate(d.event.date))}</div>
      <h1>${esc(d.event.name ?? "Fight card")}</h1>
      <div class="facts">${[`${d.fights.length} picks`, d.fights.length ? `${priced} priced` : "",
        d.skipped?.length ? `<span class="warn">${d.skipped.length} not predicted</span>` : "",
        d.dataset_end ? `results to ${esc(shortDate(d.dataset_end))}` : ""].filter(Boolean).join(" · ")}</div>
      ${overLine(GRADED)}
    </div>
    ${fold(d.caveats.model)}
    ${d.fights.length ? `<div class="matches">${d.fights.map(boutRow).join("")}</div>`
      : `<div class="empty">No fights to predict on this card yet.</div>`}
    ${skipped}
    ${d.fights.length ? parlayTickets(d) : ""}
    ${d.fights.length ? doubtCard(d.fights, d.caveats.flag) : ""}
    ${pastCardsSection()}
    <details class="fold"><summary><span class="ic">${icon("info")}</span><span class="clip"><b>Reading the card.</b>
      ${esc(FORM_LEGEND)}</span><span class="more">More</span></summary>
      <div class="fold-body">${LEGEND}${about}</div></details>`;
  showCompareLinks();
  wirePastCards(el);
  const want = new URLSearchParams(location.search).get("bout");
  if (want) openBout(want, true);
};

/* ------------------------------------------------------------ past cards */
// Every earlier UFC card's full predictions as they stood before the first
// bout (engine/card_archive.py keeps the last card.json of each event),
// drawn with the same bout card, each pick tagged with how it went from the
// track record (performance.json's by_event), as the live card is once over.
let PERF = null;
const PAST_CARDS = new Map();

// An opened bout opens every section at once (the default), with one switch
// to fold them all, as the owner last chose on this phone.
let OPEN_ALL = (() => { try { return localStorage.getItem("yourmma-open-all") !== "0"; } catch (e) { return true; } })();
const openAllBar = () => `<div class="openall"><button type="button" class="linkbtn" data-openall>${
  OPEN_ALL ? "Fold every section" : "Open every section"}</button></div>`;
const setFolds = (box, open) => box && box.querySelectorAll(".detail details.fold").forEach((x) => { x.open = open; });
document.addEventListener("toggle", (e) => {
  const m = e.target;
  if (m && m.matches && m.matches("details.match") && m.open) setFolds(m, OPEN_ALL);
}, true);
document.addEventListener("click", (e) => {
  const b = e.target.closest && e.target.closest("[data-openall]");
  if (!b) return;
  e.preventDefault();
  OPEN_ALL = !OPEN_ALL;
  try { localStorage.setItem("yourmma-open-all", OPEN_ALL ? "1" : "0"); } catch (err) { /* private mode */ }
  document.querySelectorAll("details.match[open]").forEach((m) => setFolds(m, OPEN_ALL));
  document.querySelectorAll("[data-openall]").forEach((x) => { x.textContent = OPEN_ALL ? "Fold every section" : "Open every section"; });
});
const pastCardsSection = () => `<div class="card" id="past-cards"><details class="cardfold">
    <summary><div class="cf-head"><h2>${icon("calendar")} Past cards</h2>${icon("chevron")}</div>
      <div class="take">Each earlier card's full predictions as they stood before the first bout, with how each pick went.</div></summary>
    <div class="cardfold-body"><div class="chips past-chips" data-pastchips role="group" aria-label="Pick a card"></div><div data-pastcard></div></div></details></div>`;
function wirePastCards(el) {
  const box = el.querySelector("#past-cards");
  if (!box) return;
  const fold = box.querySelector("details");
  const body = box.querySelector("[data-pastcard]"), chips = box.querySelector("[data-pastchips]");
  let idx = null;
  const show = (i) => {
    chips.querySelectorAll("[data-pc]").forEach((b) => b.setAttribute("aria-pressed", String(Number(b.getAttribute("data-pc")) === i)));
    showPastCard(body, idx[i]);
  };
  fold.addEventListener("toggle", async () => {
    if (!fold.open || idx) return;
    body.innerHTML = DESK.skeleton(2);
    try { idx = (await load("cards/index")).cards || []; }
    catch (e) { idx = null; body.innerHTML = `<div class="note">Past cards could not be loaded: ${esc(e.message)}.</div>`; return; }
    const now = CARD && CARD.event;
    idx = idx.filter((r) => !(now && r.date === now.date && r.name === now.name));
    if (!idx.length) { body.innerHTML = `<div class="empty">No earlier card on file yet.</div>`; return; }
    chips.innerHTML = idx.map((r, i) => `<button type="button" class="chip" data-pc="${i}" aria-pressed="${i === 0}">${esc(shortDate(r.date))} · ${esc(r.name || "card")}</button>`).join("");
    chips.querySelectorAll("[data-pc]").forEach((b) => b.addEventListener("click", () => show(Number(b.getAttribute("data-pc")))));
    show(0);
  });
}
async function showPastCard(body, r) {
  body.setAttribute("data-showing", r.key);
  body.innerHTML = DESK.skeleton(2);
  let c = PAST_CARDS.get(r.key);
  if (!c) {
    try { c = await load(r.file.replace(/\.json$/, "")); PAST_CARDS.set(r.key, c); }
    catch (e) { body.innerHTML = `<div class="note">That card could not be loaded: ${esc(e.message)}.</div>`; return; }
  }
  if (body.getAttribute("data-showing") !== r.key) return;
  const graded = cardOver(c, PERF);
  // The bout card reads the graded results from GRADED: this card's, while it is drawn.
  const live = GRADED;
  let bouts;
  try { GRADED = graded; bouts = (c.fights || []).map(boutRow).join(""); } finally { GRADED = live; }
  // A past card with no row in the track record had no pick logged before
  // its first bout, or none graded since: it is not part of the record.
  const how = !graded || graded.graded == null ? "not in the track record: no graded pick on file for this card"
    : `${graded.correct} of ${graded.graded} picks right${graded.void ? ` · ${graded.void} void` : ""}`;
  const skipped = (c.skipped || []).length ? `<div class="mini" style="margin-top:8px">Not predicted: ${
    c.skipped.map((x) => `${esc(x.fight || [x.red, x.blue].filter(Boolean).join(" vs "))} (${esc(x.reason || "no reason given")})`).join("; ")}</div>` : "";
  body.innerHTML = `<div class="past-head"><b>${esc(c.event.name || "Card")}</b><div class="mini">${esc(longDate(c.event.date))} · ${esc(how)}</div></div>
    ${bouts ? `<div class="matches">${bouts}</div>` : `<div class="empty">No bout was predicted on this card.</div>`}${skipped}`;
}

/* ------------------------------------------------------------------ PFL */
// P1-02. The results model's card: who beat whom, in every promotion - no
// fight statistics exist for PFL bouts. Its PFL record (registered test
// P1-01) sits above the bouts; every sentence about it is built from
// pfl.json, which builds it from the test's result file.
let PFLD = null;
const won = (f) => f.new ? "no bouts on file" : `${f.wins} wins in ${f.bouts} bouts`;
function pflFighter(f) {
  if (f.new) return `<li><b>${esc(f.name)}</b> - no bout on file: starts at the base rating, so the chance says more about the other fighter.</li>`;
  const bits = [won(f), f.finishes ? `${f.finishes} by finish` : "", f.ko_losses ? `${f.ko_losses} KO/TKO loss${f.ko_losses > 1 ? "es" : ""}` : "",
    f.streak ? (f.streak > 0 ? `won last ${f.streak}` : `lost last ${-f.streak}`) : "",
    f.last ? `last fought ${shortDate(f.last)}` : "", f.elo != null ? `rating ${Math.round(f.elo)}` : ""].filter(Boolean);
  return `<li><b>${esc(f.name)}</b> - ${esc(bits.join(" · "))}</li>`;
}
function pflBout(b, i) {
  const aPicked = b.pick != null && b.pick === b.a.name;
  const share = b.p_a;
  const bar = share == null ? `<div class="probbar none"><i style="flex:1"></i></div>`
    : `<div class="probbar${b.pick != null ? " has-pick" : ""}" role="img" aria-label="${esc(b.a.name)} ${pct(share)}, ${esc(b.b.name)} ${pct(1 - share)}">
         <i class="r${aPicked ? " pk" : ""}" style="flex:${share}"></i><i class="b${b.pick != null && !aPicked ? " pk" : ""}" style="flex:${1 - share}"></i></div>`;
  const badges = [i === 0 ? `<span class="badge accent">Main event</span>` : "",
    b.weight ? `<span class="badge">${esc(b.weight)}</span>` : ""].filter(Boolean);
  const tags = [b.a.new || b.b.new ? `<span class="tag warn">New on file: ${esc([b.a, b.b].filter((f) => f.new).map((f) => surname(f.name)).join(", "))}</span>` : ""];
  const pickChip = b.pick == null ? `<span class="mini">No pick</span>`
    : `<span class="pick">${icon("check")}<span class="sr">Pick: </span>${esc(surname(b.pick))}</span>`;
  const chev = `<span class="chev">${icon("chevron")}</span>`;
  return `<details class="match pfl">
    <summary>
      <div class="match-top">${badges.join("")}${chev}</div>
      <div class="sides">
        ${side("r", b.a.name, esc(won(b.a)), share, aPicked)}
        ${side("b", b.b.name, esc(won(b.b)), share == null ? null : 1 - share, b.pick != null && !aPicked)}
      </div>
      ${bar}
      <div class="pickline">${pickChip}${tags.join("")}</div>
    </summary>
    <div class="detail"><div class="mini" style="margin-bottom:6px">On file, all promotions:</div>
      <ul class="pfl-on-file">${pflFighter(b.a)}${pflFighter(b.b)}</ul></div>
  </details>`;
}
// The test's own numbers, as a record card. A chance band whose favourites
// won clearly less often than the model said is named under the table.
function pflRecord(rec) {
  if (!rec || rec.missing_reason) return `<div class="note">${esc(rec ? rec.missing_reason : "no PFL record on file")}</div>`;
  const cal = Array.isArray(rec.calibration) ? rec.calibration : [];
  const over = Array.isArray(rec.overconfident) ? rec.overconfident : [];
  const p65 = rec.picks_65;
  return `<div class="card"><h2>How it has done on PFL</h2>
    <p style="margin:0 0 8px">${esc(rec.sentence)}</p>
    ${p65 && p65.bouts && p65.at_least ? `<div class="mini">Picks at ${pct(p65.at_least)} or more: won ${pct(p65.won)} of ${p65.bouts}.</div>` : ""}
    ${cal.length ? `<table class="pfl-cal num"><thead><tr><th>Model's chance</th><th>Bouts</th><th>Said</th><th>Won</th></tr></thead><tbody>
      ${cal.map((c) => `<tr><td>${esc(c.band)}</td><td>${c.bouts}</td><td>${pct(c.mean_chance)}</td><td>${pct(c.favourite_won)}</td></tr>`).join("")}
      </tbody></table>` : ""}
    ${over.map((c) => `<div class="mini warn">In the ${esc(c.band)} band the favourite won ${pct(c.favourite_won)} of ${c.bouts} against the ${pct(c.mean_chance)} the model gave: read chances there as less sure than they look.</div>`).join("")}
  </div>`;
}
async function pflCard() {
  const el = $("view-card");
  el.innerHTML = leagueSwitch() + DESK.skeleton(3);
  DESK.staleBar([], []);
  let d;
  try { d = PFLD || (PFLD = await load("pfl")); }
  catch (e) { return fail(el, e, "the PFL card", () => { PFLD = null; BOOT.card(); }); }
  if (LEAGUE !== "pfl") return;
  const qbar = quickMma(await quickData(), DESK.quickGet(QKEY)).bar;
  if (LEAGUE !== "pfl") return;
  const s = $("stamp");
  if (s) s.textContent = d.generated ? `PFL updated ${DESK.ago(d.generated)}` : "Fight Desk";
  const cav = d.caveats || {};
  const about = `<details class="fold"><summary><span class="ic">${icon("info")}</span><span class="clip">${esc(cav.results_only || "")}</span><span class="more">More</span></summary>
    <div class="fold-body">${[cav.new, cav.pfl_only_refresh, d.event && d.event.source ? `Bouts from Wikipedia: ${d.event.source}.` : ""]
      .filter(Boolean).map((t) => `<p style="margin:0 0 6px">${esc(t)}</p>`).join("")}</div></details>`;
  const upcoming = (d.upcoming || []).filter((u) => !d.event || u.name !== d.event.name);
  const next = upcoming.length ? `<div class="card"><h2>Next PFL events</h2><ul class="pfl-next">${upcoming.map((u) =>
    `<li><span>${esc(u.name)}</span><span class="mini">${esc(shortDate(u.date))}</span></li>`).join("")}</ul>
    <div class="mini">Bouts appear once Wikipedia lists them; checked daily.</div></div>` : "";
  if (!d.event) {
    const last = d.last_event ? `Last event: ${d.last_event.name}, ${shortDate(d.last_event.date)}.` : "";
    el.innerHTML = `${leagueSwitch()}${DESK.banner()}${qbar}
      <div class="hero"><div class="eyebrow">PFL</div><h1>No PFL card to predict yet</h1>
        <div class="facts">${esc(d.missing_reason || "no card on file")}${d.data_through ? ` · results to ${esc(shortDate(d.data_through))}` : ""}</div></div>
      <div class="empty">${esc(last)} The next card appears here once its bouts are announced; checked daily.</div>
      ${next}${pflRecord(d.record)}${about}`;
    return;
  }
  const picks = d.bouts.filter((b) => b.pick != null).length;
  const fresh = d.bouts.filter((b) => b.a.new || b.b.new).length;
  el.innerHTML = `${leagueSwitch()}${DESK.banner()}${qbar}
    <div class="hero">
      <div class="eyebrow">${esc(longDate(d.event.date))} · PFL</div>
      <h1>${esc(d.event.name)}</h1>
      <div class="facts">${[`${picks} picks`, "results only, no prices",
        fresh ? `<span class="warn">${fresh} with a fighter new on file</span>` : "",
        d.data_through ? `results to ${esc(shortDate(d.data_through))}` : ""].filter(Boolean).join(" · ")}</div>
    </div>
    ${d.chances_shown === false ? `<div class="note">${esc(d.record && d.record.sentence || "")}</div>` : ""}
    ${d.bouts.length ? `<div class="matches">${d.bouts.map(pflBout).join("")}</div>` : `<div class="empty">No bouts listed yet.</div>`}
    ${pflRecord(d.record)}${next}${about}`;
}

// The header's second line: when the card was made and how far the data runs.
function stamp() {
  const s = $("stamp");
  if (!s || !CARD || LEAGUE === "pfl") return;
  const made = CARD.generated ? DESK.ago(CARD.generated) : "";
  s.textContent = made ? `Updated ${made}` : "Fight Desk";
}

/* --------------------------------------------------------------- compare */
let FIGHTERS = null, NAMES = null, M = null, FORM = null;

function fighterById(id) {
  const row = FIGHTERS.index.get(id);
  if (!row) return null;
  const out = {};
  FIGHTERS.columns.forEach((c, i) => { out[c] = row[i]; });
  return out;
}

const int = (x) => (x == null ? "—" : String(Math.round(x)));
// A height or reach outside the band matchup.js trusts is a scrape's units
// bug (381 cm), shown as unmeasured - as the size line under it already does.
const inBand = (v, what) => {
  const C = FIGHTERS.constants;
  return v == null || v < C[`${what}_MIN_CM`] || v > C[`${what}_MAX_CM`] ? null : v;
};
// A no-break space keeps each unit with its number, so a label wraps
// between words and never strands "min" on a line of its own.
const TAPE = [
  ["UFC record", (s) => (s.cd_wins == null ? null
    : `${Math.round(s.cd_wins)}–${Math.round(s.cd_losses)}`), "high"],
  ["UFC bouts", (s) => s.cd_bouts, "high", int],
  ["Win rate", (s) => s.cd_win_rate, "high", pct],
  ["Height", (s) => inBand(s.height_cm, "HEIGHT"), "high", (v) => (v == null ? "—" : `${v.toFixed(0)} cm`)],
  ["Reach", (s) => inBand(s.reach_cm, "REACH"), "high", (v) => (v == null ? "—" : `${v.toFixed(0)} cm`)],
  ["Strikes landed per min", (s) => s.cd_slpm, "high"],
  ["Striking accuracy", (s) => s.cd_str_acc, "high", pct],
  ["Strikes absorbed per min", (s) => s.cd_sapm, "low"],
  ["Striking defence", (s) => s.cd_str_def, "high", pct],
  ["Takedowns per 15 min", (s) => s.cd_td_per15, "high"],
  ["Takedown defence", (s) => s.cd_td_def, "high", pct],
  ["Submission att per 15 min", (s) => s.cd_sub_per15, "high"],
  ["Control share", (s) => s.cd_ctrl_share, "high", pct],
  ["Knockdowns per 15 min", (s) => s.cd_kd_per15, "high"],
];

// Every gauge is drawn on the same scale: three standard deviations of that
// advantage across the league. Without one shared scale a small edge in a
// narrow statistic would look like a large one.
// Each format is [number, unit], so the unit sits under its number.
const GAUGES = [
  ["Striking", "strikingAdvantage", "STRIKE_ADV_SD", (v) => [signed(v, 2), "strikes/min"]],
  ["Control", "controlAdvantage", "CTRL_ADV_SD", (v) => [signed(v, 1), "sec/min"]],
  ["Takedowns", "takedownAdvantage", "TD_ADV_SD", (v) => [signed(v * 15, 2), "per 15 min"]],
  ["Submissions", "submissionAdvantage", "SUB_ADV_SD", (v) => [signed(v * 15, 2), "per 15 min"]],
];

function renderCompare(redId, blueId) {
  const out = $("compare-out");
  if (!redId || !blueId) {
    out.innerHTML = `<div class="empty">Pick a fighter for each corner to see the tale of the tape
      and who has the edge where.${CARD && CARD.fights.length ? `<br><br>Or start from this weekend's card:` : ""}</div>
      ${cardShortcuts()}`;
    return;
  }
  if (redId === blueId) {
    out.innerHTML = `<div class="note">Those are the same fighter.</div>`;
    return;
  }
  const a = fighterById(redId), b = fighterById(blueId);
  const fa = FORM(a), fb = FORM(b);
  const C = FIGHTERS.constants;

  const tape = TAPE.map(([label, get, better, fmt]) => {
    const va = get(a), vb = get(b);
    const f = fmt || ((v) => (v == null ? "—" : typeof v === "number" ? num(v) : v));
    let aw = "", bw = "";
    if (typeof va === "number" && typeof vb === "number" && va !== vb) {
      const aBetter = better === "high" ? va > vb : va < vb;
      aw = aBetter ? "win r" : ""; bw = aBetter ? "" : "win b";
    }
    return `<div class="l num ${aw}">${f(va)}</div>
            <div class="lab">${label}</div>
            <div class="r2 num ${bw}">${f(vb)}</div>`;
  }).join("");

  const gauges = GAUGES.map(([label, fn, sd, fmt]) => {
    const v = M[fn](fa, fb);
    if (v == null || !Number.isFinite(v)) {
      return `<div class="adv-row"><div class="lab">${label}</div>
        <div class="gauge"><div class="mid"></div></div>
        <div class="advval">not measured</div></div>`;
    }
    const scale = C[sd] * 3;
    const frac = Math.max(-1, Math.min(1, v / scale));
    const half = Math.abs(frac) * 50;
    // Red's edge grows to the left, under the red column of the tape.
    const sideCss = frac >= 0
      ? `right:50%;width:${half}%;background:var(--red)`
      : `left:50%;width:${half}%;background:var(--blue)`;
    const [n, u] = fmt(v);
    return `<div class="adv-row"><div class="lab">${label}</div>
      <div class="gauge" role="img" aria-label="${label}: ${n} ${u}">
        <div class="mid"></div><i style="${sideCss}"></i>
      </div>
      <div class="advval num">${n}<small>${u}</small></div></div>`;
  }).join("");

  const size = M.sizeAdvantage(fa, fb);
  const height = M.heightAdvantage(fa, fb);
  const reach = M.reachAdvantage(fa, fb);

  out.innerHTML = `
    <div class="card">
      <div class="tape">
        <div class="l head">${esc(NAMES[redId])}</div><div class="lab"></div><div class="r2 head">${esc(NAMES[blueId])}</div>
        ${tape}
      </div>
    </div>
    <div class="card">
      <h2>Matchup advantage</h2>
      <div class="mini">Each fighter's offence against the other's defence,
        not a difference of two averages. Bars run
        <span style="color:var(--red-ink)">${esc(NAMES[redId])}</span> left,
        <span style="color:var(--blue-ink)">${esc(NAMES[blueId])}</span> right,
        on a shared scale of three league standard deviations.</div>
      <div class="adv">${gauges}</div>
      <div class="mini">Size ${Number.isFinite(size) ? `${signed(size, 2)} SD` : "not measured"}
        · height ${Number.isFinite(height) ? `${signed(height, 0)} cm` : "—"}
        · reach ${Number.isFinite(reach) ? `${signed(reach, 0)} cm` : "—"}</div>
    </div>
    <div class="note">These are the same formulas the engine uses, run here on
      each fighter's record as it stands today. They describe the matchup; they
      are not the model's win probability, which needs the full pipeline and
      appears on the Card tab.</div>`;
}

// This weekend's bouts as one-tap pairs, for the fighters the archive knows.
function cardShortcuts() {
  if (!CARD || !NAMES) return "";
  const idOf = (n) => (NAMES.order.find(([, x]) => x === n) || [])[0];
  const pairs = CARD.fights.map((f) => [idOf(f.red), idOf(f.blue), f]).filter(([a, b]) => a && b).slice(0, 8);
  if (!pairs.length) return "";
  return `<div class="chips" style="justify-content:center">${pairs.map(([a, b, f]) =>
    `<button class="chip" type="button" data-pair="${esc(a)}|${esc(b)}">${esc(surname(f.red))} v ${esc(surname(f.blue))}</button>`).join("")}</div>`;
}

// A search box with its suggestions as buttons underneath. A datalist was
// used before; phones show it badly or not at all.
// "Lone’er" typed on an iPhone, "Abdul Rakhman", "alex volkanovski": the
// phone's curly apostrophe, a space for a hyphen, a short first name.
const foldName = (t) => String(t || "").normalize("NFKD").replace(/[\u0300-\u036f]/g, "")
  .toLowerCase().replace(/[’‘'.]/g, "").replace(/[-\s]+/g, " ").trim();
function attachPicker(inputId, listId, onPick) {
  const input = $(inputId);
  const list = $(listId);
  const close = () => { list.innerHTML = ""; list.hidden = true; };
  input.addEventListener("input", () => {
    const q = foldName(input.value);
    if (q.length < 2) { close(); onPick(null); return; }
    const words = q.split(" ");
    // Six, so the list clears an iPhone keyboard.
    const hits = NAMES.order.filter(([, , f]) => words.every((w) => f.includes(w))).slice(0, 6);
    const exact = hits.find(([, , f]) => f === q);
    onPick(exact ? exact[0] : null);
    if (exact && hits.length === 1) { close(); return; }
    list.hidden = !hits.length;
    list.innerHTML = hits.map(([id, n]) => {
      const s = fighterById(id);
      const rec = s && s.cd_wins != null ? `${Math.round(s.cd_wins)}–${Math.round(s.cd_losses)} UFC` : "";
      return `<button type="button" data-id="${esc(id)}"><span>${esc(n)}</span><span class="mini">${esc(rec)}</span></button>`;
    }).join("");
  });
  // Enter takes the first suggestion, as the keyboard's Search key promises.
  input.addEventListener("keydown", (e) => {
    if (e.key !== "Enter") return;
    e.preventDefault();
    const b = list.querySelector("button[data-id]");
    if (b) b.click();
    input.blur();
  });
  input.addEventListener("focus", () => setTimeout(() => {
    input.select();
    input.closest(".field").scrollIntoView({ block: "start", behavior: DESK.calm() ? "auto" : "smooth" });
  }, 0));
  list.addEventListener("click", (e) => {
    const b = e.target.closest("button[data-id]");
    if (!b) return;
    const id = b.getAttribute("data-id");
    input.value = NAMES[id];
    close();
    onPick(id);
  });
}

BOOT.compare = async () => {
  const el = $("view-compare");
  el.innerHTML = DESK.skeleton(2);
  try {
    const [f, n, c] = await Promise.all([
      load("fighters"), load("names"), load("constants")]);
    FIGHTERS = {
      columns: f.columns,
      constants: c.matchup,
      index: new Map(f.ids.map((id, i) => [id, f.values[i]])),
    };
    NAMES = n.names;
    NAMES.order = Object.entries(n.names)
      .map(([id, name]) => [id, name, foldName(name)])
      .sort((a, b) => a[1].localeCompare(b[1]));
    M = makeMatchup(c.matchup);
    FORM = makeForm(c.matchup);
  } catch (e) { return fail(el, e, "the fighter database", () => BOOT.compare()); }
  if (!CARD) { try { CARD = await load("card"); } catch (e) { /* shortcuts only */ } }

  el.innerHTML = `
    <div class="hero">
      <div class="eyebrow">Head to head</div>
      <h1>Compare any two fighters</h1>
      <p class="lede">${FIGHTERS.index.size.toLocaleString()} fighters, each
        described only by the bouts they had actually fought.</p>
    </div>
    <div class="card pickers">
      <div class="field r">
        <label for="pick-red">Red corner</label>
        <input id="pick-red" autocomplete="off" autocorrect="off" autocapitalize="words" spellcheck="false"
               enterkeyhint="search" placeholder="Search a fighter">
        <div class="suggest" id="list-red" hidden></div>
      </div>
      <div class="field b">
        <label for="pick-blue">Blue corner</label>
        <input id="pick-blue" autocomplete="off" autocorrect="off" autocapitalize="words" spellcheck="false"
               enterkeyhint="search" placeholder="Search a fighter">
        <div class="suggest" id="list-blue" hidden></div>
      </div>
    </div>
    <div id="compare-out"></div>`;

  let redId = null, blueId = null;
  const keep = () => pairToUrl(redId && NAMES[redId], blueId && NAMES[blueId]);
  attachPicker("pick-red", "list-red", (id) => { redId = id; keep(); renderCompare(redId, blueId); });
  attachPicker("pick-blue", "list-blue", (id) => { blueId = id; keep(); renderCompare(redId, blueId); });
  $("compare-out").addEventListener("click", (e) => {
    const b = e.target.closest("[data-pair]");
    if (!b) return;
    [redId, blueId] = b.getAttribute("data-pair").split("|");
    $("pick-red").value = NAMES[redId];
    $("pick-blue").value = NAMES[blueId];
    keep();
    renderCompare(redId, blueId);
  });
  // A pair by name, from a bout's link or the page address.
  const idByName = (name) => (NAMES.order.find(([, x]) => x === name) || [])[0] || null;
  applyPair = (red, blue) => {
    const r = idByName(red), b = idByName(blue);
    if (!r || !b) return;
    [redId, blueId] = [r, b];
    $("pick-red").value = NAMES[r];
    $("pick-blue").value = NAMES[b];
    renderCompare(redId, blueId);
  };
  const q = new URLSearchParams(location.search);
  if (q.get("red") && q.get("blue")) applyPair(q.get("red"), q.get("blue"));
  else renderCompare(null, null);
};

/* ---------------------------------------------------------------- record */
function lineChart(rows, key, opts) {
  const W = 600, H = 210, L = 72, R = 12, T = 16, B = 40;
  const tick = (v) => (opts.fmt ? opts.fmt(v) : v.toFixed(2));
  const xs = rows.map((r) => r.year);
  const ys = rows.map((r) => r[key]);
  const lo = Math.min(opts.floor, ...ys), hi = Math.max(...ys);
  const pad = (hi - lo) * 0.12 || 0.02;
  const y0 = lo - pad, y1 = hi + pad;
  const X = (i) => L + (i / (rows.length - 1)) * (W - L - R);
  const Y = (v) => T + (1 - (v - y0) / (y1 - y0)) * (H - T - B);
  const path = ys.map((v, i) => `${i ? "L" : "M"}${X(i).toFixed(1)},${Y(v).toFixed(1)}`).join("");
  const area = `${path}L${X(ys.length - 1).toFixed(1)},${(H - B).toFixed(1)}L${X(0).toFixed(1)},${(H - B).toFixed(1)}Z`;
  const ticks = [y0 + (y1 - y0) * 0.1, (y0 + y1) / 2, y1 - (y1 - y0) * 0.1];
  return `<svg viewBox="0 0 ${W} ${H}" role="img"
    aria-label="${opts.label}">
    <defs><linearGradient id="g-${key}" x1="0" x2="0" y1="0" y2="1">
      <stop offset="0" stop-color="var(--blue)" stop-opacity=".28"/><stop offset="1" stop-color="var(--blue)" stop-opacity="0"/></linearGradient></defs>
    ${ticks.map((t) => `<line x1="${L}" x2="${W - R}" y1="${Y(t).toFixed(1)}"
        y2="${Y(t).toFixed(1)}" stroke="var(--line-soft)" stroke-width="1"/>
      <text x="${L - 6}" y="${(Y(t) + 6).toFixed(1)}" text-anchor="end"
        font-size="17" font-family="Inter,system-ui,sans-serif"
        fill="var(--ink-3)">${tick(t)}</text>`).join("")}
    ${opts.rule != null ? `<line x1="${L}" x2="${W - R}" y1="${Y(opts.rule).toFixed(1)}"
        y2="${Y(opts.rule).toFixed(1)}" stroke="var(--ink-3)" stroke-width="1"
        stroke-dasharray="3 3"/>` : ""}
    <path d="${area}" fill="url(#g-${key})"/>
    <path d="${path}" fill="none" stroke="var(--blue)" stroke-width="3.6"
      stroke-linejoin="round" stroke-linecap="round"/>
    ${ys.map((v, i) => `<circle cx="${X(i).toFixed(1)}" cy="${Y(v).toFixed(1)}"
        r="${i === ys.length - 1 ? 6.5 : 4.5}" fill="var(--blue)"
        stroke="var(--surface)" stroke-width="2.5"><title>${xs[i]}: ${opts.fmt ? opts.fmt(v) : v.toFixed(3)}</title></circle>`).join("")}
    ${xs.map((x, i) => (i % 2 === 0 || i === xs.length - 1
      ? `<text x="${X(i).toFixed(1)}" y="${H - 8}" text-anchor="${i === xs.length - 1 ? "end" : "middle"}"
          font-size="17" font-family="Inter,system-ui,sans-serif"
          fill="var(--ink-3)">${String(x).slice(2)}</text>` : "")).join("")}
  </svg>`;
}

function roiChart(rows) {
  const W = 600, H = 210, L = 72, R = 12, T = 16, B = 40;
  const vals = rows.map((r) => r.roi);
  const hi = Math.max(0.02, ...vals), lo = Math.min(-0.02, ...vals);
  const X = (i) => L + (i / rows.length) * (W - L - R);
  const bw = ((W - L - R) / rows.length) - 3;
  const Y = (v) => T + (1 - (v - lo) / (hi - lo)) * (H - T - B);
  const zero = Y(0);
  return `<svg viewBox="0 0 ${W} ${H}" role="img"
    aria-label="Flat-stake return by year, model strategy">
    ${[hi, 0, lo].map((t) => `<text x="${L - 6}" y="${(Y(t) + 6).toFixed(1)}"
        text-anchor="end" font-size="17" font-family="Inter,system-ui,sans-serif"
        fill="var(--ink-3)">${(t * 100).toFixed(0)}%</text>`).join("")}
    ${rows.map((r, i) => {
      const y = Y(r.roi), h = Math.max(1.5, Math.abs(y - zero));
      const up = r.roi >= 0;
      return `<rect x="${X(i).toFixed(1)}" y="${(up ? y : zero).toFixed(1)}"
        width="${bw.toFixed(1)}" height="${h.toFixed(1)}" rx="3"
        fill="${up ? "var(--gain)" : "var(--loss)"}">
        <title>${r.label}: ${(r.roi * 100).toFixed(1)}% over ${r.bets} bets</title></rect>`;
    }).join("")}
    <line x1="${L}" x2="${W - R}" y1="${zero.toFixed(1)}" y2="${zero.toFixed(1)}"
      stroke="var(--ink-3)" stroke-width="1"/>
    ${rows.map((r, i) => (i % 2 === 0 || i === rows.length - 1
      ? `<text x="${(X(i) + bw / 2).toFixed(1)}" y="${H - 8}" text-anchor="middle"
          font-size="17" font-family="Inter,system-ui,sans-serif"
          fill="var(--ink-3)">${String(r.label).slice(2)}</text>` : "")).join("")}
  </svg>`;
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

// The parlay profiles on the Record tab: the backtest the tickets are scored
// by (read from its file by the engine; absent when it has not been run) and
// the logged tickets' live record since. A performance.json built before the
// profiles existed draws nothing.
// Every backtest row says what it is: the named profile, mixed on its own (the
// pre-registered comparison), the shipped fallback, the control, the props.
const ROLE_WORD = {
  named: "this profile", "pre-registered": "mixed alone", shipped: "mixed, else this profile",
  control: "market only", props: "as KO/sub props",
};

function parlayRecord(pp) {
  if (!pp) return "";
  const bt = pp.backtest, live = pp.live || {};
  const roiCell = (s) => (!s || !s.tickets || s.roi == null ? `<td class="n">—</td>`
    : `<td class="n ${s.roi >= 0 ? "gain" : "loss"}">${signed(s.roi * 100, 0)}%${
      s.roi_low != null && s.roi_high != null
        ? `<span class="mini">${signed(s.roi_low * 100, 0)} to ${signed(s.roi_high * 100, 0)}</span>` : ""}</td>`);
  const dev = bt && bt.periods && bt.periods.dev
    ? `Dev ${String(bt.periods.dev[0]).slice(0, 4)}–${String(bt.periods.dev[1]).slice(0, 4)}` : "Dev";
  const rows = bt ? (bt.rows || []).map((r) => `
    <tr class="has-sub"><td><b>${esc(r.label)}</b><br><span class="mini">${esc(r.target)}${
      ROLE_WORD[r.role] ? ` · ${esc(ROLE_WORD[r.role])}` : ""}</span>${
      r.shipped ? ` <span class="tag good">ships</span>` : ""}</td>
      <td class="n">${r.window && r.window.tickets != null ? r.window.tickets.toLocaleString() : "—"}</td>
      <td class="n">${r.window && r.window.tickets ? r.window.wins : "—"}</td>
      ${roiCell(r.window)}</tr>
    <tr class="sub"><td colspan="4">${esc(ticketRecord(r.dev, dev))}</td></tr>`).join("") : "";
  const backtest = bt ? `
    <div class="mini">One ticket a card per profile, built point in time from the prices and records
      known before each card; flat stake, one unit a ticket. Window ${esc(bt.periods?.window?.[0] ?? "—")}
      to ${esc(bt.periods?.window?.[1] ?? "—")}${bt.cards?.window != null ? `, ${bt.cards.window} cards` : ""}.</div>
    <div class="scroll"><table>
      <thead><tr><th>${esc(windowLabel(bt.periods))}</th><th class="n">Tickets</th><th class="n">Won</th>
        <th class="n">Return a ticket</th></tr></thead>
      <tbody>${rows}</tbody>
    </table></div>`
    : `<div class="note warnbox"><b>Not measured yet.</b> The tickets' record is read from a backtest
        the engine has to run (<code>experiments/parlay_profiles.py</code>); it is not carried in the
        app as a constant.</div>`;

  const profiles = Object.values(live.profiles || {});
  const liveRows = profiles.map((p) => `<li><span><b>${esc(p.label)} ${esc(p.target)}</b><br><span class="mini">${
      p.settled} settled, ${p.won} won${p.void ? `, ${p.void} void` : ""}${p.pending ? ` · ${p.pending} to come` : ""}${
      p.none ? ` · ${p.none} card${p.none === 1 ? "" : "s"} with no ticket` : ""}</span></span>
      <span class="end num">${p.units == null ? "—" : `${signed(p.units, 2)} u`}<br><span class="mini">${
        p.roi == null ? "no ticket settled" : `ROI ${signed(p.roi * 100, 0)}%`}</span></span></li>`).join("");
  const STATUS = { won: "won", lost: "lost", void: "void", pending: "to come" };
  // The engine's label for the profile, never one typed here.
  const labelOf = (k) => ((live.profiles || {})[k] || {}).label || k || "";
  const recent = (live.last || []).map((t) => `<li><span><b>${esc(labelOf(t.profile))}</b> <span class="mini">${esc(t.event_date)}</span><br><span class="mini">${
      (t.legs || []).map((l) => esc(surname(l.pick))).join(" · ")}</span></span>
      <span class="end num">${mult(t.multiplier)}<br><span class="mini">${esc(STATUS[t.status] || t.status || "")}${
        t.profit != null && t.status !== "pending" ? ` ${signed(t.profit, 2)}` : ""}</span></span></li>`).join("");
  const more = (bt && bt.caveats || []).map((c) => `<p style="margin:0">${esc(c)}</p>`).join("");

  return `<div class="card">
    <h2>Parlay profiles</h2>
    <div class="note"><b>The market is hard to beat.</b> These tickets are the card's likeliest
      combinations at each payout, not bets expected to profit.</div>
    ${backtest}
    <div class="eyebrow">Live, logged before each card</div>
    ${liveRows ? `<ul class="list">${liveRows}</ul>` : `<div class="mini">No ticket logged yet.</div>`}
    ${recent ? `<ul class="list">${recent}</ul>` : ""}
    ${fold(pp.caveats && pp.caveats.profiles, more)}
    ${fold(oldParlays(pp.caveats && pp.caveats.parlay))}
  </div>`;
}

BOOT.record = async () => {
  const el = $("view-record");
  el.innerHTML = DESK.skeleton(2);
  let d;
  try { d = await load("performance"); }
  catch (e) { return fail(el, e, "the record", () => BOOT.record()); }

  const t = d.track_record;
  const meta = d.strategy_meta || {};
  const from = meta.confirm_from;
  const strategies = (d.strategies || []).map((s) => `
    <tr class="has-sub"><td><b>${esc(s.name)}</b></td>
      <td class="n">${s.bets == null ? "—" : s.bets.toLocaleString()}</td>
      <td class="n">${pct(s.hit_rate, 1)}</td>
      <td class="n ${s.roi == null ? "" : s.roi >= 0 ? "gain" : "loss"}">${s.roi == null ? "—" : `${signed(s.roi * 100, 1)}%`}${
        Array.isArray(s.interval) && s.interval[0] != null
          ? `<span class="mini">${signed(s.interval[0] * 100, 1)} to ${signed(s.interval[1] * 100, 1)}</span>` : ""}</td></tr>
    <tr class="sub"><td colspan="4">${esc(s.description)}</td></tr>`).join("");

  // Does betting the picks make money? The answer, up front.
  const ms = (d.strategies || []).find((s) => s.name === "MODEL");
  const iv = ms && Array.isArray(ms.interval) && ms.interval[0] != null ? ms.interval : null;
  const bettingTile = ms && ms.roi != null ? `<div class="tile wide"><div class="k">Betting every pick${from != null ? ` since ${esc(from)}` : ""}</div>
      <div class="v ${ms.roi >= 0 ? "gain" : "loss"}">${signed(ms.roi * 100, 1)}%</div>
      <div class="s">return a bet over ${ms.bets.toLocaleString()} priced bets${
        iv ? `, somewhere between ${signed(iv[0] * 100, 1)}% and ${signed(iv[1] * 100, 1)}%` : ""}.</div>
      <div class="s">${esc(modelVerdict(d))}</div></div>` : "";

  const auc = (d.auc_by_year || []).filter((r) => r.auc != null);
  const acc = (d.auc_by_year || []).filter((r) => r.accuracy != null);
  const roi = (d.roi_by_year || []).filter((r) => r.roi != null);
  const events = (t.by_event || []).slice(0, 8);

  el.innerHTML = `
    <div class="hero">
      <div class="eyebrow">Measured, not claimed</div>
      <h1>Track record</h1>
      <p class="lede">Live picks are logged before each card and graded against the result.</p>
    </div>
    <div class="tiles">
      <div class="tile hero-tile">${ring(t.accuracy)}
        <div><div class="k">Live accuracy</div>
        <div class="v">${pct(t.accuracy, 1)}</div>
        <div class="s">over ${t.unique_bouts ?? "—"} settled bouts, each picked before the fight</div></div></div>
      ${bettingTile}
    </div>
    <div class="mini">${t.upcoming ?? "—"} upcoming · ${t.predictions == null ? "—" : t.predictions.toLocaleString()} predictions logged,
      ${t.graded ?? "—"} graded (accuracy counts each bout once) · ${d.bouts == null ? "—" : d.bouts.toLocaleString()} bouts,
      results to ${esc(d.dataset_end ?? "—")} · built ${esc(d.generated ? DESK.ago(d.generated) : "—")}</div>
    ${DESK.expectedRange(t.expected_range)}

    ${events.length ? `<div class="card">
      <h2>Recent cards</h2>
      <ul class="rank">${events.map((e) => `<li><span><b>${esc(e.event)}</b><br><span class="mini">${esc(e.date)}</span></span>
        <span class="num ${e.correct / e.graded >= 0.5 ? "good" : "warn"}">${e.correct}/${e.graded}</span></li>`).join("")}</ul>
      <div class="mini">Picks logged before each card, graded against the result.</div>
    </div>` : ""}

    <div class="card">
      <h2>The three strategies</h2>
      ${strategies ? `
        <div class="mini">Confirm period only — ${esc(from)}
          onward. Flat stake, one unit a bet.${
            meta.flag_quality != null
              ? ` The flag that drives FADE and COMBINED scores
                  ${meta.flag_quality.toFixed(3)}, where 0.5 is a coin toss.`
              : ""}</div>
        <div class="scroll"><table>
          <thead><tr><th>Strategy</th><th class="n">Bets</th><th class="n">Hit</th>
            <th class="n">Return a bet</th></tr></thead>
          <tbody>${strategies}</tbody>
        </table></div>
        ${fold(d.notes.which_number_counts)}`
      : `<div class="note warnbox"><b>Not measured yet.</b> These numbers are
          read from a backtest the engine has to run; they are deliberately not
          carried in the app as constants, because a hand-copied result goes
          stale silently. Run the <code>historical_backtest</code> experiment
          to fill this in.</div>`}
    </div>

    ${parlayRecord(d.parlay_profiles)}

    ${roi.length ? `<div class="card">
      <h2>Return by year</h2>
      <div class="mini">Model strategy, flat stakes.${absentYears(roi)}</div>
      ${roiChart(roi)}
      <div class="legend">
        <span><i style="background:var(--gain)"></i>profit</span>
        <span><i style="background:var(--loss)"></i>loss</span>
      </div>
    </div>` : ""}

    ${acc.length > 1 ? `<div class="card">
      <h2>Model alone, by year</h2>
      <div class="mini">Share of each year's bouts where the model alone, before the
        market blend, picked the winner. 50% is a coin toss, marked by the dashed line.</div>
      ${lineChart(acc, "accuracy", { floor: 0.5, rule: 0.5, fmt: (v) => `${Math.round(v * 100)}%`,
        label: "Model alone: bouts picked right, by year" })}
      ${auc.length ? fold(`Ranking power (AUC: the chance the winner is rated above the loser; 0.50 is a coin toss), by year: ${
        auc.map((r) => `${r.year} ${r.auc.toFixed(2)}`).join(" · ")}.`) : ""}
    </div>` : ""}

    ${fold(d.notes.leak)}`;
};

// The model strategy's verdict (DESK.verdict), from performance.json.
function modelVerdict(perf) {
  const ms = ((perf && perf.strategies) || []).find((s) => s.name === "MODEL");
  const from = perf && perf.strategy_meta && perf.strategy_meta.confirm_from;
  if (!ms) return "Betting every pick: the measured return could not be loaded.";
  return DESK.verdict({ roi: ms.roi, interval: ms.interval, bets: ms.bets, record: "Backtest of betting every pick",
    period: from != null ? `${from} onward` : "" });
}
// Years inside the chart's span with no priced bets, read off the data.
function absentYears(rows) {
  const ys = rows.map((r) => Number(r.label ?? r.year)).filter(Number.isFinite);
  if (ys.length < 2) return "";
  const have = new Set(ys), gone = [];
  for (let y = Math.min(...ys); y <= Math.max(...ys); y++) if (!have.has(y)) gone.push(y);
  return gone.length ? ` ${gone.join(", ")} ${gone.length === 1 ? "is" : "are"} absent: no priced bets on file.` : "";
}

/* ---------------------------------------------------------------- method */
// Every figure on this page is read from card.json and performance.json;
// what cannot be loaded is said, never typed in its place.
BOOT.method = async () => {
  let card = CARD, perf = null;
  try { card = card || await load("card"); } catch (e) { card = null; }
  try { perf = await load("performance"); } catch (e) { perf = null; }
  const sims = card && (card.fights || []).map((f) => f.simulation && f.simulation.simulations).find(Number.isFinite);
  const simLine = card && card.caveats && card.caveats.simulation;
  const leak = perf && perf.notes && perf.notes.leak;
  $("view-method").innerHTML = `
    <div class="hero">
      <div class="eyebrow">What this is</div>
      <h1>How it works</h1>
    </div>
    <div class="card"><h2>Reading a pick</h2>${LEGEND}</div>
    <div class="card">
      <h2>Two layers</h2>
      <p class="lede">A statistical model rates each fighter from the bouts they
        had already fought. Its chance is then blended with the betting market's
        (the price with the bookmaker's cut removed), with the weight learned
        from earlier years. That blend is the percentage on the Card tab;
        "Model alone" in an opened bout is the number before it. A Monte Carlo
        simulation then runs each matchup ${sims ? `${sims.toLocaleString()} times` : "many times"} from both fighters'
        measured rates, which is where the method, round and duration come from.</p>
      <p class="lede">${simLine ? `${esc(simLine)} ` : ""}The simulation is shown beside the model
        and never instead of it. When they disagree they are using different
        information, and that is worth seeing rather than averaging away.</p>
    </div>
    <div class="card">
      <h2>What it does not do</h2>
      <ul class="plain">
        <li>${esc(modelVerdict(perf))} The measured figures, each with its range,
          are on the Record tab.</li>
        <li>It refuses fights it cannot describe rather than guessing. A name
          it does not recognise gets "no data", not a coin flip.</li>
        <li>A blank where a number should be means it was never measured — not
          that it is zero.</li>
      </ul>
    </div>
    <div class="card">
      <h2>Where the results come from</h2>
      <p class="lede">UFC fight statistics, through a public dataset of
        UFCStats. When that dataset falls behind, the latest results are read
        from each event's Wikipedia page and added as provisional bouts:
        winner, method and round, but no strike counts. Their strike counts
        come from <a href="https://github.com/Greco1899/scrape_ufc_stats"
        rel="noopener">Greco1899/scrape_ufc_stats</a>, another public scrape
        of UFCStats (GPL-3.0), once it has them and they pass the same
        checks; a bout it cannot match stays provisional.</p>
    </div>
    <div class="card">
      <h2>Every number is point-in-time</h2>
      <p class="lede">A fighter is described only by bouts that had already
        happened when the fight took place.</p>
      ${fold(`Why this matters: the dataset's wins column is a fighter's lifetime record as of the day it was downloaded, pasted onto every fight of their career, so a model reading it could see how each career turned out. ${leak || "The note on what it did to the published figures could not be loaded."}`)}
    </div>
    <div class="note">Built from UFC results. Nothing here is betting advice. ${esc(modelVerdict(perf))}</div>`;
};

/* ------------------------------------------------------------------ boot */
DESK.init({
  key: "yourmma",
  name: "YourMMA",
  icon: "icons/icon-192.png",
  siblings: [{ name: "YourNFL", href: "../nfl/app/", blurb: "The NFL pick desk" },
    { name: "YourSoccer", href: "../soccer/app/", blurb: "Soccer picks" },
    { name: "YourMulti", href: "../parlays/app/", blurb: "Same-day parlays" }],
  stamp: () => (CARD && CARD.generated ? `Card updated ${DESK.ago(CARD.generated)}` : "Fetch the latest card"),
  onReload: () => location.reload(),
});
const TABS = DESK.tabs(["card", "compare", "record", "method"], BOOT, "yourmma.tab", "card");
setInterval(stamp, 60000);
