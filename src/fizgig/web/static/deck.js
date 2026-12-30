// A phone, tablet or browser window as a deck (/deck): the server runs the same deck code as for a real one and this
// page shows its keys and sends back the presses. What it shows and how many keys is kept on this device.
"use strict";
const TOKEN = document.querySelector('meta[name="fizgig-token"]').content, $ = (id) => document.getElementById(id);
const SIZES = [[3, 2], [4, 2], [4, 3], [5, 3], [6, 4], [8, 4], [3, 5], [4, 6], [4, 8]], KEEP = "fizgig.deckpage";
let sid = "", version = 0, round = 0;

async function api(path, body) {
  const r = await fetch(path, body === undefined ? {headers: {"X-Fizgig-Token": TOKEN}} :
    {method: "POST", headers: {"X-Fizgig-Token": TOKEN, "Content-Type": "application/json"}, body: JSON.stringify(body)});
  const d = await r.json().catch(() => ({}));
  if (!r.ok) throw Object.assign(new Error(d.login ? "Log in to Fizgig on this device first, then open this again." : d.error || r.statusText), {status: r.status});
  return d;
}
const web = (b) => api("/api/hardware/web", {sid, ...b});

// a key's touches, sent one after another; while it is held the page keeps saying so (the server lets it go otherwise)
function hold(b, k) {
  let beat = 0, last = Promise.resolve(), busy = 0;
  const send = (m) => { busy++; last = last.then(() => web({k, ...m})).catch(() => {}).finally(() => busy--); };
  b.addEventListener("pointerdown", (e) => {
    e.preventDefault(); if (beat) return;
    b.setPointerCapture(e.pointerId); send({op: "press", down: true});
    beat = setInterval(() => { if (!busy) send({op: "held"}); }, 150);
  });
  for (const n of ["pointerup", "pointercancel"]) b.addEventListener(n, () => { if (beat) { clearInterval(beat); beat = 0; send({op: "press", down: false}); } });
}

function fit(cols, rows) {                          // the biggest square keys the window holds
  const w = innerWidth - 24, h = innerHeight - $("bar").offsetHeight - 24;
  $("deck").style.setProperty("--key", Math.max(40, Math.floor(Math.min(w / cols, h / rows) - 8)) + "px");
}

async function open() {
  const mine = ++round, [cols, rows] = $("size").value.split("x").map(Number), host = $("deck");
  localStorage.setItem(KEEP, JSON.stringify({setup: $("setup").value, size: $("size").value}));
  if (sid) web({op: "close"}).catch(() => {});
  host.style.setProperty("--cols", cols); host.style.setProperty("--rows", rows);
  fit(cols, rows);
  host.replaceChildren(...Array.from({length: cols * rows}, (_, k) => {
    const b = document.createElement("button");
    b.className = "hw-key"; b.type = "button"; b.setAttribute("aria-label", "Key " + (k + 1));
    hold(b, k);
    b.addEventListener("contextmenu", (e) => e.preventDefault());
    return b;
  }));
  const px = Math.round(parseInt(getComputedStyle(host).getPropertyValue("--key"), 10) * Math.min(2, devicePixelRatio || 1));
  while (mine === round) {                          // a restart or a sleep ends the server's side: opened again
    try {
      sid = (await api("/api/hardware/web", {op: "open", key: $("setup").value, cols, rows, px, follow: true})).sid;
      version = 0; $("note").textContent = "";
      while (mine === round) {
        const r = await api(`/api/hardware/web?sid=${sid}&v=${version}`);
        version = r.v;
        host.style.filter = r.light < 100 ? `brightness(${Math.max(.25, r.light / 100)})` : "";      // Dim now, Brighter, Dimmer
        for (const [k, pic] of Object.entries(r.keys)) if (host.children[k]) host.children[k].style.backgroundImage = `url(${pic})`;
      }
    } catch (e) {
      if (mine !== round) return;
      if (e.status === 401) { $("note").textContent = e.message; return; }
      if (e.status === 403) { location.reload(); return; }          // Fizgig restarted: this page's key is old
      if (e.status !== 410) $("note").textContent = "Looking for Fizgig…";
      await new Promise((ok) => setTimeout(ok, e.status === 410 ? 100 : 2000));
    }
  }
}

async function awake() { try { await navigator.wakeLock.request("screen"); } catch (e) { /* not on this device */ } }

(async () => {
  if (location.search) history.replaceState(null, "", location.pathname);        // the code's one-time pass is spent
  let keep = {};
  try { keep = JSON.parse(localStorage.getItem(KEEP) || "{}"); } catch (e) { /* nothing kept */ }
  let st;
  try { st = await api("/api/hardware"); } catch (e) { $("note").textContent = e.message; return; }
  $("setup").replaceChildren(...st.setups.map((s) => new Option(s.name, s.key)));
  $("setup").value = st.setups.some((s) => s.key === keep.setup) ? keep.setup : "";
  $("size").replaceChildren(...SIZES.map(([c, r]) => new Option(`${c} × ${r} keys`, `${c}x${r}`)));
  $("size").value = keep.size || (innerHeight > innerWidth ? "3x5" : "5x3");
  for (const id of ["setup", "size"]) $(id).addEventListener("change", open);
  $("full").hidden = !document.documentElement.requestFullscreen;
  $("full").addEventListener("click", () => (document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen()));
  document.addEventListener("fullscreenchange", () => { $("full").textContent = document.fullscreenElement ? "Leave full screen" : "Full screen"; });
  addEventListener("resize", () => fit(...$("size").value.split("x").map(Number)));
  document.addEventListener("visibilitychange", () => { if (!document.hidden) awake(); });
  addEventListener("pagehide", () => { if (sid) fetch("/api/hardware/web", {method: "POST", keepalive: true, headers: {"X-Fizgig-Token": TOKEN, "Content-Type": "application/json"}, body: JSON.stringify({op: "close", sid})}); });
  awake();
  open();
})();
