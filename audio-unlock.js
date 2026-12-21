/* Browsers keep Web Audio silent until the visitor clicks. This remembers every AudioContext the page makes
   and resumes them on the first click, tap or key press, then hides the hint. */
(function () {
  var ctxs = [], hint = null, Native = window.AudioContext || window.webkitAudioContext;
  if (Native) {
    var Wrapped = function () { var c = new (Function.prototype.bind.apply(Native, [null].concat([].slice.call(arguments))))(); ctxs.push(c); return c; };
    Wrapped.prototype = Native.prototype; window.AudioContext = Wrapped;
  }
  window.__audioCtxs = ctxs;
  function resume() { ctxs.forEach(function (c) { if (c.state !== "running") c.resume(); }); }
  function unlock() { resume(); if (hint) { hint.remove(); hint = null; } }
  ["pointerdown", "keydown", "touchend"].forEach(function (k) { document.addEventListener(k, unlock, true); });
  setInterval(function () { if (!hint) resume(); }, 1000);
  document.addEventListener("DOMContentLoaded", function () {
    hint = document.createElement("div");
    hint.textContent = "\u266A Click anywhere to turn the music on";
    hint.style.cssText = "position:fixed;left:50%;bottom:64px;transform:translateX(-50%);padding:8px 14px;background:#000a;color:#fff;border-radius:18px;font:14px system-ui,sans-serif;z-index:9;pointer-events:none";
    document.body.appendChild(hint);
  });
}());
