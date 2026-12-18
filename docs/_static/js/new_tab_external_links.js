// Open external documentation links in a new tab (#552).
// Internal anchors (same page, local targets) are untouched; external
// links get target="_blank" + rel="noopener noreferrer", which
// prevents reverse tabnabbing on these new-tab links.
document.addEventListener("DOMContentLoaded", function () {
  document.querySelectorAll("a[href]").forEach(function (a) {
    var href = a.getAttribute("href");
    if (href.indexOf("http://") === 0 || href.indexOf("https://") === 0) {
      if (a.host !== window.location.host) {
        a.setAttribute("target", "_blank");
        a.setAttribute("rel", "noopener noreferrer");
      }
    }
  });
});
