// Material replaces the page and tabs on instant navigation.
(function () {
  function update() {
    const tabs = document.querySelector(".md-tabs__list");
    const active = tabs?.querySelector(".md-tabs__item--active");
    if (active && active.offsetLeft + active.offsetWidth > tabs.clientWidth) {
      tabs.scrollLeft = active.previousElementSibling?.offsetLeft || active.offsetLeft;
    }

    // Direct visits retain the static previous-page link. For in-site journeys
    // return to the actual page visited, skipping same-page anchor changes.
    const prev = document.querySelector('.mobile-nav [rel="prev"]');
    const home = document.querySelector(".md-header__button.md-logo");
    const nav = window.navigation;
    if (!prev || !home || !nav?.currentEntry) return;
    const entry = nav.entries().slice(0, nav.currentEntry.index).reverse()
      .find(item => item.url && new URL(item.url).pathname !== location.pathname);
    if (!entry || !entry.url.startsWith(home.href)) return;
    prev.href = entry.url;
    prev.querySelector("span").textContent = "Back";
    prev.setAttribute("aria-label", "Back to the last page visited");
    prev.addEventListener("click", event => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      event.stopPropagation();
      nav.traverseTo(entry.key);
    });
  }
  if (window.document$) document$.subscribe(update);
  else update();
})();
