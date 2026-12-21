(function () {
  var KEY = 'torchebm-stars';
  var format = new Intl.NumberFormat('en', { notation: 'compact' });

  function render(badge, n) {
    badge.querySelector('.home-star-count-value').textContent = format.format(n);
    badge.hidden = false;
  }

  function showStars(root) {
    root.querySelectorAll('[data-stars]').forEach(function (badge) {
      var cached = null;
      try { cached = sessionStorage.getItem(KEY); } catch (e) {}
      if (cached !== null) return render(badge, Number(cached));
      fetch('https://api.github.com/repos/' + badge.dataset.stars)
        .then(function (response) { return response.ok ? response.json() : null; })
        .then(function (repo) {
          if (!repo || typeof repo.stargazers_count !== 'number') return;
          try { sessionStorage.setItem(KEY, repo.stargazers_count); } catch (e) {}
          render(badge, repo.stargazers_count);
        })
        .catch(function () {});
    });
  }

  if (window.document$) {
    document$.subscribe(function () { showStars(document); });
  } else if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', function () { showStars(document); });
  } else {
    showStars(document);
  }
})();
