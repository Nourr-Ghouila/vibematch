// VibeMatch: the light/dark switch and the live song suggestions.
// The site also works without JavaScript: the search form then shows the results after "Search".

// light/dark switch: we remember the choice in the browser (localStorage)
const themeButton = document.querySelector("[data-theme-toggle]");
if (themeButton) {
  themeButton.addEventListener("click", () => {
    const current = document.documentElement.dataset.theme
      || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    const next = current === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("vibematch-theme", next); } catch (error) {}
  });
}

// live suggestions: we ask the server while the visitor types, at most every 250 ms
document.querySelectorAll("[data-search]").forEach((form) => {
  const input = form.querySelector('input[name="q"]');
  const list = form.querySelector("[data-suggestions]");
  const pickUrl = form.dataset.pickUrl;
  const picked = new URLSearchParams(location.search).get("songs") || "";
  let timer = null;
  let lastQuery = input.value.trim();

  const show = (songs) => {
    form.querySelector("[data-no-match]")?.remove();
    list.replaceChildren(...songs
      // on Instant start, a song already picked is not proposed again
      .filter((song) => !picked.split(",").includes(String(song.row)))
      .map((song) => {
        const item = document.createElement("li");
        const link = document.createElement("a");
        link.href = pickUrl.replace("{row}", song.row);
        const name = document.createElement("span");
        name.className = "suggestion-name";
        name.textContent = song.name;          // textContent: a song name is never read as HTML
        const details = document.createElement("span");
        details.className = "muted";
        details.textContent = `${song.artists} · ${song.year}`;
        link.append(name, details);
        item.append(link);
        return item;
      }));
    list.hidden = list.children.length === 0;
  };

  input.addEventListener("input", () => {
    clearTimeout(timer);
    timer = setTimeout(async () => {
      const query = input.value.trim();
      if (query === lastQuery) return;
      lastQuery = query;
      if (query.length < 2) { show([]); return; }
      try {
        const response = await fetch(`/api/search?q=${encodeURIComponent(query)}`);
        if (response.ok && input.value.trim() === query) show(await response.json());
      } catch (error) {
        // no network: the "Search" button still works
      }
    }, 250);
  });
});
