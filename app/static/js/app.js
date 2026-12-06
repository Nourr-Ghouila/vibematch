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
    list.replaceChildren(...songs
      // on Instant start, a song already picked is not proposed again
      .filter((song) => !picked.split(",").includes(String(song.row)))
      .map((song) => {
        const item = document.createElement("li");
        const link = document.createElement("a");
        link.href = pickUrl.replace("{row}", song.row);
        link.dataset.pick = "";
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
    const noMatch = form.querySelector("[data-no-match]");
    if (noMatch) noMatch.hidden = !(input.value.trim().length >= 2 && songs.length === 0);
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

// play buttons on the covers: one 30-second Deezer preview at a time,
// with a small "now playing" bar at the bottom that only shows while it plays
const player = new Audio();
const bar = document.querySelector("[data-now-playing]");
let playing = null;
const stop = () => {
  if (playing) {
    playing.setAttribute("aria-pressed", "false");
    playing.querySelector(".icon").textContent = "play_arrow";
  }
  playing = null;
  if (bar) bar.hidden = true;
};
player.addEventListener("ended", stop);
document.querySelectorAll("[data-preview]").forEach((button) => {
  button.setAttribute("aria-pressed", "false");
  button.addEventListener("click", () => {
    const same = playing === button;
    player.pause();
    stop();
    if (same) return;
    player.src = button.dataset.preview;
    player.play().catch(stop);
    playing = button;
    button.setAttribute("aria-pressed", "true");
    button.querySelector(".icon").textContent = "pause";
    if (bar) {
      bar.querySelector("[data-now-cover]").src = button.dataset.cover || "";
      bar.querySelector("[data-now-title]").textContent = button.dataset.title;
      bar.querySelector("[data-now-artist]").textContent = button.dataset.artist;
      bar.hidden = false;
    }
  });
});
bar?.querySelector("[data-now-pause]").addEventListener("click", () => { player.pause(); stop(); });

// a clicked cover or suggestion is marked as chosen right away, while the next page loads
document.addEventListener("click", (event) => {
  const link = event.target.closest("[data-pick]");
  if (link) link.classList.add("is-picked");
});

// the gray shimmer behind a cover stops once the image is there
document.querySelectorAll("img").forEach((image) => {
  const done = () => { image.style.animation = "none"; };
  if (image.complete) done(); else image.addEventListener("load", done, { once: true });
});

// a light tint taken from a cover: the average color of the image, read on a tiny canvas
// (Deezer sends the CORS header, so the browser lets us read the pixels)
document.querySelectorAll("[data-tint]").forEach((block) => {
  const image = block.querySelector("[data-tint-from]");
  if (!image) return;
  const paint = () => {
    try {
      const canvas = document.createElement("canvas");
      canvas.width = canvas.height = 8;
      const context = canvas.getContext("2d");
      context.drawImage(image, 0, 0, 8, 8);
      const pixels = context.getImageData(0, 0, 8, 8).data;
      let r = 0, g = 0, b = 0;
      for (let i = 0; i < pixels.length; i += 4) { r += pixels[i]; g += pixels[i + 1]; b += pixels[i + 2]; }
      const n = pixels.length / 4;
      block.style.setProperty("--tint", `rgb(${Math.round(r / n)} ${Math.round(g / n)} ${Math.round(b / n)})`);
    } catch (error) {
      // no CORS on this image: the block simply stays without a tint
    }
  };
  if (image.complete && image.naturalWidth) paint(); else image.addEventListener("load", paint);
});

// the arrows of the rows that scroll sideways: shown only when there is more to see on that side
document.querySelectorAll("[data-scroller]").forEach((scroller) => {
  const list = scroller.querySelector("[data-scroll-list]");
  const prev = scroller.querySelector('[data-scroll="-1"]');
  const next = scroller.querySelector('[data-scroll="1"]');
  const update = () => {
    const cover = list.querySelector("img");
    if (cover) scroller.style.setProperty("--cover-size", `${cover.clientWidth}px`);
    prev.hidden = list.scrollLeft <= 4;
    next.hidden = list.scrollLeft + list.clientWidth >= list.scrollWidth - 4;
  };
  [prev, next].forEach((button) => button.addEventListener("click", () => {
    list.scrollBy({ left: Number(button.dataset.scroll) * list.clientWidth * 0.9 });
  }));
  list.addEventListener("scroll", update, { passive: true });
  addEventListener("resize", update);
  update();
});
