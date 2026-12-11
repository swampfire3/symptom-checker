(() => {
  "use strict";

  const root = document.documentElement;
  const storageKey = "humanaware-theme";
  const legacyStorageKey = "symptom-checker-theme";
  const themeToggle = document.querySelector("[data-theme-toggle]");

  try {
    if (!localStorage.getItem(storageKey)) {
      const legacy = localStorage.getItem(legacyStorageKey);
      if (legacy === "light" || legacy === "dark") {
        localStorage.setItem(storageKey, legacy);
        localStorage.removeItem(legacyStorageKey);
      }
    }
  } catch (error) {
    // Storage can be unavailable; the default theme still applies.
  }

  const currentTheme = () => (root.dataset.theme === "light" ? "light" : "dark");

  const syncThemeButton = () => {
    if (!themeToggle) return;
    const next = currentTheme() === "dark" ? "light" : "dark";
    themeToggle.setAttribute("aria-label", `Switch to ${next} theme`);
    themeToggle.setAttribute("title", `Switch to ${next} theme`);
  };

  if (themeToggle) {
    themeToggle.addEventListener("click", () => {
      const next = currentTheme() === "dark" ? "light" : "dark";
      root.dataset.theme = next;
      try {
        localStorage.setItem(storageKey, next);
      } catch (error) {
        // The theme still applies for this page when storage is unavailable.
      }
      syncThemeButton();
    });
    syncThemeButton();
  }

  const list = document.querySelector("[data-symptom-list]");
  if (!list) return;

  const search = document.querySelector("[data-symptom-search]");
  const count = document.querySelector("[data-selected-count]");
  const clearButton = document.querySelector("[data-clear-selection]");
  const noMatches = document.querySelector("[data-no-matches]");
  const tray = document.querySelector("[data-selected-tray]");
  const trayChips = document.querySelector("[data-tray-chips]");
  const labels = Array.from(list.querySelectorAll("[data-symptom]"));
  const boxes = Array.from(list.querySelectorAll('input[type="checkbox"]'));

  function makeChip(box) {
    const label = box.closest(".symptom");
    const name = (label && label.dataset.name) || box.value;
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "tray-chip";
    chip.dataset.removeSymptom = box.value;
    chip.setAttribute("aria-label", `Remove ${name}`);
    chip.append(name);

    const close = document.createElement("span");
    close.className = "tray-x";
    close.setAttribute("aria-hidden", "true");
    close.textContent = "\u00d7";
    chip.append(close);
    return chip;
  }

  function renderTray(selected) {
    if (!tray || !trayChips) return;
    trayChips.replaceChildren(...selected.map(makeChip));
    tray.hidden = selected.length === 0;
  }

  function updateCount() {
    const selected = boxes.filter((box) => box.checked);
    if (count) count.textContent = `${selected.length} selected`;
    if (clearButton) clearButton.hidden = selected.length === 0;
    renderTray(selected);
  }

  function applyFilter() {
    if (!search) return;
    const term = search.value.trim().toLowerCase();
    let visible = 0;
    for (const label of labels) {
      const name = (label.dataset.name || "").toLowerCase();
      const matches = term === "" || name.includes(term);
      label.hidden = !matches;
      if (matches) visible += 1;
    }
    if (noMatches) noMatches.hidden = visible !== 0;
  }

  list.addEventListener("change", updateCount);

  if (trayChips) {
    trayChips.addEventListener("click", (event) => {
      const chip = event.target.closest("[data-remove-symptom]");
      if (!chip) return;
      const box = boxes.find((item) => item.value === chip.dataset.removeSymptom);
      if (!box) return;
      box.checked = false;
      updateCount();
    });
  }

  if (clearButton) {
    clearButton.addEventListener("click", () => {
      boxes.forEach((box) => {
        box.checked = false;
      });
      if (search) search.value = "";
      applyFilter();
      updateCount();
      if (search) search.focus();
    });
  }

  if (search) {
    search.addEventListener("input", applyFilter);
    search.addEventListener("keydown", (event) => {
      if (event.key === "Escape") {
        search.value = "";
        applyFilter();
      }
      if (event.key === "Enter") {
        event.preventDefault();
      }
    });
  }

  updateCount();

  const results = document.getElementById("results");
  const isNarrow = window.matchMedia("(max-width: 900px)").matches;
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (results && results.dataset.hasResult === "true" && isNarrow) {
    results.scrollIntoView({
      behavior: reduceMotion ? "auto" : "smooth",
      block: "start",
    });
  }
})();
