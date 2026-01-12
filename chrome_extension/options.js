const baseUrlInput = document.getElementById("base-url");
const statusEl = document.getElementById("status");
const saveButton = document.getElementById("save");

function setStatus(message, isError = false) {
  statusEl.textContent = message;
  statusEl.style.color = isError ? "#b91c1c" : "#2563eb";
}

async function loadSettings() {
  const { baseUrl } = await chrome.storage.sync.get({
    baseUrl: "http://localhost:5173"
  });
  baseUrlInput.value = baseUrl;
}

async function saveSettings() {
  const baseUrl = baseUrlInput.value.trim();
  if (!baseUrl) {
    setStatus("Base URL is required.", true);
    return;
  }

  await chrome.storage.sync.set({ baseUrl });
  setStatus("Saved!");
}

saveButton.addEventListener("click", () => {
  saveSettings().catch((error) => {
    setStatus(error?.message || "Unable to save.", true);
  });
});

void loadSettings();
