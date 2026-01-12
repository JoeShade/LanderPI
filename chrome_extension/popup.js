const partInput = document.getElementById("part-number");
const statusEl = document.getElementById("status");
const detectButton = document.getElementById("detect");
const downloadButton = document.getElementById("download");
const optionsLink = document.getElementById("open-options");

function setStatus(message, isError = false) {
  statusEl.textContent = message;
  statusEl.style.color = isError ? "#b91c1c" : "#444";
}

async function getActiveTab() {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  return tab;
}

async function detectPartNumber() {
  setStatus("Looking for LCSC part number on the page...");
  const tab = await getActiveTab();
  if (!tab?.id) {
    setStatus("No active tab found.", true);
    return;
  }

  chrome.tabs.sendMessage(tab.id, { type: "detectPartNumber" }, (response) => {
    const partNumber = response?.partNumber || "";
    partInput.value = partNumber;
    if (partNumber) {
      setStatus(`Detected ${partNumber}.`);
    } else {
      setStatus("No LCSC part number detected. Enter one manually.", true);
    }
  });
}

async function downloadCadFiles() {
  const partNumber = partInput.value.trim();
  if (!partNumber) {
    setStatus("Enter an LCSC part number first.", true);
    return;
  }

  setStatus("Requesting CAD files...");
  chrome.runtime.sendMessage(
    { type: "downloadCadFiles", partNumber },
    (response) => {
      if (chrome.runtime.lastError) {
        setStatus(chrome.runtime.lastError.message, true);
        return;
      }

      if (!response?.ok) {
        setStatus(response?.error || "Download failed.", true);
        return;
      }

      const downloaded = response.payload.results
        .map((entry) => entry.filename)
        .join(", ");
      setStatus(`Downloaded: ${downloaded}`);
    }
  );
}

optionsLink.addEventListener("click", (event) => {
  event.preventDefault();
  chrome.runtime.openOptionsPage();
});

detectButton.addEventListener("click", () => {
  detectPartNumber();
});

downloadButton.addEventListener("click", () => {
  downloadCadFiles();
});

void detectPartNumber();
