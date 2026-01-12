const DEFAULT_BASE_URL = "http://localhost:5173";

async function getBaseUrl() {
  const { baseUrl } = await chrome.storage.sync.get({ baseUrl: DEFAULT_BASE_URL });
  return baseUrl || DEFAULT_BASE_URL;
}

async function downloadBlob({ blob, filename }) {
  const url = URL.createObjectURL(blob);
  try {
    await chrome.downloads.download({
      url,
      filename,
      saveAs: true
    });
  } finally {
    URL.revokeObjectURL(url);
  }
}

async function fetchCadFile({ baseUrl, partNumber, type }) {
  const endpoint = `${baseUrl.replace(/\/$/, "")}/api/lcsc/${encodeURIComponent(
    partNumber
  )}/${type}`;
  const response = await fetch(endpoint, {
    method: "GET",
    headers: {
      Accept: "application/octet-stream"
    }
  });

  if (!response.ok) {
    throw new Error(`Failed to fetch ${type} (${response.status})`);
  }

  const blob = await response.blob();
  const extensionMap = {
    symbol: "kicad_sym",
    footprint: "kicad_mod",
    model3d: "step"
  };
  const extension = extensionMap[type] || "dat";
  return { blob, filename: `${partNumber}_${type}.${extension}` };
}

async function handleDownloadCadFiles(partNumber) {
  const baseUrl = await getBaseUrl();
  const types = ["symbol", "footprint", "model3d"];

  const results = [];
  for (const type of types) {
    const { blob, filename } = await fetchCadFile({ baseUrl, partNumber, type });
    await downloadBlob({ blob, filename });
    results.push({ type, filename });
  }

  return { baseUrl, results };
}

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (message?.type === "downloadCadFiles") {
    handleDownloadCadFiles(message.partNumber)
      .then((payload) => sendResponse({ ok: true, payload }))
      .catch((error) =>
        sendResponse({ ok: false, error: error?.message || String(error) })
      );
    return true;
  }

  if (message?.type === "getBaseUrl") {
    getBaseUrl()
      .then((baseUrl) => sendResponse({ ok: true, baseUrl }))
      .catch((error) =>
        sendResponse({ ok: false, error: error?.message || String(error) })
      );
    return true;
  }

  return false;
});
