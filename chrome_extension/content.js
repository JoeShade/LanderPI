function normalizeText(value) {
  return value.replace(/\s+/g, " ").trim();
}

function extractFromJlcpcb() {
  const rows = Array.from(document.querySelectorAll("dl"));
  for (const row of rows) {
    const label = row.querySelector("dt");
    if (!label) {
      continue;
    }
    const text = normalizeText(label.textContent || "").toLowerCase();
    if (text === "jlcpcb part #") {
      const value = row.querySelector("dd");
      return normalizeText(value?.textContent || "");
    }
  }
  return "";
}

function extractFromLcsc() {
  const rows = Array.from(document.querySelectorAll("table.tableInfoWrap tr"));
  for (const row of rows) {
    const cells = row.querySelectorAll("td");
    if (cells.length < 2) {
      continue;
    }
    const label = normalizeText(cells[0].textContent || "").toLowerCase();
    if (label === "lcsc part #") {
      const value = normalizeText(cells[1].textContent || "");
      return value;
    }
  }
  return "";
}

function guessPartNumber() {
  return extractFromJlcpcb() || extractFromLcsc();
}

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (message?.type === "detectPartNumber") {
    const partNumber = guessPartNumber();
    sendResponse({ partNumber });
  }
});
