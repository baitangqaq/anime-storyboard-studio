let currentTab = null;

function setLog(msg, isErr = false) {
  const el = document.getElementById("logBox");
  el.textContent = msg;
  el.style.color = isErr ? "#ff7b8e" : "#7ee6b2";
}

chrome.runtime.sendMessage({ type: "CHECK_STUDIO" }, (res) => {
  const badge = document.getElementById("studioBadge");
  if (res && res.ok) {
    badge.textContent = `🟢 工坊在线 (B:${res.db?.b_sources ?? 0})`;
    badge.classList.add("ok");
  } else {
    badge.textContent = "🔴 工坊未启动";
    badge.classList.add("bad");
  }
});

chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
  currentTab = tabs && tabs[0];
  const url = currentTab?.url || "";
  const el = document.getElementById("curPageText");
  const isPx = /pixiv\.net\/(?:[a-z]{2}\/)?artworks\/(\d{5,12})/.exec(url);
  const isX = /(?:x\.com|twitter\.com)\/([A-Za-z0-9_]+)\/status\/(\d+)/.exec(url);
  if (isPx) {
    el.textContent = `当前命中：Pixiv 作品 #${isPx[1]}`;
  } else if (isX) {
    el.textContent = `当前命中：X 推文 @${isX[1]}/${isX[2]}`;
  } else {
    el.textContent = "当前页非作品页（打开 Pixiv 作品或 X 推文即可一键抓取）";
    document.getElementById("btnARef").disabled = true;
    document.getElementById("btnStudio").disabled = true;
    document.getElementById("btnDown").disabled = true;
  }
});

function runCurrent(mode) {
  if (!currentTab?.url) return;
  setLog("⏳ 正在使用浏览器登录态抓取...");
  chrome.runtime.sendMessage({ type: "GRAB_URL", url: currentTab.url, mode, tabId: currentTab.id }, (res) => {
    if (res && res.ok) setLog(res.message || "✅ 完成");
    else setLog(`❌ ${(res && res.error) || "抓取失败"}`, true);
  });
}

document.getElementById("btnARef").addEventListener("click", () => runCurrent("a_ref"));
document.getElementById("btnStudio").addEventListener("click", () => runCurrent("studio"));
document.getElementById("btnDown").addEventListener("click", () => runCurrent("download"));

document.getElementById("btnSyncCookie").addEventListener("click", () => {
  setLog("⏳ 正在读取 Edge Pixiv Cookie 并同步...");
  chrome.runtime.sendMessage({ type: "SYNC_COOKIE" }, (res) => {
    if (res && res.ok) setLog(res.message);
    else setLog(`❌ ${(res && res.error) || "同步失败"}`, true);
  });
});

function runBatch(mode) {
  const text = document.getElementById("batchUrls").value.trim();
  if (!text) return setLog("请先粘贴至少一条链接", true);
  setLog("⏳ 正在批量抓取中，请勿关闭弹窗...");
  chrome.runtime.sendMessage({ type: "GRAB_BATCH", text, mode }, (res) => {
    if (res && res.ok) {
      const errTxt = res.errors?.length ? `；失败：${res.errors.join(" | ")}` : "";
      setLog(`✅ 批量完成：成功 ${res.okCount}/${res.total}${errTxt}`, !!res.errors?.length);
    } else {
      setLog(`❌ ${(res && res.error) || "批量抓取失败"}`, true);
    }
  });
}

document.getElementById("btnBatchARef").addEventListener("click", () => runBatch("a_ref"));
document.getElementById("btnBatchStudio").addEventListener("click", () => runBatch("studio"));
document.getElementById("btnBatchDown").addEventListener("click", () => runBatch("download"));
