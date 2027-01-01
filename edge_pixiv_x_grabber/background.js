const STUDIO_BASE = "http://127.0.0.1:8765";

function sanitizeName(str, maxLen = 40) {
  return String(str || "untitled")
    .replace(/[\\/:*?"<>|\r\n\t]+/g, "_")
    .replace(/^[.\s_]+|[.\s_]+$/g, "")
    .slice(0, maxLen) || "untitled";
}

function getExtFromUrl(url) {
  try {
    const p = new URL(url).pathname;
    const m = p.match(/(\.[a-zA-Z0-9]{2,5})$/);
    if (m) {
      const ext = m[1].toLowerCase();
      if ([".png", ".jpg", ".jpeg", ".webp", ".gif"].includes(ext)) return ext;
    }
  } catch (_) {}
  return ".png";
}

function arrayBufferToBase64(buffer) {
  const bytes = new Uint8Array(buffer);
  const chunkSize = 0x8000;
  let binary = "";
  for (let i = 0; i < bytes.length; i += chunkSize) {
    binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunkSize));
  }
  return btoa(binary);
}

function notifyProgress(tabId, text, done = false, error = false) {
  if (!tabId) return;
  chrome.tabs.sendMessage(tabId, { type: "GRAB_PROGRESS", text, done, error }).catch(() => {});
}

async function fetchPixivInfo(illustId) {
  const metaResp = await fetch(`https://www.pixiv.net/ajax/illust/${illustId}`, {
    credentials: "include",
    headers: { Accept: "application/json" },
  });
  if (!metaResp.ok) throw new Error(`Pixiv 元数据请求失败 (${metaResp.status})`);
  const metaJson = await metaResp.json();
  if (metaJson.error) throw new Error(metaJson.message || "Pixiv 返回错误（请确认浏览器已登录）");
  const body = metaJson.body || {};

  const pagesResp = await fetch(`https://www.pixiv.net/ajax/illust/${illustId}/pages`, {
    credentials: "include",
    headers: { Accept: "application/json" },
  });
  if (!pagesResp.ok) throw new Error(`Pixiv 分页请求失败 (${pagesResp.status})`);
  const pagesJson = await pagesResp.json();
  if (pagesJson.error) throw new Error(pagesJson.message || "获取分页失败");

  const pages = (pagesJson.body || [])
    .map((p) => p?.urls?.original || p?.urls?.regular || p?.urls?.small)
    .filter(Boolean);
  if (!pages.length) throw new Error("未获取到任何图片（可能是动图或受限作品）");

  const tags = ((body.tags && body.tags.tags) || []).map((t) => t.tag).filter(Boolean);
  return {
    source_type: "pixiv",
    source_ref: `pixiv:${illustId}`,
    item_id: String(illustId),
    title: body.title || `pixiv_${illustId}`,
    author: body.userName || "",
    tags,
    urls: pages,
  };
}

async function fetchXInfo(username, tweetId) {
  let urls = [];
  let title = "";
  let author = username;
  let tags = [];

  try {
    const r = await fetch(`https://api.fxtwitter.com/${username}/status/${tweetId}`, {
      headers: { Accept: "application/json" },
    });
    if (r.ok) {
      const data = await r.json();
      const tw = data.tweet || {};
      author = tw.author?.name || tw.author?.screen_name || username;
      const rawText = String(tw.text || "").trim();
      title = rawText.split(/\r?\n/)[0].slice(0, 50) || `@${username}_${tweetId}`;
      tags = (rawText.match(/#([^\s#]+)/g) || []).map((s) => s.slice(1));
      const photos = tw.media?.photos || [];
      urls = photos.map((p) => p.url).filter(Boolean);
      if (!urls.length && Array.isArray(tw.media?.all)) {
        urls = tw.media.all.filter((m) => m.type === "photo" && m.url).map((m) => m.url);
      }
    }
  } catch (_) {}

  if (!urls.length) {
    const r2 = await fetch(`https://api.vxtwitter.com/${username}/status/${tweetId}`, {
      headers: { Accept: "application/json" },
    });
    if (r2.ok) {
      const data = await r2.json();
      author = data.user_name || data.user_screen_name || username;
      const rawText = String(data.text || "").trim();
      title = title || rawText.split(/\r?\n/)[0].slice(0, 50) || `@${username}_${tweetId}`;
      const extMedia = data.media_extended || [];
      urls = extMedia.filter((m) => m.type === "image" && m.url).map((m) => m.url);
      if (!urls.length && Array.isArray(data.mediaURLs)) urls = data.mediaURLs;
    }
  }

  if (!urls.length) throw new Error("未在该推文里找到图片");
  urls = urls.map((u) => {
    if (u.includes("pbs.twimg.com/media/") && !u.includes("name=")) {
      return u + (u.includes("?") ? "&" : "?") + "name=orig";
    }
    return u;
  });

  return {
    source_type: "x",
    source_ref: `x:${tweetId}`,
    item_id: `${sanitizeName(username, 20)}_${tweetId}`,
    title: title || `@${username}_${tweetId}`,
    author,
    tags,
    urls,
  };
}

async function runGrab(info, mode, tabId) {
  const total = info.urls.length;
  const folderSub = `${info.source_type}_grab/${sanitizeName(info.author, 24)}_${sanitizeName(info.item_id, 28)}`;

  if (mode === "download" || mode === "both") {
    for (let i = 0; i < total; i++) {
      const u = info.urls[i];
      const ext = getExtFromUrl(u);
      const filename = `${folderSub}/${sanitizeName(info.item_id, 28)}_p${String(i).padStart(3, "0")}${ext}`;
      notifyProgress(tabId, `⬇️ 下载中 ${i + 1}/${total}...`);
      await chrome.downloads.download({ url: u, filename, conflictAction: "overwrite" });
    }
  }

  if (mode === "studio" || mode === "a_ref" || mode === "both") {
    // 先探测本地分镜工坊是否在线
    try {
      const ping = await fetch(`${STUDIO_BASE}/api/status`);
      if (!ping.ok) throw new Error("status " + ping.status);
    } catch (_) {
      throw new Error("本地分镜工坊未启动！请先双击 start_studio.bat");
    }

    const toARef = mode === "a_ref";
    const endpoint = toARef ? `${STUDIO_BASE}/api/a_refs/ext_upload_page` : `${STUDIO_BASE}/api/b/ext_upload_page`;
    const labelPrefix = toARef ? "🗂️ 推送A杂图" : "🎬 推送B库";

    for (let i = 0; i < total; i++) {
      const u = info.urls[i];
      notifyProgress(tabId, `${labelPrefix} ${i + 1}/${total}...`);
      const imgResp = await fetch(u, { credentials: "include" });
      if (!imgResp.ok) throw new Error(`第 ${i + 1} 页原图抓取失败 (${imgResp.status})`);
      const buf = await imgResp.arrayBuffer();
      const b64 = arrayBufferToBase64(buf);
      const ext = getExtFromUrl(u);

      const upResp = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          source_type: info.source_type,
          source_ref: info.source_ref,
          item_id: info.item_id,
          title: info.title,
          author: info.author,
          tags: info.tags,
          page_index: i,
          total_pages: total,
          ext,
          data_base64: b64,
          finalize: i === total - 1,
        }),
      });
      const upJson = await upResp.json();
      if (!upJson.ok) throw new Error(upJson.error || "写入分镜工坊失败");
    }
  }

  const doneText =
    mode === "download"
      ? `✅ 已下载 ${total} 页原图`
      : mode === "a_ref"
      ? `✅ 已入A杂图 (${total}页)`
      : mode === "studio"
      ? `✅ 已入B库 (${total}页)`
      : `✅ 已下载并入B库 (${total}页)`;
  notifyProgress(tabId, doneText, true, false);
  return { ok: true, count: total, title: info.title, message: doneText };
}

function parseTargetUrl(url) {
  const s = String(url || "").trim();
  const pm = s.match(/pixiv\.net\/(?:[a-z]{2}\/)?artworks\/(\d{5,12})/);
  if (pm) return { kind: "pixiv", illustId: pm[1] };
  if (/^\d{5,12}$/.test(s)) return { kind: "pixiv", illustId: s };
  const xm = s.match(/(?:x\.com|twitter\.com)\/([A-Za-z0-9_]+)\/status\/(\d+)/);
  if (xm) return { kind: "x", username: xm[1], tweetId: xm[2] };
  return null;
}

async function handleGrabUrl(url, mode, tabId) {
  const target = parseTargetUrl(url);
  if (!target) throw new Error("当前页面不是 Pixiv 作品页或 X 推文页");
  notifyProgress(tabId, "⏳ 读取作品信息...");
  const info =
    target.kind === "pixiv"
      ? await fetchPixivInfo(target.illustId)
      : await fetchXInfo(target.username, target.tweetId);
  return await runGrab(info, mode, tabId);
}

async function syncPixivCookie() {
  const cookie = await chrome.cookies.get({ url: "https://www.pixiv.net", name: "PHPSESSID" });
  if (!cookie || !cookie.value) {
    throw new Error("未在 Edge 中检测到 Pixiv 登录 Cookie (PHPSESSID)，请先登录 Pixiv");
  }
  const resp = await fetch(`${STUDIO_BASE}/api/config`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ phpsessid: cookie.value }),
  });
  const data = await resp.json();
  if (!data.ok) throw new Error(data.error || "同步失败");
  return { ok: true, message: "✅ 已将 Edge 的 Pixiv 登录态同步到分镜工坊！" };
}

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  const tabId = msg.tabId || sender?.tab?.id || null;

  if (msg.type === "GRAB_URL") {
    handleGrabUrl(msg.url, msg.mode || "studio", tabId)
      .then((res) => sendResponse(res))
      .catch((err) => {
        notifyProgress(tabId, `❌ ${err.message}`, true, true);
        sendResponse({ ok: false, error: err.message });
      });
    return true;
  }

  if (msg.type === "GRAB_BATCH") {
    (async () => {
      const lines = String(msg.text || "")
        .split(/\r?\n/)
        .map((x) => x.trim())
        .filter(Boolean);
      let okCount = 0;
      const errors = [];
      for (const ln of lines) {
        try {
          await handleGrabUrl(ln, msg.mode || "studio", null);
          okCount++;
        } catch (e) {
          errors.push(`${ln}: ${e.message}`);
        }
      }
      sendResponse({ ok: true, okCount, total: lines.length, errors });
    })();
    return true;
  }

  if (msg.type === "SYNC_COOKIE") {
    syncPixivCookie()
      .then((res) => sendResponse(res))
      .catch((err) => sendResponse({ ok: false, error: err.message }));
    return true;
  }

  if (msg.type === "CHECK_STUDIO") {
    fetch(`${STUDIO_BASE}/api/status`)
      .then((r) => r.json())
      .then((d) => sendResponse({ ok: !!d.ok, db: d.db }))
      .catch(() => sendResponse({ ok: false }));
    return true;
  }
});
