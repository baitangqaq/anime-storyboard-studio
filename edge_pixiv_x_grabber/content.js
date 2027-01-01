(() => {
  const BAR_ID = "sb-studio-pixiv-x-bar";
  let lastUrl = "";

  function isTargetPage(url) {
    return (
      /pixiv\.net\/(?:[a-z]{2}\/)?artworks\/\d{5,12}/.test(url) ||
      /(?:x\.com|twitter\.com)\/[A-Za-z0-9_]+\/status\/\d+/.test(url)
    );
  }

  function ensureBar() {
    const url = window.location.href;
    const active = isTargetPage(url);
    let bar = document.getElementById(BAR_ID);

    if (!active) {
      if (bar) bar.style.display = "none";
      return;
    }

    if (!bar) {
      bar = document.createElement("div");
      bar.id = BAR_ID;
      Object.assign(bar.style, {
        position: "fixed",
        right: "18px",
        bottom: "18px",
        zIndex: "2147483647",
        display: "flex",
        alignItems: "center",
        gap: "7px",
        padding: "8px 11px",
        borderRadius: "12px",
        background: "rgba(17, 22, 34, 0.94)",
        border: "1px solid #3c5482",
        boxShadow: "0 8px 28px rgba(0,0,0,0.48)",
        fontFamily: '"Segoe UI", "Microsoft YaHei", sans-serif',
        fontSize: "12.5px",
        color: "#eef3fc",
        backdropFilter: "blur(6px)",
      });

      const mkBtn = (label, bg, border, mode) => {
        const b = document.createElement("button");
        b.textContent = label;
        Object.assign(b.style, {
          background: bg,
          color: "#fff",
          border: `1px solid ${border}`,
          borderRadius: "8px",
          padding: "5px 10px",
          cursor: "pointer",
          fontWeight: "600",
          fontSize: "12px",
          whiteSpace: "nowrap",
        });
        b.addEventListener("click", () => triggerGrab(mode));
        return b;
      };

      const statusSpan = document.createElement("span");
      statusSpan.id = `${BAR_ID}-status`;
      Object.assign(statusSpan.style, {
        fontSize: "11.5px",
        color: "#a7b8d8",
        maxWidth: "210px",
        overflow: "hidden",
        textOverflow: "ellipsis",
        whiteSpace: "nowrap",
      });
      statusSpan.textContent = "工坊就绪";

      bar.appendChild(mkBtn("🗂️ 抓入A杂图", "#4f3287", "#8a63d2", "a_ref"));
      bar.appendChild(mkBtn("🎬 抓入B库", "#1b5e3e", "#35a46e", "studio"));
      bar.appendChild(mkBtn("⬇️ 下原图", "#244375", "#4778c7", "download"));
      bar.appendChild(statusSpan);
      document.body.appendChild(bar);
    }

    bar.style.display = "flex";
    if (url !== lastUrl) {
      lastUrl = url;
      const st = document.getElementById(`${BAR_ID}-status`);
      if (st) {
        st.style.color = "#a7b8d8";
        st.textContent = /pixiv\.net/.test(url) ? "Pixiv 作品就绪" : "X 推文就绪";
      }
    }
  }

  function setStatus(text, color = "#a7b8d8") {
    const st = document.getElementById(`${BAR_ID}-status`);
    if (st) {
      st.textContent = text;
      st.style.color = color;
    }
  }

  function triggerGrab(mode) {
    setStatus("⏳ 正在抓取...", "#f5c556");
    chrome.runtime.sendMessage(
      { type: "GRAB_URL", url: window.location.href, mode },
      (resp) => {
        if (chrome.runtime.lastError) {
          setStatus("❌ 扩展通信失败，请刷新页面", "#ff6d82");
          return;
        }
        if (resp && resp.ok) {
          setStatus(resp.message || "✅ 完成", "#4be299");
        } else {
          setStatus(`❌ ${(resp && resp.error) || "失败"}`, "#ff6d82");
        }
      }
    );
  }

  chrome.runtime.onMessage.addListener((msg) => {
    if (msg && msg.type === "GRAB_PROGRESS") {
      const color = msg.error ? "#ff6d82" : msg.done ? "#4be299" : "#f5c556";
      setStatus(msg.text || "", color);
    }
  });

  ensureBar();
  setInterval(ensureBar, 800);
})();
