"""Self-contained loopback page. No external scripts, storage or audio."""

PAGE = """<!doctype html><html lang="vi"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ImageGuard · Chia sẻ tab</title>
<style>
body{margin:0;background:#101723;color:#ecf2ff;font:17px/1.6 system-ui}
main{max-width:35em;margin:9vh auto;padding:2em}
header{letter-spacing:.12em;color:#79d6be;font-size:.82em;font-weight:bold}
h1{font-size:1.8em;line-height:1.25}p{color:#c2cee0}
button{background:#94e9d4;color:#102c29;border:0;padding:.8em 1.4em;
border-radius:.6em;font:bold 1em system-ui;cursor:pointer}
button:disabled{opacity:.6}#stop{background:#ffc5b9}
#status{border-left:3px solid #79d6be;padding-left:1em;color:white}
</style><main><header>IMAGEGUARD &nbsp; / &nbsp; GIÁM SÁT HỌP</header>
<h1>Chọn tab có cuộc họp</h1>
<p>Trong hộp chia sẻ, chọn <b>Thẻ Chrome</b> hoặc <b>Tab</b>, chọn đúng
phòng Meet rồi bấm <b>Chia sẻ</b>. Bạn có thể chuyển sang tab khác sau đó.</p>
<p>Chỉ hình ảnh của tab đã chọn được gửi về ImageGuard trên máy này.
Không thu âm. Giữ trang này và tab cuộc họp mở. Dừng chia sẻ trước khi
dùng tab đã chọn để mở trang khác.</p>
<button id="start">Chọn tab Meet</button>
<button hidden id="stop">Dừng chia sẻ</button>
<p role="status" id="status">Chưa chia sẻ hình ảnh.</p></main>
<script src="/tab.js"></script></html>"""

SCRIPT = r"""
const start = document.getElementById("start");
const stop = document.getElementById("stop");
const statusLine = document.getElementById("status");
const key = location.hash.slice(1);
history.replaceState(null, "", "/");
let track, reader, ended = false;
const post = async (path, body) => {
  const response = await fetch(path, {
    method: "POST", headers: {"X-Session": key}, body,
    cache: "no-store", credentials: "omit", redirect: "error",
    keepalive: path === "/stop"
  });
  if (!response.ok) throw Error("closed");
  return response.status;
};
async function watchDesktop() {
  while (!ended && await post("/watch") === 202) {
    // The server holds each request until stop or a 20-second heartbeat.
  }
}
function finish(message) {
  if (ended) return;
  ended = true;
  track?.stop();
  reader?.cancel().catch(() => {});
  stop.hidden = true;
  start.hidden = true;
  statusLine.textContent = message + " Bạn có thể đóng trang này.";
  post("/stop").catch(() => {});
}
stop.onclick = () => finish("Đã dừng chia sẻ.");
window.addEventListener("pagehide", stop.onclick);
if (!key || !navigator.mediaDevices?.getDisplayMedia || !window.MediaStreamTrackProcessor) {
  start.disabled = true;
  statusLine.textContent = "Dừng và bắt đầu lại trong ImageGuard với Chrome hoặc Edge mới.";
}
start.onclick = async () => {
  start.disabled = true;
  let stream;
  try {
    stream = await navigator.mediaDevices.getDisplayMedia({
      video: {displaySurface: "browser", frameRate: {ideal: 6, max: 8}},
      audio: false, selfBrowserSurface: "exclude", monitorTypeSurfaces: "exclude",
      surfaceSwitching: "exclude"
    });
  } catch {
    statusLine.textContent = "Chưa chia sẻ. Bạn có thể chọn lại tab.";
    start.disabled = false;
    return;
  }
  track = stream.getVideoTracks()[0];
  if (ended || track?.getSettings().displaySurface !== "browser") {
    stream.getTracks().forEach(t => t.stop());
    statusLine.textContent = "Chỉ hỗ trợ một tab. Hãy chọn lại tab Meet.";
    start.disabled = false;
    return;
  }
  track.onended = stop.onclick;
  start.hidden = true;
  stop.hidden = false;
  statusLine.textContent = "Đang kết nối ImageGuard…";
  try {
    await post("/start");
    // A pending request wakes up on desktop stop, even for a static tab.
    watchDesktop().then(stop.onclick, stop.onclick);
    const canvas = new OffscreenCanvas(1, 1);
    const ctx = canvas.getContext("2d", {alpha: false});
    reader = new MediaStreamTrackProcessor({track, maxBufferSize: 1}).readable.getReader();
    let last = -Infinity, count = 0;
    while (!ended) {
      const {value: frame, done} = await reader.read();
      if (done) break;
      try {
        if (ended || track.muted || performance.now() - last < 145) continue;
        last = performance.now();
        const ratio = Math.min(1, 1920/frame.displayWidth, 1080/frame.displayHeight);
        canvas.width = Math.round(frame.displayWidth * ratio);
        canvas.height = Math.round(frame.displayHeight * ratio);
        ctx.drawImage(frame, 0, 0, canvas.width, canvas.height);
      } finally {
        frame.close();
      }
      const data = await canvas.convertToBlob({type: "image/png"});
      if (ended) break;
      await post("/frame", data);
      if (!ended) statusLine.textContent =
        "Đang chia sẻ tab · " + (++count) + " khung đã gửi. Bạn có thể chuyển tab.";
    }
    stop.onclick();
  } catch {
    finish("Mất kết nối. Hãy bắt đầu lại từ ImageGuard.");
  }
};
"""
