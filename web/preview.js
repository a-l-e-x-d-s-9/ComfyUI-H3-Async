import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const previews = new WeakMap();
const statusText = {
    decoding: "Decoding on secondary GPU",
    synchronous: "Decoding on render GPU",
    waiting: "Waiting to retry on render GPU",
    failed: "Decode failed · see server log",
    saved: "Saved",
};

function attach(node) {
    const get = name => node.widgets.find(w => w.name === name)?.value;
    const root = document.createElement("div");
    root.className = "h3async-preview";
    root.style.cssText = "height:100%;display:flex;flex-direction:column;gap:6px;background:#121719;color:#d0dfda;padding:8px;box-sizing:border-box;border-radius:8px;font:13px system-ui";
    const status = document.createElement("div");
    status.setAttribute("role", "status");
    const video = document.createElement("video");
    video.controls = true;
    video.playsInline = true;
    video.muted = true;
    video.preload = "metadata";
    video.style.cssText = "width:100%;min-height:0;flex:1;object-fit:contain;background:black;border-radius:4px";
    const bar = document.createElement("div");
    bar.style.cssText = "display:flex;gap:10px;align-items:center";
    const history = document.createElement("select");
    history.style.cssText = "flex:1;min-width:0;color:inherit;background:#243133;border:0;padding:4px";
    history.title = "Recent videos in this session";
    const open = document.createElement("a");
    open.textContent = "Open";
    open.target = "_blank";
    open.rel = "noopener";
    const download = document.createElement("a");
    download.textContent = "Download";
    open.style.color = download.style.color = "#92dfc6";
    bar.append(history, open, download);
    root.append(status, video, bar);
    const widget = node.addDOMWidget("h3_preview", "h3video", root, {
        serialize: false, hideOnZoom: false, getMinHeight: () => get("preview") ? 260 : 28,
    });
    widget.serialize = false;
    const items = [];
    let timer, started, active, lastStatus = "";
    function mute() {
        if (get("audio_mode") !== "Controls") video.muted = true;
    }
    function hover() {
        if (get("audio_mode") !== "On hover" || !video.src) return;
        const playing = !video.paused;
        video.muted = false;
        if (playing) video.play().catch(() => {
            video.muted = true;
            video.play().catch(() => {});
            status.textContent = "Click the video to allow audio";
        });
    }
    video.onmouseenter = hover;
    video.onmouseleave = mute;
    video.onvolumechange = () => {
        if (get("audio_mode") === "Muted") video.muted = true;
    };
    video.onerror = () => {
        if (video.getAttribute("src")) status.textContent = "Preview unavailable · check the output file";
    };
    function show(item) {
        if (!item) return;
        const params = new URLSearchParams({filename: item.filename, subfolder: item.subfolder, type: "output"});
        const url = api.apiURL("/view?" + params);
        open.href = download.href = url;
        download.download = item.filename;
        video.muted = true;
        video.loop = Boolean(get("loop"));
        video.src = url;
        video.title = item.filename;
        if (get("autoplay")) video.play().catch(() => {});
    }
    history.onchange = () => show(items[history.selectedIndex]);
    function refresh() {
        const enabled = Boolean(get("preview"));
        video.hidden = !enabled || !items.length;
        bar.style.display = video.hidden ? "none" : "flex";
        if (!enabled) {
            clearInterval(timer);
            video.pause();
            video.muted = true;
            status.textContent = "Preview off";
        } else if (lastStatus) {
            status.textContent = lastStatus;
        } else if (!items.length && !active) {
            status.textContent = "Waiting for the first completed video";
        }
        video.loop = Boolean(get("loop"));
        mute();
    }
    for (const name of ["preview", "loop", "audio_mode"]) {
        const field = node.widgets.find(w => w.name === name);
        if (!field) continue;
        const prior = field.callback;
        field.callback = function(...args) {
            prior?.apply(this, args);
            refresh();
        };
    }
    function update(data) {
        if (!get("preview") || !Object.hasOwn(statusText, data.state)) return;
        if (data.workflow && app.graph.id && data.workflow !== app.graph.id) return;
        clearInterval(timer);
        active = data.job;
        started = performance.now() - data.seconds * 1000;
        const render = () => {
            const seconds = Math.max(0, (performance.now() - started) / 1000);
            const label = data.device ? "Decoding · " + data.device : statusText[data.state];
            lastStatus = label + " · " + seconds.toFixed(1) + " s";
            status.textContent = lastStatus;
        };
        render();
        if (data.state === "saved") {
            items.unshift(data);
            items.splice(Math.min(20, Math.max(1, Number(get("history")) || 1)));
            history.replaceChildren(...items.map(item => new Option(item.filename, item.job)));
            history.selectedIndex = 0;
            show(data);
        } else if (data.state !== "failed") {
            timer = setInterval(render, 500);
        }
        refresh();
    }
    const configure = node.onConfigure;
    node.onConfigure = function(...args) {
        const result = configure?.apply(this, args);
        refresh();
        return result;
    };
    const cleanup = node.onRemoved;
    node.onRemoved = function(...args) {
        clearInterval(timer);
        video.pause();
        video.removeAttribute("src");
        video.load();
        previews.delete(node);
        return cleanup?.apply(this, args);
    };
    previews.set(node, update);
    refresh();
}

app.registerExtension({
    name: "H3Async.Preview",
    nodeCreated(node) {
        if (node.comfyClass === "H3AsyncVideo") attach(node);
    },
    setup() {
        api.addEventListener("h3async.status", ({detail}) => {
            const node = app.graph?.getNodeById(detail.node);
            previews.get(node)?.(detail);
        });
    },
});
