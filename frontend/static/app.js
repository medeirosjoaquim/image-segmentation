(function () {
    "use strict";

    const els = {
        dropZone: document.getElementById("drop-zone"),
        fileInput: document.getElementById("file-input"),
        uploadPrompt: document.getElementById("upload-prompt"),
        uploadPreview: document.getElementById("upload-preview"),
        canvas: document.getElementById("canvas"),
        removeBtn: document.getElementById("remove-btn"),
        queryInput: document.getElementById("query-input"),
        runBtn: document.getElementById("run-btn"),
        boxTh: document.getElementById("box-th"),
        boxThVal: document.getElementById("box-th-val"),
        textTh: document.getElementById("text-th"),
        textThVal: document.getElementById("text-th-val"),
        clickMode: document.getElementById("click-mode"),
        clickLabel: document.getElementById("click-label"),
        clearMasksBtn: document.getElementById("clear-masks-btn"),
        cutoutMode: document.getElementById("cutout-mode"),
        exportBtn: document.getElementById("export-btn"),
        status: document.getElementById("status"),
        maskList: document.getElementById("mask-list"),
    };

    let nextClickColor = 0;
    const CLICK_PALETTE = [
        "#ff3b30","#34c759","#0a84ff","#ffd60a","#ff2d92",
        "#5ac8fa","#ff9500","#bf5af2","#30d158","#ff453a",
        "#64d2ff","#ac8fff","#ff9f0a","#76e0a8","#ffb84d",
    ];

    const ctx = els.canvas.getContext("2d");
    let currentFile = null;
    let currentImage = null;
    let lastMasks = null;

    function setStatus(text, kind) {
        if (!text) {
            els.status.hidden = true;
            els.status.textContent = "";
            return;
        }
        els.status.hidden = false;
        els.status.textContent = text;
        els.status.className = "status" + (kind ? " status-" + kind : "");
    }

    function setMaskList(masks) {
        if (!masks || masks.length === 0) {
            els.maskList.hidden = false;
            els.maskList.innerHTML = '<p class="no-results">No objects found. Try lowering the box threshold or rewording the query.</p>';
            return;
        }
        els.maskList.hidden = false;
        els.maskList.innerHTML = masks.map(m => `
            <div class="mask-entry">
                <span class="color-dot" style="background:${m.color}"></span>
                <span class="mask-label">${escapeHtml(m.label)}</span>
                <span class="mask-bbox">score ${m.score} · area ${m.area} · bbox [${m.bbox.join(", ")}]</span>
            </div>
        `).join("");
    }

    function clearMaskList() {
        els.maskList.hidden = true;
        els.maskList.innerHTML = "";
    }

    function escapeHtml(s) {
        return String(s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
    }

    function loadImageFromFile(file) {
        return new Promise((resolve, reject) => {
            const reader = new FileReader();
            reader.onload = () => {
                const img = new Image();
                img.onload = () => resolve(img);
                img.onerror = () => reject(new Error("could not decode image"));
                img.src = reader.result;
            };
            reader.onerror = () => reject(new Error("could not read file"));
            reader.readAsDataURL(file);
        });
    }

    async function drawCanvas(img, masks) {
        const maxW = els.dropZone.clientWidth - 40;
        const scale = Math.min(1, maxW / img.naturalWidth);
        const w = Math.round(img.naturalWidth * scale);
        const h = Math.round(img.naturalHeight * scale);
        els.canvas.width = w;
        els.canvas.height = h;
        els.canvas.style.width = w + "px";
        els.canvas.style.height = h + "px";
        ctx.clearRect(0, 0, w, h);
        els.exportBtn.disabled = !(masks && masks.length);

        if (els.cutoutMode.checked) {
            await drawCutoutOn(ctx, img, masks || [], w, h);
            return;
        }
        ctx.drawImage(img, 0, 0, w, h);
        if (!masks) return;
        await Promise.all(masks.map(m => drawMask(m, w, h)));
        drawBoxes(masks, w, h);
    }

    function drawMask(mask, canvasW, canvasH) {
        return new Promise(resolve => {
            const maskImg = new Image();
            maskImg.onload = () => {
                const off = document.createElement("canvas");
                off.width = canvasW;
                off.height = canvasH;
                const octx = off.getContext("2d");
                octx.drawImage(maskImg, 0, 0, canvasW, canvasH);
                const imgData = octx.getImageData(0, 0, canvasW, canvasH);
                const [r, g, b] = hexToRgb(mask.color);
                const px = imgData.data;
                for (let i = 0; i < px.length; i += 4) {
                    const v = px[i];
                    if (v > 0) {
                        px[i] = r;
                        px[i + 1] = g;
                        px[i + 2] = b;
                        px[i + 3] = Math.round(v * 0.4);
                    } else {
                        px[i + 3] = 0;
                    }
                }
                octx.putImageData(imgData, 0, 0);
                ctx.drawImage(off, 0, 0);
                resolve();
            };
            maskImg.onerror = () => resolve();
            maskImg.src = "data:image/png;base64," + mask.mask_png_b64;
        });
    }

    function drawBoxes(masks, canvasW, canvasH) {
        if (!currentImage) return;
        const sx = canvasW / currentImage.naturalWidth;
        const sy = canvasH / currentImage.naturalHeight;
        ctx.font = "12px -apple-system, sans-serif";
        ctx.textBaseline = "bottom";
        for (const m of masks) {
            const [x1, y1, x2, y2] = m.bbox;
            const X = x1 * sx, Y = y1 * sy, W = (x2 - x1) * sx, H = (y2 - y1) * sy;
            ctx.strokeStyle = m.color;
            ctx.lineWidth = 1.5;
            ctx.strokeRect(X, Y, W, H);
            const text = `${m.label} ${m.score}`;
            const tw = ctx.measureText(text).width + 8;
            ctx.fillStyle = m.color;
            ctx.fillRect(X, Math.max(0, Y - 16), tw, 16);
            ctx.fillStyle = "#000";
            ctx.fillText(text, X + 4, Math.max(13, Y - 2));
        }
    }

    function hexToRgb(hex) {
        const m = hex.replace("#", "");
        return [
            parseInt(m.slice(0, 2), 16),
            parseInt(m.slice(2, 4), 16),
            parseInt(m.slice(4, 6), 16),
        ];
    }

    function loadMaskImage(b64) {
        return new Promise(resolve => {
            const img = new Image();
            img.onload = () => resolve(img);
            img.onerror = () => resolve(null);
            img.src = "data:image/png;base64," + b64;
        });
    }

    function drawCheckerboard(targetCtx, w, h, sz = 12) {
        const a = "#2a2d3a";
        const b = "#3a3e4d";
        for (let y = 0; y < h; y += sz) {
            for (let x = 0; x < w; x += sz) {
                targetCtx.fillStyle = (((x / sz) | 0) + ((y / sz) | 0)) & 1 ? a : b;
                targetCtx.fillRect(x, y, sz, sz);
            }
        }
    }

    async function buildUnionAlpha(masks, w, h) {
        const off = document.createElement("canvas");
        off.width = w;
        off.height = h;
        const octx = off.getContext("2d");
        const out = octx.createImageData(w, h);
        for (const m of masks) {
            const img = await loadMaskImage(m.mask_png_b64);
            if (!img) continue;
            const tmp = document.createElement("canvas");
            tmp.width = w;
            tmp.height = h;
            const tctx = tmp.getContext("2d");
            tctx.drawImage(img, 0, 0, w, h);
            const d = tctx.getImageData(0, 0, w, h).data;
            for (let i = 0; i < d.length; i += 4) {
                const v = d[i];
                if (v > out.data[i + 3]) {
                    out.data[i + 3] = v;
                    out.data[i] = 255;
                    out.data[i + 1] = 255;
                    out.data[i + 2] = 255;
                }
            }
        }
        octx.putImageData(out, 0, 0);
        return off;
    }

    async function drawCutoutOn(targetCtx, img, masks, w, h) {
        drawCheckerboard(targetCtx, w, h);
        if (!masks || masks.length === 0) return;
        const layer = document.createElement("canvas");
        layer.width = w;
        layer.height = h;
        const lctx = layer.getContext("2d");
        lctx.drawImage(img, 0, 0, w, h);
        const alpha = await buildUnionAlpha(masks, w, h);
        lctx.globalCompositeOperation = "destination-in";
        lctx.drawImage(alpha, 0, 0);
        targetCtx.drawImage(layer, 0, 0);
    }

    async function selectFile(file) {
        currentFile = file;
        lastMasks = null;
        clearMaskList();
        setStatus("");
        try {
            currentImage = await loadImageFromFile(file);
        } catch (e) {
            setStatus("Could not load image: " + e.message, "error");
            return;
        }
        els.uploadPrompt.hidden = true;
        els.uploadPreview.hidden = false;
        drawCanvas(currentImage, null);
    }

    function clearFile() {
        currentFile = null;
        currentImage = null;
        lastMasks = null;
        els.fileInput.value = "";
        els.uploadPrompt.hidden = false;
        els.uploadPreview.hidden = true;
        clearMaskList();
        setStatus("");
        ctx.clearRect(0, 0, els.canvas.width, els.canvas.height);
    }

    async function runSegment() {
        if (!currentFile) {
            setStatus("Pick an image first.", "error");
            return;
        }
        const query = els.queryInput.value.trim();
        if (!query) {
            setStatus("Type at least one concept to segment.", "error");
            return;
        }
        els.runBtn.disabled = true;
        setStatus("Segmenting… first request may take ~30-60s for cold start.", "loading");
        clearMaskList();
        const t0 = performance.now();
        try {
            const fd = new FormData();
            fd.append("image", currentFile);
            fd.append("query", query);
            fd.append("box_threshold", els.boxTh.value);
            fd.append("text_threshold", els.textTh.value);
            const resp = await fetch("/segment", { method: "POST", body: fd });
            const elapsed = ((performance.now() - t0) / 1000).toFixed(1);
            let data;
            try { data = await resp.json(); }
            catch { throw new Error(`HTTP ${resp.status}: non-JSON response`); }
            if (!resp.ok || data.ok === false) {
                throw new Error(data.error || `HTTP ${resp.status}`);
            }
            lastMasks = data.masks;
            await drawCanvas(currentImage, data.masks);
            setStatus(
                `${data.masks.length} masks · detect ${data.detect_ms} ms + segment ${data.segment_ms} ms · wall ${elapsed} s`,
                data.masks.length ? "ok" : "error",
            );
            setMaskList(data.masks);
        } catch (e) {
            console.error(e);
            setStatus("Error: " + e.message, "error");
        } finally {
            els.runBtn.disabled = false;
        }
    }

    els.dropZone.addEventListener("click", e => {
        if (e.target.closest("button")) return;
        if (els.clickMode.checked && currentImage) return;
        els.fileInput.click();
    });
    els.dropZone.addEventListener("dragover", e => {
        e.preventDefault();
        els.dropZone.classList.add("dragover");
    });
    els.dropZone.addEventListener("dragleave", () => els.dropZone.classList.remove("dragover"));
    els.dropZone.addEventListener("drop", e => {
        e.preventDefault();
        els.dropZone.classList.remove("dragover");
        const f = e.dataTransfer.files[0];
        if (f) selectFile(f);
    });
    els.fileInput.addEventListener("change", () => {
        const f = els.fileInput.files[0];
        if (f) selectFile(f);
    });
    els.removeBtn.addEventListener("click", e => {
        e.stopPropagation();
        clearFile();
    });
    els.runBtn.addEventListener("click", runSegment);
    els.queryInput.addEventListener("keydown", e => {
        if (e.key === "Enter") {
            e.preventDefault();
            runSegment();
        }
    });
    els.boxTh.addEventListener("input", () => { els.boxThVal.textContent = els.boxTh.value; });
    els.textTh.addEventListener("input", () => { els.textThVal.textContent = els.textTh.value; });

    els.cutoutMode.addEventListener("change", () => {
        if (currentImage) drawCanvas(currentImage, lastMasks);
    });

    els.exportBtn.addEventListener("click", async () => {
        if (!currentImage || !lastMasks || lastMasks.length === 0) return;
        els.exportBtn.disabled = true;
        setStatus("Building export…", "loading");
        try {
            const w = currentImage.naturalWidth;
            const h = currentImage.naturalHeight;
            const out = document.createElement("canvas");
            out.width = w;
            out.height = h;
            const octx = out.getContext("2d");
            octx.drawImage(currentImage, 0, 0, w, h);
            const alpha = await buildUnionAlpha(lastMasks, w, h);
            octx.globalCompositeOperation = "destination-in";
            octx.drawImage(alpha, 0, 0);
            const blob = await new Promise(res => out.toBlob(res, "image/png"));
            const fname = (currentFile?.name?.replace(/\.[^.]+$/, "") || "cutout") + "_cutout.png";
            const url = URL.createObjectURL(blob);
            const a = document.createElement("a");
            a.href = url;
            a.download = fname;
            document.body.appendChild(a);
            a.click();
            a.remove();
            setTimeout(() => URL.revokeObjectURL(url), 1000);
            setStatus(`Exported ${fname} (${w}x${h}, ${(blob.size / 1024).toFixed(0)} KB)`, "ok");
        } catch (e) {
            console.error(e);
            setStatus("Export failed: " + e.message, "error");
        } finally {
            els.exportBtn.disabled = false;
        }
    });

    els.clickMode.addEventListener("change", () => {
        els.canvas.style.cursor = els.clickMode.checked ? "crosshair" : "default";
    });

    els.clearMasksBtn.addEventListener("click", () => {
        lastMasks = null;
        clearMaskList();
        setStatus("");
        if (currentImage) drawCanvas(currentImage, null);
    });

    els.canvas.addEventListener("click", async (e) => {
        if (!els.clickMode.checked || !currentImage || !currentFile) return;
        e.preventDefault();
        e.stopPropagation();
        const rect = els.canvas.getBoundingClientRect();
        const cx = e.clientX - rect.left;
        const cy = e.clientY - rect.top;
        const sx = currentImage.naturalWidth / els.canvas.width;
        const sy = currentImage.naturalHeight / els.canvas.height;
        const ix = cx * sx;
        const iy = cy * sy;
        await addPointMask(ix, iy);
    });

    function resolveClickLabel() {
        const raw = els.clickLabel.value.trim();
        if (raw) return raw;
        const n = (lastMasks?.length ?? 0) + 1;
        return `object ${n}`;
    }

    async function addPointMask(x, y) {
        const t0 = performance.now();
        const label = resolveClickLabel();
        setStatus(`Segmenting ${label} at (${Math.round(x)}, ${Math.round(y)})…`, "loading");
        try {
            const fd = new FormData();
            fd.append("image", currentFile);
            fd.append("x", String(x));
            fd.append("y", String(y));
            const resp = await fetch("/segment_point", { method: "POST", body: fd });
            const data = await resp.json();
            if (!resp.ok || data.ok === false) {
                throw new Error(data.error || `HTTP ${resp.status}`);
            }
            const elapsed = ((performance.now() - t0) / 1000).toFixed(1);
            const color = CLICK_PALETTE[nextClickColor++ % CLICK_PALETTE.length];
            const id = (lastMasks?.length ?? 0);
            const newMask = {
                id,
                label,
                bbox: data.mask.bbox,
                area: data.mask.area,
                score: data.mask.score,
                color,
                mask_png_b64: data.mask.mask_png_b64,
            };
            lastMasks = (lastMasks || []).concat([newMask]);
            await drawCanvas(currentImage, lastMasks);
            setStatus(
                `+1 mask (${label}) · model ${data.inference_time_ms} ms · wall ${elapsed} s · score ${newMask.score}`,
                "ok",
            );
            setMaskList(lastMasks);
        } catch (e) {
            console.error(e);
            setStatus("Click error: " + e.message, "error");
        }
    }

    window.addEventListener("resize", () => {
        if (currentImage) drawCanvas(currentImage, lastMasks);
    });
})();
