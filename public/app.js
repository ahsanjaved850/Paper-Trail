// The PaperTrail page (DOM side). Plain ES module, no framework, no build step.
//
// Talks to the local API ("The API contract", docs/STEP3_PLAN.md; shapes typed in src/types.js):
//   GET /api/configs      the config picker
//   POST /api/ask         the answer, with citations and timings
//   GET /api/chunks/:id   the passage behind one citation, for the side panel
//
// Safety: model, chunk and user text only ever reaches the page through textContent or text nodes, and
// the only link the page creates goes through safeArxivUrl() in setArxivLink().
//
// The node builders below take the document as a parameter and are exported, so test/ui.test.js can run
// them against a small fake document. init() only runs in a browser.

import {
    answerSegments,
    counterLabel,
    errorMessage,
    formatMs,
    formatUsage,
    isAskResponse,
    isChunkView,
    passageErrorMessage,
    passageMeta,
    questionProblem,
    refusalNote,
    safeArxivUrl,
    sourceDetail,
    sourceLabel,
    timingStages,
    validCitations,
} from "./render.js";

/** @typedef {import("../src/types.js").Citation} Citation */
/** @typedef {import("../src/types.js").AskResponse} AskResponse */
/** @typedef {import("../src/types.js").ChunkView} ChunkView */
/** @typedef {import("../src/types.js").ConfigList} ConfigList */
/** @typedef {(citation: Citation, button: HTMLButtonElement) => void} CiteHandler */
/** @typedef {{ ok: boolean, status: number, body: any }} JsonResult */

/**
 * Send a request and parse a JSON body. Never throws: a network failure is status 0, a body that is not
 * JSON is null.
 * @param {typeof fetch} fetchImpl
 * @param {string} url
 * @param {RequestInit} [init]
 * @returns {Promise<JsonResult>}
 */
export async function requestJson(fetchImpl, url, init) {
    let res;
    try {
        res = await fetchImpl(url, {...init, headers: {accept: "application/json", ...(init?.headers ?? {})}});
    } catch {
        return {ok: false, status: 0, body: null};
    }
    let body = null;
    try {
        body = await res.json();
    } catch {
        body = null;
    }
    return {ok: res.ok, status: res.status, body};
}

/**
 * Point a link at an arXiv abstract page, or hide it. This is the only place the page sets an href.
 * @param {HTMLAnchorElement} link
 * @param {unknown} url
 * @returns {boolean} Whether the link is now shown.
 */
export function setArxivLink(link, url) {
    const href = safeArxivUrl(url);
    if (!href) {
        link.removeAttribute("href");
        link.hidden = true;
        return false;
    }
    link.href = href;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.hidden = false;
    return true;
}

/**
 * One citation button, labelled "[n]".
 * @param {Document} doc
 * @param {Citation} citation
 * @param {CiteHandler} onCite
 * @param {string} [text] - Visible text; defaults to "[n]".
 * @returns {HTMLButtonElement}
 */
export function buildCiteButton(doc, citation, onCite, text) {
    const button = doc.createElement("button");
    button.type = "button";
    button.className = "cite";
    button.textContent = text ?? `[${citation.n}]`;
    button.setAttribute("aria-label", `Source ${citation.n}: ${sourceLabel(citation) || "open passage"}`);
    button.setAttribute("aria-controls", "passage-panel");
    button.setAttribute("aria-expanded", "false");
    button.addEventListener("click", () => onCite(citation, button));
    return button;
}

/**
 * The answer: text runs as text nodes, each matched [n] as a button. A refusal is shown as a plain answer
 * with a one-line note on why.
 * @param {Document} doc
 * @param {AskResponse} response
 * @param {CiteHandler} onCite
 * @returns {HTMLElement}
 */
export function buildAnswer(doc, response, onCite) {
    const wrap = doc.createElement("div");
    const para = doc.createElement("p");
    para.className = response.refused ? "answer-text refusal" : "answer-text";
    for (const seg of answerSegments(response.answer, validCitations(response.citations))) {
        if (seg.kind === "text") para.append(doc.createTextNode(seg.text));
        else para.append(buildCiteButton(doc, seg.citation, onCite));
    }
    wrap.append(para);

    const note = response.refused ? refusalNote(response.refusedBy) : "";
    if (note) {
        const p = doc.createElement("p");
        p.className = "note";
        p.textContent = note;
        wrap.append(p);
    }
    return wrap;
}

/**
 * The sources list under the answer: one button per citation (also those cited only in the model's list,
 * not inline). Null when there are none.
 * @param {Document} doc
 * @param {Citation[]} citations
 * @param {CiteHandler} onCite
 * @returns {HTMLElement | null}
 */
export function buildSources(doc, citations, onCite) {
    const valid = validCitations(citations);
    if (valid.length === 0) return null;
    const wrap = doc.createElement("div");
    const heading = doc.createElement("h3");
    heading.className = "section-title";
    heading.textContent = "Sources";
    const list = doc.createElement("ul");
    list.className = "source-list";
    for (const c of valid) {
        const item = doc.createElement("li");
        const button = buildCiteButton(doc, c, onCite, "");
        button.className = "source";
        const num = doc.createElement("span");
        num.className = "source-n";
        num.textContent = `[${c.n}]`;
        const label = doc.createElement("span");
        label.className = "source-label";
        const title = doc.createElement("span");
        title.className = "source-title";
        title.textContent = c.title || c.paperId || "Source";
        label.append(title);
        const detail = sourceDetail(c);
        if (detail) {
            const line = doc.createElement("span");
            line.className = "source-detail";
            line.textContent = detail;
            label.append(line);
        }
        button.append(num, label);
        item.append(button);
        list.append(item);
    }
    wrap.append(heading, list);
    return wrap;
}

/**
 * The line under the answer: config and total time, a bar with one segment per pipeline stage (width in
 * proportion to its time), a legend, and the token counts. Null when the response has no timings.
 * @param {Document} doc
 * @param {AskResponse} response
 * @returns {HTMLElement | null}
 */
export function buildTimings(doc, response) {
    const stages = timingStages(response.timings);
    const total = formatMs(response.timings?.total_ms);
    if (!total && stages.length === 0) return null;
    const wrap = doc.createElement("div");

    const head = doc.createElement("p");
    head.className = "timing-head";
    head.textContent = [response.config, total && `${total} total`, formatUsage(response.usage)].filter(Boolean).join(" · ");
    wrap.append(head);

    if (stages.length > 0) {
        const bar = doc.createElement("div");
        bar.className = "timing-bar";
        bar.setAttribute("role", "img");
        bar.setAttribute("aria-label", `Time per stage: ${stages.map((st) => `${st.label} ${st.text}`).join(", ")}`);
        const legend = doc.createElement("ul");
        legend.className = "timing-legend";
        legend.setAttribute("aria-hidden", "true");
        for (const st of stages) {
            const seg = doc.createElement("span");
            seg.className = `seg seg-${st.key}`;
            seg.style.flexGrow = String(st.ms); // a number from the response, set through the CSSOM (CSP-safe)
            bar.append(seg);
            const item = doc.createElement("li");
            const swatch = doc.createElement("span");
            swatch.className = `swatch seg-${st.key}`;
            item.append(swatch, doc.createTextNode(`${st.label} ${st.text}`));
            legend.append(item);
        }
        wrap.append(bar, legend);
    }
    return wrap;
}

/**
 * The side panel's elements.
 * @typedef {object} PanelEls
 * @property {HTMLElement} title
 * @property {HTMLElement} meta
 * @property {HTMLElement} text
 * @property {HTMLElement} status
 * @property {HTMLElement} kicker
 * @property {HTMLAnchorElement} link
 */

/**
 * Fill the panel's header from what the citation already says (shown while the passage loads).
 * @param {PanelEls} els
 * @param {Citation} citation
 */
export function fillPanelFromCitation(els, citation) {
    els.kicker.textContent = `Source [${citation.n}]`;
    els.title.textContent = citation.title || citation.paperId || "Source";
    els.meta.textContent = passageMeta(citation);
    els.text.textContent = "";
    setArxivLink(els.link, citation.absUrl);
}

/**
 * Fill the panel with a fetched passage.
 * @param {PanelEls} els
 * @param {ChunkView} chunk
 */
export function fillPanelFromChunk(els, chunk) {
    els.title.textContent = chunk.title || chunk.paperId || "Source";
    els.meta.textContent = passageMeta(chunk);
    els.text.textContent = chunk.text;
    els.status.textContent = "";
    setArxivLink(els.link, chunk.absUrl);
}

/** Same breakpoint as styles.css: at this width the source panel covers the whole page. */
const PANEL_COVERS_PAGE = "(max-width: 40rem)";

/**
 * Whether a key event belongs to an IME composition. Safari sends the Enter that confirms a candidate
 * with isComposing false but keyCode 229.
 * @param {KeyboardEvent} e
 * @returns {boolean}
 */
function isComposing(e) {
    return e.isComposing || e.keyCode === 229;
}

/**
 * Wire up the page. Browser only.
 * @param {Document} doc
 * @param {Window & typeof globalThis} win
 */
function init(doc, win) {
    const byId = (id) => doc.getElementById(id);
    const form = /** @type {HTMLFormElement} */ (byId("ask-form"));
    const question = /** @type {HTMLTextAreaElement} */ (byId("question"));
    const counter = /** @type {HTMLElement} */ (byId("question-counter"));
    const configRow = /** @type {HTMLElement} */ (byId("config-row"));
    const configSelect = /** @type {HTMLSelectElement} */ (byId("config"));
    const askButton = /** @type {HTMLButtonElement} */ (byId("ask-button"));
    const status = /** @type {HTMLElement} */ (byId("status"));
    const elapsed = /** @type {HTMLElement} */ (byId("elapsed"));
    const layout = /** @type {HTMLElement} */ (byId("layout"));
    const main = /** @type {HTMLElement} */ (byId("main"));
    const errorBox = /** @type {HTMLElement} */ (byId("error"));
    const result = /** @type {HTMLElement} */ (byId("result"));
    const answerBox = /** @type {HTMLElement} */ (byId("answer"));
    const sourcesBox = /** @type {HTMLElement} */ (byId("sources"));
    const timingsBox = /** @type {HTMLElement} */ (byId("timings"));
    const asked = /** @type {HTMLElement} */ (byId("asked"));
    const answerHeading = /** @type {HTMLElement} */ (byId("answer-heading"));
    const progress = /** @type {HTMLElement} */ (byId("progress"));
    const configCurrent = /** @type {HTMLElement} */ (byId("config-current"));
    const examplesBox = /** @type {HTMLElement} */ (byId("examples"));
    const exampleButtons = /** @type {HTMLButtonElement[]} */ ([...examplesBox.querySelectorAll("button.example")]);
    const panel = /** @type {HTMLElement} */ (byId("passage-panel"));
    const closeButton = /** @type {HTMLButtonElement} */ (byId("panel-close"));
    /** @type {PanelEls} */
    const panelEls = {
        title: /** @type {HTMLElement} */ (byId("passage-title")),
        meta: /** @type {HTMLElement} */ (byId("passage-meta")),
        text: /** @type {HTMLElement} */ (byId("passage-text")),
        status: /** @type {HTMLElement} */ (byId("passage-status")),
        kicker: /** @type {HTMLElement} */ (byId("passage-kicker")),
        link: /** @type {HTMLAnchorElement} */ (byId("passage-link")),
    };

    // The limit lives on the textarea (index.html maxlength); test/ui.test.js pins it to API_QUESTION_MAX_CHARS.
    const maxChars = question.maxLength;
    const fetchImpl = win.fetch.bind(win);

    const state = {
        busy: false,
        configsLoaded: false,
        /** @type {HTMLButtonElement | null} */
        activeButton: null,
        passageToken: 0,
        /** @type {Map<string, Promise<JsonResult>>} */
        chunkCache: new Map(),
    };

    // ---- question box ------------------------------------------------------------------------------
    const updateCounter = () => {
        const length = question.value.length;
        counter.textContent = counterLabel(length, maxChars);
        counter.classList.toggle("near", length >= maxChars * 0.9);
    };
    question.addEventListener("input", updateCounter);

    // "/" anywhere outside a text field jumps to the question box.
    doc.addEventListener("keydown", (e) => {
        if (e.key !== "/" || e.ctrlKey || e.metaKey || e.altKey || isComposing(e)) return;
        const target = /** @type {HTMLElement | null} */ (e.target);
        const tag = target?.tagName ?? "";
        if (tag === "TEXTAREA" || tag === "INPUT" || tag === "SELECT" || target?.isContentEditable) return;
        e.preventDefault();
        question.focus();
    });

    // Example questions: fill the box and ask.
    for (const button of exampleButtons) {
        button.addEventListener("click", () => {
            if (state.busy) return;
            question.value = button.dataset.question ?? "";
            updateCounter();
            form.requestSubmit();
        });
    }
    question.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && !e.shiftKey && !isComposing(e)) {
            e.preventDefault();
            form.requestSubmit();
        }
    });
    form.addEventListener("submit", (e) => {
        e.preventDefault();
        void ask();
    });
    updateCounter();

    // ---- messages ----------------------------------------------------------------------------------
    const showError = (message) => {
        errorBox.textContent = message;
        errorBox.hidden = false;
    };
    const hideError = () => {
        errorBox.textContent = "";
        errorBox.hidden = true;
    };

    // ---- config picker -----------------------------------------------------------------------------
    void (async () => {
        const res = await requestJson(fetchImpl, "/api/configs");
        /** @type {ConfigList | null} */
        const list = res.ok && res.body && Array.isArray(res.body.configs) ? res.body : null;
        if (!list || list.configs.length === 0) return; // the server's default config is used
        for (const c of list.configs) {
            if (!c || typeof c.id !== "string") continue;
            const option = doc.createElement("option");
            option.value = c.id;
            option.textContent = c.description ? `${c.id} — ${c.description}` : c.id;
            if (c.id === list.default) {
                option.selected = true;
                option.textContent += " (default)";
            }
            configSelect.append(option);
        }
        state.configsLoaded = configSelect.options.length > 0;
        configRow.hidden = !state.configsLoaded;
        configCurrent.textContent = configSelect.value;
    })();

    configSelect.addEventListener("change", () => {
        configCurrent.textContent = configSelect.value;
    });

    // ---- asking ------------------------------------------------------------------------------------
    const setBusy = (busy) => {
        state.busy = busy;
        askButton.disabled = busy;
        askButton.textContent = busy ? "Answering…" : "Ask";
        progress.hidden = !busy;
        for (const button of exampleButtons) button.disabled = busy;
    };

    async function ask() {
        if (state.busy) return;
        const problem = questionProblem(question.value, maxChars);
        if (problem) {
            showError(problem);
            question.focus();
            return;
        }
        hideError();
        closePanel(false);
        result.hidden = true;
        answerBox.replaceChildren();
        sourcesBox.replaceChildren();
        timingsBox.replaceChildren();
        asked.textContent = "";
        setBusy(true);

        // Announced once (live region); the seconds count sits outside it, so screen readers are not
        // told about every tick.
        status.textContent = "Searching the papers and writing an answer. This usually takes 10 to 20 seconds…";
        const started = win.performance.now();
        const tick = () => {
            elapsed.textContent = `${Math.floor((win.performance.now() - started) / 1000)} s`;
        };
        tick();
        const timer = win.setInterval(tick, 1000);

        /** @type {{ question: string, config?: string }} */
        const body = {question: question.value.trim()};
        const askedText = body.question;
        if (state.configsLoaded && configSelect.value) body.config = configSelect.value;

        try {
            const res = await requestJson(fetchImpl, "/api/ask", {
                method: "POST",
                headers: {"content-type": "application/json"},
                body: JSON.stringify(body),
            });
            if (res.ok && isAskResponse(res.body)) {
                showAnswer(res.body, askedText);
                const total = formatMs(res.body.timings?.total_ms);
                status.textContent = total ? `Answer ready in ${total}.` : "Answer ready.";
            } else {
                status.textContent = "";
                showError(res.ok ? errorMessage(null, 500) : errorMessage(res.body, res.status));
            }
        } catch {
            // A 200 body the page cannot render (outside the contract): say so instead of a stuck status.
            result.hidden = true;
            status.textContent = "";
            showError(errorMessage(null, 500));
        } finally {
            win.clearInterval(timer);
            elapsed.textContent = "";
            setBusy(false);
        }
    }

    /**
     * @param {AskResponse} response
     * @param {string} questionText
     */
    function showAnswer(response, questionText) {
        asked.textContent = questionText;
        answerHeading.textContent = response.refused ? "No answer in the papers" : "Answer";
        result.classList.toggle("is-refusal", response.refused);
        answerBox.replaceChildren(buildAnswer(doc, response, openPassage));
        const sources = response.refused ? null : buildSources(doc, response.citations, openPassage);
        if (sources) sourcesBox.replaceChildren(sources);
        const timings = buildTimings(doc, response);
        if (timings) timingsBox.replaceChildren(timings);
        result.hidden = false;
    }

    // ---- passage panel -----------------------------------------------------------------------------
    /**
     * @param {Citation} citation
     * @param {HTMLButtonElement} button
     */
    async function openPassage(citation, button) {
        if (state.activeButton && state.activeButton !== button) state.activeButton.setAttribute("aria-expanded", "false");
        state.activeButton = button;
        button.setAttribute("aria-expanded", "true");

        const token = ++state.passageToken;
        fillPanelFromCitation(panelEls, citation);
        panelEls.status.textContent = "Loading the passage…";
        panel.hidden = false;
        layout.classList.add("panel-open");
        // At phone width the panel covers the page: keep focus out of what is behind it until it closes.
        main.inert = win.matchMedia(PANEL_COVERS_PAGE).matches;
        panelEls.title.focus();

        const id = String(citation.chunkId ?? "");
        let pending = state.chunkCache.get(id);
        if (!pending) {
            pending = requestJson(fetchImpl, `/api/chunks/${encodeURIComponent(id)}`);
            state.chunkCache.set(id, pending);
        }
        const res = await pending;
        if (!(res.ok && isChunkView(res.body))) state.chunkCache.delete(id); // retry on the next click
        if (token !== state.passageToken || panel.hidden) return; // another citation was opened, or closed

        if (res.ok && isChunkView(res.body)) fillPanelFromChunk(panelEls, res.body);
        else panelEls.status.textContent = res.ok ? errorMessage(null, 500) : passageErrorMessage(res.body, res.status);
    }

    /** @param {boolean} returnFocus */
    function closePanel(returnFocus) {
        state.passageToken++;
        if (panel.hidden) return;
        panel.hidden = true;
        layout.classList.remove("panel-open");
        main.inert = false;
        const button = state.activeButton;
        state.activeButton = null;
        if (button) {
            button.setAttribute("aria-expanded", "false");
            if (returnFocus && button.isConnected) button.focus();
        }
    }

    closeButton.addEventListener("click", () => closePanel(true));
    doc.addEventListener("keydown", (e) => {
        if (e.key === "Escape" && !panel.hidden && !isComposing(e)) {
            e.preventDefault();
            closePanel(true);
        }
    });
}

if (typeof document !== "undefined" && document.getElementById("ask-form")) {
    init(document, window);
}
