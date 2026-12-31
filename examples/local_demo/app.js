"use strict";
const token = document.querySelector('meta[name="demo-token"]').content;
const notice = document.getElementById("notice");
const buttons = Array.from(document.querySelectorAll("[data-workflow]"));
const jobNames = {backtest:"Backtest", forecast:"Train & forecast", agent:"MCP reference client"};
let catalog = [], config = null, inFlight = false, lastJobs = "";
function el(tag, text, className) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = String(text);
    if (className) node.className = className;
    return node;
}
async function get(path) {
    const response = await fetch(path, {cache:"no-store"});
    if (!response.ok) throw new Error("Local lab request failed.");
    return response.json();
}
function renderJobs(state) {
    document.getElementById("run-count").textContent = state.jobs.length + " / " + state.max_runs + " session runs";
    const busy = state.jobs.some(j => j.status === "running");
    for (const b of buttons) b.disabled = inFlight || busy || state.jobs.length >= state.max_runs
        || (b.dataset.workflow === "agent" && !state.mcp_enabled);
    document.getElementById("mcp-note").textContent = state.mcp_enabled
        ? "Pinned MCP SDK available" : "Optional: restart with --with-mcp";
    const serialized = JSON.stringify(state.jobs);
    if (serialized === lastJobs) return;
    lastJobs = serialized;
    if (!state.jobs.length) return;
    const target = document.getElementById("jobs");
    target.className = "";
    target.replaceChildren();
    for (const job of state.jobs.slice().reverse()) {
        const card = el("article", undefined, "job");
        const head = el("div", undefined, "job-header");
        head.append(el("h3", jobNames[job.workflow] || job.workflow), el("span", job.status, "job-state " + job.status));
        card.append(head);
        if (job.status === "running") card.append(el("p", job.workflow === "agent"
            ? "Running the MCP benchmark and verifying its report; allow up to three minutes."
            : "Running fixed synthetic fixture…"));
        if (job.result) {
            if (job.status === "succeeded") {
                const summary = el("div", undefined, "result-summary");
                const facts = [["Synthetic cohort", job.result.cohort_count]];
                if (job.result.metrics && typeof job.result.metrics.mae === "number") {
                    facts.push(["Log-return MAE", job.result.metrics.mae.toFixed(6)]);
                } else if (job.result.metrics && typeof job.result.metrics.costs === "number") {
                    facts.push(["Simulated costs", "$" + job.result.metrics.costs.toFixed(2)]);
                } else if (Array.isArray(job.result.metrics_artifacts)) {
                    facts.push(["Verified comparison arms", job.result.metrics_artifacts.length]);
                }
                for (const [label, value] of facts) {
                    const item = el("div");
                    item.append(el("small", label), el("strong", value));
                    summary.append(item);
                }
                card.append(summary);
            }
            const details = el("details");
            details.append(el("summary", "View actual workflow JSON"), el("pre", JSON.stringify(job.result, null, 2)));
            card.append(details);
        }
        if (job.dashboard) {
            const link = el("a", "Open read-only diagnostics ↗");
            link.href = job.dashboard; link.target = "_blank"; link.rel = "noopener noreferrer";
            card.append(link);
        }
        target.append(card);
    }
}
async function refresh() {
    try { renderJobs(await get("/api/status")); }
    catch (_) { notice.textContent = "Unable to refresh local run status. Is the lab still running?"; }
}
async function start(workflow) {
    if (inFlight) return;
    inFlight = true; buttons.forEach(b => b.disabled = true); notice.textContent = "";
    try {
        const response = await fetch("/api/run", {method:"POST", headers:{"Content-Type":"application/json","X-Demo-Token":token},
            body: JSON.stringify({workflow})});
        const data = await response.json();
        if (!response.ok) notice.textContent = data.error || "Unable to start workflow.";
    } catch (_) { notice.textContent = "Unable to start the local workflow."; }
    finally { inFlight = false; await refresh(); }
}
function renderCatalog() {
    const value = document.getElementById("filter").value.toLowerCase();
    const body = document.getElementById("catalog"); body.replaceChildren();
    for (const c of catalog) {
        if (!(c.id + " " + c.family).toLowerCase().includes(value)) continue;
        const row = el("tr");
        for (const field of [c.id, c.family, c.version, (c.capabilities || []).join(", ")]) row.append(el("td", field));
        body.append(row);
    }
}
buttons.forEach(b => b.addEventListener("click", () => start(b.dataset.workflow)));
document.getElementById("filter").addEventListener("input", renderCatalog);
document.getElementById("copy-config").addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(JSON.stringify(config, null, 2)); notice.textContent = "Local MCP configuration copied."; }
    catch (_) { notice.textContent = "Copy the configuration text manually."; }
});
get("/api/catalog").then(data => {catalog=data.components;renderCatalog();}).catch(() => {notice.textContent="Unable to load catalog.";});
get("/api/mcp-config").then(data => {
    if (data.config) {config=data.config; document.getElementById("mcp-config").textContent=JSON.stringify(config,null,2);
        document.getElementById("copy-config").disabled=false;}
}).catch(() => {});
refresh(); setInterval(refresh, 1200);
