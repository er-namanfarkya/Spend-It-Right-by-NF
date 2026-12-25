"""
Builds the standalone AI-native interactive prototype (web/index.html + Canvas deliverable)
with artifacts/bundle.json embedded directly so it runs instantly in ANY browser with zero setup.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUNDLE_PATH = ROOT / "artifacts" / "bundle.json"
WEB_OUT = ROOT / "web" / "index.html"
DELIVERABLE_OUT = ROOT.parent / "artifacts" / "file_generation" / "ttl=63d" / "output" / "spend_it_right_prototype.html"


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Spend It Right — AI-Native Creator Campaign Co-Pilot</title>
<style>
  :root {
    --bg: #F6F7FB;
    --surface: #FFFFFF;
    --surface-muted: #F1F5F9;
    --ink: #0F172A;
    --ink-2: #475569;
    --ink-3: #64748B;
    --border: #E2E8F0;
    --accent: #4F46E5;
    --accent-soft: #EEF2FF;
    --green: #059669;
    --green-soft: #ECFDF5;
    --amber: #B45309;
    --amber-soft: #FFFBEB;
    --red: #B91C1C;
    --red-soft: #FEF2F2;
    --radius: 14px;
    --shadow: 0 1px 2px rgba(15, 23, 42, 0.04), 0 8px 24px rgba(15, 23, 42, 0.05);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
    background: var(--bg);
    color: var(--ink);
    line-height: 1.5;
    -webkit-font-smoothing: antialiased;
  }
  .topbar {
    background: #FFFFFF;
    border-bottom: 1px solid var(--border);
    padding: 14px 24px;
    position: sticky;
    top: 0;
    z-index: 20;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
    font-weight: 700;
    font-size: 16px;
    letter-spacing: -0.02em;
  }
  .brand-mark {
    width: 30px; height: 30px; border-radius: 9px;
    background: linear-gradient(135deg, #4F46E5, #7C3AED);
    display: grid; place-items: center; color: #fff; font-size: 14px; font-weight: 800;
  }
  .brand-sub { color: var(--ink-3); font-weight: 500; font-size: 12px; margin-left: 2px; }
  .pill-row { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
  .pill {
    font-size: 11px; font-weight: 600; padding: 4px 10px; border-radius: 999px;
    border: 1px solid var(--border); background: var(--surface-muted); color: var(--ink-2);
    letter-spacing: 0.02em;
  }
  .pill.sim { background: var(--amber-soft); color: var(--amber); border-color: #FDE68A; }
  .pill.real { background: var(--green-soft); color: var(--green); border-color: #A7F3D0; }

  .container { max-width: 1120px; margin: 0 auto; padding: 24px 20px 60px; }

  /* Hero Goal Input */
  .goal-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 20px 22px;
    box-shadow: var(--shadow);
    margin-bottom: 20px;
  }
  .goal-label {
    font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em;
    color: var(--accent); margin-bottom: 8px;
  }
  .goal-bar { display: flex; gap: 10px; align-items: stretch; }
  .goal-input {
    flex: 1; font-size: 15.5px; padding: 13px 16px;
    border: 1.5px solid var(--border); border-radius: 12px;
    outline: none; color: var(--ink); background: #FBFCFE;
    transition: border-color 0.15s, box-shadow 0.15s;
  }
  .goal-input:focus { border-color: var(--accent); box-shadow: 0 0 0 3px rgba(79,70,229,0.12); background: #fff; }
  .btn-primary {
    background: var(--accent); color: #fff; border: none; border-radius: 12px;
    padding: 0 22px; font-size: 14px; font-weight: 600; cursor: pointer;
    white-space: nowrap; transition: opacity 0.15s, transform 0.05s;
  }
  .btn-primary:hover { opacity: 0.92; }
  .btn-primary:active { transform: translateY(1px); }

  .chips { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 12px; align-items: center; }
  .chip-label { font-size: 12px; color: var(--ink-3); }
  .chip {
    font-size: 12px; padding: 5px 11px; border-radius: 999px;
    border: 1px solid var(--border); background: #fff; color: var(--ink-2);
    cursor: pointer; transition: all 0.12s;
  }
  .chip:hover { border-color: var(--accent); color: var(--accent); background: var(--accent-soft); }

  /* Reply / Co-pilot Response Banner */
  .copilot-reply {
    background: var(--accent-soft);
    border: 1px solid #C7D2FE;
    border-radius: 14px;
    padding: 13px 16px;
    margin-bottom: 18px;
    font-size: 13.5px;
    color: #1E1B4B;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
  }
  .copilot-reply strong { color: #312E81; }

  /* KPI Strip */
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 14px;
    margin-bottom: 20px;
  }
  @media (max-width: 780px) { .kpi-grid { grid-template-columns: repeat(2, 1fr); } }
  .kpi {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 16px 18px;
  }
  .kpi-title { font-size: 12px; color: var(--ink-3); font-weight: 500; margin-bottom: 4px; }
  .kpi-val { font-size: 22px; font-weight: 700; letter-spacing: -0.02em; color: var(--ink); }
  .kpi-sub { font-size: 12px; color: var(--ink-3); margin-top: 2px; }

  /* Layout */
  .main-grid {
    display: grid;
    grid-template-columns: 1.55fr 1fr;
    gap: 20px;
    align-items: start;
  }
  @media (max-width: 920px) { .main-grid { grid-template-columns: 1fr; } }

  .section-head {
    display: flex; justify-content: space-between; align-items: baseline;
    margin: 0 0 12px;
  }
  .section-title { font-size: 16px; font-weight: 700; letter-spacing: -0.01em; margin: 0; }
  .section-note { font-size: 12px; color: var(--ink-3); }

  /* Creator Allocation Card */
  .creator-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 16px 18px;
    margin-bottom: 12px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
  }
  .cc-top { display: flex; justify-content: space-between; gap: 12px; flex-wrap: wrap; align-items: flex-start; }
  .cc-id { font-size: 15.5px; font-weight: 700; }
  .cc-topic {
    font-size: 11px; font-weight: 600; color: var(--accent); background: var(--accent-soft);
    padding: 2px 8px; border-radius: 6px; margin-left: 6px; text-transform: capitalize;
  }
  .cc-spend { text-align: right; }
  .cc-spend-num { font-size: 16px; font-weight: 700; color: var(--ink); }
  .cc-posts { font-size: 11.5px; color: var(--ink-3); }

  .agent-tags { display: flex; gap: 6px; flex-wrap: wrap; margin: 10px 0 10px; }
  .atag { font-size: 11px; font-weight: 600; padding: 3px 8px; border-radius: 6px; }
  .atag.ok { background: var(--green-soft); color: var(--green); }
  .atag.warn { background: var(--amber-soft); color: var(--amber); }
  .atag.bad { background: var(--red-soft); color: var(--red); }
  .atag.neu { background: var(--surface-muted); color: var(--ink-2); }

  .cc-reason { font-size: 13.5px; color: var(--ink-2); margin: 0 0 8px; }
  .cc-uncert { font-size: 12px; color: var(--ink-3); margin: 0 0 10px; }

  .range-wrap { margin: 8px 0 10px; }
  .range-meta { display: flex; justify-content: space-between; font-size: 11.5px; color: var(--ink-3); margin-bottom: 4px; }
  .range-bar { height: 8px; background: #E2E8F0; border-radius: 999px; position: relative; overflow: hidden; }
  .range-fill { position: absolute; top: 0; bottom: 0; background: rgba(79, 70, 229, 0.35); border-radius: 999px; }
  .range-dot { position: absolute; top: -1px; bottom: -1px; width: 4px; background: var(--accent); border-radius: 2px; }

  .conflict-inline {
    background: var(--amber-soft);
    border-left: 3px solid #D97706;
    padding: 8px 10px;
    border-radius: 6px;
    font-size: 12px;
    color: #78350F;
    margin: 8px 0 10px;
  }

  .cc-actions { display: flex; gap: 8px; justify-content: flex-end; }
  .btn-ghost {
    font-size: 12px; font-weight: 600; padding: 5px 11px; border-radius: 8px;
    border: 1px solid var(--border); background: #fff; color: var(--ink-2); cursor: pointer;
  }
  .btn-ghost:hover { border-color: #CBD5E1; color: var(--ink); background: var(--surface-muted); }
  .btn-ghost.danger:hover { border-color: #FCA5A5; color: var(--red); background: var(--red-soft); }

  /* Right Panel Cards */
  .side-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 16px 18px;
    margin-bottom: 16px;
  }
  .side-card h3 { margin: 0 0 10px; font-size: 14px; font-weight: 700; color: var(--ink); }
  .side-list { margin: 0; padding: 0; list-style: none; }
  .side-list li {
    font-size: 12.5px; color: var(--ink-2); padding: 7px 0;
    border-bottom: 1px solid #F1F5F9;
  }
  .side-list li:last-child { border-bottom: none; padding-bottom: 0; }
  .risk-item { font-size: 12.5px; color: var(--ink-2); margin: 6px 0; padding-left: 14px; position: relative; }
  .risk-item::before { content: "•"; position: absolute; left: 2px; color: var(--amber); font-weight: 700; }

  /* Model Proof Section */
  .proof-toggle {
    width: 100%; text-align: left; background: var(--surface);
    border: 1px solid var(--border); border-radius: var(--radius);
    padding: 14px 18px; font-size: 14px; font-weight: 700; color: var(--ink);
    cursor: pointer; display: flex; justify-content: space-between; align-items: center;
    margin-top: 12px;
  }
  .proof-panel {
    background: var(--surface);
    border: 1px solid var(--border);
    border-top: none;
    border-radius: 0 0 var(--radius) var(--radius);
    padding: 18px 20px;
    display: none;
  }
  .proof-panel.open { display: block; }
  .proof-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 16px; }
  @media (max-width: 720px) { .proof-grid { grid-template-columns: 1fr; } }
  .mini-table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  .mini-table th, .mini-table td { text-align: left; padding: 7px 8px; border-bottom: 1px solid #F1F5F9; }
  .mini-table th { color: var(--ink-3); font-weight: 600; font-size: 11.5px; }
  .highlight-row { background: var(--accent-soft); font-weight: 700; }
</style>
</head>
<body>

<div class="topbar">
  <div class="brand">
    <div class="brand-mark">S</div>
    <div>
      Spend It Right
      <span class="brand-sub">· Live2.ai × EnCode 2027</span>
    </div>
  </div>
  <div class="pill-row">
    <span id="dataSourceBadge" class="pill sim">SIMULATED_DEV</span>
    <span class="pill">Prices: SIMULATED (INR CPM)</span>
    <span class="pill">Creators: Anonymized</span>
  </div>
</div>

<div class="container">
  <!-- Single-sentence AI-native Goal Bar (Zero forms, zero filters) -->
  <div class="goal-card">
    <div class="goal-label">Tell me your goal — or push back on the plan</div>
    <div class="goal-bar">
      <input id="goalInput" class="goal-input" type="text"
             placeholder='e.g. "We are launching a sunscreen for college students and we have ₹10 lakh"' />
      <button class="btn-primary" onclick="handlePrompt()">Update Plan</button>
    </div>
    <div class="chips">
      <span class="chip-label">Try:</span>
      <button class="chip" onclick="quickPrompt('We are launching a sunscreen for college students and we have ₹10 lakh')">₹10L Sunscreen Launch</button>
      <button class="chip" onclick="quickPrompt('Cut the budget to ₹6,00,000')">Cut budget to ₹6,00,000</button>
      <button class="chip" onclick="quickPrompt('Give me a safe low-risk plan with ₹10 lakh')">Safe / Low-Risk Mode</button>
      <button class="chip" onclick="quickPrompt('Why not Creator_008?')">Why not Creator_008?</button>
      <button class="chip" onclick="resetOverrides()">Reset overrides</button>
    </div>
  </div>

  <!-- Co-pilot Reply -->
  <div id="copilotReply" class="copilot-reply"></div>

  <!-- KPI Strip -->
  <div class="kpi-grid" id="kpiGrid"></div>

  <!-- Main Unified Workspace -->
  <div class="main-grid">
    <div>
      <div class="section-head">
        <h2 class="section-title">Recommended Spending Plan</h2>
        <span class="section-note" id="planMeta"></span>
      </div>
      <div id="allocList"></div>
    </div>

    <div>
      <div class="side-card">
        <h3>Agent Disagreements Settled</h3>
        <ul class="side-list" id="conflictList"></ul>
      </div>

      <div class="side-card">
        <h3>What Was Given Up (Top Unfunded)</h3>
        <ul class="side-list" id="givenUpList"></ul>
      </div>

      <div class="side-card">
        <h3>What Could Prove This Plan Wrong</h3>
        <div id="riskList"></div>
      </div>

      <div class="side-card">
        <h3>Topic Momentum (Trend Scout)</h3>
        <ul class="side-list" id="trendList"></ul>
      </div>
    </div>
  </div>

  <!-- Expandable Honest Evaluation & 4 Checks -->
  <button class="proof-toggle" onclick="toggleProof()">
    <span>Model Proof &amp; 4 Mandatory Evaluation Checks (Click to inspect)</span>
    <span id="proofArrow">▼</span>
  </button>
  <div id="proofPanel" class="proof-panel"></div>
</div>

<script>
const BUNDLE = __BUNDLE_JSON__;

// Interactive client-side state
let state = {
  budget: BUNDLE.parsed_default_goal.budget_inr || 1000000,
  topics: [...(BUNDLE.parsed_default_goal.inferred_topics || ["skincare", "college_lifestyle"])],
  riskProfile: BUNDLE.parsed_default_goal.risk_profile || "balanced",
  excludes: new Set(),
  forces: new Set(),
  lastMessage: ""
};

const TOPIC_KWS = {
  skincare: ["sunscreen", "skincare", "skin", "spf", "glow", "acne", "serum", "beauty", "makeup"],
  college_lifestyle: ["college", "hostel", "student", "campus", "exam", "semester", "study"],
  fitness_health: ["workout", "gym", "fitness", "protein", "health", "yoga", "running", "diet"],
  tech_gadgets: ["phone", "laptop", "review", "unboxing", "tech", "gadget", "app", "ai"],
  fashion_style: ["outfit", "fashion", "style", "haul", "summer", "thrift", "wardrobe"],
  food_cooking: ["recipe", "food", "cooking", "cafe", "snack"],
  finance_career: ["money", "finance", "invest", "saving", "career", "internship"],
  entertainment_comedy: ["comedy", "sketch", "prank", "funny", "meme", "reaction"],
  travel: ["travel", "trip", "goa", "manali", "weekend", "solo"]
};

function fmtINR(n) {
  return "₹" + Math.round(n).toLocaleString("en-IN");
}
function fmtViews(n) {
  if (n >= 1e6) return (n / 1e6).toFixed(2) + "M";
  if (n >= 1e3) return Math.round(n / 1e3) + "K";
  return String(Math.round(n));
}

function solveClientKnapsack() {
  const w = state.riskProfile === "conservative" ? [0.55, 0.40, 0.05]
          : state.riskProfile === "aggressive"   ? [0.05, 0.55, 0.40]
          : [0.25, 0.55, 0.20];

  const items = BUNDLE.candidates.map(c => {
    const rel = state.topics.includes(c.primary_topic) ? 1.25 : 0.85;
    const riskAdj = w[0]*c.pred_p10 + w[1]*c.pred_p50 + w[2]*c.pred_p90;
    const score = riskAdj * c.trend_multiplier * c.audit_trust_mult * rel;
    let ub = c.max_posts_allowed;
    if (state.excludes.has(c.creator_id)) ub = 0;
    else if (state.forces.has(c.creator_id) && ub === 0) ub = 1;
    return { ...c, effScore: score, topicRel: rel, ub, roi: score / c.simulated_cost_per_post };
  });

  // Sort eligible by efficiency (risk-adjusted views per rupee)
  const allocMap = {};
  let spend = 0;

  // 1. Force-included creators first
  for (const c of items) {
    if (state.forces.has(c.creator_id) && !state.excludes.has(c.creator_id) && c.ub > 0) {
      if (spend + c.simulated_cost_per_post <= state.budget) {
        allocMap[c.creator_id] = 1;
        spend += c.simulated_cost_per_post;
      }
    }
  }

  // 2. Greedy post-by-post integer knapsack (mirrors OR-Tools objective)
  const pool = [];
  for (const c of items) {
    const already = allocMap[c.creator_id] || 0;
    for (let k = already; k < c.ub; k++) {
      // Slight diminishing return on 2nd post so plan diversifies naturally
      const mult = k === 0 ? 1.0 : 0.94;
      pool.push({ c, adjRoi: c.roi * mult, cost: c.simulated_cost_per_post });
    }
  }
  pool.sort((a, b) => b.adjRoi - a.adjRoi);

  for (const slot of pool) {
    if (spend + slot.cost <= state.budget) {
      allocMap[slot.c.creator_id] = (allocMap[slot.c.creator_id] || 0) + 1;
      spend += slot.cost;
    }
  }

  const allocations = [];
  const skipped = [];
  let totP10 = 0, totP50 = 0, totP90 = 0, totPosts = 0;
  const conflicts = [];

  for (const c of items) {
    const posts = allocMap[c.creator_id] || 0;
    if (posts > 0) {
      totPosts += posts;
      totP10 += posts * c.pred_p10;
      totP50 += posts * c.pred_p50;
      totP90 += posts * c.pred_p90;
      allocations.push({
        ...c,
        allocated_posts: posts,
        allocated_spend_inr: posts * c.simulated_cost_per_post,
        expected_views_p10: posts * c.pred_p10,
        expected_views_p50: posts * c.pred_p50,
        expected_views_p90: posts * c.pred_p90
      });
      if (c.has_disagreement) conflicts.push({ id: c.creator_id, note: c.disagreement_note, action: `Capped at ${posts} post(s)` });
    } else {
      let skip_reason = "Outranked on risk-adjusted views per ₹.";
      if (state.excludes.has(c.creator_id)) skip_reason = "Excluded by your override.";
      else if (c.audit_status === "OFF_BRAND") skip_reason = "Excluded by Campaign Auditor (brand-safety check).";
      else if (c.simulated_cost_per_post > state.budget) skip_reason = "Cost exceeds total budget.";
      skipped.push({ ...c, skip_reason });
      if (c.has_disagreement && (c.audit_status === "OFF_BRAND" || c.audit_status === "REVIEW_SUGGESTED")) {
        conflicts.push({ id: c.creator_id, note: c.disagreement_note, action: "Skipped / held back" });
      }
    }
  }

  allocations.sort((a, b) => b.allocated_spend_inr - a.allocated_spend_inr);
  skipped.sort((a, b) => b.pred_p50 - a.pred_p50);

  return {
    budget: state.budget,
    spend,
    unspent: state.budget - spend,
    utilPct: ((spend / Math.max(state.budget, 1)) * 100).toFixed(1),
    creatorsCount: allocations.length,
    postsCount: totPosts,
    p10: totP10, p50: totP50, p90: totP90,
    cpm: spend > 0 ? ((spend / Math.max(totP50, 1)) * 1000).toFixed(1) : "0.0",
    allocations,
    skipped: skipped.slice(0, 5),
    conflicts: conflicts.slice(0, 6)
  };
}

function handlePrompt() {
  const raw = document.getElementById("goalInput").value.trim();
  if (!raw) return;
  const low = raw.toLowerCase();

  // Check "Why not Creator_XXX?"
  const whyMatch = low.match(/why\s+(?:not|didn'?t|skip|exclude).*(creator_\d{3})/);
  if (whyMatch) {
    const targetId = whyMatch[1].replace("creator_", "Creator_");
    const c = BUNDLE.candidates.find(x => x.creator_id === targetId);
    if (c) {
      const reasons = [];
      if (c.audit_status !== "CLEAR") reasons.push(`Campaign Auditor marked it ${c.audit_status}: ${c.audit_summary}`);
      if (c.audit_flags && c.audit_flags.length) reasons.push(c.audit_flags[0]);
      reasons.push(`ML model predicts ~${fmtViews(c.pred_p50)} views (80% range ${fmtViews(c.pred_p10)}–${fmtViews(c.pred_p90)}) at simulated fee ${fmtINR(c.simulated_cost_per_post)}.`);
      if (c.has_disagreement) reasons.push(c.disagreement_note);
      state.lastMessage = `<strong>About ${targetId}:</strong> ${reasons.join(" ")}`;
      render();
      return;
    }
  }

  // Exclude / Include pushback
  const exMatch = low.match(/(?:exclude|remove|drop|skip)\s+(creator_\d{3})/);
  if (exMatch) {
    const cid = exMatch[1].replace("creator_", "Creator_");
    state.excludes.add(cid);
    state.forces.delete(cid);
    state.lastMessage = `Removed <strong>${cid}</strong> and re-optimized your spending plan within ${fmtINR(state.budget)}.`;
    render();
    return;
  }
  const incMatch = low.match(/(?:include|add|back|force)\s+(creator_\d{3})/);
  if (incMatch) {
    const cid = incMatch[1].replace("creator_", "Creator_");
    state.forces.add(cid);
    state.excludes.delete(cid);
    state.lastMessage = `Added <strong>${cid}</strong> (manager override) and re-balanced the remaining budget.`;
    render();
    return;
  }

  // Budget update
  const mLakh = low.match(/(?:₹|rs\.?|inr)?\s*(\d+(?:\.\d+)?)\s*(?:lakh|lac|l)\b/);
  const mNum = low.match(/(?:₹|rs\.?|inr)\s*([\d,]+)/);
  const mPlain = raw.match(/\b(\d{1,2},\d{2},\d{3}|\d{5,7})\b/);
  if (mLakh) state.budget = Math.max(50000, Math.round(parseFloat(mLakh[1]) * 100000));
  else if (mNum) state.budget = Math.max(50000, parseInt(mNum[1].replace(/,/g, ""), 10));
  else if (mPlain) state.budget = Math.max(50000, parseInt(mPlain[1].replace(/,/g, ""), 10));

  // Topic inference (only replace if user explicitly mentions topics)
  const newTopics = [];
  for (const [topic, kws] of Object.entries(TOPIC_KWS)) {
    if (kws.some(k => low.includes(k)) || low.includes(topic.replace("_", " "))) {
      newTopics.push(topic);
    }
  }
  if (newTopics.length > 0) state.topics = newTopics;

  // Risk mode
  if (/safe|reliable|low[- ]risk|conservative|verified/.test(low)) state.riskProfile = "conservative";
  else if (/aggressive|viral|bold|high upside|growth/.test(low)) state.riskProfile = "aggressive";
  else if (/balanced/.test(low)) state.riskProfile = "balanced";

  state.lastMessage = `Plan updated for <strong>${fmtINR(state.budget)}</strong> · themes: <strong>${state.topics.map(t => t.replace("_", " ")).join(", ")}</strong> · risk mode: <strong>${state.riskProfile}</strong>. Every number below comes from the trained model & data.`;
  render();
}

function quickPrompt(txt) {
  document.getElementById("goalInput").value = txt;
  handlePrompt();
}
function excludeCreator(cid) {
  state.excludes.add(cid);
  state.forces.delete(cid);
  state.lastMessage = `Excluded <strong>${cid}</strong> and re-allocated ${fmtINR(state.budget)} to the next best creators.`;
  render();
}
function forceCreator(cid) {
  state.forces.add(cid);
  state.excludes.delete(cid);
  state.lastMessage = `Force-included <strong>${cid}</strong> as a manager override and re-balanced the remaining budget.`;
  render();
}
function resetOverrides() {
  state.excludes.clear();
  state.forces.clear();
  state.budget = 1000000;
  state.riskProfile = "balanced";
  state.topics = ["skincare", "college_lifestyle"];
  document.getElementById("goalInput").value = BUNDLE.default_goal;
  state.lastMessage = `Reset to default <strong>₹10,00,000</strong> sunscreen launch plan.`;
  render();
}

function toggleProof() {
  const panel = document.getElementById("proofPanel");
  const arrow = document.getElementById("proofArrow");
  const isOpen = panel.classList.toggle("open");
  arrow.textContent = isOpen ? "▲" : "▼";
}

function render() {
  const plan = solveClientKnapsack();

  // Top badge
  const dsBadge = document.getElementById("dataSourceBadge");
  if (BUNDLE.data_source === "REAL_PUBLIC") {
    dsBadge.textContent = "REAL_PUBLIC (YouTube India)";
    dsBadge.className = "pill real";
  } else {
    dsBadge.textContent = "SIMULATED_DEV (Drop INvideos.csv to retrain)";
    dsBadge.className = "pill sim";
  }

  // Reply banner
  document.getElementById("copilotReply").innerHTML =
    `<div>${state.lastMessage || `Initial plan built for <strong>${BUNDLE.default_goal}</strong>. Push back in plain English anytime (e.g. cut budget, exclude a creator, or ask "Why not Creator_008?").`}</div>` +
    `<div style="font-size:12px;color:#4338CA;font-weight:600;white-space:nowrap;">${plan.utilPct}% budget used</div>`;

  // KPIs
  document.getElementById("kpiGrid").innerHTML = `
    <div class="kpi">
      <div class="kpi-title">Allocated Spend (Simulated)</div>
      <div class="kpi-val">${fmtINR(plan.spend)}</div>
      <div class="kpi-sub">of ${fmtINR(plan.budget)} · ${fmtINR(plan.unspent)} buffer</div>
    </div>
    <div class="kpi">
      <div class="kpi-title">Expected Views (p50)</div>
      <div class="kpi-val">${fmtViews(plan.p50)}</div>
      <div class="kpi-sub">80% range: ${fmtViews(plan.p10)} – ${fmtViews(plan.p90)}</div>
    </div>
    <div class="kpi">
      <div class="kpi-title">Blended Est. CPM</div>
      <div class="kpi-val">₹${plan.cpm}</div>
      <div class="kpi-sub">per 1,000 predicted views</div>
    </div>
    <div class="kpi">
      <div class="kpi-title">Portfolio Shape</div>
      <div class="kpi-val">${plan.creatorsCount} creators</div>
      <div class="kpi-sub">${plan.postsCount} total posts · ${state.riskProfile}</div>
    </div>
  `;

  document.getElementById("planMeta").textContent = `Sorted by ₹ allocation · ${plan.postsCount} posts across ${plan.creatorsCount} creators`;

  // Allocations
  const maxP90 = Math.max(...plan.allocations.map(a => a.expected_views_p90), 1);
  document.getElementById("allocList").innerHTML = plan.allocations.map(a => {
    const tClass = a.trend_status === "SURGING" || a.trend_status === "GROWING" ? "ok" : (a.trend_status === "COOLING" ? "bad" : "neu");
    const aClass = a.audit_status === "CLEAR" ? "ok" : (a.audit_status === "OFF_BRAND" ? "bad" : "warn");
    const leftPct = Math.max(0, (a.expected_views_p10 / maxP90) * 100);
    const widthPct = Math.max(3, ((a.expected_views_p90 - a.expected_views_p10) / maxP90) * 100);
    const midPct = Math.max(0, Math.min(98, (a.expected_views_p50 / maxP90) * 100));

    return `
      <div class="creator-card">
        <div class="cc-top">
          <div>
            <span class="cc-id">${a.creator_id}</span>
            <span class="cc-topic">${a.primary_topic.replace("_", " ")}</span>
          </div>
          <div class="cc-spend">
            <div class="cc-spend-num">${fmtINR(a.allocated_spend_inr)}</div>
            <div class="cc-posts">${a.allocated_posts} post${a.allocated_posts > 1 ? "s" : ""} × ${fmtINR(a.simulated_cost_per_post)} (sim)</div>
          </div>
        </div>
        <div class="agent-tags">
          <span class="atag ${tClass}">Trend: ${a.trend_status} (${a.trend_growth_pct > 0 ? "+" : ""}${a.trend_growth_pct}%/wk)</span>
          <span class="atag neu">Intel: ${a.lift_vs_usual_pct > 0 ? "+" : ""}${a.lift_vs_usual_pct}% vs usual</span>
          <span class="atag ${aClass}">Audit: ${a.audit_status.replace("_", " ")}</span>
        </div>
        <p class="cc-reason">${a.plain_reason}</p>
        <div class="range-wrap">
          <div class="range-meta">
            <span>p10: ${fmtViews(a.expected_views_p10)}</span>
            <span><strong>Expected p50: ${fmtViews(a.expected_views_p50)}</strong></span>
            <span>p90: ${fmtViews(a.expected_views_p90)}</span>
          </div>
          <div class="range-bar">
            <div class="range-fill" style="left:${leftPct}%; width:${widthPct}%;"></div>
            <div class="range-dot" style="left:${midPct}%;"></div>
          </div>
        </div>
        <p class="cc-uncert">⚠ ${a.uncertainty_note}</p>
        ${a.has_disagreement ? `<div class="conflict-inline"><strong>Agent Disagreement Settled:</strong> ${a.disagreement_note}</div>` : ""}
        <div class="cc-actions">
          <button class="btn-ghost danger" onclick="excludeCreator('${a.creator_id}')">Exclude from plan</button>
        </div>
      </div>
    `;
  }).join("") || `<div class="creator-card">No creators fit the current budget and overrides. Try increasing the budget or resetting overrides.</div>`;

  // Disagreements
  document.getElementById("conflictList").innerHTML = plan.conflicts.length
    ? plan.conflicts.map(c => `<li><strong>${c.id}</strong> (${c.action})<br/>${c.note}</li>`).join("")
    : `<li>No major agent disagreements in the active shortlist.</li>`;

  // Given up
  document.getElementById("givenUpList").innerHTML = plan.skipped.map(s => `
    <li>
      <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
        <strong>${s.creator_id}</strong>
        <button class="btn-ghost" style="padding:2px 8px;font-size:11px;" onclick="forceCreator('${s.creator_id}')">Add</button>
      </div>
      ${fmtViews(s.pred_p50)} pred · ${fmtINR(s.simulated_cost_per_post)} (sim) · <em>${s.skip_reason}</em>
    </li>
  `).join("");

  // Risks
  document.getElementById("riskList").innerHTML = BUNDLE.default_plan.what_could_prove_wrong
    .map(r => `<div class="risk-item">${r}</div>`).join("");

  // Trends
  document.getElementById("trendList").innerHTML = BUNDLE.trend_forecasts.slice(0, 6).map(t => {
    const color = t.status === "SURGING" || t.status === "GROWING" ? "#059669" : (t.status === "COOLING" ? "#B91C1C" : "#64748B");
    return `<li style="display:flex;justify-content:space-between;">
      <span>${t.topic.replace("_", " ")}</span>
      <strong style="color:${color};">${t.weekly_growth_pct > 0 ? "+" : ""}${t.weekly_growth_pct}%/wk (${t.status})</strong>
    </li>`;
  }).join("");

  // Model Proof Panel
  const m = BUNDLE.metrics;
  document.getElementById("proofPanel").innerHTML = `
    <div class="proof-grid">
      <div>
        <h3 style="margin-top:0;font-size:13.5px;">Check 1 &amp; 2: Future-Post Baselines (Temporal Split)</h3>
        <p style="font-size:12px;color:#64748B;margin:0 0 8px;">
          Train: ${m.split.train_rows} posts (up to ${m.split.train_end}) · Cal: ${m.split.cal_rows} · Held-out Test: ${m.split.test_rows} (${m.split.test_start} → ${m.split.test_end})
        </p>
        <table class="mini-table">
          <thead><tr><th>Model / Baseline</th><th>MAE (log views)</th><th>RMSE (log)</th><th>MAPE</th></tr></thead>
          <tbody>
            <tr class="highlight-row"><td>Trained Residual GBRT</td><td>${m.baselines.trained_gbrt.mae_log}</td><td>${m.baselines.trained_gbrt.rmse_log}</td><td>${m.baselines.trained_gbrt.mape_pct}%</td></tr>
            <tr><td>Recent 3-Post Average</td><td>${m.baselines.recent_3post_avg.mae_log}</td><td>${m.baselines.recent_3post_avg.rmse_log}</td><td>${m.baselines.recent_3post_avg.mape_pct}%</td></tr>
            <tr><td>LLM-Style Heuristic Proxy</td><td>${m.baselines.llm_heuristic_proxy.mae_log}</td><td>${m.baselines.llm_heuristic_proxy.rmse_log}</td><td>${m.baselines.llm_heuristic_proxy.mape_pct}%</td></tr>
          </tbody>
        </table>
      </div>
      <div>
        <h3 style="margin-top:0;font-size:13.5px;">Check 3 &amp; 4: Calibration &amp; ₹10L Backtest</h3>
        <table class="mini-table">
          <thead><tr><th>Check</th><th>Metric</th><th>Value</th></tr></thead>
          <tbody>
            <tr><td>80% Interval Calibration</td><td>Actual Coverage</td><td><strong>${m.calibration.empirical_coverage_pct}%</strong> (target 80%)</td></tr>
            <tr><td>Calibration Tails</td><td>Below p10 / Above p90</td><td>${m.calibration.below_p10_pct}% / ${m.calibration.above_p90_pct}%</td></tr>
            <tr class="highlight-row"><td>Backtest: Our Plan</td><td>Realized Future Views</td><td>${fmtViews(m.backtest.our_plan_realized_views)}</td></tr>
            <tr><td>Backtest: Most-Followed</td><td>Realized Future Views</td><td>${fmtViews(m.backtest.most_followed_realized_views)}</td></tr>
            <tr class="highlight-row"><td>Backtest Lift</td><td>vs. Most-Followed</td><td>${m.backtest.realized_lift_pct > 0 ? "+" : ""}${m.backtest.realized_lift_pct}%</td></tr>
          </tbody>
        </table>
      </div>
    </div>
    <div style="margin-top:14px;font-size:12px;color:#475569;">
      <strong>Leakage &amp; Honesty Audit:</strong> ${m.leakage_audit.join(" · ")}
    </div>
  `;
}

// Initial boot
document.getElementById("goalInput").value = BUNDLE.default_goal;
document.getElementById("goalInput").addEventListener("keydown", e => { if (e.key === "Enter") handlePrompt(); });
render();
</script>
</body>
</html>
"""


def main() -> None:
    bundle_text = BUNDLE_PATH.read_text(encoding="utf-8")
    html = HTML_TEMPLATE.replace("__BUNDLE_JSON__", bundle_text)
    WEB_OUT.parent.mkdir(parents=True, exist_ok=True)
    WEB_OUT.write_text(html, encoding="utf-8")
    DELIVERABLE_OUT.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(WEB_OUT, DELIVERABLE_OUT)
    print(f"Built web prototype: {WEB_OUT}")
    print(f"Copied standalone prototype: {DELIVERABLE_OUT}")


if __name__ == "__main__":
    main()
