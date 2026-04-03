/**
 * SignaTech Pro — React JSX Conversion
 * Luminous Observer v1.0
 * Single-file SPA using React state for routing
 */

import { useState, useEffect, useRef, useCallback } from "react";

/* ─── Global CSS injected once ─────────────────────────────────────── */
const GLOBAL_CSS = `
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@300;400;500;600;700;800&family=Inter:wght@300;400;500;600&display=swap');
@import url('https://fonts.googleapis.com/icon?family=Material+Icons+Round');

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
html { scroll-behavior: smooth; }

:root {
  --background:            #010e24;
  --surface:               #010e24;
  --surface-dim:           #010e24;
  --surface-container-low: #02132b;
  --surface-container:     #061934;
  --surface-container-high:#0b203d;
  --surface-container-highest: #102645;
  --surface-bright:        #152c4e;
  --surface-variant:       #102645;
  --primary:               #8ff5ff;
  --primary-container:     #00eefc;
  --primary-dim:           #00deec;
  --on-primary:            #005d63;
  --secondary:             #669dff;
  --secondary-container:   #005bc0;
  --on-secondary:          #001f49;
  --tertiary:              #9de1ff;
  --tertiary-container:    #70d6ff;
  --on-surface:            #dbe6ff;
  --on-surface-variant:    #9eabc8;
  --on-background:         #dbe6ff;
  --error:                 #ff716c;
  --outline:               #687690;
  --outline-variant:       #3b4861;
  --font-display:          'Manrope', sans-serif;
  --font-body:             'Inter', sans-serif;
  --radius-sm:  4px;
  --radius-md:  8px;
  --radius-lg:  12px;
  --radius-xl:  20px;
  --radius-2xl: 28px;
  --sidebar-w: 224px;
  --transition: 0.22s cubic-bezier(0.4, 0, 0.2, 1);
}

body {
  font-family: var(--font-body);
  background: var(--background);
  color: var(--on-surface);
  display: flex;
  min-height: 100vh;
  overflow-x: hidden;
}

a { text-decoration: none; color: inherit; }

/* Sidebar */
.sidebar {
  width: var(--sidebar-w);
  min-height: 100vh;
  background: var(--surface-container-low);
  display: flex;
  flex-direction: column;
  position: fixed;
  left: 0; top: 0; bottom: 0;
  z-index: 100;
  border-right: 1px solid rgba(59,72,97,0.3);
  padding: 0 0 16px;
}
.sidebar-brand {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 24px 20px 20px;
  border-bottom: 1px solid rgba(59,72,97,0.25);
}
.brand-icon {
  width: 40px; height: 40px;
  border-radius: var(--radius-md);
  background: linear-gradient(135deg, var(--primary) 0%, var(--secondary-container) 100%);
  display: flex; align-items: center; justify-content: center;
  flex-shrink: 0;
}
.brand-icon .material-icons-round { color: var(--on-primary); font-size: 22px; }
.brand-text { display: flex; flex-direction: column; }
.brand-name  { font-family: var(--font-display); font-weight: 700; font-size: 15px; color: var(--on-surface); letter-spacing: -0.02em; }
.brand-version { font-size: 10px; color: var(--on-surface-variant); font-weight: 400; }
.sidebar-nav {
  flex: 1;
  padding: 16px 12px;
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.nav-item {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 10px 12px;
  border-radius: var(--radius-md);
  font-size: 13.5px;
  font-weight: 500;
  color: var(--on-surface-variant);
  transition: background var(--transition), color var(--transition);
  cursor: pointer;
  border: none;
  background: transparent;
  width: 100%;
  text-align: left;
}
.nav-item:hover { background: var(--surface-container); color: var(--on-surface); }
.nav-item.active { background: rgba(143, 245, 255, 0.1); color: var(--primary); }
.nav-item .material-icons-round { font-size: 20px; flex-shrink: 0; }
.sidebar-footer {
  padding: 12px 12px 0;
  border-top: 1px solid rgba(59,72,97,0.25);
  display: flex;
  flex-direction: column;
  gap: 4px;
}

/* Main */
.main-content { margin-left: var(--sidebar-w); flex: 1; padding: 28px 32px; min-height: 100vh; }
.top-header { display: flex; align-items: center; justify-content: space-between; margin-bottom: 28px; }
.header-left { display: flex; align-items: center; gap: 16px; }
.page-title { font-family: var(--font-display); font-size: 24px; font-weight: 700; letter-spacing: -0.02em; color: var(--on-surface); }
.status-badge { display: flex; align-items: center; gap: 6px; padding: 4px 10px; border-radius: 20px; font-size: 11px; font-weight: 600; letter-spacing: 0.08em; }
.status-badge.live { background: rgba(143, 245, 255, 0.12); color: var(--primary); border: 1px solid rgba(143, 245, 255, 0.25); }
.pulse-dot { width: 7px; height: 7px; border-radius: 50%; background: var(--primary); animation: pulse 1.6s ease-in-out infinite; }
@keyframes pulse { 0%, 100% { opacity: 1; transform: scale(1); } 50% { opacity: 0.4; transform: scale(0.7); } }
.header-right { display: flex; align-items: center; gap: 16px; }
.tracking-chips { display: flex; gap: 8px; }
.chip { display: flex; align-items: center; gap: 6px; padding: 5px 12px; border-radius: 20px; font-size: 12px; font-weight: 500; background: var(--surface-container); color: var(--on-surface-variant); border: 1px solid transparent; transition: all var(--transition); }
.chip.active { border-color: rgba(143, 245, 255, 0.3); color: var(--primary); }
.chip-dot { width: 6px; height: 6px; border-radius: 50%; background: var(--primary); }
.chip-dot.dim { background: var(--outline); }

/* Cards */
.card { background: var(--surface-container); border-radius: var(--radius-xl); padding: 24px; border: 1px solid rgba(59,72,97,0); position: relative; overflow: hidden; }

/* Buttons */
.btn-primary {
  display: flex; align-items: center; gap: 8px;
  padding: 11px 22px;
  border-radius: var(--radius-xl);
  border: none;
  background: linear-gradient(135deg, var(--primary) 0%, var(--secondary-container) 100%);
  color: #003f43;
  font-family: var(--font-body);
  font-size: 14px; font-weight: 600;
  cursor: pointer;
  transition: all var(--transition);
  flex: 1; justify-content: center;
}
.btn-primary:hover { filter: brightness(1.12); transform: translateY(-1px); box-shadow: 0 8px 24px rgba(143,245,255,0.25); }
.btn-primary:disabled { opacity: 0.6; cursor: not-allowed; transform: none; }
.btn-ghost {
  display: flex; align-items: center; justify-content: center;
  width: 42px; height: 42px;
  border-radius: var(--radius-md);
  border: 1px solid rgba(59,72,97,0.4);
  background: transparent;
  color: var(--on-surface-variant);
  cursor: pointer;
  transition: all var(--transition);
}
.btn-ghost:hover { background: var(--surface-container-high); color: var(--on-surface); border-color: rgba(143,245,255,0.2); }
.btn-outline {
  display: flex; align-items: center; gap: 6px;
  padding: 8px 16px;
  border-radius: var(--radius-md);
  border: 1px solid var(--outline-variant);
  background: transparent;
  color: var(--on-surface-variant);
  font-size: 13px; font-weight: 500;
  cursor: pointer;
  transition: all var(--transition);
  font-family: var(--font-body);
}
.btn-outline:hover { border-color: rgba(143,245,255,0.35); color: var(--primary); background: rgba(143,245,255,0.05); }

/* Panel header */
.panel-header { display: flex; align-items: center; justify-content: space-between; margin-bottom: 16px; }
.panel-title { font-family: var(--font-display); font-size: 15px; font-weight: 600; color: var(--on-surface); letter-spacing: -0.01em; }
.latency-badge { font-size: 11px; color: var(--primary); background: rgba(143,245,255,0.1); padding: 3px 9px; border-radius: 20px; border: 1px solid rgba(143,245,255,0.2); }
.link-subtle { font-size: 12px; color: var(--secondary); transition: color var(--transition); background: none; border: none; cursor: pointer; }
.link-subtle:hover { color: var(--primary); }

/* Dashboard grid */
.dashboard-grid { display: grid; grid-template-columns: 1.4fr 1fr; grid-template-rows: auto auto auto; gap: 20px; }
.video-panel { grid-column: 1; grid-row: 1 / 3; padding: 20px; }
.translation-panel { grid-column: 2; grid-row: 1; }
.stats-row { grid-column: 1 / 3; grid-row: 3; display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; }
.pipeline-card { grid-column: 2; grid-row: 2; }

/* Video */
.video-frame { background: var(--surface-container-low); border-radius: var(--radius-lg); position: relative; aspect-ratio: 16/10; overflow: hidden; margin-bottom: 16px; }
.video-placeholder { width: 100%; height: 100%; display: flex; flex-direction: column; align-items: center; justify-content: center; background: radial-gradient(ellipse at 50% 60%, rgba(0,238,252,0.04) 0%, transparent 70%); }
.skeleton-hands { width: 100%; height: 100%; display: flex; flex-direction: column; align-items: center; justify-content: center; }
.hand-svg { width: 85%; height: 85%; filter: drop-shadow(0 0 8px rgba(143,245,255,0.3)); animation: float 3s ease-in-out infinite; }
@keyframes float { 0%, 100% { transform: translateY(0); } 50% { transform: translateY(-6px); } }
.video-label { font-size: 11px; color: var(--on-surface-variant); letter-spacing: 0.04em; position: absolute; bottom: 12px; left: 50%; transform: translateX(-50%); white-space: nowrap; }
.video-overlay-tl { position: absolute; top: 12px; left: 12px; }
.overlay-chip { display: flex; align-items: center; gap: 4px; font-size: 11px; font-weight: 500; padding: 4px 10px; border-radius: 20px; background: rgba(16,38,69,0.75); backdrop-filter: blur(10px); color: var(--on-surface-variant); border: 1px solid rgba(59,72,97,0.3); }
.video-overlay-tr { position: absolute; top: 12px; right: 12px; display: flex; gap: 14px; padding: 8px 14px; border-radius: var(--radius-md); background: rgba(16,38,69,0.6); backdrop-filter: blur(20px); border: 1px solid rgba(143,245,255,0.15); }
.metric-item { display: flex; flex-direction: column; align-items: center; }
.metric-label { font-size: 10px; color: var(--on-surface-variant); letter-spacing: 0.04em; }
.metric-value { font-size: 15px; font-weight: 600; font-family: var(--font-display); color: var(--on-surface); }
.primary-text { color: var(--primary); }
.video-controls { display: flex; align-items: center; gap: 10px; }

/* Translation */
.translation-hero { background: var(--surface-container-high); border-radius: var(--radius-lg); padding: 20px; min-height: 90px; display: flex; align-items: center; margin-bottom: 14px; border-left: 2px solid var(--primary); }
.translation-text { font-family: var(--font-display); font-size: 22px; font-weight: 700; letter-spacing: -0.02em; color: var(--on-surface); line-height: 1.3; }
.animate-in { animation: fadeSlide 0.4s ease-out; }
@keyframes fadeSlide { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: translateY(0); } }
.translation-history { display: flex; flex-direction: column; gap: 0; margin-bottom: 14px; }
.history-item { display: flex; align-items: center; justify-content: space-between; padding: 10px 0; }
.history-item + .history-item { margin-top: 2px; }
.history-word { font-family: var(--font-display); font-size: 13px; font-weight: 600; letter-spacing: 0.05em; color: var(--on-surface); }
.history-time { font-size: 11px; color: var(--on-surface-variant); }
.translation-actions { display: flex; gap: 8px; }

/* Stat cards */
.stats-row .card { padding: 18px 20px; }
.stat-card { display: flex; align-items: center; gap: 14px; }
.stat-icon { width: 42px; height: 42px; border-radius: var(--radius-md); display: flex; align-items: center; justify-content: center; flex-shrink: 0; }
.stat-info { flex: 1; display: flex; flex-direction: column; }
.stat-value { font-family: var(--font-display); font-size: 20px; font-weight: 700; color: var(--on-surface); letter-spacing: -0.02em; line-height: 1; }
.stat-label { font-size: 11px; color: var(--on-surface-variant); margin-top: 3px; }
.stat-trend { font-size: 11px; font-weight: 500; padding: 2px 8px; border-radius: 20px; }
.stat-trend.up { color: #4ade80; background: rgba(74,222,128,0.1); }
.stat-trend.neutral { color: var(--on-surface-variant); background: var(--surface-container-high); }

/* Pipeline card on dashboard */
.pipeline-modules { display: flex; flex-direction: column; gap: 14px; }
.pipeline-module { display: grid; grid-template-columns: 10px 1fr auto; grid-template-rows: auto 6px; column-gap: 10px; row-gap: 6px; align-items: center; }
.module-status { width: 8px; height: 8px; border-radius: 50%; grid-row: 1; }
.module-status.ok   { background: #4ade80; box-shadow: 0 0 6px rgba(74,222,128,0.6); }
.module-status.warn { background: #facc15; box-shadow: 0 0 6px rgba(250,204,21,0.6); }
.module-name { font-size: 13px; font-weight: 500; color: var(--on-surface); grid-row: 1; grid-column: 2; }
.module-fps  { font-size: 11px; color: var(--on-surface-variant); grid-row: 1; grid-column: 3; }
.progress-bar { height: 4px; background: var(--surface-bright); border-radius: 2px; grid-row: 2; grid-column: 1 / 4; overflow: hidden; }
.progress-fill { height: 100%; border-radius: 2px; background: linear-gradient(90deg, var(--primary), var(--secondary)); transition: width 1.2s ease; }
.progress-fill.warn { background: linear-gradient(90deg, #facc15, #f97316); }

/* Sentence builder */
.builder-grid { display: grid; grid-template-columns: 1fr 340px; grid-template-rows: auto 1fr; gap: 20px; height: calc(100vh - 140px); }
.word-stream-panel { grid-column: 1; grid-row: 1; }
.sentence-area { grid-column: 1; grid-row: 2; display: flex; flex-direction: column; }
.history-panel { grid-column: 2; grid-row: 1 / 3; display: flex; flex-direction: column; }
.word-stream { display: flex; flex-wrap: wrap; gap: 10px; min-height: 60px; padding: 16px; background: var(--surface-container-high); border-radius: var(--radius-lg); }
.word-token { padding: 6px 14px; border-radius: 20px; font-size: 13px; font-weight: 600; letter-spacing: 0.04em; display: flex; align-items: center; gap: 6px; animation: popIn 0.25s ease-out; }
@keyframes popIn { from { transform: scale(0.8); opacity: 0; } to { transform: scale(1); opacity: 1; } }
.word-token.main-word { background: rgba(143,245,255,0.15); color: var(--primary); border: 1px solid rgba(143,245,255,0.3); }
.word-token.new-word { background: rgba(102,157,255,0.15); color: var(--secondary); border: 1px solid rgba(102,157,255,0.3); }
.word-token.dim-word { background: var(--surface-container-highest); color: var(--on-surface-variant); border: 1px solid transparent; }
.sentence-compose { flex: 1; background: var(--surface-container-high); border-radius: var(--radius-lg); padding: 24px; display: flex; flex-direction: column; gap: 16px; }
.sentence-output { flex: 1; font-family: var(--font-display); font-size: 28px; font-weight: 700; letter-spacing: -0.02em; color: var(--on-surface); line-height: 1.4; border-left: 2px solid var(--primary); padding-left: 16px; }
.sentence-meta { display: flex; gap: 12px; flex-wrap: wrap; }
.meta-chip { display: flex; align-items: center; gap: 6px; padding: 6px 12px; border-radius: var(--radius-sm); background: var(--surface-container); font-size: 12px; color: var(--on-surface-variant); }
.meta-chip .material-icons-round { font-size: 14px; color: var(--primary); }
.sentence-actions { display: flex; gap: 10px; }
.history-list { flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 0; }
.history-list::-webkit-scrollbar { width: 4px; }
.history-list::-webkit-scrollbar-thumb { background: var(--outline-variant); border-radius: 2px; }
.history-sentence { padding: 14px 16px; border-radius: var(--radius-md); cursor: pointer; transition: background var(--transition); }
.history-sentence:hover { background: var(--surface-container-high); }
.history-sentence-text { font-size: 13.5px; color: var(--on-surface); font-weight: 500; line-height: 1.5; }
.history-sentence-time { font-size: 11px; color: var(--on-surface-variant); margin-top: 4px; }

/* Pipeline monitor page */
.pipeline-grid { display: grid; grid-template-columns: 1fr 1fr; grid-template-rows: auto auto; gap: 20px; }
.module-card { display: flex; flex-direction: column; gap: 0; }
.module-header { display: flex; align-items: center; gap: 10px; padding: 16px 20px; background: var(--surface-container-high); border-radius: var(--radius-lg) var(--radius-lg) 0 0; border-bottom: 1px solid rgba(59,72,97,0.3); }
.module-title { font-family: var(--font-display); font-size: 14px; font-weight: 600; flex: 1; }
.module-badge { font-size: 11px; font-weight: 600; letter-spacing: 0.05em; padding: 3px 9px; border-radius: 20px; }
.badge-ok   { background: rgba(74,222,128,0.15); color: #4ade80; }
.badge-warn { background: rgba(250,204,21,0.15);  color: #facc15; }
.module-body { padding: 20px; }
.perf-bars { display: flex; flex-direction: column; gap: 14px; }
.perf-row { display: flex; align-items: center; gap: 12px; }
.perf-label { font-size: 12px; color: var(--on-surface-variant); width: 110px; flex-shrink: 0; }
.perf-bar-wrap { flex: 1; height: 6px; background: var(--surface-bright); border-radius: 3px; overflow: hidden; }
.perf-bar { height: 100%; border-radius: 3px; background: linear-gradient(90deg, var(--primary), var(--secondary)); transition: width 1.4s ease; }
.perf-bar.warn { background: linear-gradient(90deg, #facc15, #f97316); }
.perf-val { font-size: 12px; color: var(--on-surface); width: 50px; text-align: right; font-weight: 500; }
.perf-chart-area { display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; margin-bottom: 20px; }
.chart-card { background: var(--surface-container-high); border-radius: var(--radius-lg); padding: 16px; }
.chart-title { font-size: 12px; color: var(--on-surface-variant); margin-bottom: 10px; font-weight: 600; letter-spacing: 0.04em; }
.chart-val   { font-family: var(--font-display); font-size: 28px; font-weight: 700; color: var(--on-surface); letter-spacing: -0.02em; }
.chart-unit  { font-size: 12px; color: var(--on-surface-variant); margin-top: 2px; }
.sparkline   { width: 100%; height: 40px; margin-top: 10px; }
.log-console { background: #000; border-radius: var(--radius-lg); padding: 16px 20px; font-family: 'Courier New', monospace; font-size: 12px; line-height: 1.8; max-height: 240px; overflow-y: auto; color: var(--on-surface); }
.log-console::-webkit-scrollbar { width: 4px; }
.log-console::-webkit-scrollbar-thumb { background: var(--outline-variant); border-radius: 2px; }
.log-ok-c   { color: #4ade80; }
.log-info-c { color: var(--primary); }
.log-warn-c { color: #facc15; }
.log-dim-c  { color: var(--on-surface-variant); }
.module-metrics { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 12px; }
.mini-metric { background: var(--surface-container); border-radius: var(--radius-md); padding: 10px 14px; }
.mini-metric-val { font-family: var(--font-display); font-size: 18px; font-weight: 700; color: var(--on-surface); }
.mini-metric-lbl { font-size: 11px; color: var(--on-surface-variant); }

/* Settings */
.settings-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
.settings-section-title { font-family: var(--font-display); font-size: 11px; font-weight: 700; letter-spacing: 0.1em; color: var(--on-surface-variant); text-transform: uppercase; margin-bottom: 16px; }
.setting-row { display: flex; align-items: center; justify-content: space-between; padding: 14px 0; border-bottom: 1px solid rgba(59,72,97,0.12); }
.setting-row:last-of-type { border-bottom: none; }
.setting-label-group { display: flex; flex-direction: column; gap: 2px; }
.setting-label { font-size: 14px; font-weight: 500; color: var(--on-surface); }
.setting-desc  { font-size: 12px; color: var(--on-surface-variant); }
.toggle { position: relative; width: 44px; height: 24px; cursor: pointer; display: inline-block; }
.toggle input { display: none; }
.toggle-track { width: 100%; height: 100%; background: var(--surface-bright); border-radius: 12px; display: block; transition: background var(--transition); }
.toggle input:checked + .toggle-track { background: var(--primary); }
.toggle-thumb { position: absolute; top: 3px; left: 3px; width: 18px; height: 18px; border-radius: 50%; background: white; transition: transform var(--transition); pointer-events: none; }
.toggle input:checked ~ .toggle-thumb { transform: translateX(20px); }
.range-wrap { display: flex; align-items: center; gap: 12px; }
.range-slider { -webkit-appearance: none; appearance: none; width: 160px; height: 4px; border-radius: 2px; background: linear-gradient(90deg, var(--primary) 65%, var(--surface-bright) 65%); outline: none; cursor: pointer; }
.range-slider::-webkit-slider-thumb { -webkit-appearance: none; width: 16px; height: 16px; border-radius: 50%; background: var(--primary); box-shadow: 0 0 8px rgba(143,245,255,0.5); cursor: pointer; }
.range-val { font-size: 12px; font-weight: 600; color: var(--primary); width: 36px; }
.waveform { display: flex; align-items: center; gap: 3px; height: 40px; padding: 8px 16px; background: var(--surface-container-high); border-radius: var(--radius-md); margin-top: 12px; }
.wave-bar { width: 3px; border-radius: 2px; background: var(--primary); opacity: 0.7; animation: wave 1.2s ease-in-out infinite; }
@keyframes wave { 0%, 100% { transform: scaleY(0.3); } 50% { transform: scaleY(1); } }
.engine-status-row { display: flex; align-items: center; gap: 10px; padding: 12px 16px; background: var(--surface-container-high); border-radius: var(--radius-md); margin-top: 12px; }
.engine-dot { width: 8px; height: 8px; border-radius: 50%; background: #4ade80; box-shadow: 0 0 6px rgba(74,222,128,0.6); flex-shrink: 0; }
.engine-label { font-size: 13px; font-weight: 600; color: var(--on-surface); flex:1; }
.engine-metrics { font-size: 11px; color: var(--on-surface-variant); }
.calibration-box { background: var(--surface-container-high); border-radius: var(--radius-lg); padding: 28px; display: flex; flex-direction: column; align-items: center; text-align: center; gap: 16px; border: 1px dashed rgba(143,245,255,0.2); }
.calibration-icon { font-size: 48px; color: var(--primary); opacity: 0.7; }
.calibration-title { font-family: var(--font-display); font-size: 16px; font-weight: 700; color: var(--on-surface); }
.calibration-desc  { font-size: 13px; color: var(--on-surface-variant); line-height: 1.6; max-width: 280px; }
.styled-select { background: var(--surface-container-high); color: var(--on-surface); border: 1px solid var(--outline-variant); border-radius: var(--radius-md); padding: 8px 12px; font-family: var(--font-body); font-size: 13px; cursor: pointer; outline: none; transition: border-color var(--transition); }
.styled-select:focus { border-color: rgba(143,245,255,0.4); }

/* Toast */
.toast {
  position: fixed; bottom: 28px; right: 28px;
  background: var(--surface-container-highest);
  border: 1px solid rgba(143,245,255,0.25);
  color: var(--on-surface); padding: 12px 20px;
  border-radius: var(--radius-lg); font-size: 13px; font-weight: 500;
  display: flex; align-items: center; gap: 10px;
  box-shadow: 0 24px 48px rgba(0,0,0,0.4); backdrop-filter: blur(16px);
  z-index: 999;
  transition: opacity 0.3s ease, transform 0.3s ease;
}
.toast.hidden { opacity: 0; transform: translateY(12px); pointer-events: none; }
.toast.visible { opacity: 1; transform: translateY(0); }

@keyframes spin { to { transform: rotate(360deg); } }
.spin { animation: spin 1s linear infinite; }
@keyframes cursor-blink { 0%,100% { opacity:1; } 50% { opacity:0.2; } }

/* Responsive */
@media (max-width: 1100px) {
  .dashboard-grid { grid-template-columns: 1fr; }
  .video-panel { grid-row: 1; grid-column: 1; }
  .translation-panel { grid-column: 1; grid-row: 2; }
  .pipeline-card { grid-column: 1; grid-row: 3; }
  .stats-row { grid-column: 1; grid-row: 4; grid-template-columns: repeat(2,1fr); }
  .pipeline-grid { grid-template-columns: 1fr; }
  .settings-grid { grid-template-columns: 1fr; }
  .builder-grid { grid-template-columns: 1fr; grid-template-rows: auto auto auto; height: auto; }
  .history-panel { grid-column: 1; grid-row: 3; }
  .perf-chart-area { grid-template-columns: 1fr; }
}
@media (max-width: 768px) {
  :root { --sidebar-w: 0px; }
  .sidebar { display: none; }
  .main-content { margin-left: 0; padding: 20px 16px; }
  .stats-row { grid-template-columns: 1fr 1fr; }
  .top-header { flex-direction: column; align-items: flex-start; gap: 12px; }
}
`;

/* ─── Constants ─────────────────────────────────────────────────────── */
const ISL_WORDS = ['HELLO','MY','NAME','IS','ALEX','WHERE','IS','THE','STATION','THANK','YOU','HELP','PLEASE','YES','NO','GOOD','MORNING','WATER','FOOD','HOSPITAL','SCHOOL'];
const SENTENCES = ['Hello, my name is Alex.','Where is the nearest station?','Thank you for your help.','Can you please repeat that?','I need water urgently.','Good morning, how are you?'];
const WORDS_POOL = ['WHERE','IS','THE','NEAREST','SUBWAY','STATION','PLEASE','HELP','ME','THANK','YOU','I','NEED','WATER'];
const LOG_MESSAGES = [
  ['INFO','log-info-c','Gesture detected: HELLO (conf: 0.97)'],
  ['OK','log-ok-c','Speech synthesized in 14ms'],
  ['INFO','log-info-c','NLP inference complete: 12ms'],
  ['INFO','log-info-c','Frame processed: 1920x1080'],
  ['WARN','log-warn-c','TTS buffer at 78% — consider flush'],
  ['INFO','log-info-c','Gesture detected: WHERE (conf: 0.96)'],
  ['OK','log-ok-c','Pipeline heartbeat: all modules alive'],
  ['INFO','log-info-c','BERT context window updated'],
  ['INFO','log-info-c','Gesture detected: STATION (conf: 0.91)'],
];
const INIT_LOG = [
  {t:'01:15:00',cls:'log-ok-c',  level:'OK',   msg:'app.py initialized — all modules loaded'},
  {t:'01:15:01',cls:'log-info-c',level:'INFO', msg:'MediaPipe Hands model loaded (lite)'},
  {t:'01:15:01',cls:'log-info-c',level:'INFO', msg:'BERT tokenizer vocab: 30522 tokens'},
  {t:'01:15:02',cls:'log-ok-c',  level:'OK',   msg:'inference.py — ISL classifier ready'},
  {t:'01:15:02',cls:'log-info-c',level:'INFO', msg:'T5 model loaded in 1.24s'},
  {t:'01:15:03',cls:'log-ok-c',  level:'OK',   msg:'Camera stream opened at 1080p/60fps'},
  {t:'01:15:04',cls:'log-info-c',level:'INFO', msg:'Gesture detected: HELLO (conf: 0.97)'},
  {t:'01:15:05',cls:'log-info-c',level:'INFO', msg:'Gesture detected: MY (conf: 0.94)'},
  {t:'01:15:06',cls:'log-info-c',level:'INFO', msg:'Gesture detected: NAME (conf: 0.98)'},
  {t:'01:15:07',cls:'log-warn-c',level:'WARN', msg:'TTS buffer at 78% — consider flush'},
  {t:'01:15:07',cls:'log-info-c',level:'INFO', msg:'NLP output: "Hello, my name is Alex."'},
  {t:'01:15:08',cls:'log-ok-c',  level:'OK',   msg:'Speech synthesized in 14ms'},
  {t:'01:15:09',cls:'log-info-c',level:'INFO', msg:'Gesture detected: WHERE (conf: 0.96)'},
  {t:'01:15:10',cls:'log-info-c',level:'INFO', msg:'Gesture detected: IS (conf: 0.91)'},
  {t:'01:15:11',cls:'log-info-c',level:'INFO', msg:'Gesture detected: THE (conf: 0.95)'},
  {t:'01:15:12',cls:'log-info-c',level:'INFO', msg:'Pipeline running — awaiting next gesture...'},
];
const HISTORY_SENTENCES = [
  {text:'Where is the nearest subway station?',time:'Just now'},
  {text:'I need assistance with my luggage, thank you.',time:'2 min ago'},
  {text:'My name is Alex and I am learning sign language.',time:'5 min ago'},
  {text:'Can you repeat that slowly please?',time:'8 min ago'},
  {text:'Hello, my name is Alex.',time:'12 min ago'},
  {text:'Thank you for your help today.',time:'18 min ago'},
  {text:'How do I get to the hospital from here?',time:'25 min ago'},
];

/* ─── Helpers ───────────────────────────────────────────────────────── */
function speak(text, lang = 'en-GB', rate = 0.95) {
  if ('speechSynthesis' in window) {
    const utt = new SpeechSynthesisUtterance(text);
    utt.lang = lang; utt.rate = rate;
    speechSynthesis.speak(utt);
  }
}

/* ─── Toast ─────────────────────────────────────────────────────────── */
function Toast({ message, visible }) {
  return (
    <div className={`toast ${visible ? 'visible' : 'hidden'}`}>
      <span className="material-icons-round" style={{color:'var(--primary)',fontSize:18}}>check_circle</span>
      {message}
    </div>
  );
}

function useToast() {
  const [state, setState] = useState({ message: '', visible: false });
  const timerRef = useRef(null);
  const show = useCallback((message) => {
    clearTimeout(timerRef.current);
    setState({ message, visible: true });
    timerRef.current = setTimeout(() => setState(s => ({ ...s, visible: false })), 2800);
  }, []);
  return [state, show];
}

/* ─── Sidebar ───────────────────────────────────────────────────────── */
function Sidebar({ page, setPage }) {
  const nav = [
    { id: 'dashboard', icon: 'dashboard',  label: 'Dashboard' },
    { id: 'builder',   icon: 'translate',  label: 'Sentence Builder' },
    { id: 'pipeline',  icon: 'analytics',  label: 'Pipeline Monitor' },
    { id: 'settings',  icon: 'settings',   label: 'Settings' },
  ];
  return (
    <aside className="sidebar">
      <div className="sidebar-brand">
        <div className="brand-icon">
          <span className="material-icons-round">sign_language</span>
        </div>
        <div className="brand-text">
          <span className="brand-name">SignaTech</span>
          <span className="brand-version">Luminous Observer v1.0</span>
        </div>
      </div>
      <nav className="sidebar-nav">
        {nav.map(n => (
          <button key={n.id} className={`nav-item${page === n.id ? ' active' : ''}`} onClick={() => setPage(n.id)}>
            <span className="material-icons-round">{n.icon}</span>
            <span>{n.label}</span>
          </button>
        ))}
      </nav>
      <div className="sidebar-footer">
        <button className="nav-item"><span className="material-icons-round">help_outline</span><span>Support</span></button>
        <button className="nav-item"><span className="material-icons-round">description</span><span>Documentation</span></button>
      </div>
    </aside>
  );
}

/* ─── Hand SVG ──────────────────────────────────────────────────────── */
function HandSVG() {
  return (
    <svg viewBox="0 0 320 240" className="hand-svg">
      <circle cx="160" cy="120" r="3" fill="var(--primary)" opacity="0.9"/>
      <line x1="160" y1="120" x2="155" y2="85" stroke="var(--primary)" strokeWidth="2" opacity="0.7"/>
      <line x1="160" y1="120" x2="162" y2="82" stroke="var(--primary)" strokeWidth="2" opacity="0.7"/>
      <line x1="160" y1="120" x2="168" y2="82" stroke="var(--primary)" strokeWidth="2" opacity="0.7"/>
      <line x1="160" y1="120" x2="175" y2="84" stroke="var(--primary)" strokeWidth="2" opacity="0.7"/>
      <line x1="160" y1="120" x2="180" y2="90" stroke="var(--primary)" strokeWidth="2" opacity="0.7"/>
      {[{cx:155,cy:85},{cx:162,cy:82},{cx:168,cy:82},{cx:175,cy:84},{cx:180,cy:90}].map((p,i) => (
        <circle key={i} cx={p.cx} cy={p.cy} r="2" fill="var(--primary-container)" opacity="0.9"/>
      ))}
      {[{cx:152,cy:68},{cx:159,cy:65},{cx:166,cy:65},{cx:173,cy:67},{cx:183,cy:75}].map((p,i) => (
        <circle key={i} cx={p.cx} cy={p.cy} r="2.5" fill="var(--secondary)" opacity="0.8"/>
      ))}
      {[[155,85,152,68],[162,82,159,65],[168,82,166,65],[175,84,173,67],[180,90,183,75]].map((l,i) => (
        <line key={i} x1={l[0]} y1={l[1]} x2={l[2]} y2={l[3]} stroke="var(--primary)" strokeWidth="1.5" opacity="0.6"/>
      ))}
      <circle cx="100" cy="130" r="3" fill="var(--primary)" opacity="0.9"/>
      <line x1="100" y1="130" x2="95" y2="95" stroke="var(--primary)" strokeWidth="2" opacity="0.7"/>
      <line x1="100" y1="130" x2="102" y2="92" stroke="var(--primary)" strokeWidth="2" opacity="0.7"/>
      <line x1="100" y1="130" x2="108" y2="92" stroke="var(--primary)" strokeWidth="2" opacity="0.7"/>
      <line x1="100" y1="130" x2="115" y2="94" stroke="var(--primary)" strokeWidth="2" opacity="0.7"/>
      <line x1="100" y1="130" x2="120" y2="102" stroke="var(--primary)" strokeWidth="2" opacity="0.7"/>
      {[{cx:95,cy:95},{cx:102,cy:92},{cx:108,cy:92},{cx:115,cy:94},{cx:120,cy:102}].map((p,i) => (
        <circle key={i} cx={p.cx} cy={p.cy} r="2" fill="var(--primary-container)" opacity="0.9"/>
      ))}
      {[{cx:92,cy:78},{cx:99,cy:75},{cx:106,cy:75},{cx:113,cy:77},{cx:123,cy:87}].map((p,i) => (
        <circle key={i} cx={p.cx} cy={p.cy} r="2.5" fill="var(--secondary)" opacity="0.8"/>
      ))}
      {[[95,95,92,78],[102,92,99,75],[108,92,106,75],[115,94,113,77],[120,102,123,87]].map((l,i) => (
        <line key={i} x1={l[0]} y1={l[1]} x2={l[2]} y2={l[3]} stroke="var(--primary)" strokeWidth="1.5" opacity="0.6"/>
      ))}
      <line x1="0" y1="80" x2="320" y2="80" stroke="var(--primary)" strokeWidth="0.5" opacity="0.1"/>
      <line x1="0" y1="160" x2="320" y2="160" stroke="var(--primary)" strokeWidth="0.5" opacity="0.1"/>
    </svg>
  );
}

/* ─── DASHBOARD PAGE ────────────────────────────────────────────────── */
function Dashboard({ showToast, setPage }) {
  const [translating, setTranslating] = useState(false);
  const [outputText, setOutputText] = useState('Hello, my name is Alex.');
  const [animKey, setAnimKey] = useState(0);
  const [history, setHistory] = useState([
    {word:'HELLO',time:'0.4s ago'},{word:'MY',time:'1.2s ago'},{word:'NAME',time:'2.5s ago'},
    {word:'IS',time:'3.8s ago'},{word:'ALEX',time:'5.1s ago'},
  ]);
  const intervalRef = useRef(null);
  const wordIdx = useRef(0);
  const sentIdx = useRef(0);

  const startTranslation = () => {
    setTranslating(true);
    wordIdx.current = 0;
    intervalRef.current = setInterval(() => {
      const word = ISL_WORDS[wordIdx.current % ISL_WORDS.length];
      setHistory(h => [{word, time:'just now'}, ...h.slice(0, 5)]);
      if (wordIdx.current % 5 === 4) {
        setOutputText(SENTENCES[sentIdx.current % SENTENCES.length]);
        setAnimKey(k => k + 1);
        sentIdx.current++;
      }
      wordIdx.current++;
    }, 1800);
  };
  const stopTranslation = () => {
    setTranslating(false);
    clearInterval(intervalRef.current);
  };
  useEffect(() => () => clearInterval(intervalRef.current), []);

  return (
    <main className="main-content">
      <header className="top-header">
        <div className="header-left">
          <h1 className="page-title">Translation Dashboard</h1>
          <span className="status-badge live"><span className="pulse-dot"></span>LIVE</span>
        </div>
        <div className="header-right">
          <div className="tracking-chips">
            <div className="chip active"><span className="chip-dot"></span>Left Hand</div>
            <div className="chip active"><span className="chip-dot"></span>Right Hand</div>
            <div className="chip"><span className="chip-dot dim"></span>Face</div>
          </div>
          <div><span className="material-icons-round" style={{color:'var(--on-surface-variant)',fontSize:28}}>account_circle</span></div>
        </div>
      </header>

      <div className="dashboard-grid">
        {/* Video panel */}
        <section className="video-panel card">
          <div className="video-frame">
            <div className="video-placeholder">
              <div className="skeleton-hands"><HandSVG/></div>
              <div className="video-label">Camera Feed — Gesture Recognition Active</div>
            </div>
            <div className="video-overlay-tl">
              <span className="overlay-chip">
                <span className="material-icons-round" style={{fontSize:12}}>videocam</span>
                1080p · 60fps
              </span>
            </div>
            <div className="video-overlay-tr">
              <div className="metric-item"><span className="metric-label">Confidence</span><span className="metric-value primary-text">97.4%</span></div>
              <div className="metric-item"><span className="metric-label">FPS</span><span className="metric-value">60</span></div>
            </div>
          </div>
          <div className="video-controls">
            <button className="btn-primary" onClick={() => translating ? stopTranslation() : startTranslation()}>
              <span className="material-icons-round">{translating ? 'stop' : 'play_arrow'}</span>
              {translating ? 'Stop Translation' : 'Start Translation'}
            </button>
            <button className="btn-ghost"><span className="material-icons-round">pause</span></button>
            <button className="btn-ghost"><span className="material-icons-round">photo_camera</span></button>
          </div>
        </section>

        {/* Translation panel */}
        <section className="translation-panel card">
          <div className="panel-header">
            <h2 className="panel-title">Live Translation</h2>
            <span className="latency-badge">14ms latency</span>
          </div>
          <div className="translation-hero">
            <p key={animKey} className="translation-text animate-in">{outputText}</p>
          </div>
          <div className="translation-history">
            {history.map((h, i) => (
              <div key={i} className="history-item">
                <span className="history-word">{h.word}</span>
                <span className="history-time">{h.time}</span>
              </div>
            ))}
          </div>
          <div className="translation-actions">
            <button className="btn-outline" onClick={() => { navigator.clipboard?.writeText(outputText).catch(()=>{}); showToast('Copied to clipboard'); }}>
              <span className="material-icons-round">content_copy</span> Copy
            </button>
            <button className="btn-outline" onClick={() => speak(outputText)}>
              <span className="material-icons-round">volume_up</span> Speak
            </button>
            <button className="btn-outline" onClick={() => { setOutputText('—'); setHistory([]); }}>
              <span className="material-icons-round">clear</span> Clear
            </button>
          </div>
        </section>

        {/* Stats row */}
        <section className="stats-row">
          {[
            {icon:'speed',color:'var(--primary)',bg:'rgba(143,245,255,0.1)',val:'14ms',label:'Avg Latency',trend:'up',trendTxt:'▲ 3%'},
            {icon:'track_changes',color:'var(--secondary)',bg:'rgba(102,157,255,0.1)',val:'97.4%',label:'Accuracy',trend:'up',trendTxt:'▲ 1.2%'},
            {icon:'gesture',color:'var(--tertiary)',bg:'rgba(157,225,255,0.1)',val:'2,418',label:'Signs Today',trend:'up',trendTxt:'▲ 12%'},
            {icon:'memory',color:'var(--primary)',bg:'rgba(143,245,255,0.1)',val:'1.8 GB',label:'Model Memory',trend:'neutral',trendTxt:'— stable'},
          ].map((s, i) => (
            <div key={i} className="stat-card card">
              <div className="stat-icon" style={{background:s.bg}}>
                <span className="material-icons-round" style={{color:s.color}}>{s.icon}</span>
              </div>
              <div className="stat-info">
                <span className="stat-value">{s.val}</span>
                <span className="stat-label">{s.label}</span>
              </div>
              <div className={`stat-trend ${s.trend}`}>{s.trendTxt}</div>
            </div>
          ))}
        </section>

        {/* Pipeline stability */}
        <section className="pipeline-card card">
          <div className="panel-header">
            <h2 className="panel-title">Pipeline Stability</h2>
            <button className="link-subtle" onClick={() => setPage('pipeline')}>View Full Monitor</button>
          </div>
          <div className="pipeline-modules">
            {[
              {status:'ok',name:'Vision (MediaPipe)',fps:'60fps',width:'96%',warn:false},
              {status:'ok',name:'Gesture Classifier',fps:'58fps',width:'94%',warn:false},
              {status:'ok',name:'NLP (T5/BERT)',fps:'45fps',width:'88%',warn:false},
              {status:'warn',name:'TTS Engine',fps:'22fps',width:'62%',warn:true},
            ].map((m, i) => (
              <div key={i} className="pipeline-module">
                <div className={`module-status ${m.status}`}></div>
                <span className="module-name">{m.name}</span>
                <span className="module-fps">{m.fps}</span>
                <div className="progress-bar">
                  <div className={`progress-fill${m.warn?' warn':''}`} style={{width:m.width}}></div>
                </div>
              </div>
            ))}
          </div>
        </section>
      </div>
    </main>
  );
}

/* ─── SENTENCE BUILDER PAGE ─────────────────────────────────────────── */
function SentenceBuilder({ showToast }) {
  const initialWords = [
    {word:'WHERE',type:'main-word'},{word:'IS',type:'main-word'},{word:'THE',type:'new-word'},
    {word:'NEAREST',type:'new-word'},{word:'SUBWAY',type:'dim-word'},{word:'STATION',type:'dim-word'},
  ];
  const [words, setWords] = useState(initialWords);
  const [sentence, setSentence] = useState('Where is the nearest subway station?');
  const [history, setHistory] = useState(HISTORY_SENTENCES.map(h => ({...h})));
  const wordIdxRef = useRef(6);

  useEffect(() => {
    const id = setInterval(() => {
      if (wordIdxRef.current >= WORDS_POOL.length) return;
      const newWord = WORDS_POOL[wordIdxRef.current++];
      setWords(w => [...w, {word: newWord, type:'new-word'}]);
    }, 3000);
    return () => clearInterval(id);
  }, []);

  const clearStream = () => { setWords([]); wordIdxRef.current = 0; };

  const saveToHistory = () => {
    setHistory(h => [{text: sentence, time:'Just now'}, ...h]);
    showToast('Saved to history');
  };

  return (
    <main className="main-content">
      <header className="top-header">
        <div className="header-left">
          <h1 className="page-title">Sentence Builder</h1>
          <span className="status-badge live"><span className="pulse-dot"></span>STREAMING</span>
        </div>
        <div className="header-right">
          <div className="tracking-chips">
            <div className="chip active"><span className="chip-dot"></span>14ms Latency</div>
            <div className="chip active"><span className="chip-dot"></span>60 FPS</div>
          </div>
        </div>
      </header>
      <p style={{fontSize:13,color:'var(--on-surface-variant)',marginBottom:20,marginTop:-10}}>
        Refine and synthesize gesture stream into natural language.
      </p>

      <div className="builder-grid">
        {/* Word stream */}
        <section className="word-stream-panel card">
          <div className="panel-header">
            <h2 className="panel-title">Detected Word Stream</h2>
            <button className="btn-ghost" onClick={clearStream} title="Clear stream" style={{width:36,height:36}}>
              <span className="material-icons-round" style={{fontSize:18}}>backspace</span>
            </button>
          </div>
          <div className="word-stream">
            {words.map((w, i) => (
              <div key={i} className={`word-token ${w.type}`}>{w.word}</div>
            ))}
            <div className="word-token dim-word" style={{borderStyle:'dashed',animation:'cursor-blink 1.2s ease-in-out infinite'}}>▌</div>
          </div>
        </section>

        {/* Sentence compose */}
        <section className="sentence-area card">
          <div className="panel-header">
            <h2 className="panel-title">Composed Sentence</h2>
            <span className="latency-badge">NLP Active</span>
          </div>
          <div className="sentence-compose">
            <div className="sentence-output">{sentence}</div>
            <div className="sentence-meta">
              <div className="meta-chip"><span className="material-icons-round">psychology</span>NLP Context: General Conversation</div>
              <div className="meta-chip"><span className="material-icons-round">record_voice_over</span>Voice: Neutral English (UK)</div>
              <div className="meta-chip"><span className="material-icons-round">speed</span>Lat: 14ms · FPS: 60</div>
            </div>
            <div className="sentence-actions">
              <button className="btn-primary" style={{flex:'none',padding:'10px 22px'}} onClick={() => speak(sentence)}>
                <span className="material-icons-round">volume_up</span> Speak Now
              </button>
              <button className="btn-outline" onClick={() => { navigator.clipboard?.writeText(sentence).catch(()=>{}); showToast('Sentence copied!'); }}>
                <span className="material-icons-round">content_copy</span> Copy
              </button>
              <button className="btn-outline" onClick={saveToHistory}>
                <span className="material-icons-round">bookmark_add</span> Save
              </button>
              <div style={{flex:1}}></div>
              <button className="btn-ghost" style={{width:36,height:36}} onClick={() => { setSentence(''); setWords([]); wordIdxRef.current = 0; }}>
                <span className="material-icons-round">add</span>
              </button>
            </div>
          </div>
        </section>

        {/* History */}
        <section className="history-panel card">
          <div className="panel-header">
            <h2 className="panel-title">History</h2>
            <button className="btn-ghost" style={{width:32,height:32}} onClick={() => setHistory([])}>
              <span className="material-icons-round" style={{fontSize:16}}>delete_outline</span>
            </button>
          </div>
          <div className="history-list">
            {history.map((h, i) => (
              <div key={i} className="history-sentence" onClick={() => setSentence(h.text)}>
                <p className="history-sentence-text">{h.text}</p>
                <p className="history-sentence-time">{h.time}</p>
              </div>
            ))}
          </div>
          <div style={{marginTop:16,borderTop:'1px solid rgba(59,72,97,0.25)',paddingTop:14}}>
            <p style={{fontSize:11,color:'var(--on-surface-variant)',textTransform:'uppercase',letterSpacing:'0.08em',fontWeight:600,marginBottom:10}}>Quick Phrases</p>
            <div style={{display:'flex',flexWrap:'wrap',gap:8}}>
              {['Hello','Thank you','Help me','Yes / No','Emergency'].map(p => (
                <button key={p} className="btn-outline quick-phrase" style={{fontSize:12,padding:'6px 12px'}}
                  onClick={() => setSentence(p + '.')}>
                  {p}
                </button>
              ))}
            </div>
          </div>
        </section>
      </div>
    </main>
  );
}

/* ─── PIPELINE MONITOR PAGE ─────────────────────────────────────────── */
function PipelineMonitor() {
  const [logs, setLogs] = useState(INIT_LOG);
  const logIdxRef = useRef(0);
  const logTimeRef = useRef(13);
  const logConsoleRef = useRef(null);

  const appendLog = useCallback(() => {
    const [level, cls, msg] = LOG_MESSAGES[logIdxRef.current % LOG_MESSAGES.length];
    logIdxRef.current++;
    const t = `01:15:${String(12 + logTimeRef.current++).padStart(2,'0')}`;
    setLogs(l => [...l, {t, cls, level, msg}]);
  }, []);

  useEffect(() => {
    const id = setInterval(appendLog, 5000);
    return () => clearInterval(id);
  }, [appendLog]);

  useEffect(() => {
    if (logConsoleRef.current) logConsoleRef.current.scrollTop = logConsoleRef.current.scrollHeight;
  }, [logs]);

  return (
    <main className="main-content">
      <header className="top-header">
        <div className="header-left">
          <h1 className="page-title">Pipeline Monitor</h1>
          <span className="status-badge live"><span className="pulse-dot"></span>ALL SYSTEMS</span>
        </div>
        <div className="header-right">
          <button className="btn-outline" onClick={() => { appendLog(); appendLog(); appendLog(); }}>
            <span className="material-icons-round">refresh</span> Refresh
          </button>
          <button className="btn-ghost" title="Export logs">
            <span className="material-icons-round">download</span>
          </button>
        </div>
      </header>

      {/* Perf overview */}
      <div className="perf-chart-area">
        {[
          {title:'PIPELINE FPS',val:'60',unit:'frames / second',color:'var(--primary)',pts:'0,35 15,28 30,30 45,20 60,22 75,18 90,15 105,12 120,10'},
          {title:'END-TO-END LATENCY',val:<>14<span style={{fontSize:16,fontWeight:400}}>ms</span></>,unit:'avg over last 60s',color:'var(--secondary)',pts:'0,30 15,25 30,28 45,22 60,18 75,20 90,16 105,14 120,14'},
          {title:'MODEL ACCURACY',val:<>97.4<span style={{fontSize:16,fontWeight:400}}>%</span></>,unit:'confidence threshold ≥ 0.85',color:'var(--tertiary)',pts:'0,20 15,18 30,22 45,17 60,15 75,14 90,13 105,12 120,11'},
        ].map((c, i) => (
          <div key={i} className="chart-card">
            <div className="chart-title">{c.title}</div>
            <div className="chart-val">{c.val}</div>
            <div className="chart-unit">{c.unit}</div>
            <svg className="sparkline" viewBox="0 0 120 40">
              <polyline points={c.pts} fill="none" stroke={c.color} strokeWidth="2" strokeLinecap="round"/>
            </svg>
          </div>
        ))}
      </div>

      <div className="pipeline-grid">
        {/* Vision */}
        <div className="card module-card">
          <div className="module-header">
            <span className="material-icons-round" style={{color:'var(--primary)',fontSize:18}}>visibility</span>
            <span className="module-title">Vision Pipeline</span>
            <span className="module-badge badge-ok">HEALTHY</span>
          </div>
          <div className="module-body">
            <div className="perf-bars">
              {[['MediaPipe Hands','96%','96fps'],['Landmark Detect','92%','92%'],['Frame Buffer','42%','42%'],['GPU Utilization','68%','68%']].map(([label,width,val]) => (
                <div key={label} className="perf-row">
                  <span className="perf-label">{label}</span>
                  <div className="perf-bar-wrap"><div className="perf-bar" style={{width}}></div></div>
                  <span className="perf-val">{val}</span>
                </div>
              ))}
            </div>
            <div className="module-metrics">
              <div className="mini-metric"><div className="mini-metric-val">21</div><div className="mini-metric-lbl">Landmarks tracked</div></div>
              <div className="mini-metric"><div className="mini-metric-val">1080p</div><div className="mini-metric-lbl">Input resolution</div></div>
            </div>
          </div>
        </div>

        {/* NLP */}
        <div className="card module-card">
          <div className="module-header">
            <span className="material-icons-round" style={{color:'var(--secondary)',fontSize:18}}>psychology</span>
            <span className="module-title">NLP Engine (T5 / BERT)</span>
            <span className="module-badge badge-ok">HEALTHY</span>
          </div>
          <div className="module-body">
            <div className="perf-bars">
              {[['T5 Inference','88%','88%'],['BERT Context','74%','74%'],['Token Queue','32%','3/10'],['RAM Usage','55%','1.8 GB']].map(([label,width,val]) => (
                <div key={label} className="perf-row">
                  <span className="perf-label">{label}</span>
                  <div className="perf-bar-wrap"><div className="perf-bar" style={{width}}></div></div>
                  <span className="perf-val">{val}</span>
                </div>
              ))}
            </div>
            <div className="module-metrics">
              <div className="mini-metric"><div className="mini-metric-val">14ms</div><div className="mini-metric-lbl">Inference latency</div></div>
              <div className="mini-metric"><div className="mini-metric-val">2418</div><div className="mini-metric-lbl">Signs processed</div></div>
            </div>
          </div>
        </div>

        {/* TTS */}
        <div className="card module-card">
          <div className="module-header">
            <span className="material-icons-round" style={{color:'var(--tertiary)',fontSize:18}}>record_voice_over</span>
            <span className="module-title">TTS Speech Engine</span>
            <span className="module-badge badge-warn">DEGRADED</span>
          </div>
          <div className="module-body">
            <div className="perf-bars">
              {[
                ['Neural TTS','62%','62%',true],
                ['Audio Buffer','78%','78%',true],
                ['Output Stream','90%','OK',false],
              ].map(([label,width,val,warn]) => (
                <div key={label} className="perf-row">
                  <span className="perf-label">{label}</span>
                  <div className="perf-bar-wrap"><div className={`perf-bar${warn?' warn':''}`} style={{width}}></div></div>
                  <span className="perf-val">{val}</span>
                </div>
              ))}
            </div>
            <div className="module-metrics">
              <div className="mini-metric"><div className="mini-metric-val" style={{color:'#facc15'}}>22fps</div><div className="mini-metric-lbl">Current throughput</div></div>
              <div className="mini-metric"><div className="mini-metric-val">99.4%</div><div className="mini-metric-lbl">Confidence score</div></div>
            </div>
          </div>
        </div>

        {/* Log */}
        <div className="card module-card">
          <div className="module-header">
            <span className="material-icons-round" style={{color:'var(--on-surface-variant)',fontSize:18}}>terminal</span>
            <span className="module-title">Integration Log (app.py)</span>
            <span className="module-badge badge-ok">RUNNING</span>
          </div>
          <div className="module-body">
            <div className="log-console" ref={logConsoleRef}>
              {logs.map((l, i) => (
                <div key={i}>
                  <span className="log-dim-c">{l.t}</span>{' '}
                  <span className={l.cls}>[{l.level}]</span>{' '}
                  {l.msg}
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </main>
  );
}

/* ─── SETTINGS PAGE ─────────────────────────────────────────────────── */
const WAVE_HEIGHTS = [40,70,50,85,60,90,45,75,55,80,40,65,95,50,70,42,60,88];

function RangeSlider({ id, min, max, value, onChange }) {
  const pct = ((value - min) / (max - min)) * 100;
  const bg = `linear-gradient(90deg, var(--primary) ${pct}%, var(--surface-bright) ${pct}%)`;
  return (
    <input type="range" className="range-slider" min={min} max={max} value={value}
      style={{background: bg}}
      onChange={e => onChange(Number(e.target.value))}
    />
  );
}

function Toggle({ checked, onChange }) {
  return (
    <label className="toggle">
      <input type="checkbox" checked={checked} onChange={e => onChange(e.target.checked)} />
      <span className="toggle-track"></span>
      <span className="toggle-thumb"></span>
    </label>
  );
}

function Settings({ showToast }) {
  const [settings, setSettings] = useState(() => {
    try { return JSON.parse(localStorage.getItem('signatech-settings') || '{}'); } catch { return {}; }
  });
  const [hires, setHires]           = useState(settings.hires !== undefined ? settings.hires : true);
  const [flip, setFlip]             = useState(settings.flip !== undefined ? settings.flip : false);
  const [night, setNight]           = useState(settings.night !== undefined ? settings.night : true);
  const [autospeak, setAutospeak]   = useState(settings.autospeak !== undefined ? settings.autospeak : true);
  const [fps, setFps]               = useState(settings.fps || '60 fps');
  const [voice, setVoice]           = useState(settings.voice || 'Neutral English (UK)');
  const [threshold, setThreshold]   = useState(Number(settings.threshold) || 65);
  const [stabilize, setStabilize]   = useState(Number(settings.stabilize) || 40);
  const [rate, setRate]             = useState(Number(settings.rate) || 120);
  const [calState, setCalState]     = useState('idle'); // idle | running | done

  const save = () => {
    const s = {hires,flip,night,autospeak,fps,voice,threshold,stabilize,rate};
    try { localStorage.setItem('signatech-settings', JSON.stringify(s)); } catch {}
    showToast('Settings saved successfully');
  };
  const reset = () => {
    try { localStorage.removeItem('signatech-settings'); } catch {}
    setHires(true); setFlip(false); setNight(true); setAutospeak(true);
    setFps('60 fps'); setVoice('Neutral English (UK)');
    setThreshold(65); setStabilize(40); setRate(120);
    showToast('Settings reset to defaults');
  };
  const startCal = () => {
    setCalState('running');
    setTimeout(() => { setCalState('done'); showToast('Hand calibration complete!'); }, 3000);
    setTimeout(() => setCalState('idle'), 5500);
  };

  return (
    <main className="main-content">
      <header className="top-header">
        <div className="header-left">
          <h1 className="page-title">Settings & Calibration</h1>
        </div>
        <div className="header-right">
          <button className="btn-outline" onClick={reset}>
            <span className="material-icons-round">restart_alt</span> Reset Defaults
          </button>
          <button className="btn-primary" style={{flex:'none',padding:'10px 20px'}} onClick={save}>
            <span className="material-icons-round">save</span> Save Changes
          </button>
        </div>
      </header>

      <div className="settings-grid">
        {/* Camera */}
        <div className="card">
          <p className="settings-section-title">Camera Configuration</p>
          <div className="setting-row">
            <div className="setting-label-group">
              <span className="setting-label">High Resolution Feed</span>
              <span className="setting-desc">Prioritize 1080p for better tracking precision</span>
            </div>
            <Toggle checked={hires} onChange={setHires}/>
          </div>
          <div className="setting-row">
            <div className="setting-label-group">
              <span className="setting-label">Horizontal Flip (Mirror)</span>
              <span className="setting-desc">Reflect video input for natural hand coordination</span>
            </div>
            <Toggle checked={flip} onChange={setFlip}/>
          </div>
          <div className="setting-row">
            <div className="setting-label-group">
              <span className="setting-label">Frame Rate</span>
              <span className="setting-desc">Target capture rate</span>
            </div>
            <select className="styled-select" value={fps} onChange={e => setFps(e.target.value)}>
              <option>60 fps</option><option>30 fps</option><option>24 fps</option>
            </select>
          </div>
          <div className="setting-row">
            <div className="setting-label-group">
              <span className="setting-label">Night Mode Enhancement</span>
              <span className="setting-desc">Boost contrast in low-light environments</span>
            </div>
            <Toggle checked={night} onChange={setNight}/>
          </div>
        </div>

        {/* Calibration */}
        <div className="card">
          <p className="settings-section-title">Spatial Hand Calibration</p>
          <div className="calibration-box">
            <span className="material-icons-round calibration-icon">pan_tool</span>
            <h3 className="calibration-title">Calibrate Your Hands</h3>
            <p className="calibration-desc">Optimize the Luminous Observer's skeletal tracking by mapping your unique hand size and range of motion. Recommended for first-time use or new environments.</p>
            <button className="btn-primary" style={{flex:'none',padding:'11px 28px'}} onClick={startCal} disabled={calState === 'running'}>
              {calState === 'idle' && <><span className="material-icons-round">my_location</span> Start Calibration</>}
              {calState === 'running' && <><span className="material-icons-round spin">sync</span> Calibrating...</>}
              {calState === 'done' && <><span className="material-icons-round">check_circle</span> Calibration Complete</>}
            </button>
            <p style={{fontSize:11.5,color:'var(--on-surface-variant)'}}>Last calibrated: Today at 11:30 AM</p>
          </div>
        </div>

        {/* Tracking */}
        <div className="card">
          <p className="settings-section-title">Tracking Sensitivity</p>
          <div className="setting-row" style={{flexDirection:'column',alignItems:'flex-start',gap:12}}>
            <div className="setting-label-group">
              <span className="setting-label">Gesture Threshold</span>
              <span className="setting-desc">Higher values require more definite movements to trigger translation.</span>
            </div>
            <div className="range-wrap">
              <RangeSlider id="threshold" min={0} max={100} value={threshold} onChange={setThreshold}/>
              <span className="range-val">{threshold}</span>
            </div>
          </div>
          <div className="setting-row" style={{flexDirection:'column',alignItems:'flex-start',gap:12}}>
            <div className="setting-label-group">
              <span className="setting-label">Stabilization Filter</span>
              <span className="setting-desc">Stabilizes shaky movement. High values may introduce perceived input lag.</span>
            </div>
            <div className="range-wrap">
              <RangeSlider id="stabilize" min={0} max={100} value={stabilize} onChange={setStabilize}/>
              <span className="range-val">{stabilize}</span>
            </div>
          </div>
          <div style={{marginTop:14,padding:'12px 16px',background:'rgba(143,245,255,0.06)',borderRadius:'var(--radius-md)',border:'1px solid rgba(143,245,255,0.15)',fontSize:12.5,color:'var(--on-surface-variant)',lineHeight:1.6}}>
            <span className="material-icons-round" style={{fontSize:14,color:'var(--primary)',verticalAlign:'middle',marginRight:4}}>auto_awesome</span>
            Dynamic smoothing is currently <strong style={{color:'var(--primary)'}}>enabled</strong>. The system will auto-adjust based on ambient lighting conditions.
          </div>
        </div>

        {/* Speech */}
        <div className="card">
          <p className="settings-section-title">Speech Synthesis Engine</p>
          <div className="setting-row">
            <div className="setting-label-group">
              <span className="setting-label">Voice Profile</span>
              <span className="setting-desc">Synthesized output voice</span>
            </div>
            <select className="styled-select" value={voice} onChange={e => setVoice(e.target.value)}>
              <option>Neutral English (UK)</option>
              <option>Neutral English (US)</option>
              <option>Hindi (IN)</option>
              <option>Tamil (IN)</option>
            </select>
          </div>
          <div className="setting-row">
            <div className="setting-label-group">
              <span className="setting-label">Speaking Rate</span>
              <span className="setting-desc">Words per minute</span>
            </div>
            <div className="range-wrap">
              <RangeSlider id="rate" min={50} max={200} value={rate} onChange={setRate}/>
              <span className="range-val">{rate}</span>
            </div>
          </div>
          <div className="setting-row">
            <div className="setting-label-group">
              <span className="setting-label">Auto-Speak on Sentence</span>
              <span className="setting-desc">Automatically speak translated sentences</span>
            </div>
            <Toggle checked={autospeak} onChange={setAutospeak}/>
          </div>
          <p style={{fontSize:12,color:'var(--on-surface-variant)',marginTop:12,marginBottom:6}}>Real-time spectral preview of selected voice</p>
          <div className="waveform">
            {WAVE_HEIGHTS.map((h, i) => (
              <div key={i} className="wave-bar" style={{height:`${h}%`,animationDelay:`${(i*0.07).toFixed(2)}s`}}></div>
            ))}
          </div>
          <div className="engine-status-row" style={{marginTop:12}}>
            <div className="engine-dot"></div>
            <span className="engine-label">Neural Engine Live</span>
            <span className="engine-metrics">Latency: 14ms | Confidence: 99.4%</span>
          </div>
        </div>
      </div>
    </main>
  );
}

/* ─── ROOT APP ──────────────────────────────────────────────────────── */
export default function App() {
  const [page, setPage] = useState('dashboard');
  const [toast, showToast] = useToast();

  // Inject global CSS once
  useEffect(() => {
    const id = 'signatech-global-css';
    if (!document.getElementById(id)) {
      const el = document.createElement('style');
      el.id = id;
      el.textContent = GLOBAL_CSS;
      document.head.appendChild(el);
    }
  }, []);

  const pageProps = { showToast, setPage };

  return (
    <>
      <Sidebar page={page} setPage={setPage}/>
      {page === 'dashboard' && <Dashboard {...pageProps}/>}
      {page === 'builder'   && <SentenceBuilder {...pageProps}/>}
      {page === 'pipeline'  && <PipelineMonitor {...pageProps}/>}
      {page === 'settings'  && <Settings {...pageProps}/>}
      <Toast message={toast.message} visible={toast.visible}/>
    </>
  );
}
