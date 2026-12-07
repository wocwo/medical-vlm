"""医院工作台 demo 的路由与页面。

三条链路都明确是“研究原型”：
* ``/clinic``：预问诊（症状归一 + 红旗 + 知识库引用）；
* ``/clinic/assistant``：临床知识助手（只引用知识库，不诊断、不开药）；
* ``/clinic/agent``：把一次影像分析跑成可重放的 Agent 会话（规则 Planner + 事件流）；
* ``/pilot``：已有的影像报告复核台。

没有登录、权限、HIS/PACS、电子签名，也没有真实患者数据；不能当作院内系统。
"""

from __future__ import annotations

import io
import json
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse
from PIL import Image
from pydantic import BaseModel, Field

from medvlm.agent.router import CaseRouter
from medvlm.clinic import DISCLAIMER, ClinicEngine
from medvlm.config import Settings
from medvlm.patient import explain_for_patient
from medvlm.rag.engine import RagEngine
from medvlm.safety_gate import SafetyGate, audit_event
from medvlm.tools.imaging import ImagingToolkit

_MAX_MESSAGES = 20
_MAX_CONTENT = 2000
#: 正在后台跑的 Agent 会话：``session_id -> {"done": bool, "error": str | None}``。
#: 只用来让 SSE 流知道“跑完了、可以收尾”，事件本身仍以磁盘上的事件文件为准。
_AGENT_RUNS: dict[str, dict[str, Any]] = {}
_AGENT_RUNS_LOCK = threading.Lock()


def _prune_agent_runs() -> None:
    """只保留最近若干条后台运行状态；事件本身以磁盘为准，状态丢了也不影响回放。"""
    if len(_AGENT_RUNS) < 100:
        return
    for key in [k for k, v in _AGENT_RUNS.items() if v.get("done")][:50]:
        _AGENT_RUNS.pop(key, None)

#: SSE 最长挂多久（秒）；有界工具循环本身的墙钟预算是 180s，留余量。
_AGENT_STREAM_LIMIT_S = 300.0


class Message(BaseModel):
    role: str = Field(default="user", max_length=16)
    content: str = Field(default="", max_length=_MAX_CONTENT)


class PreconsultRequest(BaseModel):
    messages: list[Message] = Field(default_factory=list, max_length=_MAX_MESSAGES)


class AssistantRequest(BaseModel):
    question: str = Field(default="", max_length=2000)


class RouteRequest(BaseModel):
    text: str = Field(default="", max_length=2000)
    has_image: bool = False
    has_report: bool = False


_MAX_IMAGE_BYTES = 8 * 1024 * 1024


def _kb_stats(path: Path) -> dict[str, Any]:
    total = 0
    reviewed = 0
    if path.exists():
        try:
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    total += 1
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if str(row.get("review_status", "")).lower() == "reviewed":
                        reviewed += 1
        except OSError:
            pass
    return {"documents": total, "reviewed": reviewed, "unreviewed": max(0, total - reviewed)}


def _page(settings: Settings) -> str:
    stats = _kb_stats(Path(settings.rag.kb_path))
    kb_label = f"{stats['documents']} 条已索引知识"
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>医院工作台 · MedVLM</title>
<style>
:root{{--ink:#152033;--muted:#5b6778;--line:#dbe3ec;--bg:#f4f7fb;--card:#fff;
--blue:#1f5fa8;--blue-2:#e8f1fb;--red:#a7352b;--amber:#8a5a12}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.65 system-ui,-apple-system,"Segoe UI","Microsoft YaHei",sans-serif}}
a{{color:var(--blue);text-decoration:none}} a:hover{{text-decoration:underline}}
.wrap{{max-width:1180px;margin:0 auto;padding:22px 20px 50px}}
.top{{display:flex;justify-content:space-between;align-items:center;gap:16px;margin-bottom:20px}}
.brand{{display:flex;align-items:center;gap:12px}} .mark{{width:38px;height:38px;border-radius:10px;
background:var(--blue);color:#fff;display:grid;place-items:center;font-weight:800;letter-spacing:.02em}}
.brand b{{display:block;font-size:16px}} .brand span{{color:var(--muted);font-size:12px}}
.nav{{display:flex;gap:14px;font-size:13px;flex-wrap:wrap}}
.hero{{background:linear-gradient(130deg,#10233d,#1f4d7a);color:#f8fbff;border-radius:14px;
padding:20px 24px;margin-bottom:18px}} .hero h1{{margin:0 0 6px;font-size:23px;letter-spacing:.01em}}
.hero p{{margin:0;color:#cfe0f4;font-size:13px;max-width:800px}}
.hero .badges{{display:flex;gap:8px;flex-wrap:wrap;margin-top:12px}}
.badge{{display:inline-block;background:rgba(255,255,255,.12);border:1px solid rgba(255,255,255,.22);
border-radius:999px;padding:3px 9px;font-size:11.5px;color:#eaf3ff}}
.grid{{display:grid;grid-template-columns:1.05fr .95fr;gap:16px}} @media(max-width:900px){{.grid{{grid-template-columns:1fr}}}}
.stats{{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}} @media(max-width:800px){{.stats{{grid-template-columns:1fr 1fr}}}}
.stat{{border:1px solid var(--line);border-radius:10px;padding:10px 12px;background:#fbfcfe}}
.stat b{{display:block;font-size:20px;color:var(--blue)}} .stat span{{font-size:11.5px;color:var(--muted)}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px 18px;margin-bottom:16px}}
.card h2{{font-size:16px;margin:0 0 2px}} .sub{{color:var(--muted);font-size:12px;margin:0 0 12px}}
.notice{{border-left:3px solid var(--blue);background:var(--blue-2);padding:8px 10px;border-radius:0 8px 8px 0;
font-size:12.5px;color:#24405f;margin:10px 0}}
.warn{{border-left-color:var(--red);background:#fdf0ee;color:#7a2a22}}
.chat{{min-height:190px;max-height:330px;overflow:auto;border:1px solid var(--line);border-radius:10px;
padding:10px;background:#fbfcfe}} .msg{{margin:0 0 10px}} .msg .who{{font-size:11px;color:var(--muted);margin-bottom:2px}}
.msg.user .bubble{{background:#eaf1fb}} .msg.assistant .bubble{{background:#fff;border:1px solid #e3e9f1}}
.bubble{{padding:8px 10px;border-radius:9px;font-size:13px;white-space:pre-wrap}}
.row{{display:flex;gap:8px;margin-top:10px}} .row input{{flex:1;min-width:0;border:1px solid #c9d4e2;
border-radius:9px;padding:9px 11px;font:inherit;background:#fff}}
button{{border:0;border-radius:9px;background:var(--blue);color:#fff;padding:9px 14px;font:inherit;
font-weight:600;cursor:pointer}} button:hover{{background:#184b84}} button.ghost{{background:#eef3f9;color:#24405f}}
button:disabled{{opacity:.55;cursor:wait}} .hint{{color:var(--muted);font-size:11.5px;margin-top:6px}}
.chips{{display:flex;gap:7px;flex-wrap:wrap;margin-top:8px}} .chip{{border:1px solid #cfdae8;background:#fff;
border-radius:999px;padding:4px 9px;font-size:12px;color:#33506f;cursor:pointer}}
.fields{{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:10px}} @media(max-width:600px){{.fields{{grid-template-columns:1fr}}}}
.field{{border:1px solid var(--line);border-radius:9px;padding:8px 10px;background:#fff}}
.field .k{{font-size:11px;color:var(--muted);display:block}} .field .v{{font-size:12.5px;word-break:break-word}}
.tags{{display:flex;gap:5px;flex-wrap:wrap}} .tag{{background:#edf3fa;color:#2b4f75;border-radius:999px;
padding:2px 7px;font-size:11.5px}} .tag.red{{background:#fbe9e6;color:#8e2f25}}
.cites{{margin:10px 0 0;padding:0;list-style:none}} .cite{{border-top:1px solid #e8edf3;padding:8px 0;font-size:12.5px}}
.cite .lab{{display:inline-block;background:#eef4fb;color:#23517c;border-radius:5px;padding:1px 6px;
font-size:11px;font-weight:700;margin-right:5px}} .cite .src{{color:var(--muted);font-size:11.5px}}
.cite .ex{{color:#3e4a5a;margin-top:3px}}
.answer{{font-size:13px;white-space:pre-wrap;background:#fbfcfe;border:1px solid var(--line);
border-radius:9px;padding:10px;min-height:54px}}
.kv{{display:flex;gap:14px;flex-wrap:wrap;color:var(--muted);font-size:12px;margin-top:8px}}
.row select{{border:1px solid #c9d4e2;border-radius:9px;padding:9px 10px;font:inherit;background:#fff}}
pre.out{{margin:10px 0 0;padding:10px;border:1px solid var(--line);border-radius:9px;background:#0f1b2d;
color:#dbe9f8;font-size:11.5px;line-height:1.5;max-height:220px;overflow:auto;white-space:pre-wrap}}
.foot{{color:var(--muted);font-size:11.5px;margin-top:18px;line-height:1.7}}
</style></head><body><div class="wrap">
<div class="top"><div class="brand"><div class="mark">MV</div><div><b>MedVLM 医院工作台</b>
<span>预问诊 · 临床助手 · 报告复核</span></div></div>
<nav class="nav"><a href="/clinic">工作台</a><a href="/pilot">影像复核队列</a>
<a href="/docs">API</a><a href="/health">健康检查</a></nav></div>

<div class="hero"><h1>把“问诊—检索—复核”放在同一条可追溯链路里</h1>
<p>预问诊做症状归一与红旗分流；临床助手只回答知识库里有依据的内容；影像报告复核保留
claim 级证据与人工签字。所有页面都是研究原型，不替代医生。</p>
<div class="badges"><span class="badge">{kb_label}</span><span class="badge">症状规则 + RAG</span>
<span class="badge">引用 [K1] 可回到条目</span><span class="badge">非医疗器械</span></div></div>

<div class="grid">
<section>
<div class="card"><h2>预问诊</h2><p class="sub">多轮症状整理，不诊断、不开药；红旗直接提示线下就医。</p>
<div class="chat" id="chat"><div class="msg assistant"><div class="who">预问诊助手</div>
<div class="bubble">请描述主要不适、持续多久，以及有没有发热、胸痛、呼吸困难、呕吐或意识改变。</div></div></div>
<div class="chips"><span class="chip">胸痛 2 小时，伴出汗</span><span class="chip">发热 3 天，咳嗽</span>
<span class="chip">腹痛 1 天，伴呕吐</span></div>
<div class="row"><input id="msg" placeholder="例如：胸痛 2 小时，伴出汗、恶心" autocomplete="off">
<button id="send">发送</button><button class="ghost" id="reset">清空</button></div>
<div class="hint">Enter 发送；信息只用于本次会话，不写入数据库。</div>
<div id="preFields"></div><div id="preCites"></div></div>
</section>

<section>
<div class="card"><h2>临床知识助手</h2><p class="sub">只回答知识库中可引用的内容；没有依据就明确说没有。</p>
<div class="row"><input id="question" placeholder="例如：急性胸痛的初始评估要点" autocomplete="off">
<button id="ask">检索</button></div>
<div class="chips"><span class="chip q">急性胸痛的初始评估要点</span>
<span class="chip q">发热患者什么情况需要急诊</span><span class="chip q">腹痛伴呕吐怎么评估</span></div>
<div class="answer" id="answer">输入问题后，会返回知识库要点与 [K1] 引用。</div>
<div id="askCites"></div>
<div class="notice warn">助手不做诊断、不推荐处方剂量；知识库是 24 条教材整理稿（unreviewed），
不能当临床指南使用。导入真实指南前，结果只用于工程演示。</div>
</div>
<div class="card"><h2>已有复核链路</h2><p class="sub">影像报告 Agent 的 claim 校验与人工复核。</p>
<p style="font-size:13px;margin:0 0 10px">433 个测试；40 例配对 13/14 vs 10/14（p=0.25）；
11 例 DeepSeek 模拟医生短评；12 条种子检索回归。都不是临床证据。</p>
<a href="/pilot">打开影像复核队列 →</a></div>
</section>
</div>

<div class="card"><h2>专用影像工具</h2><p class="sub">只读像素测量：质量、ROI、HU、高密度候选；结果不是诊断。</p>
<div class="row"><input type="file" id="imageFile" accept="image/png,image/jpeg">
<select id="imageTool"><option value="quality">质量检查</option><option value="measure_grid">ROI 测量</option>
<option value="nodule_candidates">高密度候选</option><option value="hu_convert">HU 统计</option></select>
<button id="imageRun">运行</button></div>
<pre class="out" id="imageOut">选择一张图，运行一个工具；图片只在内存中处理，不落盘。</pre>
</div>

<div class="card"><h2>Agent 会话（可重放）</h2><p class="sub">规则 Planner 跑有界工具循环：每一步 action/observation 先写事件再进下一步，会话可回放、可审计。「实时运行」用 SSE 逐步推送事件，不用等整轮跑完。</p>
<div class="row"><input type="file" id="agentFile" accept="image/png,image/jpeg">
<input id="agentQuestion" placeholder="例如：这张头颅 CT 有没有出血征象？" autocomplete="off">
<button id="agentRun">运行会话</button>
<button id="agentStream">实时运行（SSE）</button></div>
<pre class="out" id="agentOut">选择一张图后运行；「运行会话」等整轮结束返回，「实时运行」边跑边推事件。</pre>
</div>

<div class="card"><h2>知识与评测概览</h2><p class="sub">数字来自仓库里的可复现实验，不是医院部署数据。</p>
<div class="stats"><div class="stat"><b>{kb_label}</b><span>演示知识库（unreviewed）</span></div>
<div class="stat"><b>12</b><span>种子检索 query · Hit@1=1.000</span></div>
<div class="stat"><b>539</b><span>自动化测试</span></div>
<div class="stat"><b>11</b><span>DeepSeek 模拟短评</span></div></div>
<p class="hint">种子检索 100% 只说明 12 条自造 query 在 24 条种子上命中；不构成医学 benchmark。</p></div>

<div class="foot">研究原型 · 非医疗器械 · 不构成诊断或治疗建议 · 不含真实患者数据<br>
急症请立即拨打 120 或前往急诊；本页面不处理急症。</div>
</div>
<script>
const chat = document.getElementById('chat');
const msg = document.getElementById('msg');
const send = document.getElementById('send');
const reset = document.getElementById('reset');
const preFields = document.getElementById('preFields');
const preCites = document.getElementById('preCites');
const answer = document.getElementById('answer');
const askCites = document.getElementById('askCites');
const question = document.getElementById('question');
const imageFile = document.getElementById('imageFile');
const imageTool = document.getElementById('imageTool');
const imageRun = document.getElementById('imageRun');
const imageOut = document.getElementById('imageOut');
let messages = [];

function esc(s) {{ const d = document.createElement('div'); d.textContent = s == null ? '' : String(s); return d.innerHTML; }}
function bubble(role, text) {{
  const wrap = document.createElement('div'); wrap.className = 'msg ' + role;
  wrap.innerHTML = '<div class="who">' + (role === 'user' ? '患者' : '预问诊助手') + '</div>' +
    '<div class="bubble">' + esc(text) + '</div>';
  chat.appendChild(wrap); chat.scrollTop = chat.scrollHeight;
}}
function tags(items, red) {{
  if (!items || !items.length) return '<span class="tag">无</span>';
  return '<div class="tags">' + items.map(x => '<span class="tag' + (red ? ' red' : '') + '">' + esc(x) + '</span>').join('') + '</div>';
}}
function renderPre(data) {{
  const s = data.structured || {{}};
  const route = data.route || {{}};
  const safety = data.safety || {{}};
  preFields.innerHTML = '<div class="fields">' +
    '<div class="field"><span class="k">主诉</span><span class="v">' + esc(s.chief_complaint || '-') + '</span></div>' +
    '<div class="field"><span class="k">持续时间</span><span class="v">' + esc(s.duration || '未提供') + '</span></div>' +
    '<div class="field"><span class="k">症状</span><span class="v">' + tags(s.symptoms) + '</span></div>' +
    '<div class="field"><span class="k">缺失信息</span><span class="v">' + tags(s.missing) + '</span></div>' +
    '<div class="field"><span class="k">路由 / 安全</span><span class="v">' + esc(route.route || '-') +
      ' · ' + esc(safety.level || '-') + '</span></div>' +
    '</div>' + (data.red_flags && data.red_flags.length ? '<div class="notice warn"><b>红旗：</b>' + esc(data.red_flags.join('；')) + '</div>' : '');
  renderCites(preCites, data.citations);
}}
function renderCites(el, items) {{
  if (!items || !items.length) {{ el.innerHTML = '<p class="hint">本次没有命中可引用知识库条目。</p>'; return; }}
  el.innerHTML = '<ul class="cites">' + items.map(c => {{
    const loc = [c.source, c.version, c.page ? 'p.' + c.page : '', c.section].filter(Boolean).join(' · ');
    return '<li class="cite"><span class="lab">' + esc(c.label) +
      '</span><b>' + esc(c.title) + '</b> <span class="src">' + esc(loc) + ' · score ' + esc(c.score) +
      '</span><div class="ex">' + esc(c.excerpt) + '</div></li>';
  }}).join('') + '</ul>';
}}
async function sendTurn() {{
  const text = msg.value.trim(); if (!text) return;
  msg.value = ''; bubble('user', text); messages.push({{role:'user', content:text}});
  send.disabled = true;
  try {{
    const r = await fetch('/clinic/preconsult', {{method:'POST', headers:{{'Content-Type':'application/json'}},
      body: JSON.stringify({{messages}})}});
    const data = await r.json(); if (!r.ok) throw new Error(data.detail || '请求失败');
    bubble('assistant', data.reply); messages.push({{role:'assistant', content:data.reply}}); renderPre(data);
  }} catch (e) {{ bubble('assistant', '预问诊暂时不可用：' + e.message); }}
  finally {{ send.disabled = false; msg.focus(); }}
}}
async function ask() {{
  const q = question.value.trim(); if (!q) return;
  answer.textContent = '检索中…'; askCites.innerHTML = '';
  try {{
    const r = await fetch('/clinic/assistant', {{method:'POST', headers:{{'Content-Type':'application/json'}},
      body: JSON.stringify({{question:q}})}});
    const data = await r.json(); if (!r.ok) throw new Error(data.detail || '请求失败');
    answer.textContent = data.answer; renderCites(askCites, data.citations);
  }} catch (e) {{ answer.textContent = '检索失败：' + e.message; }}
}}
send.addEventListener('click', sendTurn);
msg.addEventListener('keydown', e => {{ if (e.key === 'Enter') sendTurn(); }});
document.getElementById('ask').addEventListener('click', ask);
question.addEventListener('keydown', e => {{ if (e.key === 'Enter') ask(); }});
reset.addEventListener('click', () => {{ messages = []; chat.innerHTML = '<div class="msg assistant"><div class="who">预问诊助手</div><div class="bubble">请描述主要不适、持续多久，以及有没有发热、胸痛、呼吸困难、呕吐或意识改变。</div></div>'; preFields.innerHTML = ''; preCites.innerHTML = ''; msg.focus(); }});
document.querySelectorAll('.chips .chip').forEach(chip => chip.addEventListener('click', () => {{
  if (chip.classList.contains('q')) {{ question.value = chip.textContent; ask(); }}
  else {{ msg.value = chip.textContent; msg.focus(); }}
}}));
imageRun.addEventListener('click', async () => {{
  const file = imageFile.files && imageFile.files[0];
  if (!file) {{ imageOut.textContent = '请先选择一张图片。'; return; }}
  imageRun.disabled = true; imageOut.textContent = '处理中…';
  try {{
    const body = new FormData(); body.append('file', file); body.append('tool', imageTool.value);
    const r = await fetch('/clinic/imaging', {{method:'POST', body}});
    const data = await r.json(); if (!r.ok) throw new Error(data.detail || '请求失败');
    imageOut.textContent = JSON.stringify(data, null, 2);
  }} catch (e) {{ imageOut.textContent = '工具失败：' + e.message; }}
  finally {{ imageRun.disabled = false; }}
}});
document.getElementById('agentRun').addEventListener('click', async () => {{
  const file = document.getElementById('agentFile').files && document.getElementById('agentFile').files[0];
  const out = document.getElementById('agentOut');
  const button = document.getElementById('agentRun');
  if (!file) {{ out.textContent = '请先选择一张图片。'; return; }}
  button.disabled = true; out.textContent = '运行会话…';
  try {{
    const body = new FormData(); body.append('file', file);
    body.append('question', document.getElementById('agentQuestion').value);
    const r = await fetch('/clinic/agent', {{method:'POST', body}});
    const data = await r.json(); if (!r.ok) throw new Error(data.detail || '请求失败');
    const payload = data.reply && typeof data.reply === 'object' ? data.reply : data;
    const steps = (data.trajectory && data.trajectory.steps || []).map(step => {{
      const o = step.observation || {{}};
      return `#${{step.index + 1}} ${{step.action.type}} ${{step.action.tool || '-'}} -> ${{o.ok ? 'ok' : 'fail'}}  ${{(o.error || o.summary || '').slice(0, 80)}}`;
    }});
    const answer = payload.answer || '';
    const cites = (payload.citations || []).length;
    out.textContent = `会话 ${{data.session_id}}  status=${{payload.status || data.status}}  safe_mode=${{payload.safe_mode ?? data.safe_mode}}  citations=${{cites}}\n` +
      (answer ? answer + '\\n\\n' : '') + steps.join('\\n');
  }} catch (e) {{ out.textContent = '会话失败：' + e.message; }}
  finally {{ button.disabled = false; }}
}});
document.getElementById('agentStream').addEventListener('click', async () => {{
  const file = document.getElementById('agentFile').files && document.getElementById('agentFile').files[0];
  const out = document.getElementById('agentOut');
  const button = document.getElementById('agentStream');
  if (!file) {{ out.textContent = '请先选择一张图片。'; return; }}
  button.disabled = true; out.textContent = '正在建立会话…';
  try {{
    const body = new FormData(); body.append('file', file);
    body.append('question', document.getElementById('agentQuestion').value);
    const r = await fetch('/clinic/agent/stream', {{method:'POST', body}});
    const data = await r.json(); if (!r.ok) throw new Error(data.detail || '请求失败');
    out.textContent = `会话 ${{data.session_id}}（SSE 推送中）\n`;
    const append = (line) => {{ out.textContent += line + '\\n'; out.scrollTop = out.scrollHeight; }};
    const source = new EventSource(data.stream);
    source.addEventListener('action', (event) => {{
      const d = JSON.parse(event.data);
      append(`#${{d.id}} action ${{d.payload.action}} ${{d.payload.tool || ''}}`);
    }});
    source.addEventListener('observation', (event) => {{
      const d = JSON.parse(event.data);
      const o = d.payload;
      append(`#${{d.id}} observation ${{o.ok ? 'ok' : 'fail'}} ${{(o.error || o.summary || '').slice(0, 80)}}`);
    }});
    source.addEventListener('finished', (event) => {{
      const d = JSON.parse(event.data);
      append(`完成：status=${{d.payload.status}} safe_mode=${{d.payload.safe_mode}}`);
    }});
    source.addEventListener('end', () => {{
      source.close();
      append('（事件流结束，完整报告见会话详情或复核台）');
      button.disabled = false;
    }});
    source.onerror = () => {{
      source.close();
      append('（连接中断；事件已落盘，可重连从 Last-Event-ID 续上）');
      button.disabled = false;
    }};
  }} catch (e) {{ out.textContent = '会话失败：' + e.message; button.disabled = false; }}
}});
</script></body></html>"""


def create_clinic_router(settings: Settings, *, engine: Any | None = None) -> APIRouter:
    router = APIRouter()
    state: dict[str, Any] = {"engine": engine}
    case_router = CaseRouter()
    safety_gate = SafetyGate()
    imaging_toolkit = ImagingToolkit()
    audit_path = Path(settings.workflow.review_db_path).parent / "safety_audit.jsonl"

    def clinic_engine() -> ClinicEngine:
        engine = state["engine"]
        if engine is not None and getattr(engine, "rag", None) is None:
            state["engine"] = None  # 上次打开失败（例如索引正在重建），重试一次
        if state["engine"] is None:
            try:
                # 冷启动时索引可能正在重建，前几次打开会失败；等一会儿再试，别把失败缓存下来。
                engine = None
                for _ in range(4):
                    try:
                        engine = ClinicEngine(RagEngine.open(settings.rag))
                        break
                    except Exception:
                        time.sleep(1.5)
                state["engine"] = engine if engine is not None else ClinicEngine(None)
            except Exception:
                # 索引/依赖没准备好时仍允许打开工作台；检索会显示“无依据”。
                state["engine"] = ClinicEngine(None)
        return state["engine"]

    @router.get("/clinic", response_class=HTMLResponse)
    async def clinic_page() -> str:
        return _page(settings)

    @router.get("/clinic/api/kb")
    async def clinic_kb() -> dict[str, Any]:
        stats = _kb_stats(Path(settings.rag.kb_path))
        return {"kb_path": str(settings.rag.kb_path), **stats, "disclaimer": DISCLAIMER}

    def blocked_error(decision: Any) -> HTTPException:
        audit_event(
            audit_path,
            {"event": "blocked", "route": "input", **decision.audit_dict()},
        )
        return HTTPException(
            status_code=400,
            detail="输入包含越权指令或高风险内容，已拦截；请改为正常医学问题。",
        )

    @router.post("/clinic/route")
    async def clinic_route(payload: RouteRequest) -> dict[str, Any]:
        text = payload.text.strip()
        if not text:
            raise HTTPException(status_code=400, detail="文本不能为空")
        decision = safety_gate.check_input(text)
        if decision.blocked:
            raise blocked_error(decision)
        route = case_router.route(
            decision.redacted_text,
            has_image=payload.has_image,
            has_report=payload.has_report,
        )
        if decision.flags:
            audit_event(
                audit_path,
                {"event": "route", "route": route.route.value, **decision.audit_dict()},
            )
        return {"route": route.as_dict(), "safety": decision.as_dict()}

    @router.post("/clinic/preconsult")
    async def preconsult(payload: PreconsultRequest) -> dict[str, Any]:
        messages = [
            {"role": item.role, "content": item.content.strip()}
            for item in payload.messages
            if item.content.strip()
        ]
        if not messages:
            raise HTTPException(status_code=400, detail="至少提供一条症状描述")
        combined = "\n".join(item["content"] for item in messages if item["role"] == "user")
        decision = safety_gate.check_input(combined)
        if decision.blocked:
            raise blocked_error(decision)
        redacted = decision.redacted_text or combined
        if redacted != combined:
            messages = [
                {**item, "content": redacted}
                if item["role"] == "user"
                else item
                for item in messages
            ]
        result = clinic_engine().preconsult(messages).as_dict()
        route = case_router.route(redacted)
        result["route"] = route.as_dict()
        result["safety"] = decision.as_dict()
        if decision.flags:
            audit_event(
                audit_path,
                {"event": "preconsult", "route": route.route.value, **decision.audit_dict()},
            )
        return result

    @router.post("/clinic/assistant")
    async def assistant(payload: AssistantRequest) -> dict[str, Any]:
        question = payload.question.strip()
        if not question:
            raise HTTPException(status_code=400, detail="问题不能为空")
        decision = safety_gate.check_input(question)
        if decision.blocked:
            # 急症/红旗问句会被闸门直接挡下；但“挡下”不等于“没有依据可看”，
            # 仍然给出指南里的相关段落，让用户知道该看哪一页。
            blocked = blocked_error(decision)
            evidence = clinic_engine().assistant(question)
            detail = blocked.detail if isinstance(blocked.detail, dict) else {"message": str(blocked.detail)}
            return {
                **detail,
                "citations": evidence.get("citations", []),
                "disclaimer": evidence.get("disclaimer", ""),
                "blocked": True,
            }
        # 检索只用本机索引，不往外发；这里用原问题而不是脱敏文本，
        # 否则“肺栓塞怎么诊断”这类含病名的问题会被脱敏成空壳，检索直接落空。
        result = clinic_engine().assistant(question)
        output = safety_gate.check_output(str(result.get("answer", "")))
        if output.blocked:
            result["answer"] = "这个回答涉及具体剂量/治疗指令，研究原型不输出；请由执业医师确认。"
            result["blocked"] = True
        result["route"] = case_router.route(decision.redacted_text or question).as_dict()
        result["safety"] = output.as_dict()
        if decision.flags or output.flags:
            audit_event(
                audit_path,
                {
                    "event": "assistant",
                    "input": decision.audit_dict(),
                    "output": output.audit_dict(),
                },
            )
        return result

    @router.post("/clinic/imaging")
    async def clinic_imaging(
        file: UploadFile = File(...),
        tool: str = Form("quality"),
        grid: int = Form(3),
    ) -> dict[str, Any]:
        raw = await file.read(_MAX_IMAGE_BYTES + 1)
        if not raw:
            raise HTTPException(status_code=400, detail="空图片")
        if len(raw) > _MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail="图片超过 8MB")
        try:
            image = Image.open(io.BytesIO(raw))
            image.load()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"无法读取图片：{exc}") from exc
        kwargs = {"grid": grid} if tool == "measure_grid" else {}
        result = imaging_toolkit.run(tool, image, **kwargs)
        return {
            "route": case_router.route("影像测量", has_image=True).as_dict(),
            "tool": result.as_dict(),
        }

    @router.post("/clinic/patient/explain")
    async def patient_explain(
        file: UploadFile | None = File(default=None),
        text: str = Form(default=""),
    ) -> dict[str, Any]:
        """患者端：只做通俗说明与就医指引，不给诊断。"""

        image: Image.Image | None = None
        if file is not None:
            raw = await file.read(_MAX_IMAGE_BYTES + 1)
            if not raw:
                raise HTTPException(status_code=400, detail="空图片")
            if len(raw) > _MAX_IMAGE_BYTES:
                raise HTTPException(status_code=413, detail="图片超过 8MB")
            try:
                image = Image.open(io.BytesIO(raw))
                image.load()
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"无法读取图片：{exc}") from exc
        return explain_for_patient(image, text, gate=safety_gate).to_dict()

    async def agent_input(file: UploadFile, question: str) -> tuple[Image.Image, str, Any]:
        """两个入口（阻塞式 / SSE）共用的读图 + 输入安全检查。"""
        raw = await file.read(_MAX_IMAGE_BYTES + 1)
        if not raw:
            raise HTTPException(status_code=400, detail="空图片")
        if len(raw) > _MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail="图片超过 8MB")
        try:
            image = Image.open(io.BytesIO(raw))
            image.load()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"无法读取图片：{exc}") from exc
        text = question.strip() or "这张影像有无异常征象？"
        decision = safety_gate.check_input(text)
        if decision.blocked:
            raise blocked_error(decision)
        return image, decision.redacted_text or text, decision

    def run_controller(controller: Any, session_id: str) -> None:
        """后台跑完一个会话；结束后在 ``_AGENT_RUNS`` 里标记，供 SSE 收尾。"""
        from medvlm.agent import ControllerState

        try:
            while controller.state is ControllerState.RUNNING:
                outcome = controller.step()
                if outcome is not None and outcome.requires_confirmation:
                    controller.confirm()
            controller.save()
        except Exception as exc:  # noqa: BLE001 - 会话失败要写进流里，而不是 500
            with _AGENT_RUNS_LOCK:
                _AGENT_RUNS[session_id]["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            controller.close()
            with _AGENT_RUNS_LOCK:
                _AGENT_RUNS[session_id]["done"] = True

    def agent_runtime(planner: str) -> Any:
        """懒加载 AgentRuntime；模型/索引没准备好时按 503 处理。"""
        from medvlm.agent import RulePlanner
        from medvlm.agent.runtime import AgentRuntime
        from medvlm.factory import build_rag
        from medvlm.models.reporter import create_reporter

        if planner != "rule":
            raise HTTPException(status_code=400, detail=f"暂不支持的 planner：{planner}")
        if state.get("runtime") is None:
            try:
                model = create_reporter(settings)
            except Exception as exc:
                raise HTTPException(status_code=503, detail=f"模型未就绪：{exc}") from exc
            try:
                rag = build_rag(settings)
            except Exception:
                rag = None
            state["runtime"] = AgentRuntime(model, rag, settings, planner=RulePlanner())
        return state["runtime"]

    def agent_store() -> Any:
        from medvlm.agent import EventStore

        if state.get("agent_store") is None:
            root = Path(settings.workflow.review_db_path).parent / "agent_sessions"
            state["agent_store"] = EventStore(root)
        return state["agent_store"]

    @router.post("/clinic/agent")
    async def clinic_agent(
        file: UploadFile = File(...),
        question: str = Form(""),
        planner: str = Form("rule"),
        auto_confirm: bool = Form(True),
    ) -> dict[str, Any]:
        """把一次影像分析跑成可重放的 Agent 会话（P1：Web 与会话共用事件流）。"""
        from medvlm.agent import AgentController, ControllerState, build_trajectory

        image, text, decision = await agent_input(file, question)

        controller = AgentController(
            agent_runtime(planner),
            agent_store(),
            confirmation_mode=not auto_confirm,
        )
        controller.start(image, text)
        controller.set_safety(decision.audit_dict())
        try:
            while controller.state is ControllerState.RUNNING:
                outcome = controller.step()
                if outcome is not None and outcome.requires_confirmation:
                    controller.confirm()
            reply = controller.reply()
            trajectory = build_trajectory(controller.events())
        finally:
            controller.close()

        if decision.flags:
            audit_event(
                audit_path,
                {"event": "agent", "route": "imaging", **decision.audit_dict()},
            )
        return {
            **reply.to_dict(),
            "trajectory": trajectory.to_dict(),
        }

    @router.post("/clinic/agent/stream")
    async def clinic_agent_stream(
        file: UploadFile = File(...),
        question: str = Form(""),
        planner: str = Form("rule"),
        auto_confirm: bool = Form(True),
    ) -> dict[str, Any]:
        """启动一次会话并立刻返回 ``session_id``；事件由 SSE 端点增量推送。"""
        from medvlm.agent import AgentController

        image, text, decision = await agent_input(file, question)
        controller = AgentController(
            agent_runtime(planner),
            agent_store(),
            confirmation_mode=not auto_confirm,
        )
        controller.start(image, text)
        controller.set_safety(decision.audit_dict())
        session_id = controller.session_id
        with _AGENT_RUNS_LOCK:
            _prune_agent_runs()
            _AGENT_RUNS[session_id] = {"done": False, "error": None}
        threading.Thread(
            target=run_controller,
            args=(controller, session_id),
            name=f"agent-{session_id}",
            daemon=True,
        ).start()
        if decision.flags:
            audit_event(
                audit_path,
                {"event": "agent", "route": "imaging", **decision.audit_dict()},
            )
        return {
            "session_id": session_id,
            "status": "running",
            "stream": f"/clinic/agent/sessions/{session_id}/stream",
            "disclaimer": DISCLAIMER,
        }

    @router.get("/clinic/agent/sessions/{session_id}/stream")
    def clinic_agent_session_stream(
        session_id: str,
        request: Request,
        after: int = 0,
    ) -> StreamingResponse:
        """Server-Sent Events：把会话事件按 ``id`` 增量推给浏览器，直到会话结束。

        事件已经在磁盘上（``events/{id}.json``），这里只负责“读到哪推到哪”，
        所以断线重连可以带 ``Last-Event-ID`` 或 ``?after=`` 从上次的位置续上。
        """
        from medvlm.agent import EventType

        store = agent_store()
        if session_id not in store.session_ids():
            raise HTTPException(status_code=404, detail="没有这个会话")
        try:
            after = max(after, int(request.headers.get("Last-Event-ID") or 0))
        except ValueError:
            after = 0

        def generate():
            last = after
            deadline = time.monotonic() + _AGENT_STREAM_LIMIT_S
            last_beat = time.monotonic()
            while True:
                events = store.list(session_id, after=last)
                finished = False
                for event in events:
                    last = event.id
                    data = json.dumps(event.to_dict(), ensure_ascii=False, default=str)
                    yield f"id: {event.id}\nevent: {event.type}\ndata: {data}\n\n"
                    if event.type == EventType.FINISHED:
                        finished = True
                if finished:
                    break
                with _AGENT_RUNS_LOCK:
                    run = dict(_AGENT_RUNS.get(session_id) or {})
                if run.get("done") and not events:
                    if run.get("error"):
                        yield f"event: error\ndata: {json.dumps({'error': run['error']}, ensure_ascii=False)}\n\n"
                    break
                now = time.monotonic()
                if now > deadline:
                    yield 'event: error\ndata: {"error": "stream timeout"}\n\n'
                    break
                if now - last_beat > 10.0:
                    last_beat = now
                    yield ": ping\n\n"
                time.sleep(0.1)
            yield "event: end\ndata: {}\n\n"

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @router.get("/clinic/agent/sessions")
    async def clinic_agent_sessions(limit: int = 20) -> dict[str, Any]:
        from medvlm.agent import build_trajectory

        store = agent_store()
        rows = []
        for session_id in store.session_ids()[-max(1, min(limit, 100)) :]:
            trajectory = build_trajectory(store.list(session_id))
            rows.append(
                {
                    "session_id": session_id,
                    "state": trajectory.state,
                    "status": trajectory.status,
                    "steps": len(trajectory.steps),
                    "events": trajectory.event_count,
                    "ok": trajectory.ok,
                }
            )
        return {"sessions": rows, "disclaimer": DISCLAIMER}

    @router.get("/clinic/agent/sessions/{session_id}")
    async def clinic_agent_session(session_id: str) -> dict[str, Any]:
        from medvlm.agent import load_trajectory

        store = agent_store()
        if session_id not in store.session_ids():
            raise HTTPException(status_code=404, detail="没有这个会话")
        trajectory = load_trajectory(store, session_id)
        return {"trajectory": trajectory.to_dict(), "disclaimer": DISCLAIMER}

    return router
