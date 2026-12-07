import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import {
  api,
  type CaseDetail as CaseDetailBody,
  type CaseDraft,
  type CaseMeasurement,
  type Citation,
} from "../api";
import { Button, Card, ErrorBox, KeyValue, Pill, Spinner, formatMs, formatTime, statusTone } from "../components/ui";
import { PageHeader } from "../app/Layout";
import { useAuth } from "../app/auth";

const SEVERITY_TONE = { urgent: "bad", attention: "warn", ok: "ok" } as const;
const CONFIDENCE_TONE: Record<string, "ok" | "warn" | "bad" | "info"> = {
  高: "bad",
  中: "warn",
  低: "info",
};

export function CaseDetail() {
  const { caseId = "" } = useParams();
  const [body, setBody] = useState<CaseDetailBody | null>(null);
  const [error, setError] = useState<Error | null>(null);
  const [busy, setBusy] = useState(false);

  const { user } = useAuth();
  const signer = user?.display_name || user?.username || "";

  const [impression, setImpression] = useState("");
  const [note, setNote] = useState("");
  const [saved, setSaved] = useState(false);

  const [measurements, setMeasurements] = useState<CaseMeasurement | null>(null);
  const [guidelines, setGuidelines] = useState<Citation[]>([]);
  const [draft, setDraft] = useState<CaseDraft | null>(null);
  const [drafting, setDrafting] = useState(false);
  const [draftError, setDraftError] = useState<Error | null>(null);

  const load = async () => {
    setBusy(true);
    setError(null);
    try {
      setBody(await api.caseDetail(caseId));
    } catch (exc) {
      setError(exc instanceof Error ? exc : new Error(String(exc)));
    } finally {
      setBusy(false);
    }
  };

  useEffect(() => {
    void load();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [caseId]);

  useEffect(() => {
    let alive = true;
    const row = body?.case;
    if (!row) return;
    if (row.has_image) {
      api
        .caseMeasurements(row.case_id)
        .then((next) => {
          if (alive) setMeasurements(next);
        })
        .catch(() => {
          /* 测量失败不阻塞接诊，卡片不显示即可 */
        });
    }
    if (row.text.trim()) {
      api
        .assistant(row.text)
        .then((reply) => {
          if (alive) setGuidelines(reply.citations.slice(0, 3));
        })
        .catch(() => {
          /* 知识库不可用时静默 */
        });
    }
    return () => {
      alive = false;
    };
  }, [body?.case]);

  const runDraft = async () => {
    if (!body?.case.has_image) return;
    setDrafting(true);
    setDraftError(null);
    try {
      setDraft(await api.caseDraft(body.case.case_id));
    } catch (exc) {
      setDraftError(exc instanceof Error ? exc : new Error(String(exc)));
    } finally {
      setDrafting(false);
    }
  };

  const save = async () => {
    if (!impression.trim()) {
      setError(new Error("请先写诊断意见。"));
      return;
    }
    setBusy(true);
    setError(null);
    try {
      // 签名用登录账号，服务端会落库 doctor 字段；这里不再手填。
      const result = await api.assessCase(caseId, {
        note,
        impression,
        status: "assessed",
      });
      setBody((current) =>
        current ? { case: result.case, analysis: current.analysis } : current,
      );
      setSaved(true);
    } catch (exc) {
      setError(exc instanceof Error ? exc : new Error(String(exc)));
    } finally {
      setBusy(false);
    }
  };

  const row = body?.case ?? null;
  const analysis = body?.analysis ?? null;

  return (
    <div className="stack">
      <PageHeader
        title="病例详情"
        description={caseId}
        actions={
          <Link className="btn ghost small" to="/cases">
            返回列表
          </Link>
        }
      />

      {error && <ErrorBox error={error} onRetry={() => void load()} />}
      {busy && !row && <Spinner label="正在读取病例…" />}

      {row && analysis && (
        <>
          <div className="split">
            <Card title="患者原文" description={formatTime(row.created_at)}>
              <p className="case-text">{row.text || "（没有文字描述，只上传了影像）"}</p>
              <div className="row wrap gap">
                <Pill tone={SEVERITY_TONE[row.severity]}>
                  {row.severity === "urgent" ? "紧急" : row.severity === "attention" ? "需关注" : "常规"}
                </Pill>
                <Pill tone={statusTone(row.status)}>
                  {row.status === "new" ? "待处理" : row.status === "assessed" ? "已诊断" : "已关闭"}
                </Pill>
                {row.red_flags.map((flag) => (
                  <Pill key={flag} tone="bad">
                    {flag}
                  </Pill>
                ))}
              </div>
            </Card>

            <Card title="影像" description={row.has_image ? "患者上传的原片" : "这次没有上传影像"}>
              {row.has_image ? (
                <img className="review-image" src={api.caseImageUrl(row.case_id)} alt="患者影像" />
              ) : (
                <p className="muted">没有影像，只能基于文字做分诊。</p>
              )}
            </Card>
          </div>

          <Card
            title="系统给患者的初步分析"
            description="规则生成：方向 + 依据 + 影像测量值。不是诊断，供你核对。"
          >
            <p>{analysis.summary}</p>
            {analysis.impressions.length > 0 && (
              <ul className="impression-list">
                {analysis.impressions.map((item) => (
                  <li key={item.label}>
                    <div className="row gap between">
                      <strong>{item.label}</strong>
                      <Pill tone={CONFIDENCE_TONE[item.confidence] ?? "info"}>
                        可信度 {item.confidence}
                      </Pill>
                    </div>
                    <ul className="plain-list small">
                      {item.basis.map((line) => (
                        <li key={line}>{line}</li>
                      ))}
                    </ul>
                  </li>
                ))}
              </ul>
            )}
            {analysis.findings.length > 0 && (
              <>
                <h4>影像所见</h4>
                <ul className="plain-list">
                  {analysis.findings.map((line) => (
                    <li key={line}>{line}</li>
                  ))}
                </ul>
              </>
            )}
            {analysis.technical.length > 0 && (
              <>
                <h4>测量明细</h4>
                <ul className="plain-list mono small">
                  {analysis.technical.map((line) => (
                    <li key={line}>{line}</li>
                  ))}
                </ul>
              </>
            )}
          </Card>

          {measurements && (
            <Card
              title="影像与测量"
              description="系统对原片做的质控与 3×3 ROI 测量——页面上所有数值都来自这里。"
            >
              <div className="row wrap gap" style={{ marginBottom: 10 }}>
                <Pill tone={measurements.quality.ok ? "ok" : "warn"}>
                  {measurements.quality.ok ? "影像可用" : `质量不合格（${measurements.quality.action}）`}
                </Pill>
                {!measurements.quality.ok &&
                  measurements.quality.reasons.map((reason) => (
                    <span key={reason} className="muted small">
                      {reason}
                    </span>
                  ))}
                <span className="muted small">{measurements.rois.length} 个 ROI</span>
              </div>
              <table className="table">
                <thead>
                  <tr>
                    <th>ROI</th>
                    <th>平均 HU</th>
                    <th>95 分位</th>
                    <th>最大</th>
                    <th>高密度面积</th>
                  </tr>
                </thead>
                <tbody>
                  {measurements.rois.map((roi) => (
                    <tr key={roi.roi} className={roi.p95_hu >= 55 ? "row-hot" : ""}>
                      <td className="mono">{roi.roi}</td>
                      <td>{roi.mean_hu.toFixed(1)}</td>
                      <td>{roi.p95_hu.toFixed(1)}</td>
                      <td>{roi.max_hu.toFixed(1)}</td>
                      <td>{roi.high_area_mm2.toFixed(1)} mm²</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="muted small">高亮行是 95 分位 ≥ 55 HU 的区域。这是测量，不是诊断。</p>
            </Card>
          )}

          {guidelines.length > 0 && (
            <Card title="相关指南" description="按病例原文检索到的指南段落，供你写诊断时对照。">
              <ol className="citations">
                {guidelines.map((item) => (
                  <li key={item.id}>
                    <div className="row gap between">
                      <strong>{item.title}</strong>
                      <span className="muted small">{Math.round(item.score * 100)}% 相关</span>
                    </div>
                    <p className="small">{item.excerpt}</p>
                    <span className="muted small">
                      {item.source}
                      {item.page ? ` · 第 ${item.page} 页` : ""}
                    </span>
                  </li>
                ))}
              </ol>
            </Card>
          )}

          {row.has_image && (
            <Card
              title="AI 复核草稿"
              description="用同一张原片跑一次 Agent：每一步调了什么工具、得到什么，都可追溯。草稿不替代你的判断。"
              actions={
                <Button variant="ghost" onClick={runDraft} loading={drafting}>
                  {draft ? "重新生成" : "生成草稿"}
                </Button>
              }
            >
              {draftError && <ErrorBox error={draftError} onRetry={() => void runDraft()} />}
              {!draft && !drafting && (
                <p className="muted">还没有草稿。生成后这里会显示工具轨迹和草稿正文。</p>
              )}
              {draft && (
                <>
                  <div className="row wrap gap">
                    <Pill tone={statusTone(draft.status)}>{draft.status}</Pill>
                    {draft.safe_mode && <Pill tone="warn">安全模式</Pill>}
                    <span className="muted small">{formatMs(draft.latency_ms)}</span>
                    <span className="muted small mono">会话 {draft.session_id}</span>
                  </div>
                  <ol className="timeline">
                    {draft.trajectory.steps.map((step) => (
                      <li className="step" key={step.index}>
                        <span className={step.observation?.ok === false ? "step-dot bad" : "step-dot"}>
                          {step.index + 1}
                        </span>
                        <div className="step-body">
                          <p>
                            <span className="mono small">{step.action.tool ?? step.action.action}</span>
                            {step.observation?.summary ? (
                              <span className="muted small"> · {step.observation.summary}</span>
                            ) : null}
                          </p>
                        </div>
                      </li>
                    ))}
                  </ol>
                  {draft.report ? (
                    <pre className="draft-report">{draft.report}</pre>
                  ) : (
                    <p className="muted small">
                      这次会话没有产出报告（可能被质量闸门或无依据校验拦下）。
                    </p>
                  )}
                </>
              )}
            </Card>
          )}

          <div className="split">
            <Card
              title="你的诊断"
              description={row.doctor ? `上次由 ${row.doctor} 填写` : "填写后患者凭编号可看到状态变化"}
            >
              <div className="stack">
                <div className="field">
                  <span>签名</span>
                  <div className="signed-by">
                    <Pill tone="info">{signer || "未登录"}</Pill>
                    <span className="muted small">以当前登录账号签署，会写入病例记录</span>
                  </div>
                </div>
                <label className="field">
                  <span>诊断意见</span>
                  <textarea
                    rows={4}
                    value={impression || row.doctor_impression}
                    onChange={(event) => setImpression(event.target.value)}
                    placeholder="例如：考虑社区获得性肺炎，右肺上叶实变，建议抗感染治疗后复查。"
                  />
                </label>
                <label className="field">
                  <span>补充说明（可留空）</span>
                  <textarea
                    rows={3}
                    value={note || row.doctor_note}
                    onChange={(event) => setNote(event.target.value)}
                    placeholder="查体、化验、随访建议等"
                  />
                </label>
                <div className="row gap">
                  <Button onClick={save} loading={busy}>
                    保存诊断
                  </Button>
                  {saved && <span className="muted">已保存</span>}
                </div>
              </div>
            </Card>

            <Card title="当前状态">
              <KeyValue
                rows={[
                  ["状态", row.status === "new" ? "待处理" : row.status === "assessed" ? "已诊断" : "已关闭"],
                  ["医生", row.doctor || "—"],
                  ["诊断时间", row.assessed_at ? formatTime(row.assessed_at) : "—"],
                  ["影像质量", analysis.quality.ok ? "可用" : `不可用（${analysis.quality.action}）`],
                  ["AI 草稿会话", row.agent_session_id || "—"],
                ]}
              />
              {row.doctor_impression && (
                <>
                  <h4>已保存的诊断意见</h4>
                  <p className="case-text">{row.doctor_impression}</p>
                </>
              )}
            </Card>
          </div>
        </>
      )}
    </div>
  );
}
