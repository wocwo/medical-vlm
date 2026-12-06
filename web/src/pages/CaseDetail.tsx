import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api, type CaseDetail as CaseDetailBody } from "../api";
import { Button, Card, ErrorBox, KeyValue, Pill, Spinner, formatTime, statusTone } from "../components/ui";
import { PageHeader } from "../app/Layout";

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

  const [doctor, setDoctor] = useState("");
  const [impression, setImpression] = useState("");
  const [note, setNote] = useState("");
  const [saved, setSaved] = useState(false);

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

  const save = async () => {
    if (!doctor.trim()) {
      setError(new Error("请填写医生姓名或工号。"));
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const result = await api.assessCase(caseId, {
        doctor: doctor.trim(),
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

          <div className="split">
            <Card title="你的诊断" description={row.doctor ? `上次由 ${row.doctor} 填写` : "填写后患者凭编号可看到状态变化"}>
              <div className="stack">
                <label className="field">
                  <span>医生姓名 / 工号</span>
                  <input
                    className="input"
                    value={doctor || row.doctor}
                    onChange={(event) => setDoctor(event.target.value)}
                    placeholder="例如 dr-li"
                  />
                </label>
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
