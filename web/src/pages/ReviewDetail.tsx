import { useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api, type ReviewDetail as Detail } from "../api";
import {
  Button,
  Card,
  Empty,
  ErrorBox,
  Field,
  KeyValue,
  Pill,
  Spinner,
  formatMs,
  formatTime,
  statusTone,
} from "../components/ui";
import { PageHeader } from "../app/Layout";
import { useAuth } from "../app/auth";

export function ReviewDetail() {
  const { reviewId = "" } = useParams();
  const navigate = useNavigate();
  const [detail, setDetail] = useState<Detail | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);
  const { user } = useAuth();
  const [reviewer, setReviewer] = useState(user?.display_name || user?.username || "");
  const [note, setNote] = useState("");
  const [draft, setDraft] = useState("");

  useEffect(() => {
    let alive = true;
    api
      .review(reviewId)
      .then((data) => {
        if (!alive) return;
        setDetail(data);
        setDraft(data.record.report);
      })
      .catch((exc: unknown) => {
        if (alive) setError(exc);
      });
    return () => {
      alive = false;
    };
  }, [reviewId]);

  const decide = async (action: "approve" | "reject") => {
    setBusy(true);
    setError(null);
    try {
      await api.decide(reviewId, {
        action,
        reviewer: reviewer.trim(),
        note,
        edited_report: action === "approve" ? draft : "",
      });
      navigate("/reviews");
    } catch (exc) {
      setError(exc);
    } finally {
      setBusy(false);
    }
  };

  if (error !== null && !detail) {
    return (
      <div className="stack">
        <PageHeader title="复核详情" />
        <ErrorBox error={error} />
        <Link className="btn ghost" to="/reviews">
          返回队列
        </Link>
      </div>
    );
  }

  if (!detail) {
    return (
      <div className="stack">
        <PageHeader title="复核详情" />
        <Spinner label="读取草稿…" />
      </div>
    );
  }

  const { row, record, simulated } = detail;
  const provenance = record.provenance ?? {};
  const checks = record.verification && "checks" in record.verification ? record.verification.checks : [];
  const passed = record.verification && "passed" in record.verification ? record.verification.passed : null;
  const pending = row.status === "awaiting_review";

  return (
    <div className="stack">
      <PageHeader
        title={`复核 · ${row.case_id}`}
        description={`${row.review_id} · ${record.model ?? "未知模型"}`}
        actions={
          <>
            <Pill tone={statusTone(row.status)}>{row.status}</Pill>
            <Link className="btn ghost" to="/reviews">
              返回队列
            </Link>
          </>
        }
      />

      <div className="split wide-left">
        <div className="stack">
          <Card title="影像">
            <img
              className="review-image"
              src={api.reviewImageUrl(row.review_id)}
              alt={record.image_name || "复核影像"}
            />
            <p className="muted">{record.image_name}</p>
          </Card>

          <Card
            title="草稿"
            description={pending ? "可以直接改稿，批准时以改后的版本为准" : "已复核，不可再编辑"}
            actions={passed === false ? <Pill tone="bad">校验未通过</Pill> : null}
          >
            <textarea
              className="report-editor"
              value={draft}
              readOnly={!pending}
              rows={16}
              onChange={(event) => setDraft(event.target.value)}
            />
            <p className="muted">原始草稿 {record.report.length} 字 · 当前 {draft.length} 字</p>
          </Card>

          {pending && (
            <Card title="作出复核决定">
              <div className="grid cols-2">
                <Field label="复核人" hint="默认取登录账号，可改成带职称的写法">
                  <input
                    value={reviewer}
                    placeholder={user?.username || "例如：张医生"}
                    onChange={(event) => setReviewer(event.target.value)}
                  />
                </Field>
                <Field label="备注" hint="可选，会写进事件流">
                  <input
                    value={note}
                    placeholder="例如：补一条随访建议"
                    onChange={(event) => setNote(event.target.value)}
                  />
                </Field>
              </div>
              {error !== null && <ErrorBox error={error} />}
              <div className="row gap">
                <Button onClick={() => void decide("approve")} loading={busy}>
                  批准并保存
                </Button>
                <Button variant="danger" onClick={() => void decide("reject")} loading={busy}>
                  驳回
                </Button>
              </div>
            </Card>
          )}

          {!pending && (
            <Card title="复核结果">
              <KeyValue
                rows={[
                  ["状态", row.status],
                  ["复核人", record.reviewer ?? row.reviewer ?? "—"],
                  ["备注", record.note ?? row.note ?? "—"],
                  ["复核时间", formatTime(record.reviewed_at)],
                ]}
              />
            </Card>
          )}
        </div>

        <div className="stack">
          <Card title="草稿来源" description="这份草稿由哪次运行产生">
            {provenance.session_id ? (
              <KeyValue
                rows={[
                  [
                    "会话",
                    <Link className="mono" to="/agent">
                      {provenance.session_id}
                    </Link>,
                  ],
                  ["Planner", provenance.planner ?? "—"],
                  ["模型", `${provenance.model ?? record.model ?? "—"} · v${provenance.version ?? "?"}`],
                  ["Trace", provenance.trace_path ?? "—"],
                ]}
              />
            ) : (
              <p className="muted">0.19.0 之前的记录没有来源字段。</p>
            )}
            {provenance.steps && provenance.steps.length > 0 && (
              <ol className="list plain steps-small">
                {provenance.steps.map((step) => (
                  <li key={step.step}>
                    <span className="mono">
                      {step.step}. {step.tool ?? step.action}
                    </span>{" "}
                    <Pill tone={step.ok ? "ok" : "bad"}>{step.ok ? "ok" : "fail"}</Pill>
                    <span className="muted"> {step.summary}</span>
                  </li>
                ))}
              </ol>
            )}
          </Card>

          <Card title="校验" description="规则校验器，S1/S2 失败会阻断">
            {passed === null ? (
              <Empty title="没有校验结果" />
            ) : (
              <>
                <p>
                  <Pill tone={passed ? "ok" : "bad"}>{passed ? "通过" : "未通过"}</Pill>{" "}
                  <span className="muted">
                    {checks.filter((check) => check.status === "fail").length} 项失败 / 共 {checks.length} 项
                  </span>
                </p>
                <ul className="list plain">
                  {checks.map((check) => (
                    <li key={check.name} className="row gap wrap">
                      <Pill tone={check.status === "pass" ? "ok" : check.status === "warn" ? "warn" : "bad"}>
                        {check.severity}
                      </Pill>
                      <span className="mono">{check.name}</span>
                      <span className="muted">{check.details.slice(0, 2).join("；")}</span>
                    </li>
                  ))}
                </ul>
              </>
            )}
          </Card>

          <Card title="工具事实" description="报告里数字与结论的依据">
            {(record.facts ?? []).length === 0 && <Empty title="没有事实记录" />}
            <ul className="list plain">
              {(record.facts ?? []).map((fact, index) => (
                <li key={`${fact.key ?? "fact"}-${index}`}>
                  <strong className="mono">{fact.key ?? fact.kind ?? "fact"}</strong>
                  {fact.summary && <p className="muted">{fact.summary}</p>}
                </li>
              ))}
            </ul>
          </Card>

          {simulated && (
            <Card title="DeepSeek 模拟医生短评" description="合成评审，不构成临床验证">
              <pre className="sim-review">{JSON.stringify(simulated, null, 2).slice(0, 1200)}</pre>
            </Card>
          )}

          <Card title="运行信息">
            <KeyValue
              rows={[
                ["创建", formatTime(row.created_at)],
                ["延迟", formatMs(row.latency_ms)],
                ["校验通过", row.verifier_passed === null ? "—" : row.verifier_passed ? "是" : "否"],
                ["safe_mode", row.safe_mode ? "是" : "否"],
                ["分组", row.group_name ?? "—"],
                ["期望动作", row.expected_action ?? "—"],
              ]}
            />
          </Card>
        </div>
      </div>
    </div>
  );
}
