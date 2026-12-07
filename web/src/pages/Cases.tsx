import { Fragment, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, type CaseRow } from "../api";
import { Button, Card, Empty, ErrorBox, Pill, Spinner, formatTime, statusTone } from "../components/ui";
import { PageHeader } from "../app/Layout";

const FILTERS = [
  { value: "", label: "全部" },
  { value: "new", label: "待处理" },
  { value: "assessed", label: "已诊断" },
  { value: "closed", label: "已关闭" },
];

const SEVERITY_LABEL: Record<string, string> = {
  urgent: "紧急",
  attention: "需关注",
  ok: "常规",
};

type CaseGroup = { key: string; patient_no: string; patient_name: string; rows: CaseRow[] };

function groupCases(rows: CaseRow[]): CaseGroup[] {
  const groups = new Map<string, CaseGroup>();
  for (const row of rows) {
    const key = row.patient_no || row.owner || "unassigned";
    const current = groups.get(key);
    if (current) {
      current.rows.push(row);
      continue;
    }
    groups.set(key, {
      key,
      patient_no: row.patient_no || "",
      patient_name: row.patient_name || "",
      rows: [row],
    });
  }
  return [...groups.values()];
}

export function Cases() {
  const [status, setStatus] = useState("");
  const [cases, setCases] = useState<CaseRow[] | null>(null);
  const [stats, setStats] = useState<Record<string, number>>({});
  const [error, setError] = useState<Error | null>(null);
  const [busy, setBusy] = useState(false);

  const load = async (wanted: string) => {
    setBusy(true);
    setError(null);
    try {
      const body = await api.cases(wanted || undefined);
      setCases(body.cases);
      setStats(body.stats);
    } catch (exc) {
      setError(exc instanceof Error ? exc : new Error(String(exc)));
    } finally {
      setBusy(false);
    }
  };

  const groups = cases ? groupCases(cases) : [];

  useEffect(() => {
    void load(status);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [status]);

  return (
    <div className="stack">
      <PageHeader
        title="患者病例"
        description="患者提交后生成编号；点开编号可以看原文、原片、系统分析，然后写你的诊断意见。"
        actions={
          <Button variant="ghost" onClick={() => void load(status)} loading={busy}>
            刷新
          </Button>
        }
      />

      <div className="row wrap gap">
        {FILTERS.map((item) => (
          <button
            key={item.value}
            type="button"
            className={`chip ${status === item.value ? "active" : ""}`}
            onClick={() => setStatus(item.value)}
          >
            {item.label}
            <span className="chip-count">
              {item.value ? stats[item.value] ?? 0 : stats.total ?? 0}
            </span>
          </button>
        ))}
      </div>

      {error && <ErrorBox error={error} onRetry={() => void load(status)} />}
      {busy && !cases && <Spinner label="正在读取病例…" />}

      <Card padded={false}>
        {cases && cases.length === 0 && (
          <Empty title="这个状态下还没有病例" hint="让患者在患者端提交一次症状或影像。" />
        )}
        {cases && cases.length > 0 && (
          <table className="table">
            <thead>
              <tr>
                <th>编号</th>
                <th>提交时间</th>
                <th>症状摘要</th>
                <th>分级</th>
                <th>影像</th>
                <th>状态</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {groups.map((group) => (
                <Fragment key={group.key}>
                  <tr className="group-row">
                    <td colSpan={7}>
                      <b>{group.patient_no || "未绑定患者号"}</b>
                      {group.patient_name ? <span className="muted"> · {group.patient_name}</span> : null}
                      <span className="muted"> · {group.rows.length} 次就诊</span>
                    </td>
                  </tr>
                  {group.rows.map((row) => (
                <tr key={row.case_id}>
                  <td>
                    <code className="case-id">{row.case_id}</code>
                  </td>
                  <td className="muted">{formatTime(row.created_at)}</td>
                  <td className="cell-clip">{row.text || "（只上传了影像）"}</td>
                  <td>
                    <Pill tone={row.severity === "urgent" ? "bad" : row.severity === "attention" ? "warn" : "ok"}>
                      {SEVERITY_LABEL[row.severity] ?? row.severity}
                    </Pill>
                  </td>
                  <td>{row.has_image ? "有" : "—"}</td>
                  <td>
                    <Pill tone={statusTone(row.status)}>{row.status === "new" ? "待处理" : row.status === "assessed" ? "已诊断" : "已关闭"}</Pill>
                  </td>
                  <td>
                    <Link className="btn ghost small" to={`/cases/${encodeURIComponent(row.case_id)}`}>
                      打开
                    </Link>
                  </td>
                </tr>
                  ))}
                </Fragment>
              ))}
            </tbody>
          </table>
        )}
      </Card>
    </div>
  );
}
