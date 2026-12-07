import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, type ReviewRow } from "../api";
import { Card, Empty, ErrorBox, Pill, Spinner, formatMs, formatTime, statusTone } from "../components/ui";
import { PageHeader } from "../app/Layout";

const FILTERS: Array<{ value: string | undefined; label: string }> = [
  { value: "awaiting_review", label: "待复核" },
  { value: "approved", label: "已通过" },
  { value: "rejected", label: "已驳回" },
  { value: undefined, label: "全部" },
];

export function Reviews() {
  const [status, setStatus] = useState<string | undefined>("awaiting_review");
  const [mine, setMine] = useState(false);
  const [rows, setRows] = useState<ReviewRow[] | null>(null);
  const [stats, setStats] = useState<Record<string, number>>({});
  const [error, setError] = useState<unknown>(null);

  useEffect(() => {
    let alive = true;
    setRows(null);
    api
      .reviews(status, mine)
      .then((data) => {
        if (!alive) return;
        setRows(data.reviews);
        setStats(data.stats);
      })
      .catch((exc: unknown) => {
        if (alive) setError(exc);
      });
    return () => {
      alive = false;
    };
  }, [status, mine]);

  return (
    <div className="stack">
      <PageHeader
        title="复核队列"
        description="医生在这里改稿、批准或驳回；驳回意见会写回 Agent 会话，Planner 下一轮会看到。"
      />

      <div className="row gap wrap">
        {FILTERS.map((filter) => (
          <button
            key={filter.label}
            className={`chip ${status === filter.value ? "active" : ""}`}
            onClick={() => setStatus(filter.value)}
          >
            {filter.label}
          </button>
        ))}
        <button
          className={`chip ${mine ? "active" : ""}`}
          onClick={() => setMine((value) => !value)}
          title="只看自己做出的决定"
        >
          只看我处理的
        </button>
        <span className="muted">
          待 {stats.awaiting_review ?? 0} · 通过 {stats.approved ?? 0} · 驳回 {stats.rejected ?? 0}
        </span>
      </div>

      {error !== null && <ErrorBox error={error} />}
      {rows === null && <Spinner label="读取队列…" />}

      {rows && rows.length === 0 && (
        <Card>
          <Empty
            title={status === "awaiting_review" ? "没有待复核草稿" : "这个状态没有记录"}
            hint="用 CLI 生成草稿时加 --review --review-db 就会进队列。"
          />
        </Card>
      )}

      {rows && rows.length > 0 && (
        <Card padded={false}>
          <table>
            <thead>
              <tr>
                <th>病例</th>
                <th>分组</th>
                <th>模型</th>
                <th>延迟</th>
                <th>复核人</th>
                <th>创建时间</th>
                <th>状态</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <tr key={row.review_id}>
                  <td className="mono">{row.case_id}</td>
                  <td>{row.group_name ?? "—"}</td>
                  <td>{row.model ?? "—"}</td>
                  <td>{formatMs(row.latency_ms)}</td>
                  <td className="muted">{row.reviewer || "—"}</td>
                  <td className="muted">{formatTime(row.created_at)}</td>
                  <td>
                    <Pill tone={statusTone(row.status)}>{row.status}</Pill>
                  </td>
                  <td>
                    <Link className="btn ghost" to={`/reviews/${encodeURIComponent(row.review_id)}`}>
                      打开
                    </Link>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
      )}
    </div>
  );
}
