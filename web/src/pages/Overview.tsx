import { useEffect, useState } from "react";
import { Link, useOutletContext } from "react-router-dom";
import { api, type AgentSessionRow, type Health, type ReviewRow } from "../api";
import { Card, Empty, Pill, Spinner, formatMs, statusTone } from "../components/ui";
import { PageHeader } from "../app/Layout";

const ENTRIES = [
  { to: "/preconsult", title: "预问诊", text: "把主诉拆成症状、时长、红旗项，并给出就医建议。" },
  { to: "/assistant", title: "知识助手", text: "只回答知识库里有原文的内容，逐条给出引用。" },
  { to: "/imaging", title: "影像工具", text: "质量闸门与 3×3 ROI 测量，产出可引用的数字。" },
  { to: "/agent", title: "Agent 会话", text: "看 Planner 选了哪些工具、每步观测与耗时。" },
  { to: "/reviews", title: "复核队列", text: "医生视角的批准 / 驳回，驳回意见会回灌给 Agent。" },
];

export function Overview() {
  const { health } = useOutletContext<{ health: Health | null }>();
  const [sessions, setSessions] = useState<AgentSessionRow[] | null>(null);
  const [reviews, setReviews] = useState<ReviewRow[] | null>(null);
  const [stats, setStats] = useState<Record<string, number>>({});
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    Promise.all([api.agentSessions(6), api.reviews()])
      .then(([sessionData, reviewData]) => {
        if (!alive) return;
        setSessions(sessionData.sessions);
        setReviews(reviewData.reviews.slice(0, 6));
        setStats(reviewData.stats);
      })
      .catch((exc: unknown) => {
        if (alive) setError(exc instanceof Error ? exc.message : String(exc));
      });
    return () => {
      alive = false;
    };
  }, []);

  return (
    <div className="stack">
      <PageHeader
        title="工作台概览"
        description="问诊、指南、影像测量、Agent 轨迹与人工复核，走同一条可追溯链路。"
      />

      <div className="grid cols-3">
        <Card title="服务" description="模型与知识库状态">
          {health ? (
            <div className="stat-row">
              <div>
                <span className="stat-num">{health.ready ? "就绪" : "未就绪"}</span>
                <span className="muted">v{health.version}</span>
              </div>
              <div>
                <span className="stat-num">{health.knowledge_base?.documents ?? 0}</span>
                <span className="muted">知识库条目</span>
              </div>
              <div>
                <span className="stat-num">{health.model}</span>
                <span className="muted">当前后端</span>
              </div>
            </div>
          ) : (
            <Spinner label="读取 /health…" />
          )}
        </Card>
        <Card title="复核队列" description="待处理与已处理">
          <div className="stat-row">
            <div>
              <span className="stat-num">{stats.awaiting_review ?? 0}</span>
              <span className="muted">待复核</span>
            </div>
            <div>
              <span className="stat-num">{stats.approved ?? 0}</span>
              <span className="muted">已通过</span>
            </div>
            <div>
              <span className="stat-num">{stats.rejected ?? 0}</span>
              <span className="muted">已驳回</span>
            </div>
          </div>
        </Card>
        <Card title="Agent 会话" description="事件流写入磁盘，可离线重放">
          {sessions ? (
            <div className="stat-row">
              <div>
                <span className="stat-num">{sessions.length}</span>
                <span className="muted">最近会话</span>
              </div>
              <div>
                <span className="stat-num">
                  {sessions.reduce((sum, row) => sum + row.steps, 0)}
                </span>
                <span className="muted">累计步数</span>
              </div>
              <div>
                <span className="stat-num">
                  {sessions.filter((row) => row.status === "refused").length}
                </span>
                <span className="muted">安全拒答</span>
              </div>
            </div>
          ) : (
            <Spinner label="读取会话…" />
          )}
        </Card>
      </div>

      <div className="grid cols-2">
        <Card title="入口" description="按任务分开，不再挤在一页">
          <div className="entry-list">
            {ENTRIES.map((entry) => (
              <Link key={entry.to} to={entry.to} className="entry">
                <strong>{entry.title}</strong>
                <span>{entry.text}</span>
              </Link>
            ))}
          </div>
        </Card>

        <div className="stack">
          <Card
            title="最近会话"
            actions={
              <Link className="btn ghost" to="/agent">
                全部
              </Link>
            }
          >
            {error && <p className="warn-text">{error}</p>}
            {sessions && sessions.length === 0 && <Empty title="还没有会话" hint="去 /agent 跑一张图。" />}
            {sessions && sessions.length > 0 && (
              <ul className="list">
                {sessions.map((row) => (
                  <li key={row.session_id}>
                    <Link to="/agent" className="mono">
                      {row.session_id}
                    </Link>
                    <span className="row gap">
                      <Pill tone={statusTone(row.status)}>{row.status}</Pill>
                      <span className="muted">{row.steps} 步</span>
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </Card>

          <Card
            title="待复核草稿"
            actions={
              <Link className="btn ghost" to="/reviews">
                队列
              </Link>
            }
          >
            {reviews && reviews.length === 0 && <Empty title="队列为空" />}
            {reviews && reviews.length > 0 && (
              <ul className="list">
                {reviews.map((row) => (
                  <li key={row.review_id}>
                    <Link to={`/reviews/${encodeURIComponent(row.review_id)}`} className="mono">
                      {row.case_id}
                    </Link>
                    <span className="row gap">
                      <Pill tone={statusTone(row.status)}>{row.status}</Pill>
                      <span className="muted">{formatMs(row.latency_ms)}</span>
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </Card>
        </div>
      </div>
    </div>
  );
}
