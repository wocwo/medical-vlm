import { useEffect, useState } from "react";
import { api, type AgentSessionRow, type Trajectory, type TrajectoryStep } from "../api";
import { Button, Card, Empty, ErrorBox, Pill, Spinner, formatMs, statusTone } from "../components/ui";
import { PageHeader } from "../app/Layout";

function StepRow({ step }: { step: TrajectoryStep }) {
  const observation = step.observation;
  const label = step.action.tool ?? step.action.action;
  return (
    <li className="step">
      <div className={`step-dot ${observation?.ok === false ? "bad" : "ok"}`}>{step.index + 1}</div>
      <div className="step-body">
        <div className="row gap wrap">
          <strong className="mono">{label}</strong>
          <Pill tone={observation ? (observation.ok ? "ok" : "bad") : "warn"}>
            {observation ? (observation.ok ? "ok" : observation.error ?? "failed") : "未执行"}
          </Pill>
          {observation && <span className="muted">{formatMs(observation.latency_ms)}</span>}
          {step.confirmed && <Pill tone="info">已确认</Pill>}
          {step.rejected && <Pill tone="bad">已驳回</Pill>}
        </div>
        {step.action.reason && <p className="muted">{step.action.reason}</p>}
        {observation && <p>{observation.summary}</p>}
        {observation && observation.facts.length > 0 && (
          <div className="row gap wrap">
            {observation.facts.map((fact) => (
              <Pill key={fact} tone="info">
                {fact}
              </Pill>
            ))}
          </div>
        )}
      </div>
    </li>
  );
}

export function Agent() {
  const [file, setFile] = useState<File | null>(null);
  const [question, setQuestion] = useState("这张 CT 有没有出血？");
  const [planner, setPlanner] = useState("rule");
  const [trajectory, setTrajectory] = useState<Trajectory | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [sessions, setSessions] = useState<AgentSessionRow[]>([]);

  const loadSessions = () => {
    api
      .agentSessions(12)
      .then((data) => setSessions(data.sessions))
      .catch(() => setSessions([]));
  };

  useEffect(loadSessions, []);

  const run = async () => {
    if (!file || busy) return;
    setBusy(true);
    setError(null);
    try {
      const started = await api.runAgent(file, question, planner);
      setTrajectory(started.trajectory);
      loadSessions();
    } catch (exc) {
      setError(exc);
    } finally {
      setBusy(false);
    }
  };

  const open = async (sessionId: string) => {
    setBusy(true);
    setError(null);
    try {
      const data = await api.agentSession(sessionId);
      setTrajectory(data.trajectory);
    } catch (exc) {
      setError(exc);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="stack">
      <PageHeader
        title="Agent 会话"
        description="Planner 决定下一步调用哪个工具，Runtime 执行并记录；每一步都写进事件流，可离线重放。"
      />

      <div className="split">
        <Card title="发起一次分析">
          <label className="file-pick">
            <input
              type="file"
              accept="image/*"
              onChange={(event) => setFile(event.target.files?.[0] ?? null)}
            />
            <span>{file ? file.name : "选择影像"}</span>
          </label>
          <label className="field">
            <span className="field-label">问题</span>
            <input value={question} onChange={(event) => setQuestion(event.target.value)} />
          </label>
          <div className="row gap">
            <select value={planner} onChange={(event) => setPlanner(event.target.value)}>
              <option value="rule">规则 Planner</option>
              <option value="scripted">脚本 Planner</option>
            </select>
            <Button onClick={() => void run()} loading={busy} disabled={!file}>
              运行
            </Button>
          </div>
          {error !== null && <ErrorBox error={error} onRetry={() => void run()} />}

          <div className="divider" />
          <h3>最近会话</h3>
          {sessions.length === 0 && <Empty title="没有会话" />}
          <ul className="list">
            {sessions.map((row) => (
              <li key={row.session_id}>
                <button className="link mono" onClick={() => void open(row.session_id)}>
                  {row.session_id}
                </button>
                <span className="row gap">
                  <Pill tone={statusTone(row.status)}>{row.status}</Pill>
                  <span className="muted">{row.steps} 步</span>
                </span>
              </li>
            ))}
          </ul>
        </Card>

        <div className="stack">
          {busy && <Spinner label="Agent 运行中…" />}
          {trajectory && (
            <Card
              title={`轨迹 ${trajectory.session_id}`}
              actions={
                <>
                  <Pill tone={statusTone(trajectory.status)}>{trajectory.status}</Pill>
                  <Pill tone={trajectory.ok ? "ok" : "bad"}>
                    {trajectory.ok ? "配对一致" : `${trajectory.problems.length} 个问题`}
                  </Pill>
                </>
              }
            >
              <p className="muted">
                事件 {trajectory.event_count} 条 · 步骤 {trajectory.steps.length} 步
              </p>
              {trajectory.problems.length > 0 && (
                <ul className="list plain warn-text">
                  {trajectory.problems.map((problem) => (
                    <li key={problem}>{problem}</li>
                  ))}
                </ul>
              )}
              <ol className="timeline">
                {trajectory.steps.map((step) => (
                  <StepRow key={step.action_event_id} step={step} />
                ))}
              </ol>
            </Card>
          )}
          {!trajectory && !busy && (
            <Card title="轨迹">
              <p className="muted">跑一张图，或从左侧点一个历史会话查看它的工具序列。</p>
            </Card>
          )}
        </div>
      </div>
    </div>
  );
}
