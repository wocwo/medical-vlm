import { useRef, useState } from "react";
import { api, type PreconsultReply } from "../api";
import { Button, Card, ErrorBox, KeyValue, Pill, Spinner, statusTone } from "../components/ui";
import { PageHeader } from "../app/Layout";

interface Turn {
  role: "user" | "assistant";
  content: string;
}

export function Preconsult() {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [draft, setDraft] = useState("");
  const [result, setResult] = useState<PreconsultReply | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);

  const submit = async () => {
    const text = draft.trim();
    if (!text || busy) return;
    const next: Turn[] = [...turns, { role: "user", content: text }];
    setTurns(next);
    setDraft("");
    setBusy(true);
    setError(null);
    try {
      const reply = await api.preconsult(
        next.map((turn) => ({ role: turn.role, content: turn.content })),
      );
      setResult(reply);
      setTurns([...next, { role: "assistant", content: reply.reply }]);
    } catch (exc) {
      setError(exc);
    } finally {
      setBusy(false);
      inputRef.current?.focus();
    }
  };

  const reset = () => {
    setTurns([]);
    setDraft("");
    setResult(null);
    setError(null);
  };

  return (
    <div className="stack">
      <PageHeader
        title="预问诊"
        description="只做症状整理与就医提示，不做诊断；红旗症状会优先分流到急诊建议。"
        actions={<Button variant="ghost" onClick={reset}>清空</Button>}
      />

      <div className="split">
        <Card title="对话" description="回车发送，Shift + 回车换行">
          <div className="chat">
            {turns.length === 0 && (
              <p className="muted">
                例如：胸痛 2 小时，伴出汗；或咳嗽三周，夜里加重。
              </p>
            )}
            {turns.map((turn, index) => (
              <div key={index} className={`bubble ${turn.role}`}>
                {turn.content}
              </div>
            ))}
            {busy && <Spinner label="整理中…" />}
          </div>
          <div className="composer">
            <textarea
              ref={inputRef}
              rows={3}
              value={draft}
              placeholder="描述症状、持续时间、伴随表现…"
              onChange={(event) => setDraft(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter" && !event.shiftKey) {
                  event.preventDefault();
                  void submit();
                }
              }}
            />
            <Button onClick={() => void submit()} loading={busy} disabled={!draft.trim()}>
              发送
            </Button>
          </div>
          {error !== null && <ErrorBox error={error} />}
        </Card>

        <div className="stack">
          {result && (
            <>
              <Card
                title="结构化结果"
                actions={<Pill tone={statusTone(result.route.route)}>{result.route.route}</Pill>}
              >
                <KeyValue
                  rows={[
                    ["主诉", result.structured.chief_complaint ?? "—"],
                    ["症状", (result.structured.symptoms ?? []).join("、") || "—"],
                    ["持续", result.structured.duration ?? "—"],
                    ["缺失信息", (result.structured.missing ?? []).join("、") || "—"],
                    ["安全级别", `${result.safety.level}（${result.route.safety_level}）`],
                  ]}
                />
              </Card>

              {result.red_flags.length > 0 && (
                <Card title="红旗提示" className="danger-card">
                  <ul className="list plain">
                    {result.red_flags.map((flag) => (
                      <li key={flag}>{flag}</li>
                    ))}
                  </ul>
                </Card>
              )}

              <Card title="分流依据">
                <p>{result.route.reason}</p>
                {result.route.signals.length > 0 && (
                  <div className="row gap wrap">
                    {result.route.signals.map((signal) => (
                      <Pill key={signal} tone="info">
                        {signal}
                      </Pill>
                    ))}
                  </div>
                )}
              </Card>
            </>
          )}
          {!result && (
            <Card title="结构化结果">
              <p className="muted">发送一条描述后，这里显示拆解出的症状、时长与缺失信息。</p>
            </Card>
          )}
        </div>
      </div>
    </div>
  );
}
