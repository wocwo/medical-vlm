import { useState } from "react";
import { api, type AssistantReply } from "../api";
import { Button, Card, Empty, ErrorBox, Pill, Spinner } from "../components/ui";
import { PageHeader } from "../app/Layout";

const EXAMPLES = ["肺栓塞怎么诊断", "脑出血的 CT 表现", "肠梗阻的影像征象"];

export function Assistant() {
  const [question, setQuestion] = useState("");
  const [reply, setReply] = useState<AssistantReply | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);

  const ask = async (text: string) => {
    const value = text.trim();
    if (!value || busy) return;
    setBusy(true);
    setError(null);
    try {
      setReply(await api.assistant(value));
    } catch (exc) {
      setError(exc);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="stack">
      <PageHeader
        title="知识助手"
        description="只回答知识库里有原文的内容；回答里的每个 [K#] 都能对到下面的引用条目。"
      />

      <Card title="提问">
        <div className="row gap">
          <input
            className="grow"
            value={question}
            placeholder="例如：肺栓塞的 CTPA 直接征象有哪些？"
            onChange={(event) => setQuestion(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter") void ask(question);
            }}
          />
          <Button onClick={() => void ask(question)} loading={busy} disabled={!question.trim()}>
            检索
          </Button>
        </div>
        <div className="row gap wrap examples">
          {EXAMPLES.map((example) => (
            <button
              key={example}
              className="chip"
              onClick={() => {
                setQuestion(example);
                void ask(example);
              }}
            >
              {example}
            </button>
          ))}
        </div>
      </Card>

      {error !== null && <ErrorBox error={error} onRetry={() => void ask(question)} />}
      {busy && <Spinner label="检索知识库…" />}

      {reply && (
        <div className="stack">
          <Card
            title="回答"
            actions={
              reply.blocked ? (
                <Pill tone="bad">已拦截高危输出</Pill>
              ) : (
                <Pill tone="ok">{reply.citations.length} 条引用</Pill>
              )
            }
          >
            <p className="answer">{reply.answer}</p>
            {reply.safety.flags.length > 0 && (
              <p className="muted">安全标记：{reply.safety.flags.join("、")}</p>
            )}
          </Card>

          <Card title="引用原文">
            {reply.citations.length === 0 && (
              <Empty title="没有可引用的条目" hint="换个问法，或先补充指南到知识库。" />
            )}
            <ol className="citations">
              {reply.citations.map((citation) => (
                <li key={citation.label}>
                  <div className="row gap">
                    <Pill tone="info">[{citation.label}]</Pill>
                    <strong>{citation.title}</strong>
                    <span className="muted">相关度 {citation.score.toFixed(2)}</span>
                  </div>
                  <p>{citation.excerpt}</p>
                  <p className="muted">
                    {citation.source}
                    {citation.page ? ` · 第 ${citation.page} 页` : ""}
                    {citation.version ? ` · ${citation.version}` : ""}
                  </p>
                </li>
              ))}
            </ol>
          </Card>
        </div>
      )}
    </div>
  );
}
