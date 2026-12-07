import { useEffect, useState } from "react";
import { api, type CaseDetail, type CaseRow } from "../api";
import { Button, Card, ErrorBox, Pill, Spinner } from "../components/ui";
import { PageHeader } from "../app/Layout";
import { useAuth } from "../app/auth";

const SEVERITY = {
  urgent: { tone: "bad" as const, title: "需要马上就医", hint: "请先处理症状，不要等线上回复。" },
  attention: { tone: "warn" as const, title: "建议尽快找医生看", hint: "带上原片和下面的编号去门诊。" },
  ok: { tone: "ok" as const, title: "暂时没有看到需要紧急处理的信息", hint: "仍要按医生安排复诊。" },
};

const CONFIDENCE_TONE: Record<string, "ok" | "warn" | "bad" | "info"> = {
  高: "bad",
  中: "warn",
  低: "info",
};

export function Patient() {
  const { user } = useAuth();
  const [file, setFile] = useState<File | null>(null);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<Error | null>(null);
  const [result, setResult] = useState<CaseDetail | null>(null);
  const [lookup, setLookup] = useState("");
  const [mine, setMine] = useState<CaseRow[]>([]);

  const submit = async () => {
    if (!file && !text.trim()) {
      setError(new Error("请上传影像，或用一句话描述您的症状。"));
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const reply = await api.submitCase({ file, text });
      setResult(reply);
      setMine((rows) => [reply.case, ...rows]);
    } catch (exc) {
      setError(exc instanceof Error ? exc : new Error(String(exc)));
    } finally {
      setBusy(false);
    }
  };

  const openExisting = async () => {
    const caseId = lookup.trim();
    if (!caseId) return;
    setBusy(true);
    setError(null);
    try {
      setResult(await api.patientCase(caseId, true));
    } catch (exc) {
      setError(exc instanceof Error ? exc : new Error(String(exc)));
    } finally {
      setBusy(false);
    }
  };

  const caseRow = result?.case ?? null;
  const analysis = result?.analysis ?? null;
  const banner = caseRow ? SEVERITY[caseRow.severity] : null;

  useEffect(() => {
    let alive = true;
    api
      .myCases()
      .then((reply) => {
        if (alive) setMine(reply.cases);
      })
      .catch(() => {
        /* 未登录或旧数据时静默，页面主体仍可用 */
      });
    return () => {
      alive = false;
    };
  }, []);

  return (
    <div className="stack">
      <PageHeader
        title="输入症状或上传影像，先看一份分析"
        description="系统会给出：可能的几个方向、每个方向的依据、下一步怎么做，以及一个病例编号——医生凭编号能直接调出这次记录和原片。"
      />

      {user?.patient_no ? (
        <div className="patient-no">
          <span>患者号</span>
          <b>{user.patient_no}</b>
          <span className="muted">医生按这个号能查到你的全部记录</span>
        </div>
      ) : null}

      <div className="split patient-split">
        <div className="stack">
          <Card title="开始" description="影像可选；只描述症状也可以。">
            <div className="stack">
              <label className="dropzone patient-drop">
                <input
                  type="file"
                  accept="image/*"
                  hidden
                  onChange={(event) => setFile(event.target.files?.[0] ?? null)}
                />
                <strong>{file ? file.name : "上传检查影像（CT / X 光 / 报告拍照）"}</strong>
                <span className="muted">{file ? "点击可更换" : "没有影像也可以，直接写症状"}</span>
              </label>
              <label className="field">
                <span>哪里不舒服？多久了？有没有发热、气短、咯血？</span>
                <textarea
                  rows={5}
                  value={text}
                  placeholder="例如：咳嗽咳痰伴发热三天，体温 38.5 度，走快一点会气短。"
                  onChange={(event) => setText(event.target.value)}
                />
              </label>
              <Button onClick={submit} loading={busy}>
                获取分析
              </Button>
              {error && <ErrorBox error={error} />}
              {busy && <Spinner label="正在读图、对照症状…" />}
            </div>
          </Card>

          <Card title="已经有编号？" description="输入医生给您的编号，可以重新打开这份记录。">
            <div className="row gap">
              <input
                className="input mono"
                placeholder="例如 P-20261207-4A6F"
                value={lookup}
                onChange={(event) => setLookup(event.target.value)}
              />
              <Button variant="ghost" onClick={openExisting} loading={busy}>
                打开
              </Button>
            </div>
          </Card>

          {mine.length > 0 && (
            <Card title="我的记录" description="用现在这个账号提交过的分析，点编号可以重新打开。">
              <ul className="case-list">
                {mine.map((row) => (
                  <li key={row.case_id}>
                    <button
                      type="button"
                      className="case-list-item"
                      onClick={async () => {
                        setLookup(row.case_id);
                        setBusy(true);
                        setError(null);
                        try {
                          setResult(await api.patientCase(row.case_id, true));
                        } catch (exc) {
                          setError(exc instanceof Error ? exc : new Error(String(exc)));
                        } finally {
                          setBusy(false);
                        }
                      }}
                    >
                      <span className="mono small">{row.case_id}</span>
                      <span className="case-list-text">{row.summary || row.text}</span>
                      <Pill tone={row.severity === "urgent" ? "bad" : row.severity === "attention" ? "warn" : "ok"}>
                        {row.severity === "urgent" ? "急" : row.severity === "attention" ? "待看" : "常规"}
                      </Pill>
                    </button>
                  </li>
                ))}
              </ul>
            </Card>
          )}
        </div>

        <div className="stack">
          {caseRow && banner && (
            <div className={`patient-banner ${caseRow.severity}`}>
              <Pill tone={banner.tone}>{banner.title}</Pill>
              <p>{analysis?.summary}</p>
              <div className="case-id-row">
                <span className="muted">病例编号</span>
                <code className="case-id">{caseRow.case_id}</code>
              </div>
              <span className="muted">{banner.hint}</span>
            </div>
          )}

          {result?.plain && (
            <Card title="换个说法" description="同一份依据，换成更容易读的说法；判断仍以医生看到的版本为准。">
              <p>{result.plain.summary}</p>
              {result.plain.directions.length > 0 && (
                <ul className="plain-list">
                  {result.plain.directions.map((line) => (
                    <li key={line}>{line}</li>
                  ))}
                </ul>
              )}
              {result.plain.next_steps.length > 0 && (
                <div className="stack tight">
                  <span className="muted small">接下来</span>
                  <ul className="plain-list">
                    {result.plain.next_steps.map((line) => (
                      <li key={line}>{line}</li>
                    ))}
                  </ul>
                </div>
              )}
              <span className="muted small">由 {result.plain.model} 改写，未新增结论。</span>
            </Card>
          )}

          {analysis && caseRow && (
            <>
              <Card
                title="系统分析出的方向"
                description="这是分诊提示，不是诊断；每一条都列了依据，医生会逐条核对。"
              >
                {analysis.impressions.length === 0 ? (
                  <p className="muted">现有描述没有指向特定方向，按常规复诊即可。</p>
                ) : (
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
              </Card>

              <Card title="影像上看到的" description="只写能从这张图测到的内容，不做推断。">
                <ul className="plain-list">
                  {analysis.findings.map((line) => (
                    <li key={line}>{line}</li>
                  ))}
                </ul>
                {analysis.technical.length > 0 && (
                  <details className="technical">
                    <summary>测量明细（给医生看）</summary>
                    <ul className="plain-list mono small">
                      {analysis.technical.map((line) => (
                        <li key={line}>{line}</li>
                      ))}
                    </ul>
                  </details>
                )}
              </Card>

              <Card title="建议下一步">
                <ol className="plain-list ordered">
                  {analysis.next_steps.map((step) => (
                    <li key={step}>{step}</li>
                  ))}
                </ol>
              </Card>

              {analysis.red_flags.length > 0 && (
                <Card title="需要立刻处理的信号">
                  <div className="row wrap gap">
                    {analysis.red_flags.map((flag) => (
                      <Pill key={flag} tone="bad">
                        {flag}
                      </Pill>
                    ))}
                  </div>
                </Card>
              )}

              <p className="patient-disclaimer">{analysis.disclaimer}</p>
            </>
          )}

          {!result && (
            <Card title="为什么这里能分析、但不能确诊" description="这是和医院合作的前提。">
              <ul className="plain-list">
                <li>系统能做的：把症状归到几个常见方向，把片子里测到的密度变化翻译成看得懂的话。</li>
                <li>系统不能做的：区分炎症、瘢痕、钙化还是其他病变——这需要医生结合病史、化验和既往片子。</li>
                <li>所以每份分析都带编号，医生打开编号就能看到您填的原文、原片和测量数据。</li>
              </ul>
            </Card>
          )}
        </div>
      </div>
    </div>
  );
}
