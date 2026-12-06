import { useState } from "react";
import { api, type PatientExplanation } from "../api";
import { Button, Card, ErrorBox, Pill, Spinner } from "../components/ui";
import { PageHeader } from "../app/Layout";

const SEVERITY = {
  urgent: { tone: "bad" as const, title: "需要马上就医", hint: "请不要等线上说明，先处理症状。" },
  attention: { tone: "warn" as const, title: "建议尽快找医生看", hint: "带上原片和这份说明去门诊。" },
  ok: { tone: "ok" as const, title: "暂时没有看到需要紧急处理的信息", hint: "仍要按医生安排复诊。" },
};

export function Patient() {
  const [file, setFile] = useState<File | null>(null);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<Error | null>(null);
  const [result, setResult] = useState<PatientExplanation | null>(null);

  const submit = async () => {
    if (!file && !text.trim()) {
      setError(new Error("请上传影像，或用一句话描述您的症状。"));
      return;
    }
    setBusy(true);
    setError(null);
    try {
      setResult(await api.explainForPatient({ file, text }));
    } catch (exc) {
      setError(exc instanceof Error ? exc : new Error(String(exc)));
    } finally {
      setBusy(false);
    }
  };

  const banner = result ? SEVERITY[result.severity] : null;

  return (
    <div className="stack">
      <PageHeader
        title="看懂您的影像和症状"
        description="上传检查影像，或用一句话描述不适。系统会告诉您片子能不能用、看到了什么、下一步该找谁——但不会给您下诊断。"
      />

      <div className="split patient-split">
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
              <span>哪里不舒服？多久了？</span>
              <textarea
                rows={4}
                value={text}
                placeholder="例如：咳嗽两周，晚上更明显，没有发热，上周拍过 CT。"
                onChange={(event) => setText(event.target.value)}
              />
            </label>
            <Button onClick={submit} loading={busy}>
              查看说明
            </Button>
            {error && <ErrorBox error={error} />}
            {busy && <Spinner label="正在读图和整理…" />}
          </div>
        </Card>

        <div className="stack">
          {result && banner && (
            <div className={`patient-banner ${result.severity}`}>
              <Pill tone={banner.tone}>{banner.title}</Pill>
              <p>{result.summary}</p>
              <span className="muted">{banner.hint}</span>
            </div>
          )}

          {result && (
            <>
              <Card title="系统看到了什么" description="只复述能从这张图里测到的内容。">
                <ul className="plain-list">
                  {result.what_we_saw.map((line) => (
                    <li key={line}>{line}</li>
                  ))}
                </ul>
              </Card>

              <Card title="建议下一步">
                <ol className="plain-list ordered">
                  {result.next_steps.map((step) => (
                    <li key={step}>{step}</li>
                  ))}
                </ol>
              </Card>

              {result.red_flags.length > 0 && (
                <Card title="需要立刻处理的信号">
                  <div className="row wrap gap">
                    {result.red_flags.map((flag) => (
                      <Pill key={flag} tone="bad">
                        {flag}
                      </Pill>
                    ))}
                  </div>
                </Card>
              )}

              <p className="patient-disclaimer">{result.disclaimer}</p>
            </>
          )}

          {!result && (
            <Card title="为什么这里不给诊断" description="这是和医院合作的前提。">
              <ul className="plain-list">
                <li>片子上的密度变化有很多原因，单看一张图无法区分炎症、瘢痕、钙化还是其他问题。</li>
                <li>医生需要结合您的症状、化验、既往片子一起判断，这些信息系统拿不到。</li>
                <li>所以这里只做两件事：告诉您片子能不能用，以及下一步该找谁。</li>
              </ul>
            </Card>
          )}
        </div>
      </div>
    </div>
  );
}
