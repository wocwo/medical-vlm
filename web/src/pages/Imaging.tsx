import { useState } from "react";
import { api, type ImagingReply } from "../api";
import { Button, Card, ErrorBox, KeyValue, Pill, Spinner } from "../components/ui";
import { PageHeader } from "../app/Layout";

export function Imaging() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [tool, setTool] = useState("quality");
  const [result, setResult] = useState<ImagingReply | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);

  const pick = (next: File | null) => {
    setFile(next);
    setResult(null);
    setError(null);
    if (preview) URL.revokeObjectURL(preview);
    setPreview(next ? URL.createObjectURL(next) : null);
  };

  const run = async () => {
    if (!file || busy) return;
    setBusy(true);
    setError(null);
    try {
      setResult(await api.imaging(file, tool));
    } catch (exc) {
      setError(exc);
    } finally {
      setBusy(false);
    }
  };

  const rois = result?.tool.rois ?? [];
  const hot = rois.filter((roi) => roi.high_area_mm2 > 0);

  return (
    <div className="stack">
      <PageHeader
        title="影像工具：质控与测量"
        description="这一步不是“看病”，而是判断片子能不能用、把区域量成数字；诊断文字由下一步的 Agent 生成。"
      />

      <div className="notice">
        <strong>这里做的是两件很具体的事</strong>
        <ul>
          <li>
            <b>质量检查</b>：用亮度、对比度、边缘密度和环状伪影判断这张图能不能判读；不合格会直接拒绝，不给结论。
          </li>
          <li>
            <b>ROI 测量</b>：把影像切成 3×3，逐格算平均 / 95 分位 / 最大 HU 和高密度面积——这些数字是后面报告里唯一允许引用的数值。
          </li>
        </ul>
        <p className="muted">
          想看“这张片子提示什么”，请到「Agent 会话」上传同一张图：它会先跑这两个工具，再检索指南、做安全检查，
          最后生成一份带校验的报告草稿。
        </p>
      </div>

      <div className="split">
        <Card title="上传与参数">
          <div
            className="dropzone"
            onDragOver={(event) => event.preventDefault()}
            onDrop={(event) => {
              event.preventDefault();
              const dropped = event.dataTransfer.files[0];
              if (dropped) pick(dropped);
            }}
          >
            {preview ? (
              <img src={preview} alt="待测影像" />
            ) : (
              <p className="muted">把 CT/MRI 图片拖到这里，或点击选择文件</p>
            )}
            <input
              type="file"
              accept="image/*"
              onChange={(event) => pick(event.target.files?.[0] ?? null)}
            />
          </div>
          <div className="row gap">
            <select value={tool} onChange={(event) => setTool(event.target.value)}>
              <option value="quality">质量检查</option>
              <option value="measure_grid">3×3 ROI 测量</option>
            </select>
            <Button onClick={() => void run()} loading={busy} disabled={!file}>
              运行
            </Button>
          </div>
          {file && <p className="muted">{file.name} · {(file.size / 1024).toFixed(0)} KB</p>}
          {error !== null && <ErrorBox error={error} onRetry={() => void run()} />}
        </Card>

        <div className="stack">
          {busy && <Spinner label="运行工具…" />}
          {result && (
            <>
              <Card
                title="结论"
                actions={
                  <Pill tone={result.tool.ok ? "ok" : "bad"}>
                    {result.tool.ok ? "可用" : "被闸门拦截"}
                  </Pill>
                }
              >
                <p className="muted">{result.tool.source ?? result.tool.name}</p>
                {result.tool.reasons && result.tool.reasons.length > 0 && (
                  <ul className="list plain">
                    {result.tool.reasons.map((reason) => (
                      <li key={reason}>{reason}</li>
                    ))}
                  </ul>
                )}
                {result.tool.grounded && (
                  <KeyValue
                    rows={[
                      ["最高 CT 值", `${result.tool.grounded.max_hu.toFixed(1)} HU`],
                      ["存在高密度", result.tool.grounded.high_density ? "是" : "否"],
                      ["高密度 ROI", `${hot.length} 个`],
                    ]}
                  />
                )}
              </Card>

              {rois.length > 0 && (
                <Card title="ROI 明细" padded={false}>
                  <table>
                    <thead>
                      <tr>
                        <th>ROI</th>
                        <th>均值</th>
                        <th>P95</th>
                        <th>最大</th>
                        <th>高密度面积</th>
                      </tr>
                    </thead>
                    <tbody>
                      {rois.map((roi) => (
                        <tr key={roi.roi} className={roi.high_area_mm2 > 0 ? "row-hot" : ""}>
                          <td className="mono">{roi.roi}</td>
                          <td>{roi.mean_hu.toFixed(1)}</td>
                          <td>{roi.p95_hu.toFixed(1)}</td>
                          <td>{roi.max_hu.toFixed(1)}</td>
                          <td>{roi.high_area_mm2.toFixed(1)} mm²</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </Card>
              )}
            </>
          )}
          {!result && !busy && (
            <Card title="说明">
              <p className="muted">
                质量检查会拦住全黑、全灰或对比度极低的图；测量结果里的 HU 值会进入报告的被引用事实。
              </p>
            </Card>
          )}
        </div>
      </div>
    </div>
  );
}
