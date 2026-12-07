# Web 工作台（/app）

Vite + React + TypeScript 的单页应用，源码在仓库根 `web/`，构建产物 `web/dist` 由服务端挂到 `/app`。

## 结构

```
web/
├── index.html
├── package.json
├── tsconfig.json
├── vite.config.ts          # base: /app/，dev 代理 /clinic /api /health → 8080
├── pnpm-workspace.yaml
└── src/
    ├── main.tsx
    ├── App.tsx             # HashRouter
    ├── api.ts              # 所有请求与类型
    ├── styles.css          # 设计令牌 + 组件样式
    ├── app/Layout.tsx      # 侧栏、导航、健康灯
    ├── components/ui.tsx   # Card/Button/Pill/Spinner/ErrorBox/Empty/KeyValue/Meter
    └── pages/              # Overview / Preconsult / Assistant / Imaging / Agent / Reviews / ReviewDetail
```

## 运行

```bash
cd web && pnpm install && pnpm build      # 生产构建
cd web && pnpm dev                        # 开发（5173，代理到 8080）
python -m medvlm serve --mock --port 8080 # 打开 http://localhost:8080/app/
```

`web/dist` 不存在时服务端不挂 `/app`，旧页面不受影响。

## 页面与接口的对应

| 页面 | 调用 |
| --- | --- |
| 概览 | `GET /health`、`GET /api/reviews?limit=`、`GET /clinic/agent/sessions` |
| 预问诊 | `POST /clinic/preconsult` |
| 知识助手 | `POST /clinic/assistant` |
| 影像工具 | `POST /clinic/imaging`（multipart） |
| Agent 会话 | `POST /clinic/agent` + `GET /clinic/agent/sessions/{id}` |
| 患者端 | `POST /clinic/patient/explain`（multipart，file 可选） |
| 复核队列 / 详情 | `GET /api/reviews`、`GET /api/reviews/{id}`、`POST /api/reviews/{id}/decision`、`GET /api/reviews/{id}/image` |

## 后端接口约定

- 错误统一 `{detail: "..."}`，前端 `ApiError` 会把 `detail` 抬成 message。
- 复核决定：`{"action": "approve"|"reject", "reviewer": "...", "note": "...", "edited_report": "..."}`；
  重复决定返回 409，未知 action 返回 400。
- 详情里的 `record.provenance` 就是“草稿从哪来”（会话 id、planner、工具步骤、事实键），0.19.0 之前的记录为空对象。

## 医生端与患者端

侧栏顶部有角色切换，状态存在 `localStorage`：

- `doctor`：六个页面全开，外加一个「患者端预览」入口。
- `patient`：只剩「就诊说明」（`/patient`）；访问医生页面会被 `<DoctorOnly>` 重定向回患者端。

患者端只调用 `POST /clinic/patient/explain`，拿到的是 `severity / what_we_saw / next_steps / red_flags /
quality / not_diagnosis / disclaimer`。这段文字由 `src/medvlm/patient.py` 的确定性规则生成，不走模型，
也不展示 HU 数值、ROI 表格或指南引用——患者需要的是“能不能用、看到什么、下一步找谁”。

这一层是**界面分层**，不是权限系统：真正的 RBAC（患者只能看自己的会话、医生才有队列权限）属于试点部署，
见 README 路线图第 8 条。

## 为什么是 HashRouter

单机部署下服务端只托管静态文件，`/app/#/agent` 不会打到后端；换成 BrowserRouter 就要为前端路由加 catch-all，
与“旧页面保留、根路径不动”的约束冲突。

## 构建注意

- pnpm 11 默认拦截依赖构建脚本。若报 `Cannot find package 'rollup'`，用 `pnpm install --node-linker=hoisted`。
- Windows 沙箱里 `vite build` 可能因 esbuild 子进程管道报 `spawn EPERM`，需要一次不受限的执行。
- `web/dist` 在 `.gitignore` 里，不入库。

## 登录与角色（0.31.0）

- 入口 `/login`：登录 / 注册两个页签，患者与医生是两种账号；医生注册要邀请码。
- 登录后按 `user.role` 选导航：患者只有「我的分析」，医生是「工作台 / 患者病例 / 复核队列」。
- 侧栏底部显示当前账号与「退出登录」；令牌失效时前端自动回到 `/login`。
- 患者端的「我的记录」来自 `GET /clinic/patient/cases`（只返回本人），点编号重新打开分析。
- 患者原片走 `GET /clinic/patient/cases/{id}/image`，医生原片仍走 `/api/cases/{id}/image`，两条路径分别校验归属与角色。

## 身份落到动作（0.32.0）

- 病例详情：诊断表单只有「诊断意见 / 备注」，签名取登录账号（`useAuth()` 的 `display_name || username`），保存时不再传 `doctor`，由服务端落库。
- 复核队列：新增「只看我处理的」chip，请求带 `?mine=1`；表格新增「复核人」列。
- 复核详情：`reviewer` 输入框默认填当前账号，可改成带职称写法；留空时服务端用账号名。

## 医生端工作流（0.30.0）

医生端导航只有三项：**工作台 / 患者病例 / 复核队列**。原来的“知识助手、影像工具、Agent 会话”
不再单独成页，而是病例详情里的三块证据：

| 块 | 数据来源 | 作用 |
|---|---|---|
| 影像与测量 | `GET /api/cases/{id}/measurements` | 质控结论 + 9 个 ROI 的 HU 与高密度面积 |
| 相关指南 | `POST /clinic/assistant`（用病例原文） | 最多 3 条带页码的引用，无命中则隐藏 |
| AI 复核草稿 | `POST /api/cases/{id}/draft` | 跑一次 Agent 会话，返回轨迹、草稿与校验结果 |

草稿的会话 id 会写回病例（`agent_session_id`），可用
`python -m medvlm agent replay --session <id> --events data/workflow/agent_sessions` 重放。

## 患者病例（0.29.0）

- 患者端 `/patient`：填症状、可选上传影像 → 得到病例编号 + 分析（方向、依据、影像所见、测量明细、下一步）。编号可以随时重新打开。
- 医生端 `/cases`：按状态筛选（待处理/已诊断/已关闭），列表显示编号、时间、症状摘要、分级、是否有影像。
- 医生端 `/cases/:caseId`：患者原文 + 原片 + 系统分析 + 「你的诊断」表单；保存后状态变为 `assessed`，患者重新打开编号能看到已接诊。
- 数据落在 `data/workflow/patient_cases.sqlite` 与 `data/workflow/patient_cases/{case_id}/image.png`，和复核台同一个工作目录。
