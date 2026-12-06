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
| 复核队列 / 详情 | `GET /api/reviews`、`GET /api/reviews/{id}`、`POST /api/reviews/{id}/decision`、`GET /api/reviews/{id}/image` |

## 后端接口约定

- 错误统一 `{detail: "..."}`，前端 `ApiError` 会把 `detail` 抬成 message。
- 复核决定：`{"action": "approve"|"reject", "reviewer": "...", "note": "...", "edited_report": "..."}`；
  重复决定返回 409，未知 action 返回 400。
- 详情里的 `record.provenance` 就是“草稿从哪来”（会话 id、planner、工具步骤、事实键），0.19.0 之前的记录为空对象。

## 为什么是 HashRouter

单机部署下服务端只托管静态文件，`/app/#/agent` 不会打到后端；换成 BrowserRouter 就要为前端路由加 catch-all，
与“旧页面保留、根路径不动”的约束冲突。

## 构建注意

- pnpm 11 默认拦截依赖构建脚本。若报 `Cannot find package 'rollup'`，用 `pnpm install --node-linker=hoisted`。
- Windows 沙箱里 `vite build` 可能因 esbuild 子进程管道报 `spawn EPERM`，需要一次不受限的执行。
- `web/dist` 在 `.gitignore` 里，不入库。
