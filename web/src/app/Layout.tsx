import { useEffect, useState } from "react";
import { NavLink, Outlet } from "react-router-dom";
import { api, type Health } from "../api";
import { useRole } from "./role";

const DOCTOR_NAV = [
  { to: "/", label: "概览", hint: "服务状态与入口", end: true },
  { to: "/cases", label: "患者病例", hint: "按编号看记录与原片" },
  { to: "/preconsult", label: "预问诊", hint: "症状整理与分流" },
  { to: "/assistant", label: "知识助手", hint: "指南原文与引用" },
  { to: "/imaging", label: "影像工具", hint: "质控与 ROI 测量" },
  { to: "/agent", label: "Agent 会话", hint: "工具轨迹与重放" },
  { to: "/reviews", label: "复核队列", hint: "批准 / 驳回草稿" },
];

const PATIENT_NAV = [{ to: "/patient", label: "我的分析", hint: "症状与影像的初步分析", end: true }];

export function Layout() {
  const { role, setRole } = useRole();
  const [health, setHealth] = useState<Health | null>(null);
  const [offline, setOffline] = useState(false);

  useEffect(() => {
    let alive = true;
    const load = async () => {
      try {
        const next = await api.health();
        if (alive) {
          setHealth(next);
          setOffline(false);
        }
      } catch {
        if (alive) setOffline(true);
      }
    };
    void load();
    const timer = window.setInterval(load, 30_000);
    return () => {
      alive = false;
      window.clearInterval(timer);
    };
  }, []);

  const tone = offline ? "bad" : health?.ready ? "ok" : "warn";
  const label = offline ? "服务离线" : health?.ready ? "服务正常" : "模型未就绪";
  const nav = role === "patient" ? PATIENT_NAV : DOCTOR_NAV;

  return (
    <div className={`shell role-${role}`}>
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">M</div>
          <div>
            <strong>MedVLM</strong>
            <span>{role === "patient" ? "患者端 · 就诊说明" : "医生端 · 影像复核工作台"}</span>
          </div>
        </div>

        <div className="role-switch" role="tablist" aria-label="选择使用端">
          <button
            type="button"
            role="tab"
            aria-selected={role === "doctor"}
            className={role === "doctor" ? "active" : ""}
            onClick={() => setRole("doctor")}
          >
            医生端
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={role === "patient"}
            className={role === "patient" ? "active" : ""}
            onClick={() => setRole("patient")}
          >
            患者端
          </button>
        </div>

        <nav>
          {nav.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.end}
              className={({ isActive }) => (isActive ? "nav-item active" : "nav-item")}
            >
              <span className="nav-label">{item.label}</span>
              <span className="nav-hint">{item.hint}</span>
            </NavLink>
          ))}
          {role === "doctor" && (
            <NavLink
              to="/patient"
              className={({ isActive }) => (isActive ? "nav-item subtle active" : "nav-item subtle")}
            >
              <span className="nav-label">患者端预览</span>
              <span className="nav-hint">患者看到的样子</span>
            </NavLink>
          )}
        </nav>

        <div className="sidebar-foot">
          <div className={`health ${tone}`}>
            <span className="dot" />
            <div>
              <strong>{label}</strong>
              <span>
                {health
                  ? `v${health.version} · ${health.model} · 知识库 ${health.knowledge_base?.documents ?? 0} 条`
                  : offline
                    ? "无法连接 /health"
                    : "检测中…"}
              </span>
            </div>
          </div>
          <p className="disclaimer">
            {role === "patient"
              ? "这里给出的是就医提示，不是诊断；有紧急症状请直接去急诊。"
              : "研究原型，不是医疗器械；不用于临床决策。"}
          </p>
        </div>
      </aside>
      <main className="main">
        <Outlet context={{ health }} />
      </main>
    </div>
  );
}

export function PageHeader({
  title,
  description,
  actions,
}: {
  title: string;
  description?: string;
  actions?: React.ReactNode;
}) {
  return (
    <header className="page-head">
      <div>
        <h1>{title}</h1>
        {description && <p>{description}</p>}
      </div>
      {actions && <div className="row gap">{actions}</div>}
    </header>
  );
}
