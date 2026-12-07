import { useEffect, useState } from "react";
import { NavLink, Outlet, useNavigate } from "react-router-dom";
import { api, type Health } from "../api";
import { useAuth } from "./auth";

const DOCTOR_NAV = [
  { to: "/", label: "工作台", hint: "待处理病例与队列", end: true },
  { to: "/cases", label: "患者病例", hint: "按编号接诊、写诊断" },
  { to: "/reviews", label: "复核队列", hint: "批准 / 驳回 AI 草稿" },
];

const PATIENT_NAV = [
  { to: "/patient", label: "我的分析", hint: "症状或影像的初步方向", end: true },
  { to: "/preconsult", label: "预问诊", hint: "把主诉理清、看要不要就医" },
  { to: "/assistant", label: "知识助手", hint: "指南原文怎么说" },
];

export function Layout() {
  const { user, logout } = useAuth();
  const navigate = useNavigate();
  const [health, setHealth] = useState<Health | null>(null);
  const [offline, setOffline] = useState(false);

  const role = user?.role ?? "patient";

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
  const who = user?.display_name || user?.username || "";

  const signOut = async () => {
    await logout();
    navigate("/login", { replace: true });
  };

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
        </nav>

        <div className="sidebar-foot">
          <div className="account">
            <div className="account-who">
              <strong>{who}</strong>
              <span>{role === "doctor" ? "医生账号" : "患者账号"}</span>
            </div>
            <button type="button" className="btn small ghost" onClick={() => void signOut()}>
              退出登录
            </button>
          </div>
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
