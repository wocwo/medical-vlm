import { useState } from "react";
import { Navigate, useNavigate } from "react-router-dom";
import { useAuth } from "../app/auth";

type Mode = "login" | "register";

const DEMO = [
  { label: "患者演示", username: "patient", password: "patient-demo" },
  { label: "医生演示", username: "doctor", password: "doctor-demo" },
];

export function Login() {
  const { status, user, login, register } = useAuth();
  const navigate = useNavigate();
  const [mode, setMode] = useState<Mode>("login");
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [displayName, setDisplayName] = useState("");
  const [role, setRole] = useState<"patient" | "doctor">("patient");
  const [inviteCode, setInviteCode] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (status === "authenticated" && user) {
    return <Navigate to={user.role === "patient" ? "/patient" : "/"} replace />;
  }

  const submit = async (event: React.FormEvent) => {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      if (mode === "login") {
        const next = await login(username.trim(), password);
        navigate(next.role === "patient" ? "/patient" : "/", { replace: true });
      } else {
        await register({
          username: username.trim(),
          password,
          role,
          display_name: displayName.trim(),
          invite_code: inviteCode.trim(),
        });
        const next = await login(username.trim(), password);
        navigate(next.role === "patient" ? "/patient" : "/", { replace: true });
      }
    } catch (exc) {
      setError(exc instanceof Error ? exc.message : "登录失败，请重试");
    } finally {
      setBusy(false);
    }
  };

  const fillDemo = (demo: (typeof DEMO)[number]) => {
    setMode("login");
    setUsername(demo.username);
    setPassword(demo.password);
  };

  return (
    <div className="login-shell">
      <div className="login-aurora" aria-hidden="true">
        <span className="blob blob-a" />
        <span className="blob blob-b" />
        <span className="blob blob-c" />
        <span className="login-grid" />
      </div>

      <main className="login-card">
        <header className="login-head">
          <div className="login-logo">M</div>
          <div>
            <h1>MedVLM</h1>
            <p>影像分析 · 医生复核 · 同一份可追溯记录</p>
          </div>
        </header>

        <div className="login-tabs" role="tablist">
          <button
            type="button"
            className={mode === "login" ? "active" : ""}
            onClick={() => setMode("login")}
          >
            登录
          </button>
          <button
            type="button"
            className={mode === "register" ? "active" : ""}
            onClick={() => setMode("register")}
          >
            注册
          </button>
        </div>

        <form className="login-form" onSubmit={submit}>
          <label className="login-field">
            <span>账号</span>
            <input
              value={username}
              onChange={(event) => setUsername(event.target.value)}
              autoComplete="username"
              placeholder="patient 或 doctor"
              required
            />
          </label>
          <label className="login-field">
            <span>密码</span>
            <input
              type="password"
              value={password}
              onChange={(event) => setPassword(event.target.value)}
              autoComplete={mode === "login" ? "current-password" : "new-password"}
              placeholder="至少 6 位"
              required
            />
          </label>

          {mode === "register" && (
            <>
              <div className="login-role">
                <button
                  type="button"
                  className={role === "patient" ? "active" : ""}
                  onClick={() => setRole("patient")}
                >
                  我是患者
                </button>
                <button
                  type="button"
                  className={role === "doctor" ? "active" : ""}
                  onClick={() => setRole("doctor")}
                >
                  我是医生
                </button>
              </div>
              <label className="login-field">
                <span>显示名（可选）</span>
                <input
                  value={displayName}
                  onChange={(event) => setDisplayName(event.target.value)}
                  placeholder="会出现在病例签名里"
                />
              </label>
              {role === "doctor" && (
                <label className="login-field">
                  <span>医生邀请码</span>
                  <input
                    value={inviteCode}
                    onChange={(event) => setInviteCode(event.target.value)}
                    placeholder="向管理员索取"
                  />
                </label>
              )}
            </>
          )}

          {error && <div className="login-error">{error}</div>}

          <button className="login-submit" type="submit" disabled={busy}>
            {busy ? "处理中…" : mode === "login" ? "进入工作台" : "创建账号"}
          </button>
        </form>

        <div className="login-demo">
          <span>快速体验</span>
          {DEMO.map((demo) => (
            <button key={demo.username} type="button" onClick={() => fillDemo(demo)}>
              {demo.label}
            </button>
          ))}
        </div>

        <footer className="login-foot">
          研究原型 · 不是医疗器械 · 不用于临床决策
        </footer>
      </main>
    </div>
  );
}
