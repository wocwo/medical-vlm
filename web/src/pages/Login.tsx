import { useState } from "react";
import { Navigate, useNavigate } from "react-router-dom";
import { Button, Card, Field } from "../components/ui";
import { useAuth } from "../app/auth";

type Mode = "login" | "register";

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
      setError(exc instanceof Error ? exc.message : "登录失败");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="login-page">
      <div className="login-brand">
        <div className="brand-mark">M</div>
        <div>
          <strong>MedVLM</strong>
          <span>医学影像分析与复核</span>
        </div>
      </div>

      <Card
        title={mode === "login" ? "登录" : "注册"}
        description={
          mode === "login"
            ? "患者看自己的分析记录，医生按编号接诊。"
            : "患者可直接注册；医生注册需要机构邀请码。"
        }
      >
        <form onSubmit={submit} className="stack">
          <Field label="用户名">
            <input
              className="input"
              value={username}
              onChange={(event) => setUsername(event.target.value)}
              autoComplete="username"
              required
            />
          </Field>
          <Field label="密码">
            <input
              className="input"
              type="password"
              value={password}
              onChange={(event) => setPassword(event.target.value)}
              autoComplete={mode === "login" ? "current-password" : "new-password"}
              minLength={6}
              required
            />
          </Field>

          {mode === "register" && (
            <>
              <Field label="显示名">
                <input
                  className="input"
                  value={displayName}
                  onChange={(event) => setDisplayName(event.target.value)}
                  placeholder="例如 张医生 / 李女士"
                />
              </Field>
              <Field label="身份">
                <div className="segmented">
                  <button
                    type="button"
                    className={role === "patient" ? "active" : ""}
                    onClick={() => setRole("patient")}
                  >
                    患者
                  </button>
                  <button
                    type="button"
                    className={role === "doctor" ? "active" : ""}
                    onClick={() => setRole("doctor")}
                  >
                    医生
                  </button>
                </div>
              </Field>
              {role === "doctor" && (
                <Field label="医生邀请码" hint="由科室管理员发放">
                  <input
                    className="input"
                    value={inviteCode}
                    onChange={(event) => setInviteCode(event.target.value)}
                    required
                  />
                </Field>
              )}
            </>
          )}

          {error && <div className="error">{error}</div>}

          <Button type="submit" loading={busy}>
            {mode === "login" ? "登录" : "注册并登录"}
          </Button>
        </form>

        <div className="login-switch">
          {mode === "login" ? (
            <button type="button" className="link" onClick={() => setMode("register")}>
              没有账号？去注册
            </button>
          ) : (
            <button type="button" className="link" onClick={() => setMode("login")}>
              已有账号？去登录
            </button>
          )}
        </div>

        {mode === "login" && (
          <div className="demo-accounts">
            <span className="muted">演示账号</span>
            <button
              type="button"
              className="link"
              onClick={() => {
                setUsername("patient");
                setPassword("patient-demo");
              }}
            >
              患者 patient / patient-demo
            </button>
            <button
              type="button"
              className="link"
              onClick={() => {
                setUsername("doctor");
                setPassword("doctor-demo");
              }}
            >
              医生 doctor / doctor-demo
            </button>
          </div>
        )}
      </Card>

      <p className="disclaimer login-foot">研究原型，不是医疗器械；影像与记录仅用于演示。</p>
    </div>
  );
}
