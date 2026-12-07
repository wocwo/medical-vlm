import { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";
import * as apiClient from "../api";
import type { AuthUser } from "../api";

type Status = "loading" | "anonymous" | "authenticated";

interface AuthContextValue {
  status: Status;
  user: AuthUser | null;
  error: string | null;
  login: (username: string, password: string) => Promise<AuthUser>;
  register: (payload: {
    username: string;
    password: string;
    role: "doctor" | "patient";
    display_name?: string;
    invite_code?: string;
  }) => Promise<void>;
  logout: () => Promise<void>;
}

const AuthContext = createContext<AuthContextValue | null>(null);

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [status, setStatus] = useState<Status>("loading");
  const [user, setUser] = useState<AuthUser | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const token = apiClient.storedToken();
    if (!token) {
      setStatus("anonymous");
      return;
    }
    let alive = true;
    apiClient
      .me()
      .then((reply) => {
        if (!alive) return;
        setUser(reply.user);
        setStatus("authenticated");
      })
      .catch(() => {
        if (!alive) return;
        apiClient.storeToken("");
        setStatus("anonymous");
      });
    return () => {
      alive = false;
    };
  }, []);

  const login = useCallback(async (username: string, password: string) => {
    setError(null);
    const reply = await apiClient.login(username, password);
    apiClient.storeToken(reply.token);
    setUser(reply.user);
    setStatus("authenticated");
    return reply.user;
  }, []);

  const register = useCallback<AuthContextValue["register"]>(async (payload) => {
    setError(null);
    await apiClient.register(payload);
  }, []);

  const logout = useCallback(async () => {
    try {
      await apiClient.logout();
    } catch {
      /* 令牌可能已过期，本地清理即可 */
    }
    apiClient.storeToken("");
    setUser(null);
    setStatus("anonymous");
  }, []);

  const value = useMemo<AuthContextValue>(
    () => ({ status, user, error, login, register, logout }),
    [status, user, error, login, register, logout],
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthContextValue {
  const context = useContext(AuthContext);
  if (!context) throw new Error("useAuth 必须在 AuthProvider 内使用");
  return context;
}
