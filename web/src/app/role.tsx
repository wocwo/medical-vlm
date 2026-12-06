import { createContext, useContext, useEffect, useMemo, useState } from "react";

/** 医院场景下两个入口共用一套服务端事实，但界面与话术必须分开。 */
export type Role = "doctor" | "patient";

const STORAGE_KEY = "medvlm.role";

interface RoleContextValue {
  role: Role;
  setRole: (role: Role) => void;
}

const RoleContext = createContext<RoleContextValue>({
  role: "doctor",
  setRole: () => undefined,
});

export function RoleProvider({ children }: { children: React.ReactNode }) {
  const [role, setRole] = useState<Role>(() => {
    const saved = window.localStorage.getItem(STORAGE_KEY);
    return saved === "patient" ? "patient" : "doctor";
  });

  useEffect(() => {
    window.localStorage.setItem(STORAGE_KEY, role);
    document.documentElement.dataset.role = role;
  }, [role]);

  const value = useMemo(() => ({ role, setRole }), [role]);
  return <RoleContext.Provider value={value}>{children}</RoleContext.Provider>;
}

export function useRole(): RoleContextValue {
  return useContext(RoleContext);
}
