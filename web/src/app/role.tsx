import { createContext, useContext, useEffect, useMemo, useState } from "react";

/** 医院场景下两个入口共用一套服务端事实，但界面与话术必须分开。 */
export type Role = "doctor" | "patient";

const STORAGE_KEY = "medvlm.role";

interface RoleContextValue {
  role: Role;
  setRole: (role: Role) => void;
}

const RoleContext = createContext<RoleContextValue>({
  role: "patient",
  setRole: () => undefined,
});

export function RoleProvider({ children }: { children: React.ReactNode }) {
  const [role, setRole] = useState<Role>(() => {
    // 患者是入口：新开页面默认进患者端，医生显式切换后只在本次标签页内记住。
    try {
      const saved = window.sessionStorage.getItem(STORAGE_KEY);
      return saved === "doctor" ? "doctor" : "patient";
    } catch {
      return "patient";
    }
  });

  useEffect(() => {
    try {
      window.sessionStorage.setItem(STORAGE_KEY, role);
    } catch {
      // 隐私模式下 sessionStorage 可能不可写，忽略即可。
    }
    document.documentElement.dataset.role = role;
  }, [role]);

  const value = useMemo(() => ({ role, setRole }), [role]);
  return <RoleContext.Provider value={value}>{children}</RoleContext.Provider>;
}

export function useRole(): RoleContextValue {
  return useContext(RoleContext);
}
