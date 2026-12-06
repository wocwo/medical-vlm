import { HashRouter, Navigate, Route, Routes } from "react-router-dom";
import { Layout } from "./app/Layout";
import { RoleProvider, useRole } from "./app/role";
import { Overview } from "./pages/Overview";
import { Preconsult } from "./pages/Preconsult";
import { Assistant } from "./pages/Assistant";
import { Imaging } from "./pages/Imaging";
import { Agent } from "./pages/Agent";
import { Reviews } from "./pages/Reviews";
import { ReviewDetail } from "./pages/ReviewDetail";
import { Patient } from "./pages/Patient";
import { Cases } from "./pages/Cases";
import { CaseDetail } from "./pages/CaseDetail";

function DoctorOnly({ children }: { children: React.ReactNode }) {
  const { role } = useRole();
  if (role === "patient") return <Navigate to="/patient" replace />;
  return <>{children}</>;
}

export default function App() {
  return (
    <RoleProvider>
      <HashRouter>
        <Routes>
          <Route element={<Layout />}>
            <Route path="patient" element={<Patient />} />
            <Route
              index
              element={
                <DoctorOnly>
                  <Overview />
                </DoctorOnly>
              }
            />
            <Route
              path="cases"
              element={
                <DoctorOnly>
                  <Cases />
                </DoctorOnly>
              }
            />
            <Route
              path="cases/:caseId"
              element={
                <DoctorOnly>
                  <CaseDetail />
                </DoctorOnly>
              }
            />
            <Route
              path="preconsult"
              element={
                <DoctorOnly>
                  <Preconsult />
                </DoctorOnly>
              }
            />
            <Route
              path="assistant"
              element={
                <DoctorOnly>
                  <Assistant />
                </DoctorOnly>
              }
            />
            <Route
              path="imaging"
              element={
                <DoctorOnly>
                  <Imaging />
                </DoctorOnly>
              }
            />
            <Route
              path="agent"
              element={
                <DoctorOnly>
                  <Agent />
                </DoctorOnly>
              }
            />
            <Route
              path="reviews"
              element={
                <DoctorOnly>
                  <Reviews />
                </DoctorOnly>
              }
            />
            <Route
              path="reviews/:reviewId"
              element={
                <DoctorOnly>
                  <ReviewDetail />
                </DoctorOnly>
              }
            />
            <Route
              path="*"
              element={
                <div className="card">
                  <div className="card-body">
                    <h2>页面不存在</h2>
                    <p className="muted">地址写错了，回到概览重新进入。</p>
                  </div>
                </div>
              }
            />
          </Route>
        </Routes>
      </HashRouter>
    </RoleProvider>
  );
}
