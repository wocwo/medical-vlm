import { HashRouter, Navigate, Route, Routes } from "react-router-dom";
import { AuthProvider, useAuth } from "./app/auth";
import { Layout } from "./app/Layout";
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
import { Login } from "./pages/Login";

function RequireAuth({ children }: { children: React.ReactNode }) {
  const { status } = useAuth();
  if (status === "loading") {
    return (
      <div className="login-page">
        <p className="muted">正在确认登录状态…</p>
      </div>
    );
  }
  if (status === "anonymous") return <Navigate to="/login" replace />;
  return <>{children}</>;
}

function DoctorOnly({ children }: { children: React.ReactNode }) {
  const { user } = useAuth();
  if (user?.role !== "doctor") return <Navigate to="/patient" replace />;
  return <>{children}</>;
}

function PatientOnly({ children }: { children: React.ReactNode }) {
  const { user } = useAuth();
  if (user?.role === "doctor") return <Navigate to="/" replace />;
  return <>{children}</>;
}

function Home() {
  const { user } = useAuth();
  return user?.role === "patient" ? <Navigate to="/patient" replace /> : <Overview />;
}

export default function App() {
  return (
    <AuthProvider>
      <HashRouter>
        <Routes>
          <Route path="/login" element={<Login />} />
          <Route
            element={
              <RequireAuth>
                <Layout />
              </RequireAuth>
            }
          >
            <Route index element={<Home />} />
            <Route
              path="patient"
              element={
                <PatientOnly>
                  <Patient />
                </PatientOnly>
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
                <PatientOnly>
                  <Preconsult />
                </PatientOnly>
              }
            />
            <Route
              path="assistant"
              element={
                <PatientOnly>
                  <Assistant />
                </PatientOnly>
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
    </AuthProvider>
  );
}
