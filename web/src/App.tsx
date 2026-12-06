import { HashRouter, Route, Routes } from "react-router-dom";
import { Layout } from "./app/Layout";
import { Overview } from "./pages/Overview";
import { Preconsult } from "./pages/Preconsult";
import { Assistant } from "./pages/Assistant";
import { Imaging } from "./pages/Imaging";
import { Agent } from "./pages/Agent";
import { Reviews } from "./pages/Reviews";
import { ReviewDetail } from "./pages/ReviewDetail";

export default function App() {
  return (
    <HashRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<Overview />} />
          <Route path="preconsult" element={<Preconsult />} />
          <Route path="assistant" element={<Assistant />} />
          <Route path="imaging" element={<Imaging />} />
          <Route path="agent" element={<Agent />} />
          <Route path="reviews" element={<Reviews />} />
          <Route path="reviews/:reviewId" element={<ReviewDetail />} />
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
  );
}
