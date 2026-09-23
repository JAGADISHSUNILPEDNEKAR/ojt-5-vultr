import { BrowserRouter, Route, Routes } from "react-router-dom";

import { Layout } from "./components/Layout";
import { HomePage } from "./pages/HomePage";
import { UploadPage } from "./pages/UploadPage";
import { ResultsPage } from "./pages/ResultsPage";
import { ReportPage } from "./pages/ReportPage";
import { ViewerPage } from "./pages/ViewerPage";
import { ViewerErrorBoundary } from "./components/common/ErrorBoundary";
import LandingApp from "./landing/LandingApp";

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        {/* Landing page — the 3D introduction at the root */}
        <Route path="/" element={<LandingApp />} />

        {/* Workbench — the medical analysis application under /app */}
        <Route path="/app" element={<Layout />}>
          <Route index element={<HomePage />} />
          <Route path="upload" element={<UploadPage />} />
          <Route path="cases/:caseId/jobs/:jobId" element={<ResultsPage />} />
          <Route path="cases/:caseId/jobs/:jobId/report" element={<ReportPage />} />
          <Route
            path="cases/:caseId/viewer"
            element={
              <ViewerErrorBoundary>
                <ViewerPage />
              </ViewerErrorBoundary>
            }
          />
        </Route>
      </Routes>
    </BrowserRouter>
  );
}
