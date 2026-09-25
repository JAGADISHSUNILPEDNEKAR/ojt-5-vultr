import { BrowserRouter, Route, Routes } from "react-router-dom";

import { AuthProvider } from "./auth/AuthContext";
import { PublicOnly, RequireAuth } from "./auth/RouteGuards";
import { Layout } from "./components/Layout";
import { HomePage } from "./pages/HomePage";
import { UploadPage } from "./pages/UploadPage";
import { ResultsPage } from "./pages/ResultsPage";
import { ReportPage } from "./pages/ReportPage";
import { ViewerPage } from "./pages/ViewerPage";
import { AccountPage } from "./pages/AccountPage";
import { LoginPage } from "./pages/auth/LoginPage";
import { SignupPage } from "./pages/auth/SignupPage";
import { ForgotPasswordPage } from "./pages/auth/ForgotPasswordPage";
import { ResetPasswordPage } from "./pages/auth/ResetPasswordPage";
import { ViewerErrorBoundary } from "./components/common/ErrorBoundary";
import LandingApp from "./landing/LandingApp";

export function AppRoutes() {
  return (
    <Routes>
      {/* Landing page — the 3D introduction at the root (public) */}
      <Route path="/" element={<LandingApp />} />

      {/* Signed-in users are sent on to the workbench */}
      <Route element={<PublicOnly />}>
        <Route path="/login" element={<LoginPage />} />
        <Route path="/signup" element={<SignupPage />} />
      </Route>

      {/* Reachable whether or not a session exists (e.g. a reset email opened while signed in) */}
      <Route path="/forgot-password" element={<ForgotPasswordPage />} />
      <Route path="/reset-password" element={<ResetPasswordPage />} />

      {/* Workbench — every /app route requires a valid session */}
      <Route element={<RequireAuth />}>
        <Route path="/app" element={<Layout />}>
          <Route index element={<HomePage />} />
          <Route path="upload" element={<UploadPage />} />
          <Route path="account" element={<AccountPage />} />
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
      </Route>
    </Routes>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <AuthProvider>
        <AppRoutes />
      </AuthProvider>
    </BrowserRouter>
  );
}
