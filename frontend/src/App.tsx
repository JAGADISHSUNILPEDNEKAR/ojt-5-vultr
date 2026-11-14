import { BrowserRouter, Route, Routes } from "react-router-dom";

import { AuthProvider } from "./auth/AuthContext";
import { PublicOnly, RequireAuth } from "./auth/RouteGuards";
import { Layout } from "./components/Layout";
import { HomePage } from "./pages/HomePage";
import { CasesPage } from "./pages/CasesPage";
import { SubjectsPage } from "./pages/SubjectsPage";
import { ComparePage } from "./pages/ComparePage";
import { ActivityPage } from "./pages/ActivityPage";
import { UploadPage } from "./pages/UploadPage";
import { DicomIngestPage } from "./pages/DicomIngestPage";
import { ResultsPage } from "./pages/ResultsPage";
import { ReportPage } from "./pages/ReportPage";
import { TumorBoardPage } from "./pages/TumorBoardPage";
import { DeidentificationProfilePage } from "./pages/DeidentificationProfilePage";
import { ViewerPage } from "./pages/ViewerPage";
import { AccountPage } from "./pages/AccountPage";
import { LoginPage } from "./pages/auth/LoginPage";
import { SignupPage } from "./pages/auth/SignupPage";
import { ForgotPasswordPage } from "./pages/auth/ForgotPasswordPage";
import { ResetPasswordPage } from "./pages/auth/ResetPasswordPage";
import { ErrorBoundary, ViewerErrorBoundary } from "./components/common/ErrorBoundary";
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
        <Route
          path="/app"
          element={
            <ErrorBoundary
              fallbackTitle="Workbench encountered an unexpected error"
              fallbackMessage="An unexpected error occurred while loading this section of the workbench. You can retry or return home."
            >
              <Layout />
            </ErrorBoundary>
          }
        >
          <Route index element={<HomePage />} />
          <Route path="cases" element={<CasesPage />} />
          <Route path="subjects" element={<SubjectsPage />} />
          <Route path="subjects/:subjectId" element={<SubjectsPage />} />
          <Route path="subjects/:subjectId/compare" element={<ComparePage />} />
          <Route path="upload" element={<UploadPage />} />
          <Route path="dicom" element={<DicomIngestPage />} />
          <Route path="dicom/:studyRowId" element={<DicomIngestPage />} />
          <Route path="deidentification/ingest-nifti-v1" element={<DeidentificationProfilePage />} />
          <Route path="activity" element={<ActivityPage />} />
          <Route path="account" element={<AccountPage />} />
          <Route
            path="cases/:caseId/jobs/:jobId"
            element={
              <ErrorBoundary
                fallbackTitle="Results could not be loaded"
                fallbackMessage="An unexpected error occurred while rendering the results page."
              >
                <ResultsPage />
              </ErrorBoundary>
            }
          />
          <Route
            path="cases/:caseId/jobs/:jobId/report"
            element={
              <ErrorBoundary
                fallbackTitle="Report could not be loaded"
                fallbackMessage="An unexpected error occurred while rendering the report."
              >
                <ReportPage />
              </ErrorBoundary>
            }
          />
          <Route
            path="cases/:caseId/tumor-board"
            element={
              <ErrorBoundary
                fallbackTitle="Tumor board packet could not be loaded"
                fallbackMessage="An unexpected error occurred while preparing the tumor board packet."
              >
                <TumorBoardPage />
              </ErrorBoundary>
            }
          />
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
