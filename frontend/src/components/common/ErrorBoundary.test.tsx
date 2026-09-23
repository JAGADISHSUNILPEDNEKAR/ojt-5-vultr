import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import { ViewerErrorBoundary } from "./ErrorBoundary";

// Component that conditionally throws
function ThrowingComponent({ shouldThrow }: { shouldThrow: boolean }) {
  if (shouldThrow) {
    throw new Error("Simulated rendering explosion in slice viewer");
  }
  return <div data-testid="viewer-content">Healthy Viewer Content</div>;
}

describe("ViewerErrorBoundary", () => {
  // Suppress console.error in tests when error boundary catches an error
  const originalError = console.error;
  beforeEach(() => {
    console.error = vi.fn();
  });

  afterEach(() => {
    console.error = originalError;
  });

  it("renders children when no error occurs", () => {
    render(
      <ViewerErrorBoundary>
        <ThrowingComponent shouldThrow={false} />
      </ViewerErrorBoundary>,
    );

    expect(screen.getByTestId("viewer-content")).toBeInTheDocument();
    expect(screen.getByText("Healthy Viewer Content")).toBeInTheDocument();
  });

  it("renders fallback UI when a child throws a rendering error", () => {
    render(
      <ViewerErrorBoundary>
        <ThrowingComponent shouldThrow={true} />
      </ViewerErrorBoundary>,
    );

    expect(
      screen.getByText("The medical viewer encountered an unexpected error."),
    ).toBeInTheDocument();
    expect(
      screen.getByText(
        "An unexpected error occurred while rendering the medical image viewer.",
      ),
    ).toBeInTheDocument();

    // Verify raw stack trace is not displayed
    expect(screen.queryByText(/at ThrowingComponent/i)).not.toBeInTheDocument();
    expect(
      screen.queryByText("Simulated rendering explosion in slice viewer"),
    ).not.toBeInTheDocument();

    // Verify actions exist
    expect(screen.getByRole("button", { name: /retry/i })).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: /reload viewer/i }),
    ).toBeInTheDocument();
  });

  it("resets boundary and re-renders child when Retry is clicked", () => {
    let throwError = true;
    const { rerender } = render(
      <ViewerErrorBoundary>
        <ThrowingComponent shouldThrow={throwError} />
      </ViewerErrorBoundary>,
    );

    expect(
      screen.getByText("The medical viewer encountered an unexpected error."),
    ).toBeInTheDocument();

    // Fix the error state
    throwError = false;
    rerender(
      <ViewerErrorBoundary>
        <ThrowingComponent shouldThrow={throwError} />
      </ViewerErrorBoundary>,
    );

    const retryButton = screen.getByRole("button", { name: /retry/i });
    fireEvent.click(retryButton);

    expect(screen.getByTestId("viewer-content")).toBeInTheDocument();
    expect(
      screen.queryByText("The medical viewer encountered an unexpected error."),
    ).not.toBeInTheDocument();
  });

  it("provides Reload Viewer action that calls window.location.reload", () => {
    const originalReload = window.location.reload;
    const reloadMock = vi.fn();
    Object.defineProperty(window, "location", {
      value: { ...window.location, reload: reloadMock },
      writable: true,
    });

    render(
      <ViewerErrorBoundary>
        <ThrowingComponent shouldThrow={true} />
      </ViewerErrorBoundary>,
    );

    const reloadButton = screen.getByRole("button", { name: /reload viewer/i });
    fireEvent.click(reloadButton);

    expect(reloadMock).toHaveBeenCalledTimes(1);

    Object.defineProperty(window, "location", {
      value: { ...window.location, reload: originalReload },
      writable: true,
    });
  });
});
