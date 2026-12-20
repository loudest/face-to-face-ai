import React from 'react';
import ReactDOM from 'react-dom/client';
import { App } from './App';
import { tryRecoverFromStaleChunkError } from './core/ChunkRecovery';
import './index.css';

// Recover cleanly when a previously open tab hits a replaced Vite chunk hash after a new deploy
if (typeof window !== 'undefined') {
  window.addEventListener('vite:preloadError', (event) => {
    const payload = event.payload ?? 'Failed to fetch dynamically imported module';
    if (tryRecoverFromStaleChunkError(payload)) {
      event.preventDefault();
    }
  });

  // Lock viewport against pinch-zoom, double-tap zoom, trackpad zoom, and keyboard zoom
  const preventEvent = (event: Event) => {
    event.preventDefault();
  };
  document.addEventListener('gesturestart', preventEvent, { passive: false });
  document.addEventListener('gesturechange', preventEvent, { passive: false });
  document.addEventListener('gestureend', preventEvent, { passive: false });

  document.addEventListener(
    'touchstart',
    (event: TouchEvent) => {
      if (event.touches.length > 1) {
        event.preventDefault();
      }
    },
    { passive: false },
  );
  document.addEventListener(
    'touchmove',
    (event: TouchEvent) => {
      if (event.touches.length > 1) {
        event.preventDefault();
      }
    },
    { passive: false },
  );

  let lastTouchEndMs = 0;
  document.addEventListener(
    'touchend',
    (event: TouchEvent) => {
      const now = Date.now();
      const target = event.target as HTMLElement | null;
      const isInteractive = Boolean(
        target?.closest('button, a, input, textarea, select, label, .webcam-pip'),
      );
      if (!isInteractive && event.touches.length === 0 && now - lastTouchEndMs <= 300) {
        event.preventDefault();
      }
      lastTouchEndMs = now;
    },
    { passive: false },
  );

  window.addEventListener(
    'wheel',
    (event: WheelEvent) => {
      if (event.ctrlKey || event.metaKey) {
        event.preventDefault();
      }
    },
    { passive: false },
  );

  window.addEventListener('keydown', (event: KeyboardEvent) => {
    if (
      (event.ctrlKey || event.metaKey) &&
      (event.key === '+' ||
        event.key === '-' ||
        event.key === '=' ||
        event.key === '_' ||
        event.key === '0')
    ) {
      event.preventDefault();
    }
  });
}

class RootErrorBoundary extends React.Component<
  { children: React.ReactNode },
  { error: Error | null }
> {
  constructor(props: { children: React.ReactNode }) {
    super(props);
    this.state = { error: null };
  }

  static getDerivedStateFromError(error: Error): { error: Error } {
    return { error };
  }

  render(): React.ReactNode {
    if (this.state.error) {
      return (
        <div
          style={{
            minHeight: '100vh',
            padding: '32px',
            background: '#090b10',
            color: '#f5f7fb',
            fontFamily: 'system-ui, sans-serif',
          }}
        >
          <h1 style={{ margin: '0 0 12px', fontSize: '20px' }}>
            Application Runtime Error
          </h1>
          <pre
            style={{
              padding: '16px',
              borderRadius: '12px',
              background: '#141824',
              color: '#fda4af',
              overflow: 'auto',
              fontSize: '13px',
            }}
          >
            {this.state.error.stack || this.state.error.message}
          </pre>
        </div>
      );
    }
    return this.props.children;
  }
}

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <RootErrorBoundary>
      <App />
    </RootErrorBoundary>
  </React.StrictMode>,
);
