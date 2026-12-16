/// <reference types="vite/client" />

interface DesktopBridge {
  backend: () => Promise<{ baseUrl: string; token: string; startupError?: string }>
  restartBackend?: () => Promise<{ baseUrl: string; token: string; startupError?: string }>
  platform: string
  openFile?: () => Promise<string | null>
  getPathForFile?: (file: File) => string
}

interface Window {
  desktop?: DesktopBridge
}

declare module 'plotly.js-dist-min' {
  const Plotly: any
  export default Plotly
}
