/// <reference types="vite/client" />

interface DesktopBridge {
  backend: () => Promise<{ baseUrl: string; token: string; startupError?: string }>
  restartBackend?: () => Promise<{ baseUrl: string; token: string; startupError?: string }>
  appInfo?: () => Promise<{
    version: string
    build_id: string
    built_at: string
    packaged: boolean
    execPath: string
    resourcesPath: string
  }>
  platform: string
  openFile?: () => Promise<string | null>
  getPathForFile?: (file: File) => string
  saveReportPdf?: (payload: { html: string; filename: string }) => Promise<{
    saved: boolean
    canceled?: boolean
    path?: string
    bytes?: number
  }>
}

interface Window {
  desktop?: DesktopBridge
}

declare module 'plotly.js-dist-min' {
  const Plotly: any
  export default Plotly
}
