import { join } from 'path'
import { existsSync, readFileSync } from 'fs'
import { writeFile } from 'fs/promises'
import { spawn, type ChildProcess } from 'child_process'
import { app, BrowserWindow, dialog, ipcMain, shell } from 'electron'

let mainWindow: BrowserWindow | null = null
let sidecar: ChildProcess | null = null
let backendInfo: { baseUrl: string; token: string; startupError?: string } = {
  baseUrl: 'http://127.0.0.1:8787',
  token: ''
}
let buildInfo: { version: string; build_id: string; built_at: string } = {
  version: 'dev',
  build_id: 'dev',
  built_at: ''
}

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms))

function readBuildInfo(): { version: string; build_id: string; built_at: string } {
  const candidates = app.isPackaged
    ? [
        join(process.resourcesPath, 'build-info.json'),
        join(process.resourcesPath, 'backend', 'dataagent', 'build_info.json'),
        join(process.resourcesPath, 'backend', '_internal', 'dataagent', 'build_info.json')
      ]
    : [join(app.getAppPath(), 'build', 'build-info.json')]
  for (const file of candidates) {
    try {
      if (!existsSync(file)) continue
      const data = JSON.parse(readFileSync(file, 'utf8')) as Record<string, unknown>
      return {
        version: String(data.version || app.getVersion()),
        build_id: String(data.build_id || 'dev'),
        built_at: String(data.built_at || '')
      }
    } catch {
      // try next location
    }
  }
  return { version: app.getVersion(), build_id: 'dev', built_at: '' }
}

async function waitForHealth(
  baseUrl: string,
  attempts = 140,
  shouldAbort: () => boolean = () => false
): Promise<boolean> {
  for (let i = 0; i < attempts; i += 1) {
    if (shouldAbort()) return false
    try {
      const response = await fetch(`${baseUrl}/api/health`)
      if (response.ok) return true
    } catch {
      // sidecar still starting
    }
    await sleep(500)
  }
  return false
}

async function startBackend(): Promise<void> {
  if (!app.isPackaged) {
    backendInfo = {
      baseUrl: process.env.DATAAGENT_BASE_URL || 'http://127.0.0.1:8787',
      token: process.env.DATAAGENT_TOKEN || ''
    }
    return
  }

  const port = 8700 + Math.floor(Math.random() * 200)
  const token = crypto.randomUUID()
  const executable = join(process.resourcesPath, 'backend', 'dataagent-sidecar.exe')
  if (!existsSync(executable)) {
    backendInfo = {
      baseUrl: `http://127.0.0.1:${port}`,
      token,
      startupError: `本地分析引擎文件不存在：${executable}`
    }
    return
  }
  const child = spawn(executable, [], {
    env: {
      ...process.env,
      DATAAGENT_PORT: String(port),
      DATAAGENT_TOKEN: token,
      DATAAGENT_PACKAGED: '1',
      DATAAGENT_BUILD_ID: buildInfo.build_id
    },
    stdio: 'ignore',
    windowsHide: true
  })
  sidecar = child
  let startupFailure: string | null = null
  let backendReady = false
  child.once('error', (error) => {
    startupFailure = error.message
    console.error('sidecar failed', error)
  })
  child.once('exit', (code, signal) => {
    if (!backendReady) {
      startupFailure = `sidecar exited before readiness (code=${code}, signal=${signal})`
    }
  })

  const baseUrl = `http://127.0.0.1:${port}`
  const ready = await waitForHealth(
    baseUrl,
    140,
    () => startupFailure !== null || child.exitCode !== null
  )
  if (!ready) {
    if (!child.killed && child.exitCode === null) child.kill()
    sidecar = null
    backendInfo = {
      baseUrl,
      token,
      startupError: startupFailure
        ? `本地分析引擎启动失败：${startupFailure}`
        : '本地分析引擎未能在规定时间内就绪，请查看 %LOCALAPPDATA%\\DataAgent\\logs\\sidecar.log'
    }
    return
  }
  backendReady = true
  backendInfo = { baseUrl, token }
}

function stopBackend(): void {
  if (sidecar && sidecar.exitCode === null && !sidecar.killed) {
    sidecar.kill()
  }
  sidecar = null
}

async function restartBackend(): Promise<typeof backendInfo> {
  stopBackend()
  await startBackend()
  return backendInfo
}

function safePdfFilename(raw: unknown): string {
  const fallback = '经营分析报告.pdf'
  if (typeof raw !== 'string') return fallback
  const base = raw
    .replace(/[\\/:*?"<>|\u0000-\u001f]/g, '_')
    .replace(/\.+$/g, '')
    .trim()
    .slice(0, 110)
  if (!base) return fallback
  return base.toLowerCase().endsWith('.pdf') ? base : `${base}.pdf`
}

/**
 * Render the locally generated, script-free A4 report to PDF in an isolated
 * hidden window. The user confirms the save dialog explicitly; nothing leaves
 * the machine. The external PDF file cannot be revoked remotely.
 */
async function saveReportPdf(payload: { html?: unknown; filename?: unknown }): Promise<{
  saved: boolean
  canceled?: boolean
  path?: string
  bytes?: number
}> {
  if (!payload || typeof payload.html !== 'string' || !payload.html.trim()) {
    throw new Error('报告内容为空，无法导出')
  }
  if (payload.html.length > 8_000_000) {
    throw new Error('报告内容超出本地导出上限')
  }
  const filename = safePdfFilename(payload.filename)
  const options = {
    defaultPath: filename,
    filters: [{ name: 'PDF 文档', extensions: ['pdf'] }]
  }
  const result = mainWindow
    ? await dialog.showSaveDialog(mainWindow, options)
    : await dialog.showSaveDialog(options)
  if (result.canceled || !result.filePath) return { saved: false, canceled: true }

  let printWindow: BrowserWindow | null = null
  try {
    printWindow = new BrowserWindow({
      show: false,
      width: 900,
      height: 1200,
      backgroundColor: '#ffffff',
      webPreferences: {
        sandbox: true,
        contextIsolation: true,
        nodeIntegration: false,
        javascript: true,
        webSecurity: true
      }
    })
    printWindow.webContents.setWindowOpenHandler(() => ({ action: 'deny' }))
    await printWindow.loadURL(`data:text/html;charset=utf-8,${encodeURIComponent(payload.html)}`)
    // The report has no scripts (CSP script-src 'none'). Wait for local fonts
    // and inline SVG/data images before paginating, so Chinese text and charts
    // are fully painted in the PDF.
    const ready = await printWindow.webContents.executeJavaScript(
      `(async () => {
        await document.fonts.ready;
        const images = Array.from(document.images || []);
        await Promise.all(images.map((img) => img.complete ? Promise.resolve() : new Promise((resolve) => { img.onload = resolve; img.onerror = resolve; })));
        return document.querySelectorAll('.page').length;
      })()`
    )
    if (!ready) throw new Error('报告尚未生成可打印页面')
    await sleep(120)
    const pdf = await printWindow.webContents.printToPDF({
      printBackground: true,
      pageSize: 'A4',
      preferCSSPageSize: true
    })
    if (!pdf || pdf.length < 8_000) throw new Error('生成的 PDF 异常，请重试')
    await writeFile(result.filePath, pdf)
    return { saved: true, path: result.filePath, bytes: pdf.length }
  } finally {
    if (printWindow && !printWindow.isDestroyed()) printWindow.destroy()
  }
}

function createWindow(): void {
  const iconPath = app.isPackaged
    ? join(process.resourcesPath, 'icon.ico')
    : join(app.getAppPath(), 'build', 'icon.ico')

  mainWindow = new BrowserWindow({
    width: 1400,
    height: 920,
    minWidth: 1040,
    minHeight: 700,
    show: false,
    backgroundColor: '#F7F6F3',
    titleBarStyle: 'hidden',
    ...(existsSync(iconPath) ? { icon: iconPath } : {}),
    ...(process.platform === 'win32'
      ? {
          titleBarOverlay: {
            color: '#F7F6F3',
            symbolColor: '#5B6070',
            height: 44
          }
        }
      : {}),
    trafficLightPosition: { x: 18, y: 16 },
    webPreferences: {
      preload: join(__dirname, '../preload/index.js'),
      sandbox: true,
      contextIsolation: true,
      nodeIntegration: false
    }
  })

  mainWindow.on('ready-to-show', () => mainWindow?.show())
  mainWindow.webContents.setWindowOpenHandler(({ url }) => {
    shell.openExternal(url)
    return { action: 'deny' }
  })

  if (process.env.ELECTRON_RENDERER_URL) {
    mainWindow.loadURL(process.env.ELECTRON_RENDERER_URL)
  } else {
    mainWindow.loadFile(join(__dirname, '../renderer/index.html'))
  }
}

app.whenReady().then(async () => {
  buildInfo = readBuildInfo()
  ipcMain.handle('backend:info', () => backendInfo)
  ipcMain.handle('backend:restart', () => restartBackend())
  ipcMain.handle('app:info', () => ({
    version: app.getVersion(),
    build_id: buildInfo.build_id,
    built_at: buildInfo.built_at,
    packaged: app.isPackaged,
    execPath: process.execPath,
    resourcesPath: process.resourcesPath
  }))
  ipcMain.handle('dialog:open', async () => {
    const result = await dialog.showOpenDialog({
      properties: ['openFile'],
      filters: [
        {
          name: 'Data files',
          extensions: ['csv', 'tsv', 'txt', 'xlsx', 'xls', 'xlsm', 'parquet', 'json', 'jsonl', 'ndjson']
        }
      ]
    })
    return result.canceled ? null : result.filePaths[0]
  })
  ipcMain.handle('report:save-pdf', async (_event, payload: { html?: unknown; filename?: unknown }) =>
    saveReportPdf(payload)
  )
  await startBackend()
  createWindow()

  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow()
  })
})

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') app.quit()
})

app.on('before-quit', () => {
  stopBackend()
})
