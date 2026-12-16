import { join } from 'path'
import { existsSync } from 'fs'
import { spawn, type ChildProcess } from 'child_process'
import { app, BrowserWindow, dialog, ipcMain, shell } from 'electron'

let mainWindow: BrowserWindow | null = null
let sidecar: ChildProcess | null = null
let backendInfo: { baseUrl: string; token: string; startupError?: string } = {
  baseUrl: 'http://127.0.0.1:8787',
  token: ''
}

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms))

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
      DATAAGENT_PACKAGED: '1'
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
  ipcMain.handle('backend:info', () => backendInfo)
  ipcMain.handle('backend:restart', () => restartBackend())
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
