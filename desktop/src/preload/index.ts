import { contextBridge, ipcRenderer, webUtils } from 'electron'

contextBridge.exposeInMainWorld('desktop', {
  backend: () => ipcRenderer.invoke('backend:info'),
  restartBackend: () => ipcRenderer.invoke('backend:restart'),
  appInfo: () => ipcRenderer.invoke('app:info'),
  platform: process.platform,
  openFile: () => ipcRenderer.invoke('dialog:open'),
  getPathForFile: (file: File) => webUtils.getPathForFile(file),
  saveReportPdf: (payload: { html: string; filename: string }) =>
    ipcRenderer.invoke('report:save-pdf', payload)
})
