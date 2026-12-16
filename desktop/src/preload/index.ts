import { contextBridge, ipcRenderer, webUtils } from 'electron'

contextBridge.exposeInMainWorld('desktop', {
  backend: () => ipcRenderer.invoke('backend:info'),
  restartBackend: () => ipcRenderer.invoke('backend:restart'),
  platform: process.platform,
  openFile: () => ipcRenderer.invoke('dialog:open'),
  getPathForFile: (file: File) => webUtils.getPathForFile(file)
})
