import { defineConfig } from '@playwright/test';
export default defineConfig({
  testDir: './e2e', workers: 1, reporter: 'list',
  use: { baseURL: 'http://127.0.0.1:4173', headless: true,
    launchOptions: { executablePath: process.env.BROWSER_EXECUTABLE || 'C:/Program Files/Google/Chrome/Application/chrome.exe' } },
  webServer: { command: 'npm run dev -- --port 4173 --strictPort --bypass-lock', url: 'http://127.0.0.1:4173', reuseExistingServer: false, timeout: 30000 },
});
