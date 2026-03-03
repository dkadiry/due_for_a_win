// vite.config.js
// Vite is the build tool / dev server for the React frontend.
// The proxy below means that during development, any fetch() call
// from the React app to /api/* or /auth/* gets forwarded to the
// FastAPI backend running on port 8000. This avoids CORS issues
// during local development — you only need CORS config for production.
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 3000,
    proxy: {
      // All /api/* and /auth/* requests from the frontend
      // are forwarded to the FastAPI backend
      '/api': {
        target: 'http://localhost:8000',
        changeOrigin: true,
      },
      '/auth': {
        target: 'http://localhost:8000',
        changeOrigin: true,
      },
    },
  },
})