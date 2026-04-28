import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    // Proxy API calls to the FastAPI backend — avoids CORS in development.
    // The frontend calls /predict; Vite forwards it to http://localhost:8000/predict.
    proxy: {
      '/predict': 'http://127.0.0.1:8000',
      '/health':  'http://127.0.0.1:8000',
    },
  },
})
