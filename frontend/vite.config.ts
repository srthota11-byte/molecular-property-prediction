import { defineConfig } from "vite"

export default defineConfig({
  server: {
    proxy: {
      "/api": "http://127.0.0.1:8000",
      "/benchmark-public.json": "http://127.0.0.1:8000",
    },
  },
})
