import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'
import { resolve } from 'path'

export default defineConfig({
  plugins: [vue()],
  root: process.cwd(),  // ✅ 明确指定项目根目录
  server: { 
    host: '0.0.0.0',  // ✅ 改为 '0.0.0.0' 而不是 true
    port: 5173,
    strictPort: true,  // ✅ 改为 true
    open: true,  // ✅ 自动打开浏览器
    cors: true,
    fs: {
      strict: false  // ✅ 允许访问项目根目录外的文件
    }
  },
  resolve: {
    alias: {
      '@': resolve(__dirname, 'src')  // ✅ 配置路径别名
    }
  }
})