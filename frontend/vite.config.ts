import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'
import { resolve } from 'path'

export default defineConfig({
  plugins: [vue()],
  root: process.cwd(),
  
  // ✅ 启用 Source Map
  build: {
    sourcemap: true,  // 生产环境也生成 source map
  },
  
  server: { 
    host: '0.0.0.0',
    port: 5173,
    strictPort: true,
    open: true,
    cors: true,
    
    // ✅ HMR 热更新配置
    hmr: {
      overlay: true  // 显示错误覆盖层
    },
    
    fs: {
      strict: false
    }
  },
  
  resolve: {
    alias: {
      '@': resolve(__dirname, 'src')
    }
  },
  
  // ✅ 优化依赖预构建
  optimizeDeps: {
    include: ['vue', 'vue-router', 'pinia', 'axios', 'element-plus']
  }
})