import { createApp } from 'vue'
import { createPinia } from 'pinia'
import ElementPlus from 'element-plus'
import 'element-plus/dist/index.css'
import * as ElementPlusIconsVue from '@element-plus/icons-vue'
import App from './App.vue'
import router from './router'

const app = createApp(App)

// ✅ 注册所有 Element Plus 图标
for (const [key, component] of Object.entries(ElementPlusIconsVue)) {
  app.component(key, component)
}

// ✅ 全局错误处理
app.config.errorHandler = (err, instance, info) => {
  console.error('Vue 全局错误:', err)
  console.error('错误信息:', info)
  console.error('组件实例:', instance)
}

// ✅ 路由错误处理
router.onError((error) => {
  console.error('路由错误:', error)
})

// 路由导航守卫（可选）
router.beforeEach((to, from, next) => {
  console.log(`导航: ${from.path} → ${to.path}`)
  next()
})

app.use(createPinia())
app.use(router)
app.use(ElementPlus)

app.mount('#app')

console.log('✅ Vue 应用已挂载')
console.log('当前环境:', import.meta.env.MODE)
console.log('API 基础路径:', import.meta.env.VITE_API_BASE)