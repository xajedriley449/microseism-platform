<!-- filepath: frontend/src/views/Home.vue -->
<template>
  <div class="home-container">
    <el-container>
      <el-header class="header">
        <h1>🏭 煤矿微震监测平台</h1>
        <p>Microseism Monitoring & Prediction System</p>
      </el-header>

      <el-main class="main-content">
        <!-- 系统状态检查 -->
        <el-card class="status-card" shadow="hover">
          <template #header>
            <div class="card-header">
              <span>🔍 系统状态检查</span>
            </div>
          </template>
          
          <el-descriptions :column="1" border>
            <el-descriptions-item label="前端服务">
              <el-tag type="success">✅ 运行中</el-tag>
              <span class="ml-2">http://localhost:5173</span>
            </el-descriptions-item>
            
            <el-descriptions-item label="后端服务">
              <el-tag :type="backendStatus === '✅ 正常' ? 'success' : 'danger'">
                {{ backendStatus }}
              </el-tag>
              <el-button size="small" @click="checkBackend" class="ml-2">
                检测
              </el-button>
            </el-descriptions-item>
            
            <el-descriptions-item label="API 基础路径">
              <el-text type="info">{{ apiBase }}</el-text>
            </el-descriptions-item>
          </el-descriptions>
        </el-card>

        <!-- 快速导航 -->
        <el-card class="nav-card" shadow="hover">
          <template #header>
            <div class="card-header">
              <span>🚀 快速导航</span>
            </div>
          </template>
          
          <el-row :gutter="20">
            <el-col :xs="24" :sm="12" :md="8">
              <el-card shadow="hover" class="nav-item" @click="navigateTo('/data')">
                <el-icon :size="40" color="#409EFF"><Document /></el-icon>
                <h3>数据管理</h3>
                <p>上传和管理微震数据</p>
              </el-card>
            </el-col>
            
            <el-col :xs="24" :sm="12" :md="8">
              <el-card shadow="hover" class="nav-item" @click="navigateTo('/predict')">
                <el-icon :size="40" color="#67C23A"><TrendCharts /></el-icon>
                <h3>预测分析</h3>
                <p>基于深度学习的预测</p>
              </el-card>
            </el-col>
            
            <el-col :xs="24" :sm="12" :md="8">
              <el-card shadow="hover" class="nav-item" @click="navigateTo('/viz')">
                <el-icon :size="40" color="#E6A23C"><DataAnalysis /></el-icon>
                <h3>数据可视化</h3>
                <p>2D/3D 可视化展示</p>
              </el-card>
            </el-col>
          </el-row>
        </el-card>

        <!-- 功能特性 -->
        <el-card class="features-card" shadow="hover">
          <template #header>
            <div class="card-header">
              <span>✨ 核心功能</span>
            </div>
          </template>
          
          <el-timeline>
            <el-timeline-item timestamp="已实现" type="success">
              数据管理：上传、查询、CRUD
            </el-timeline-item>
            <el-timeline-item timestamp="已实现" type="success">
              预测分析：批量预测、结果存储
            </el-timeline-item>
            <el-timeline-item timestamp="开发中" type="primary">
              数据可视化：ECharts + Three.js
            </el-timeline-item>
            <el-timeline-item timestamp="待开发" type="info">
              实时监控：WebSocket 实时推送
            </el-timeline-item>
            <el-timeline-item timestamp="待开发" type="info">
              用户管理：认证授权系统
            </el-timeline-item>
          </el-timeline>
        </el-card>
      </el-main>
    </el-container>
  </div>
</template>

<script setup lang="ts">
import { ref } from 'vue'
import { useRouter } from 'vue-router'
import { ElMessage } from 'element-plus'
import { Document, TrendCharts, DataAnalysis } from '@element-plus/icons-vue'
import axios from 'axios'
import { API_BASE } from '../services/api'

const router = useRouter()
const apiBase = ref(API_BASE)
const backendStatus = ref('未检测')

const navigateTo = (path: string) => {
  router.push(path)
}

const checkBackend = async () => {
  try {
    const response = await axios.get('http://localhost:8000/health', {
      timeout: 3000
    })
    backendStatus.value = '✅ 正常'
    ElMessage.success({
      message: `后端服务运行正常 - ${response.data.env}`,
      duration: 2000
    })
    console.log('后端响应:', response.data)
  } catch (e: any) {
    backendStatus.value = '❌ 离线'
    ElMessage.error({
      message: '后端服务未运行，请启动后端服务',
      duration: 3000
    })
    console.error('后端连接失败:', e.message)
  }
}

// 组件挂载时自动检测后端
import { onMounted } from 'vue'
onMounted(() => {
  checkBackend()
})
</script>

<style scoped>
.home-container {
  min-height: 100vh;
  background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
}

.header {
  background: rgba(255, 255, 255, 0.95);
  text-align: center;
  padding: 40px 20px;
  box-shadow: 0 2px 12px rgba(0, 0, 0, 0.1);
}

.header h1 {
  margin: 0 0 10px 0;
  color: #409EFF;
  font-size: 2.5rem;
}

.header p {
  margin: 0;
  color: #666;
  font-size: 1.2rem;
}

.main-content {
  max-width: 1200px;
  margin: 0 auto;
  padding: 40px 20px;
}

.status-card,
.nav-card,
.features-card {
  margin-bottom: 30px;
  background: rgba(255, 255, 255, 0.95);
}

.card-header {
  font-size: 1.2rem;
  font-weight: 600;
  color: #303133;
}

.ml-2 {
  margin-left: 8px;
}

.nav-item {
  text-align: center;
  cursor: pointer;
  transition: all 0.3s;
  margin-bottom: 20px;
}

.nav-item:hover {
  transform: translateY(-5px);
  box-shadow: 0 4px 20px rgba(0, 0, 0, 0.15);
}

.nav-item h3 {
  margin: 15px 0 10px 0;
  color: #303133;
}

.nav-item p {
  margin: 0;
  color: #909399;
  font-size: 0.9rem;
}

.el-timeline {
  padding-left: 20px;
}

@media (max-width: 768px) {
  .header h1 {
    font-size: 1.8rem;
  }
  
  .header p {
    font-size: 1rem;
  }
}
</style>