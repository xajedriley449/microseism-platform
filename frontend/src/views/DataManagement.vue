<!-- filepath: frontend/src/views/DataManagement.vue -->
<template>
  <div class="data-management">
    <el-page-header @back="$router.push('/')">
      <template #content>
        <h2>📊 数据管理</h2>
      </template>
    </el-page-header>

    <!-- 加载状态 -->
    <el-skeleton :loading="loading" animated :rows="5" v-if="loading" />

    <!-- 错误提示 -->
    <el-alert 
      v-if="error" 
      type="error" 
      :title="error" 
      show-icon 
      closable
      @close="error = ''"
    />

    <!-- 数据上传 -->
    <el-card shadow="hover" style="margin: 20px 0;">
      <template #header>
        <span>📤 数据上传</span>
      </template>
      <DataUpload @uploaded="refresh" />
    </el-card>

    <!-- 数据统计 -->
    <el-card shadow="hover" style="margin: 20px 0;" v-if="!loading">
      <el-statistic title="数据总量" :value="rows.length">
        <template #suffix>条</template>
      </el-statistic>
    </el-card>

    <!-- 数据表格 -->
    <el-card shadow="hover" v-if="!loading && rows.length > 0">
      <template #header>
        <span>📋 数据列表</span>
      </template>
      <BaseTable :rows="rows" />
    </el-card>

    <!-- 空状态 -->
    <el-empty 
      v-if="!loading && rows.length === 0 && !error"
      description="暂无数据，请先上传数据文件"
      :image-size="200"
    >
      <el-button type="primary" @click="refresh">刷新</el-button>
    </el-empty>
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted } from 'vue'
import { ElMessage } from 'element-plus'
import DataUpload from '../components/forms/DataUpload.vue'
import BaseTable from '../components/common/BaseTable.vue'
import { listData } from '../services/dataApi'

const rows = ref<any[]>([])
const loading = ref(false)
const error = ref('')

const refresh = async () => {
  loading.value = true
  error.value = ''
  try {
    const res = await listData()
    // 兼容后端返回格式：如果是数组直接用；如果是对象含 results 字段则取 results；否则空数组
    rows.value = Array.isArray(res.data) ? res.data : (res.data?.results ?? [])
    ElMessage.success(`✅ 加载成功，共 ${rows.value.length} 条数据`)
  } catch (e: any) {
    console.error('加载数据失败:', e)
    error.value = e.response?.data?.detail || e.message || '加载数据失败，请检查后端服务是否运行'
    ElMessage.error(error.value)
  } finally {
    loading.value = false
  }
}

onMounted(refresh)
</script>

<style scoped>
.data-management {
  padding: 20px;
  max-width: 1400px;
  margin: 0 auto;
}
</style>