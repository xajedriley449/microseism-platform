<!-- filepath: frontend/src/views/DataManagement.vue -->
<template>
  <div class="data-management">
    <el-page-header @back="$router.push('/')">
      <template #content>
        <h2>📊 数据管理</h2>
      </template>
      <template #extra>
        <el-button 
          type="primary" 
          icon="View"
          @click="$router.push('/cad')"
        >
          工作面可视化
        </el-button>
      </template>
    </el-page-header>

    <!-- 数据上传 -->
    <el-card shadow="hover" style="margin: 20px 0;">
      <template #header>
        <span>📤 数据上传</span>
      </template>
      <DataUpload @uploaded="refresh" />
    </el-card>

    <!-- 加载状态 -->
    <el-skeleton :loading="loading" animated :rows="5" v-if="loading" />

    <!-- 数据统计 -->
    <el-card shadow="hover" style="margin: 20px 0;" v-if="!loading">
      <el-statistic title="数据总量" :value="total">
        <template #suffix>条</template>
      </el-statistic>
    </el-card>

    <!-- 数据表格 -->
    <el-card shadow="hover" v-if="!loading && rows.length > 0">
      <template #header>
        <div style="display: flex; justify-content: space-between;">
          <span>📋 数据列表</span>
          <el-button size="small" @click="refresh">🔄 刷新</el-button>
        </div>
      </template>
      
      <el-table 
        :data="rows" 
        stripe 
        border 
        height="600"
        style="width: 100%"
      >
        <el-table-column prop="id" label="ID" width="80" />
        <el-table-column prop="timestamp" label="时间戳" width="180" />
        <el-table-column prop="energy" label="能量" width="120" />
        <el-table-column prop="magnitude" label="震级" width="100" />
        <el-table-column prop="x" label="X坐标" width="100" />
        <el-table-column prop="y" label="Y坐标" width="100" />
        <el-table-column prop="z" label="Z坐标" width="100" />
        <el-table-column prop="source" label="来源" width="120" />
      </el-table>
      
      <!-- 分页组件 -->
      <el-pagination
        v-model:current-page="currentPage"
        v-model:page-size="pageSize"
        :page-sizes="[50, 100, 200, 500]"
        :total="total"
        layout="total, sizes, prev, pager, next, jumper"
        @size-change="handleSizeChange"
        @current-change="handlePageChange"
        style="margin-top: 20px; justify-content: center;"
      />
    </el-card>

    <!-- 空状态 -->
    <el-empty 
      v-if="!loading && rows.length === 0 && !error"
      description="暂无数据，请先上传数据文件"
      :image-size="200"
    >
      <el-button type="primary" @click="refresh">刷新</el-button>
    </el-empty>

    <!-- 错误提示 -->
    <el-alert 
      v-if="error" 
      type="error" 
      :title="error" 
      show-icon 
      closable
      @close="error = ''"
    />
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted } from 'vue'
import { ElMessage } from 'element-plus'
import DataUpload from '../components/forms/DataUpload.vue'
import { listData, type MicroseismData, type PaginatedResponse } from '../services/dataApi'

// ✅ 添加类型注解
const rows = ref<MicroseismData[]>([])
const loading = ref<boolean>(false)
const error = ref<string>('')
const total = ref<number>(0)
const currentPage = ref<number>(1)
const pageSize = ref<number>(100)

// 加载数据
const refresh = async () => {
  loading.value = true
  error.value = ''
  
  try {
    console.log(`📡 加载第 ${currentPage.value} 页，每页 ${pageSize.value} 条`)
    
    // ✅ res 现在有正确的类型
    const res: PaginatedResponse = await listData({ 
      page: currentPage.value, 
      page_size: pageSize.value 
    })
    
    console.log('📊 返回数据:', res)
    
    // ✅ TypeScript 现在知道 res.data 和 res.total 存在
    rows.value = res.data
    total.value = res.total
    
    console.log(`✅ 第 ${res.page}/${res.total_pages} 页，显示 ${rows.value.length} 条，共 ${total.value} 条`)
    ElMessage.success(`✅ 加载成功，第 ${currentPage.value} 页（共 ${total.value} 条）`)
    
  } catch (e: any) {
    console.error('❌ 加载失败:', e)
    error.value = e.response?.data?.detail || e.message || '加载数据失败'
    ElMessage.error(error.value)
  } finally {
    loading.value = false
  }
}

// 页码改变
const handlePageChange = (page: number) => {
  currentPage.value = page
  refresh()
}

// 每页数量改变
const handleSizeChange = (size: number) => {
  pageSize.value = size
  currentPage.value = 1
  refresh()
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