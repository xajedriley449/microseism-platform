<template>
  <div class="cad-management">
    <el-page-header @back="$router.push('/data')">
      <template #content>
        <h2>🗺️ 煤矿工作面可视化</h2>
      </template>
    </el-page-header>

    <!-- 工作面选择 -->
    <el-card shadow="hover" style="margin: 20px 0;">
      <template #header>
        <div style="display: flex; justify-content: space-between; align-items: center;">
          <span>📋 选择工作面</span>
          <el-button 
            type="primary" 
            icon="Refresh"
            @click="loadWorkfaceList"
            :loading="loadingList"
          >
            刷新列表
          </el-button>
        </div>
      </template>
      
      <el-select 
        v-model="selectedFileId" 
        placeholder="请选择工作面"
        style="width: 100%;"
        size="large"
        @change="loadWorkfaceData"
        :loading="loadingList"
      >
        <el-option
          v-for="file in cadFiles"
          :key="file.id"
          :label="file.filename"
          :value="file.id"
        >
          <div style="display: flex; justify-content: space-between; width: 100%;">
            <span>{{ file.filename }}</span>
            <div style="color: #8492a6; font-size: 12px;">
              <el-tag 
                size="small" 
                :type="file.conversion_status === 'success' ? 'success' : 'warning'"
                style="margin-right: 8px;"
              >
                {{ file.conversion_status }}
              </el-tag>
              <span style="margin-right: 8px;">图层: {{ file.layer_count }}</span>
              <span>实体: {{ file.entity_count }}</span>
            </div>
          </div>
        </el-option>
      </el-select>

      <!-- 文件统计信息 -->
      <div v-if="selectedFile" style="margin-top: 16px; padding: 12px; background: #f5f7fa; border-radius: 4px;">
        <el-descriptions :column="3" size="small" border>
          <el-descriptions-item label="文件名">{{ selectedFile.filename }}</el-descriptions-item>
          <el-descriptions-item label="上传时间">{{ formatDate(selectedFile.upload_time) }}</el-descriptions-item>
          <el-descriptions-item label="文件大小">{{ formatFileSize(selectedFile.file_size) }}</el-descriptions-item>
          <el-descriptions-item label="图层数">{{ selectedFile.layer_count }}</el-descriptions-item>
          <el-descriptions-item label="实体数">{{ selectedFile.entity_count }}</el-descriptions-item>
          <el-descriptions-item label="转换状态">
            <el-tag :type="selectedFile.conversion_status === 'success' ? 'success' : 'warning'">
              {{ selectedFile.conversion_status }}
            </el-tag>
          </el-descriptions-item>
        </el-descriptions>
      </div>

      <!-- 空状态提示 -->
      <el-empty 
        v-if="!loadingList && cadFiles.length === 0" 
        description="暂无工作面数据"
        style="margin-top: 20px;"
      >
        <el-button type="primary" @click="$router.push('/data')">
          前往上传 CAD 文件
        </el-button>
      </el-empty>
    </el-card>

    <!-- 可视化区域 -->
    <el-card 
      v-if="selectedFileId" 
      shadow="hover" 
      style="margin: 20px 0;"
    >
      <template #header>
        <div style="display: flex; justify-content: space-between; align-items: center;">
          <span>🗺️ {{ selectedFile?.filename }}</span>
          <div>
            <el-button 
              size="small" 
              icon="Download"
              @click="exportGeoJSON"
              :disabled="!geojsonData"
            >
              导出 GeoJSON
            </el-button>
            <el-button 
              size="small" 
              icon="Refresh"
              @click="loadWorkfaceData"
              :loading="loadingGeojson"
            >
              刷新
            </el-button>
            <el-button 
              size="small" 
              icon="Close"
              @click="closeViewer"
            >
              关闭
            </el-button>
          </div>
        </div>
      </template>

      <!-- 加载进度条 -->
      <div v-if="loadingGeojson" style="padding: 20px;">
        <el-progress 
          :percentage="loadingProgress" 
          :status="loadingProgress === 100 ? 'success' : undefined"
        />
        <p style="text-align: center; margin-top: 12px; color: #606266;">
          {{ loadingMessage }}
        </p>
      </div>

      <!-- 地图可视化组件 -->
      <CADViewer 
        v-else-if="geojsonData"
        :geojsonData="geojsonData"
        :workfaceId="selectedFileId"
      />

      <el-empty 
        v-else
        description="该工作面暂无 GeoJSON 数据" 
      />
    </el-card>

    <!-- 占位提示 -->
    <el-card v-else-if="cadFiles.length > 0" shadow="hover" style="margin: 20px 0;">
      <el-empty description="👆 请从上方选择一个工作面进行查看" />
    </el-card>
  </div>
</template>

<script setup lang="ts">
import { ref, computed, onMounted } from 'vue'
import { ElMessage } from 'element-plus'
import CADViewer from '@/components/CADViewer.vue'
import { 
  getWorkfaceList, 
  getWorkfaceGeoJSON, 
  type CADFile 
} from '@/services/cadApi'

// 状态定义
const cadFiles = ref<CADFile[]>([])
const selectedFileId = ref<number | null>(null)
const geojsonData = ref<any>(null)
const loadingList = ref(false)
const loadingGeojson = ref(false)
const loadingProgress = ref(0)
const loadingMessage = ref('')

// 计算当前选中的文件
const selectedFile = computed(() => 
  cadFiles.value.find(file => file.id === selectedFileId.value)
)

// 生命周期：加载工作面列表
onMounted(async () => {
  await loadWorkfaceList()
})

// 加载工作面列表
const loadWorkfaceList = async () => {
  loadingList.value = true
  try {
    console.log('📡 正在加载工作面列表...')
    
    const data = await getWorkfaceList()
    cadFiles.value = data
    
    console.log('✅ 加载工作面列表成功:', data)
    
    if (data.length === 0) {
      ElMessage.info('暂无工作面数据，请先上传 CAD 文件')
    } else {
      ElMessage.success(`加载成功，共 ${data.length} 个工作面`)
    }
  } catch (err: any) {
    console.error('❌ 加载工作面列表失败:', err)
    const errorMsg = err.response?.data?.detail || err.message || '加载工作面列表失败'
    ElMessage.error(errorMsg)
  } finally {
    loadingList.value = false
  }
}

// 加载工作面 GeoJSON 数据
const loadWorkfaceData = async () => {
  if (!selectedFileId.value) return
  
  loadingGeojson.value = true
  loadingProgress.value = 0
  loadingMessage.value = '准备加载数据...'
  geojsonData.value = null
  
  try {
    console.log(`📡 正在加载工作面 ${selectedFileId.value} 的 GeoJSON 数据...`)
    
    const data = await getWorkfaceGeoJSON(
      selectedFileId.value,
      (progress, message) => {
        loadingProgress.value = Math.round(progress)
        loadingMessage.value = message
      }
    )
    
    // 检查返回的数据格式
    if (data && data.type === 'FeatureCollection') {
      geojsonData.value = data
      console.log('✅ GeoJSON 数据加载成功:', data)
      
      const featureCount = data.features?.length || 0
      const layerCount = data.metadata?.layers?.length || 0
      
      ElMessage.success(`加载成功！共 ${featureCount} 个要素，${layerCount} 个图层`)
    } else {
      console.warn('⚠️ 返回的数据格式不是标准 GeoJSON:', data)
      ElMessage.warning('数据格式异常')
    }
  } catch (err: any) {
    console.error('❌ 加载 GeoJSON 失败:', err)
    const errorMsg = err.response?.data?.detail || err.message || '加载工作面数据失败'
    ElMessage.error(errorMsg)
  } finally {
    loadingGeojson.value = false
    loadingProgress.value = 0
    loadingMessage.value = ''
  }
}

// 导出 GeoJSON
const exportGeoJSON = () => {
  if (!geojsonData.value || !selectedFile.value) return
  
  const blob = new Blob([JSON.stringify(geojsonData.value, null, 2)], {
    type: 'application/json'
  })
  const url = window.URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  
  // 生成文件名（去掉原始扩展名，添加 .geojson）
  const baseName = selectedFile.value.filename.replace(/\.(dxf|dwg)$/i, '')
  link.download = `${baseName}.geojson`
  
  link.click()
  window.URL.revokeObjectURL(url)
  
  ElMessage.success('导出成功')
}

// 关闭查看器
const closeViewer = () => {
  selectedFileId.value = null
  geojsonData.value = null
  loadingProgress.value = 0
  loadingMessage.value = ''
}

// 格式化日期
const formatDate = (dateString: string) => {
  const date = new Date(dateString)
  return date.toLocaleString('zh-CN', {
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit'
  })
}

// 格式化文件大小
const formatFileSize = (bytes: number) => {
  if (bytes === 0) return '0 B'
  if (bytes < 1024) return bytes + ' B'
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(2) + ' KB'
  return (bytes / (1024 * 1024)).toFixed(2) + ' MB'
}
</script>

<style scoped>
.cad-management {
  padding: 20px;
  min-height: 100vh;
  background-color: #f5f7fa;
}

.el-page-header {
  margin-bottom: 20px;
  background: white;
  padding: 16px;
  border-radius: 8px;
  box-shadow: 0 2px 4px rgba(0,0,0,0.1);
}

.el-card {
  border-radius: 8px;
}

:deep(.el-descriptions__cell) {
  padding: 8px 12px;
}
</style>