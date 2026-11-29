<template>
  <div class="visualization-page">
    <div class="page-header">
      <h2>微震数据可视化</h2>
      <div class="header-actions">
        <el-segmented v-model="viewMode" :options="viewModeOptions" />
        <el-button type="primary" :loading="loading" @click="loadData">
          <el-icon><Refresh /></el-icon>
          刷新数据
        </el-button>
      </div>
    </div>

    <!-- 加载状态 -->
    <div v-if="loading" class="loading-container">
      <el-skeleton :rows="5" animated />
    </div>

    <!-- 错误提示 -->
    <el-alert 
      v-if="error" 
      type="error" 
      :title="error" 
      show-icon 
      closable
      @close="error = ''"
      style="margin-bottom: 20px"
    />

    <!-- 数据展示 -->
    <template v-if="!loading && filteredData.length > 0">
      <!-- 数据统计卡片 -->
      <el-card class="stats-card" shadow="hover" v-if="statistics">
        <template #header>
          <div class="card-header">
            <span>数据统计信息</span>
            <el-tag type="info">全部数据: {{ allData.length }} 条</el-tag>
            <el-tag type="success">当前显示: {{ filteredData.length }} 条</el-tag>
          </div>
        </template>
        <el-descriptions :column="3" border>
          <el-descriptions-item label="平均能量">
            {{ statistics.energy_mean.toFixed(2) }}
          </el-descriptions-item>
          <el-descriptions-item label="能量标准差">
            {{ statistics.energy_std.toFixed(2) }}
          </el-descriptions-item>
          <el-descriptions-item label="能量中位数">
            {{ statistics.energy_p50.toFixed(2) }}
          </el-descriptions-item>
          <el-descriptions-item label="X坐标范围">
            {{ statistics.coordinate_ranges.x }} m
          </el-descriptions-item>
          <el-descriptions-item label="Y坐标范围">
            {{ statistics.coordinate_ranges.y }} m
          </el-descriptions-item>
          <el-descriptions-item label="Z坐标范围">
            {{ statistics.coordinate_ranges.z }} m
          </el-descriptions-item>
        </el-descriptions>
      </el-card>

      <!-- 时间范围选择器 -->
      <TimeRangeSelector
        :min-time="timeRange.min"
        :max-time="timeRange.max"
        :data-count="filteredData.length"
        @change="onTimeRangeChange"
      />

      <!-- 统计信息 -->
      <el-row :gutter="20" class="stats-row">
        <el-col :span="6">
          <el-statistic title="数据总数" :value="allData.length" />
        </el-col>
        <el-col :span="6">
          <el-statistic title="当前显示" :value="filteredData.length" />
        </el-col>
        <el-col :span="6">
          <el-statistic 
            title="平均能量" 
            :value="avgEnergy" 
            :precision="2"
          />
        </el-col>
        <el-col :span="6">
          <el-statistic 
            title="最大能量" 
            :value="maxEnergy" 
            :precision="2"
          />
        </el-col>
      </el-row>

      <!-- 时间序列视图 (X-T, Y-T, Z-T) -->
      <template v-if="viewMode === 'time' || viewMode === 'all'">
        <el-divider content-position="left">
          <el-tag type="primary" size="large">
            <el-icon><TrendCharts /></el-icon>
            时间序列投影 (X-T, Y-T, Z-T)
          </el-tag>
        </el-divider>
        <div class="charts-grid">
          <MicroseismTimeSeriesChart
            :data="filteredData"
            axis="x"
            title="X坐标 - 时间序列"
          />
          <MicroseismTimeSeriesChart
            :data="filteredData"
            axis="y"
            title="Y坐标 - 时间序列"
          />
          <MicroseismTimeSeriesChart
            :data="filteredData"
            axis="z"
            title="Z坐标 - 时间序列"
          />
        </div>
      </template>

      <!-- 空间投影视图 (XY, XZ, YZ) -->
      <template v-if="viewMode === 'space' || viewMode === 'all'">
        <el-divider content-position="left">
          <el-tag type="success" size="large">
            <el-icon><Grid /></el-icon>
            空间投影 (XY, XZ, YZ)
          </el-tag>
        </el-divider>
        <div class="charts-grid">
          <SpatialProjectionChart
            :data="filteredData"
            axis-x="x"
            axis-y="y"
            title="XY平面投影 (俯视图)"
          />
          <SpatialProjectionChart
            :data="filteredData"
            axis-x="x"
            axis-y="z"
            title="XZ平面投影 (正视图)"
          />
          <SpatialProjectionChart
            :data="filteredData"
            axis-x="y"
            axis-y="z"
            title="YZ平面投影 (侧视图)"
          />
        </div>
      </template>

      <!-- 3D空间分布 -->
      <template v-if="viewMode === '3d' || viewMode === 'all'">
        <el-divider content-position="left">
          <el-tag type="warning" size="large">
            <el-icon><Monitor /></el-icon>
            3D 空间分布 (XY-T / XZ-T / YZ-T / XYZ)
          </el-tag>
        </el-divider>
        <div class="spatial-chart">
          <SpatialDistribution3D :data="filteredData" />
        </div>
      </template>
    </template>

    <!-- 空状态 -->
    <el-empty
      v-if="!loading && allData.length === 0"
      description="暂无数据，请先上传微震数据"
      :image-size="200"
    >
      <el-button type="primary" @click="$router.push('/data')">
        前往数据管理
      </el-button>
    </el-empty>
  </div>
</template>

<script setup lang="ts">
import { ref, computed, onMounted } from 'vue'
import { ElMessage } from 'element-plus'
import { Refresh, Monitor, TrendCharts, Grid } from '@element-plus/icons-vue'
import TimeRangeSelector from '@/components/charts/TimeRangeSelector.vue'
import MicroseismTimeSeriesChart from '@/components/charts/MicroseismTimeSeriesChart.vue'
import SpatialProjectionChart from '@/components/charts/SpatialProjectionChart.vue'
import SpatialDistribution3D from '@/components/charts/SpatialDistribution3D.vue'
import { getTimeSeriesData } from '@/services/visualizeApi'
import type { MicroseismData } from '@/services/dataApi'

const loading = ref(false)
const error = ref('')
const allData = ref<MicroseismData[]>([])
const filteredData = ref<MicroseismData[]>([])
const statistics = ref<any>(null)

// 视图模式 - 默认时间序列
const viewMode = ref<'time' | 'space' | '3d' | 'all'>('time')
const viewModeOptions = [
  { label: '时间序列', value: 'time' },
  { label: '空间投影', value: 'space' },
  { label: '3D视图', value: '3d' },
  { label: '全部视图', value: 'all' }
]

// 时间范围（全部数据的范围）
const timeRange = ref({
  min: '',
  max: ''
})

// 当前选择的时间范围
const selectedTimeRange = ref({
  start: '',
  end: ''
})

// 统计数据
const avgEnergy = computed(() => {
  if (filteredData.value.length === 0) return 0
  const sum = filteredData.value.reduce((acc, item) => acc + item.energy, 0)
  return sum / filteredData.value.length
})

const maxEnergy = computed(() => {
  if (filteredData.value.length === 0) return 0
  return Math.max(...filteredData.value.map(d => d.energy))
})

// 计算默认时间范围（前1/3）
const calculateDefaultTimeRange = (minTime: string, maxTime: string) => {
  const minTimestamp = new Date(minTime).getTime()
  const maxTimestamp = new Date(maxTime).getTime()
  
  const timeSpan = maxTimestamp - minTimestamp
  const oneThirdSpan = timeSpan / 3
  
  const defaultEndTimestamp = minTimestamp + oneThirdSpan
  
  return {
    start: minTime,
    end: new Date(defaultEndTimestamp).toISOString()
  }
}

// 根据时间范围过滤数据
const filterDataByTimeRange = (start: string, end: string) => {
  const startTime = new Date(start).getTime()
  const endTime = new Date(end).getTime()
  
  filteredData.value = allData.value.filter(item => {
    const itemTime = new Date(item.timestamp).getTime()
    return itemTime >= startTime && itemTime <= endTime
  })
}

// 加载数据
const loadData = async () => {
  try {
    loading.value = true
    error.value = ''
    
    const response = await getTimeSeriesData({ limit: 10000 })
    
    allData.value = response.data
    timeRange.value = response.time_range
    statistics.value = response.statistics
    
    const defaultRange = calculateDefaultTimeRange(
      response.time_range.min,
      response.time_range.max
    )
    
    selectedTimeRange.value = defaultRange
    filterDataByTimeRange(defaultRange.start, defaultRange.end)
    
    ElMessage.success({
      message: `加载了 ${response.data.length} 条数据，默认显示前 1/3 时间段（${filteredData.value.length} 条）`,
      duration: 3000
    })
  } catch (err: any) {
    console.error('加载数据失败:', err)
    error.value = err.response?.data?.detail || err.message || '加载数据失败'
    ElMessage.error(error.value)
  } finally {
    loading.value = false
  }
}

// 时间范围变化
const onTimeRangeChange = (start: string, end: string) => {
  selectedTimeRange.value = { start, end }
  filterDataByTimeRange(start, end)
  
  console.log(`时间范围: ${start} ~ ${end}, 数据量: ${filteredData.value.length}`)
  
  ElMessage.info({
    message: `已更新显示范围，当前显示 ${filteredData.value.length} 条数据`,
    duration: 2000
  })
}

onMounted(() => {
  loadData()
})
</script>

<style scoped>
.visualization-page {
  padding: 20px;
}

.page-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 24px;
}

.page-header h2 {
  margin: 0;
  font-size: 24px;
  color: #303133;
}

.header-actions {
  display: flex;
  gap: 16px;
  align-items: center;
}

.loading-container {
  padding: 40px;
}

.stats-card {
  margin-bottom: 20px;
}

.card-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
}

.stats-row {
  margin-bottom: 24px;
}

.charts-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(500px, 1fr));
  gap: 20px;
  margin-bottom: 20px;
}

.spatial-chart {
  margin-bottom: 24px;
}

:deep(.el-divider) {
  margin: 32px 0 20px 0;
}

:deep(.el-divider__text) {
  background-color: #f5f7fa;
  padding: 0 20px;
}

:deep(.el-tag .el-icon) {
  margin-right: 4px;
}

@media (max-width: 1400px) {
  .charts-grid {
    grid-template-columns: 1fr;
  }
}
</style>