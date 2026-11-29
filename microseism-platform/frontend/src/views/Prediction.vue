<template>
  <div class="prediction-page">
    <div class="page-header">
      <h2>时空预测分析 - 四维时空联动 (T-X-Y-Z)</h2>
      <div class="header-actions">
        <!-- ✅ 新增：联动开关 -->
        <el-switch v-model="enableLinkage" active-text="启用四维联动" inactive-text="独立浏览" style="margin-right: 15px;"/>
        <el-button type="primary" :loading="loading" @click="loadAllViews">
          <el-icon><Refresh /></el-icon>
          重新拉取后端数据
        </el-button>
      </div>
    </div>

    <!-- ✅ 参数配置面板 -->
    <el-card class="params-card" shadow="hover" style="margin-bottom: 20px;">
      <template #header>
        <div class="card-header">
          <span>数据源参数配置 (纯数据请求)</span>
        </div>
      </template>
      <el-form :inline="true" :model="txyzParams" class="params-form">
        <el-form-item label="融合模式">
          <el-select v-model="txyzParams.fusion_mode" style="width: 150px">
            <el-option label="cov3" value="cov3" />
            <el-option label="e_data" value="e_data" />
            <el-option label="t_cov1" value="t_cov1" />
            <el-option label="xyz_cov2" value="xyz_cov2" />
          </el-select>
        </el-form-item>
        <el-form-item label="原图数据源">
          <el-select v-model="txyzParams.data_type" style="width: 150px">
            <el-option label="e_data" value="e_data" />
            <el-option label="t_cov1" value="t_cov1" />
            <el-option label="xyz_cov2" value="xyz_cov2" />
          </el-select>
        </el-form-item>
        <el-form-item>
          <el-button type="primary" @click="loadAllViews" :loading="loading">应用并加载</el-button>
        </el-form-item>
      </el-form>
    </el-card>

    <!-- 时间范围选择（本地过滤） -->
    <el-card class="time-range-card" shadow="hover">
      <template #header>
        <div class="card-header">
          <span>本地时间范围过滤（瞬间响应）</span>
          <div class="quick-actions">
            <el-button size="small" @click="resetToDefault">选择前1/3</el-button>
            <el-button size="small" @click="showAllData">显示全部</el-button>
          </div>
        </div>
      </template>
      
      <div class="selector-content">
        <div class="slider-container">
          <el-slider v-model="sliderValue" range :min="0" :max="100" :marks="sliderMarks" @change="onSliderChange" :disabled="!hasDateRange" />
        </div>
        <div class="time-inputs">
          <el-form :inline="true">
            <el-form-item label="开始日期">
              <el-date-picker v-model="startDate" type="date" placeholder="选择开始日期" format="YYYY-MM-DD" value-format="YYYY-MM-DD" @change="onDateInputChange" />
            </el-form-item>
            <el-form-item label="结束日期">
              <el-date-picker v-model="endDate" type="date" placeholder="选择结束日期" format="YYYY-MM-DD" value-format="YYYY-MM-DD" @change="onDateInputChange" />
            </el-form-item>
          </el-form>
        </div>
        <div class="range-info">
          <el-text type="info" size="small">全部数据范围: {{ fullDateRange.min || '-' }} ~ {{ fullDateRange.max || '-' }}</el-text>
          <el-text type="primary" size="small">当前选择: {{ startDate || '-' }} ~ {{ endDate || '-' }}</el-text>
        </div>
      </div>
    </el-card>

    <div v-if="loading" class="loading-container">
      <el-skeleton :rows="5" animated />
    </div>

    <el-alert v-if="error" type="error" :title="error" show-icon closable @close="error = ''" style="margin: 20px 0" />
    <el-empty v-if="!loading && !hasAnyData" description="暂无图像数据" :image-size="200" />

    <!-- 六个视角展示区 -->
    <template v-if="!loading && hasAnyData">
      <el-card class="view-selector-card" shadow="hover" style="margin-top: 20px;">
        <el-radio-group v-model="activeView" size="large">
          <el-radio-button v-for="view in viewsConfig" :key="view.key" :value="view.key">
            {{ view.title }}
          </el-radio-button>
        </el-radio-group>
      </el-card>

      <!-- 动态循环渲染 6 个视角 (两行三列) -->
      <el-row :gutter="16" style="margin-top: 20px;">
        <el-col :xs="24" :sm="24" :md="8" :lg="8" :xl="8" v-for="view in viewsConfig" :key="view.key">
          <el-card class="view-card" :class="[{ active: activeView === view.key }]" shadow="hover" :style="{ borderLeft: activeView === view.key ? `4px solid ${view.colorHex}` : `4px solid ${view.colorHex}66` }">
            <template #header>
              <div class="view-header-compact">
                <el-tag :type="view.color" size="small" effect="dark">{{ view.title }}</el-tag>
                <el-text type="info" size="small">{{ view.subTitle }}</el-text>
              </div>
            </template>

            <template v-if="filteredViewsData[view.key]">
              <div class="stats-compact">
                <el-statistic title="原始" :value="filteredViewsData[view.key].original_frames.length" :value-style="{ fontSize: '16px' }" />
                <el-statistic title="预测" :value="filteredViewsData[view.key].predicted_frames.length" :value-style="{ fontSize: '16px' }" />
                <el-statistic title="总帧" :value="filteredViewsData[view.key].combined_frames.length" :value-style="{ fontSize: '16px' }" />
              </div>

              <!-- ✅ 添加联动相关的事件与 Props -->
              <el-tabs v-model="activeTabs[view.key]" type="card" class="compact-tabs">
                <el-tab-pane label="原始" name="original">
                  <ImageFrameViewer 
                    :frames="filteredViewsData[view.key].original_frames" 
                    title="" 
                    :enable-colormap="true" 
                    default-colormap="magma"
                    :viewKey="view.key"
                    :crosshairX="enableLinkage ? getCrosshairForView(view.key, 'x') : null"
                    :crosshairY="enableLinkage ? getCrosshairForView(view.key, 'y') : null"
                    :globalSyncIndex="enableLinkage ? globalSyncFrameIndex : null"
                    @hover="handleViewerHover"
                    @frameChange="handleFrameChange"
                  />
                </el-tab-pane>
                <el-tab-pane label="预测" name="predicted">
                  <ImageFrameViewer 
                    :frames="filteredViewsData[view.key].predicted_frames" 
                    title="" 
                    :enable-colormap="true" 
                    default-colormap="magma"
                    :viewKey="view.key"
                    :crosshairX="enableLinkage ? getCrosshairForView(view.key, 'x') : null"
                    :crosshairY="enableLinkage ? getCrosshairForView(view.key, 'y') : null"
                    :globalSyncIndex="enableLinkage ? globalSyncFrameIndex : null"
                    @hover="handleViewerHover"
                    @frameChange="handleFrameChange"
                  />
                </el-tab-pane>
                <el-tab-pane label="完整" name="combined">
                  <ImageFrameViewer 
                    :frames="filteredViewsData[view.key].combined_frames" 
                    title="" 
                    :boundary-index="filteredViewsData[view.key].boundary_index" 
                    :enable-colormap="true" 
                    default-colormap="magma"
                    :viewKey="view.key"
                    :crosshairX="enableLinkage ? getCrosshairForView(view.key, 'x') : null"
                    :crosshairY="enableLinkage ? getCrosshairForView(view.key, 'y') : null"
                    :globalSyncIndex="enableLinkage ? globalSyncFrameIndex : null"
                    @hover="handleViewerHover"
                    @frameChange="handleFrameChange"
                  />
                </el-tab-pane>
              </el-tabs>
            </template>
            <el-empty v-else description="暂无数据" :image-size="80" />
          </el-card>
        </el-col>
      </el-row>
    </template>
  </div>
</template>

<script setup lang="ts">
import { ref, computed, onMounted } from 'vue'
import { ElMessage } from 'element-plus'
import { Refresh } from '@element-plus/icons-vue'
import ImageFrameViewer from '@/components/prediction/ImageFrameViewer.vue'
import { 
  getTxyzPredictionFrames,
  type PredictionFramesResponse,
  type ImageFrameInfo
} from '@/services/predictionApi'

const loading = ref(false)
const error = ref('')

const txyzParams = ref({
  fusion_mode: 'cov3',
  data_type: 'e_data'
})

// ================= 联动核心逻辑 =================
const enableLinkage = ref(true)

const activeDims = ref({
  T: null as number | null,
  X: null as number | null,
  Y: null as number | null,
  Z: null as number | null,
})

const globalSyncFrameIndex = ref<number | null>(null)

const handleViewerHover = (viewKey: string, pctX: number | null, pctY: number | null) => {
  if (!enableLinkage.value) return
  if (pctX === null || pctY === null) {
    activeDims.value = { T: null, X: null, Y: null, Z: null }
    return
  }
  const [dim1, dim2] = viewKey.split('') 
  activeDims.value[dim1.toUpperCase() as 'X'|'Y'|'Z'|'T'] = pctX
  activeDims.value[dim2.toUpperCase() as 'X'|'Y'|'Z'|'T'] = pctY
}

const handleFrameChange = (newIndex: number) => {
  if (enableLinkage.value) {
    globalSyncFrameIndex.value = newIndex
  }
}

const getCrosshairForView = (viewKey: string, axis: 'x' | 'y') => {
  const targetDim = viewKey.split('')[axis === 'x' ? 0 : 1].toUpperCase() as 'X'|'Y'|'Z'|'T'
  return activeDims.value[targetDim]
}
// ================================================

const viewsConfig = [
  { key: 'tx', title: 'T-X 投影', subTitle: '时间-X坐标', color: 'primary', colorHex: '#409EFF' },
  { key: 'ty', title: 'T-Y 投影', subTitle: '时间-Y坐标', color: 'success', colorHex: '#67C23A' },
  { key: 'tz', title: 'T-Z 投影', subTitle: '时间-Z坐标', color: 'warning', colorHex: '#E6A23C' },
  { key: 'xy', title: 'X-Y 投影', subTitle: '空间 X-Y', color: 'danger', colorHex: '#F56C6C' },
  { key: 'xz', title: 'X-Z 投影', subTitle: '空间 X-Z', color: 'info', colorHex: '#909399' },
  { key: 'yz', title: 'Y-Z 投影', subTitle: '空间 Y-Z', color: 'primary', colorHex: '#409EFF' }
]

const rawViewsData = ref<Record<string, PredictionFramesResponse>>({})
const activeView = ref<string>('tx')
const activeTabs = ref<Record<string, string>>({
  tx: 'original', ty: 'original', tz: 'original',
  xy: 'original', xz: 'original', yz: 'original'
})

const hasAnyData = computed(() => Object.values(rawViewsData.value).some(v => v !== undefined))

const fullDateRange = ref({ min: '', max: '' })
const hasDateRange = computed(() => fullDateRange.value.min && fullDateRange.value.max)
const startDate = ref<string>('')
const endDate = ref<string>('')

const sliderValue = ref<[number, number]>([0, 100])
const sliderMarks = computed(() => ({ 0: '最早', 33: '1/3', 50: '中间', 67: '2/3', 100: '最晚' }))

const filterFramesByDate = (frames: ImageFrameInfo[], start: string, end: string) => {
  if (!start || !end) return frames
  const startMs = new Date(start).getTime()
  const endMs = new Date(end).getTime() + 24 * 60 * 60 * 1000 - 1
  return frames.filter(f => {
    if (f.date.startsWith('future_')) return true
    const time = new Date(f.date.split('_')[0]).getTime()
    return time >= startMs && time <= endMs
  })
}

const filteredViewsData = computed(() => {
  const result: Record<string, any> = {}
  viewsConfig.forEach(view => {
    const raw = rawViewsData.value[view.key]
    if (raw) {
      const filteredOrig = filterFramesByDate(raw.original_frames, startDate.value, endDate.value)
      const filteredPred = filterFramesByDate(raw.predicted_frames, startDate.value, endDate.value)
      result[view.key] = {
        original_frames: filteredOrig,
        predicted_frames: filteredPred,
        combined_frames: [...filteredOrig, ...filteredPred],
        boundary_index: filteredOrig.length
      }
    }
  })
  return result
})

const calculateDateRangeFromSlider = (sliderValues: [number, number]) => {
  if (!hasDateRange.value) return
  const minTime = new Date(fullDateRange.value.min.split('_')[0]).getTime()
  const maxTime = new Date(fullDateRange.value.max.split('_')[0]).getTime()
  const totalDuration = maxTime - minTime
  const startTime = minTime + totalDuration * (sliderValues[0] / 100)
  const endTime = minTime + totalDuration * (sliderValues[1] / 100)
  startDate.value = new Date(startTime).toISOString().split('T')[0]
  endDate.value = new Date(endTime).toISOString().split('T')[0]
}

const calculateSliderFromDates = (start: string, end: string) => {
  if (!hasDateRange.value || !start || !end) return
  const minTime = new Date(fullDateRange.value.min.split('_')[0]).getTime()
  const maxTime = new Date(fullDateRange.value.max.split('_')[0]).getTime()
  const startTime = new Date(start).getTime()
  const endTime = new Date(end).getTime()
  const totalDuration = maxTime - minTime
  
  if (totalDuration === 0) { sliderValue.value = [0, 100]; return }
  
  const startPercent = ((startTime - minTime) / totalDuration) * 100
  const endPercent = ((endTime - minTime) / totalDuration) * 100
  sliderValue.value = [Math.max(0, Math.min(100, startPercent)), Math.max(0, Math.min(100, endPercent))]
}

const onSliderChange = (values: [number, number]) => calculateDateRangeFromSlider(values)
const onDateInputChange = () => { if (startDate.value && endDate.value) calculateSliderFromDates(startDate.value, endDate.value) }
const resetToDefault = () => { sliderValue.value = [0, 33]; calculateDateRangeFromSlider([0, 33]) }
const showAllData = () => { sliderValue.value = [0, 100]; calculateDateRangeFromSlider([0, 100]) }

const loadAllViews = async () => {
  loading.value = true
  error.value = ''
  
  try {
    const baseParams = {
      fusion_mode: txyzParams.value.fusion_mode,
      data_type: txyzParams.value.data_type,
      vis_type: 'raw_interp' // 强制读取纯灰度图
    }

    const promises = viewsConfig.map(view => getTxyzPredictionFrames({ ...baseParams, view_type: view.key }))
    const results = await Promise.allSettled(promises)

    viewsConfig.forEach((view, index) => {
      const res = results[index]
      rawViewsData.value[view.key] = res.status === 'fulfilled' ? res.value : undefined as any
    })

    const validView = viewsConfig.find(v => rawViewsData.value[v.key]?.original_frames.length > 0)
    if (validView) {
        const frames = rawViewsData.value[validView.key].original_frames
        fullDateRange.value = { min: frames[0].date.split('_')[0], max: frames[frames.length - 1].date.split('_')[0] }
        if (!startDate.value) showAllData()
        else calculateSliderFromDates(startDate.value, endDate.value)
    }

    const successCount = results.filter(d => d.status === 'fulfilled').length
    
    if (successCount === 0) {
      error.value = '所有视角数据加载失败，请检查参数或后端服务'
      ElMessage.error(error.value)
    } else if (successCount < 6) {
      ElMessage.warning(`部分视角数据加载成功（${successCount}/6）`)
    } else {
      ElMessage.success('6个视角原始数据加载成功，特效渲染均由前端实时完成！')
    }
  } catch (err: any) {
    console.error('加载数据失败:', err)
    error.value = err.response?.data?.detail || err.message || '加载失败'
    ElMessage.error(error.value)
  } finally {
    loading.value = false
  }
}

onMounted(() => {
  loadAllViews()
})
</script>

<style scoped>
.prediction-page { padding: 20px; }
.page-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 24px; }
.page-header h2 { margin: 0; font-size: 24px; color: #303133; }
.header-actions { display: flex; gap: 12px; align-items: center; }
.params-card { margin-bottom: 20px; }
.params-form { display: flex; flex-wrap: wrap; gap: 16px; align-items: flex-end; }
.params-form .el-form-item { margin-bottom: 0; }
.time-range-card { margin-bottom: 20px; }
.card-header { display: flex; justify-content: space-between; align-items: center; }
.quick-actions { display: flex; gap: 8px; }
.selector-content { padding: 16px 0; }
.slider-container { margin-bottom: 24px; padding: 0 8px; }
.time-inputs { margin-bottom: 16px; }
.range-info { display: flex; justify-content: space-between; padding: 12px; background: #f5f7fa; border-radius: 4px; }
.loading-container { padding: 40px; }
.view-selector-card { text-align: center; }
.view-selector-card :deep(.el-card__body) { padding: 16px; }
.view-card { height: 100%; transition: all 0.3s; margin-bottom: 16px; }
.view-card.active { box-shadow: 0 4px 12px rgba(64, 158, 255, 0.3); }
.view-card:hover { transform: translateY(-4px); box-shadow: 0 6px 16px rgba(0, 0, 0, 0.15); }
.view-header-compact { display: flex; justify-content: space-between; align-items: center; }
.stats-compact { display: flex; justify-content: space-around; margin-bottom: 12px; padding: 12px; background: #f5f7fa; border-radius: 4px; }
.stats-compact :deep(.el-statistic__head) { font-size: 12px; }
.stats-compact :deep(.el-statistic__content) { font-size: 16px; }
.compact-tabs :deep(.el-tabs__header) { margin-bottom: 8px; }
.compact-tabs :deep(.el-tabs__item) { padding: 0 12px; font-size: 13px; }
@media (max-width: 992px) { .view-card { margin-bottom: 16px; } }
</style>
