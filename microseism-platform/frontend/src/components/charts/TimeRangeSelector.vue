<template>
  <el-card class="time-range-selector" shadow="hover">
    <template #header>
      <div class="card-header">
        <span>时间范围选择</span>
        <div class="quick-actions">
          <el-button size="small" @click="resetToDefault">重置为前1/3</el-button>
          <el-button size="small" @click="showAllData">显示全部</el-button>
        </div>
      </div>
    </template>

    <div class="selector-content">
      <!-- 双滑块 -->
      <div class="slider-container">
        <el-slider
          v-model="sliderValue"
          range
          :min="0"
          :max="100"
          :marks="marks"
          @change="onSliderChange"
        />
      </div>

      <!-- 时间输入框 -->
      <div class="time-inputs">
        <el-form :inline="true">
          <el-form-item label="开始时间">
            <el-date-picker
              v-model="startTime"
              type="datetime"
              placeholder="选择开始时间"
              format="YYYY-MM-DD HH:mm:ss"
              value-format="YYYY-MM-DDTHH:mm:ss"
              @change="onTimeInputChange"
            />
          </el-form-item>
          <el-form-item label="结束时间">
            <el-date-picker
              v-model="endTime"
              type="datetime"
              placeholder="选择结束时间"
              format="YYYY-MM-DD HH:mm:ss"
              value-format="YYYY-MM-DDTHH:mm:ss"
              @change="onTimeInputChange"
            />
          </el-form-item>
        </el-form>
      </div>

      <!-- 状态信息 -->
      <div class="range-info">
        <el-text type="info" size="small">
          全部数据时间范围: {{ formatTime(props.minTime) }} ~ {{ formatTime(props.maxTime) }}
        </el-text>
        <el-text type="primary" size="small">
          当前选择: {{ formatTime(startTime) }} ~ {{ formatTime(endTime) }}
        </el-text>
        <el-text type="success" size="small">
          显示数据: {{ dataCount }} 条
        </el-text>
      </div>
    </div>
  </el-card>
</template>

<script setup lang="ts">
import { ref, watch, onMounted, computed } from 'vue'

interface Props {
  minTime: string  // ISO 格式时间字符串
  maxTime: string
  dataCount?: number
}

const props = withDefaults(defineProps<Props>(), {
  dataCount: 0
})

const emit = defineEmits<{
  (e: 'change', startTime: string, endTime: string): void
}>()

// 滑块值 [0-100]
const sliderValue = ref<[number, number]>([0, 100])

// 选中的时间范围
const startTime = ref('')
const endTime = ref('')

// 滑块标记
const marks = computed(() => ({
  0: '最早',
  33: '1/3',
  50: '中间',
  67: '2/3',
  100: '最晚'
}))

// 格式化时间显示
const formatTime = (time: string) => {
  if (!time) return '-'
  try {
    return new Date(time).toLocaleString('zh-CN', {
      year: 'numeric',
      month: '2-digit',
      day: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit'
    })
  } catch {
    return time
  }
}

// 根据滑块值计算时间范围
const calculateTimeFromSlider = (sliderValues: [number, number]) => {
  if (!props.minTime || !props.maxTime) return
  
  const minTimestamp = new Date(props.minTime).getTime()
  const maxTimestamp = new Date(props.maxTime).getTime()
  const duration = maxTimestamp - minTimestamp
  
  const startTimestamp = minTimestamp + duration * (sliderValues[0] / 100)
  const endTimestamp = minTimestamp + duration * (sliderValues[1] / 100)
  
  startTime.value = new Date(startTimestamp).toISOString()
  endTime.value = new Date(endTimestamp).toISOString()
}

// 根据时间计算滑块值
const calculateSliderFromTime = (start: string, end: string) => {
  if (!props.minTime || !props.maxTime || !start || !end) return
  
  const minTimestamp = new Date(props.minTime).getTime()
  const maxTimestamp = new Date(props.maxTime).getTime()
  const startTimestamp = new Date(start).getTime()
  const endTimestamp = new Date(end).getTime()
  const duration = maxTimestamp - minTimestamp
  
  if (duration === 0) {
    sliderValue.value = [0, 100]
    return
  }
  
  const startPercent = ((startTimestamp - minTimestamp) / duration) * 100
  const endPercent = ((endTimestamp - minTimestamp) / duration) * 100
  
  sliderValue.value = [
    Math.max(0, Math.min(100, startPercent)),
    Math.max(0, Math.min(100, endPercent))
  ]
}

// 滑块变化事件
const onSliderChange = (values: [number, number]) => {
  calculateTimeFromSlider(values)
  emit('change', startTime.value, endTime.value)
}

// 时间输入框变化事件
const onTimeInputChange = () => {
  if (startTime.value && endTime.value) {
    calculateSliderFromTime(startTime.value, endTime.value)
    emit('change', startTime.value, endTime.value)
  }
}

// 初始化默认范围（前 1/3）
const initializeDefaultRange = () => {
  if (!props.minTime || !props.maxTime) return
  
  const minTimestamp = new Date(props.minTime).getTime()
  const maxTimestamp = new Date(props.maxTime).getTime()
  const duration = maxTimestamp - minTimestamp
  
  // ✅ 修复：设置开始时间为最小时间
  startTime.value = props.minTime
  
  // 前 1/3 时间段的结束时间
  const endTimestamp = minTimestamp + duration * 0.33
  endTime.value = new Date(endTimestamp).toISOString()
  
  sliderValue.value = [0, 33]
  
  emit('change', startTime.value, endTime.value)
}

// 重置为默认（前1/3）
const resetToDefault = () => {
  initializeDefaultRange()
}

// 显示全部数据
const showAllData = () => {
  sliderValue.value = [0, 100]
  startTime.value = props.minTime
  endTime.value = props.maxTime
  
  emit('change', startTime.value, endTime.value)
}

// 监听 minTime 和 maxTime 变化
watch([() => props.minTime, () => props.maxTime], () => {
  if (props.minTime && props.maxTime) {
    initializeDefaultRange()
  }
}, { immediate: true })

onMounted(() => {
  if (props.minTime && props.maxTime) {
    initializeDefaultRange()
  }
})
</script>

<style scoped>
.time-range-selector {
  margin-bottom: 20px;
}

.card-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.quick-actions {
  display: flex;
  gap: 8px;
}

.selector-content {
  padding: 16px 0;
}

.slider-container {
  margin-bottom: 24px;
  padding: 0 8px;
}

.time-inputs {
  margin-bottom: 16px;
}

.range-info {
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding: 12px;
  background: #f5f7fa;
  border-radius: 4px;
}
</style>