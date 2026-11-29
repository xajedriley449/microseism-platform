<template>
  <div class="spatial-projection-chart">
    <div class="chart-header">
      <h3>{{ title }}</h3>
      <div class="controls">
        <el-button size="small" @click="downloadImage">下载图片</el-button>
        <el-select v-model="energyScale" size="small" style="width: 140px">
          <el-option label="能量缩放 ×1" :value="1" />
          <el-option label="能量缩放 ×2" :value="2" />
          <el-option label="能量缩放 ×5" :value="5" />
          <el-option label="能量缩放 ×10" :value="10" />
        </el-select>
        <el-select v-model="energyTransform" size="small" style="width: 140px">
          <el-option label="能量原始值" value="linear" />
          <el-option label="能量对数(log)" value="log" />
          <el-option label="能量平方根(√)" value="sqrt" />
        </el-select>
        <el-checkbox v-model="normalizeCoords" @change="updateChart">
          归一化坐标
        </el-checkbox>
      </div>
    </div>
    <div ref="chartRef" class="chart-container"></div>
    <div class="chart-info">
      <el-text size="small" type="info">
        <template v-if="normalizeCoords">
          {{ axisX.toUpperCase() }}(归一化): 0.00 ~ 1.00 | 
          {{ axisY.toUpperCase() }}(归一化): 0.00 ~ 1.00 |
          原始范围: {{ axisX.toUpperCase() }}[{{ rangeX.min.toFixed(2) }} ~ {{ rangeX.max.toFixed(2) }}] 
          {{ axisY.toUpperCase() }}[{{ rangeY.min.toFixed(2) }} ~ {{ rangeY.max.toFixed(2) }}]
        </template>
        <template v-else>
          {{ axisX.toUpperCase() }}范围: {{ rangeX.min.toFixed(2) }} ~ {{ rangeX.max.toFixed(2) }} |
          {{ axisY.toUpperCase() }}范围: {{ rangeY.min.toFixed(2) }} ~ {{ rangeY.max.toFixed(2) }}
        </template>
        | 能量: {{ energyRange.min.toFixed(2) }} ~ {{ energyRange.max.toFixed(2) }}
      </el-text>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted, watch, nextTick, onUnmounted, computed } from 'vue'
import * as echarts from 'echarts'
import type { MicroseismData } from '@/services/dataApi'

interface Props {
  data: MicroseismData[]
  axisX: 'x' | 'y' | 'z'  // 横轴
  axisY: 'x' | 'y' | 'z'  // 纵轴
  title: string
}

const props = defineProps<Props>()

const chartRef = ref<HTMLDivElement>()
const chartInstance = ref<echarts.ECharts>()
const energyScale = ref(1)
const energyTransform = ref<'linear' | 'log' | 'sqrt'>('linear')
const normalizeCoords = ref(true)  // 默认开启归一化

// 计算X轴范围
const rangeX = computed(() => {
  if (props.data.length === 0) return { min: 0, max: 0 }
  const values = props.data.map(d => d[props.axisX])
  return {
    min: Math.min(...values),
    max: Math.max(...values)
  }
})

// 计算Y轴范围
const rangeY = computed(() => {
  if (props.data.length === 0) return { min: 0, max: 0 }
  const values = props.data.map(d => d[props.axisY])
  return {
    min: Math.min(...values),
    max: Math.max(...values)
  }
})

// 计算能量范围
const energyRange = computed(() => {
  if (props.data.length === 0) return { min: 0, max: 0 }
  const energies = props.data.map(d => d.energy)
  return {
    min: Math.min(...energies),
    max: Math.max(...energies)
  }
})

// 初始化图表
const initChart = () => {
  if (!chartRef.value) return
  
  chartInstance.value = echarts.init(chartRef.value)
  updateChart()
}

// 能量转换函数
const transformEnergy = (energy: number, minEnergy: number, maxEnergy: number): number => {
  switch (energyTransform.value) {
    case 'log':
      const logEnergy = Math.log10(energy + 1)
      const logMin = Math.log10(minEnergy + 1)
      const logMax = Math.log10(maxEnergy + 1)
      return (logEnergy - logMin) / (logMax - logMin || 1)
    
    case 'sqrt':
      const sqrtEnergy = Math.sqrt(energy)
      const sqrtMin = Math.sqrt(minEnergy)
      const sqrtMax = Math.sqrt(maxEnergy)
      return (sqrtEnergy - sqrtMin) / (sqrtMax - sqrtMin || 1)
    
    default:
      return (energy - minEnergy) / (maxEnergy - minEnergy || 1)
  }
}

// 坐标归一化函数
const normalizeValue = (value: number, min: number, max: number): number => {
  if (!normalizeCoords.value) return value
  const range = max - min
  return range === 0 ? 0.5 : (value - min) / range
}

// 更新图表数据
const updateChart = () => {
  if (!chartInstance.value || props.data.length === 0) return

  const energies = props.data.map(d => d.energy)
  const minEnergy = Math.min(...energies)
  const maxEnergy = Math.max(...energies)

  const minX = rangeX.value.min
  const maxX = rangeX.value.max
  const minY = rangeY.value.min
  const maxY = rangeY.value.max

  // 准备数据：[x轴值(可能归一化), y轴值(可能归一化), 能量, 原始x, 原始y]
  const chartData = props.data.map(item => {
    const rawX = item[props.axisX]
    const rawY = item[props.axisY]
    const normalizedX = normalizeValue(rawX, minX, maxX)
    const normalizedY = normalizeValue(rawY, minY, maxY)
    const energy = item.energy
    return [normalizedX, normalizedY, energy, rawX, rawY]
  })

  const option: echarts.EChartsOption = {
    title: {
      text: props.title,
      left: 'center',
      top: 10
    },
    tooltip: {
      trigger: 'item',
      formatter: (params: any) => {
        const [normX, normY, energy, rawX, rawY] = params.data
        return `
          <div style="padding: 8px;">
            <div><strong>${props.axisX.toUpperCase()}坐标(原始):</strong> ${rawX.toFixed(2)} m</div>
            ${normalizeCoords.value ? `<div><strong>${props.axisX.toUpperCase()}坐标(归一化):</strong> ${normX.toFixed(3)}</div>` : ''}
            <div><strong>${props.axisY.toUpperCase()}坐标(原始):</strong> ${rawY.toFixed(2)} m</div>
            ${normalizeCoords.value ? `<div><strong>${props.axisY.toUpperCase()}坐标(归一化):</strong> ${normY.toFixed(3)}</div>` : ''}
            <div><strong>能量:</strong> ${energy.toFixed(2)}</div>
            <div style="color: #909399; font-size: 12px; margin-top: 4px;">
              能量变换: ${energyTransform.value === 'log' ? '对数' : energyTransform.value === 'sqrt' ? '平方根' : '线性'}
            </div>
          </div>
        `
      }
    },
    grid: {
      left: normalizeCoords.value ? 90 : 60,
      right: 40,
      top: 60,
      bottom: 60
    },
    xAxis: {
      type: 'value',
      name: normalizeCoords.value 
        ? `${props.axisX.toUpperCase()}坐标 (归一化 0-1)` 
        : `${props.axisX.toUpperCase()}坐标 (m)`,
      nameLocation: 'middle',
      nameGap: 35,
      min: normalizeCoords.value ? 0 : undefined,
      max: normalizeCoords.value ? 1 : undefined
    },
    yAxis: {
      type: 'value',
      name: normalizeCoords.value 
        ? `${props.axisY.toUpperCase()}坐标 (归一化 0-1)` 
        : `${props.axisY.toUpperCase()}坐标 (m)`,
      nameLocation: 'middle',
      nameGap: normalizeCoords.value ? 65 : 45,
      min: normalizeCoords.value ? 0 : undefined,
      max: normalizeCoords.value ? 1 : undefined
    },
    series: [
      {
        type: 'scatter',
        data: chartData,
        symbolSize: (data: number[]) => {
          const energy = data[2]
          const transformedEnergy = transformEnergy(energy, minEnergy, maxEnergy)
          return 5 + transformedEnergy * 45 * energyScale.value
        },
        itemStyle: {
          color: (params: any) => {
            const energy = params.data[2]
            const transformedEnergy = transformEnergy(energy, minEnergy, maxEnergy)
            // 能量映射到颜色（蓝色→绿色→黄色→红色）
            const hue = (1 - transformedEnergy) * 240
            return `hsl(${hue}, 70%, 50%)`
          },
          opacity: 0.7
        },
        emphasis: {
          itemStyle: {
            opacity: 1,
            borderColor: '#333',
            borderWidth: 2
          }
        }
      }
    ],
    visualMap: {
      show: true,
      min: minEnergy,
      max: maxEnergy,
      dimension: 2,
      text: ['高能量', '低能量'],
      calculable: true,
      inRange: {
        color: ['#0000ff', '#00ff00', '#ffff00', '#ff0000']
      },
      right: 10,
      top: 'middle',
      formatter: (value: any) => {
        if (typeof value === 'number') {
          return value.toFixed(2)
        }
        return String(value)
      }
    }
  }

  chartInstance.value.setOption(option, true)
}

// 下载图片
const downloadImage = () => {
  if (!chartInstance.value) return
  
  const url = chartInstance.value.getDataURL({
    type: 'png',
    pixelRatio: 2,
    backgroundColor: '#fff'
  })
  
  const link = document.createElement('a')
  link.href = url
  const timestamp = new Date().toISOString().slice(0, 19).replace(/:/g, '-')
  const normFlag = normalizeCoords.value ? '_norm' : ''
  link.download = `microseism_${props.axisX}${props.axisY}${normFlag}_${energyTransform.value}_${timestamp}.png`
  link.click()
}

// 监听数据变化
watch(() => props.data, () => {
  nextTick(() => updateChart())
}, { deep: true })

// 监听能量缩放和变换方式
watch([energyScale, energyTransform, normalizeCoords], () => {
  updateChart()
})

// 响应式调整
const handleResize = () => {
  chartInstance.value?.resize()
}

onMounted(() => {
  initChart()
  window.addEventListener('resize', handleResize)
})

onUnmounted(() => {
  window.removeEventListener('resize', handleResize)
  chartInstance.value?.dispose()
})
</script>

<style scoped>
.spatial-projection-chart {
  background: white;
  border-radius: 8px;
  padding: 16px;
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
}

.chart-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 12px;
}

.chart-header h3 {
  margin: 0;
  font-size: 16px;
  color: #303133;
}

.controls {
  display: flex;
  gap: 8px;
  align-items: center;
}

.chart-container {
  width: 100%;
  height: 400px;
}

.chart-info {
  margin-top: 8px;
  padding: 8px;
  background: #f5f7fa;
  border-radius: 4px;
  text-align: center;
}

:deep(.el-text) {
  line-height: 1.6;
}
</style>