<template>
  <div class="timeseries-chart">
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
        坐标范围: {{ coordRange.min.toFixed(2) }} ~ {{ coordRange.max.toFixed(2) }} 
        | 能量范围: {{ energyRange.min.toFixed(2) }} ~ {{ energyRange.max.toFixed(2) }}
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
  axis: 'x' | 'y' | 'z'
  title: string
}

const props = defineProps<Props>()

const chartRef = ref<HTMLDivElement>()
const chartInstance = ref<echarts.ECharts>()
const energyScale = ref(1)  // 改为1
const energyTransform = ref<'linear' | 'log' | 'sqrt'>('linear')  // 改为linear（原始值）
const normalizeCoords = ref(true)  // 默认归一化坐标

// 计算坐标范围
const coordRange = computed(() => {
  if (props.data.length === 0) return { min: 0, max: 0 }
  const coords = props.data.map(d => d[props.axis])
  return {
    min: Math.min(...coords),
    max: Math.max(...coords)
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
      // 对数变换，避免log(0)
      const logEnergy = Math.log10(energy + 1)
      const logMin = Math.log10(minEnergy + 1)
      const logMax = Math.log10(maxEnergy + 1)
      return (logEnergy - logMin) / (logMax - logMin || 1)
    
    case 'sqrt':
      // 平方根变换
      const sqrtEnergy = Math.sqrt(energy)
      const sqrtMin = Math.sqrt(minEnergy)
      const sqrtMax = Math.sqrt(maxEnergy)
      return (sqrtEnergy - sqrtMin) / (sqrtMax - sqrtMin || 1)
    
    default:
      // 线性归一化
      return (energy - minEnergy) / (maxEnergy - minEnergy || 1)
  }
}

// 坐标归一化函数
const normalizeCoordinate = (value: number, min: number, max: number): number => {
  if (!normalizeCoords.value) return value
  return (value - min) / (max - min || 1)
}

// 更新图表数据
const updateChart = () => {
  if (!chartInstance.value || props.data.length === 0) return

  const coords = props.data.map(d => d[props.axis])
  const minCoord = Math.min(...coords)
  const maxCoord = Math.max(...coords)

  const energies = props.data.map(d => d.energy)
  const minEnergy = Math.min(...energies)
  const maxEnergy = Math.max(...energies)

  // 准备数据：[时间戳, 坐标值(可能归一化), 能量, 原始坐标]
  const chartData = props.data.map(item => {
    const timestamp = new Date(item.timestamp).getTime()
    const rawCoord = item[props.axis]
    const normalizedCoord = normalizeCoordinate(rawCoord, minCoord, maxCoord)
    const energy = item.energy
    return [timestamp, normalizedCoord, energy, rawCoord]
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
        const [time, normCoord, energy, rawCoord] = params.data
        const date = new Date(time).toLocaleString('zh-CN')
        return `
          <div style="padding: 8px;">
            <div><strong>时间:</strong> ${date}</div>
            <div><strong>${props.axis.toUpperCase()}坐标(原始):</strong> ${rawCoord.toFixed(2)} m</div>
            ${normalizeCoords.value ? `<div><strong>${props.axis.toUpperCase()}坐标(归一化):</strong> ${normCoord.toFixed(3)}</div>` : ''}
            <div><strong>能量:</strong> ${energy.toFixed(2)}</div>
            <div style="color: #909399; font-size: 12px; margin-top: 4px;">
              能量变换: ${energyTransform.value === 'log' ? '对数' : energyTransform.value === 'sqrt' ? '平方根' : '线性'}
            </div>
          </div>
        `
      }
    },
    grid: {
      left: normalizeCoords.value ? 80 : 60,
      right: 40,
      top: 60,
      bottom: 60
    },
    xAxis: {
      type: 'time',
      name: '时间',
      nameLocation: 'middle',
      nameGap: 35,
      axisLabel: {
        formatter: (value: number) => {
          const date = new Date(value)
          return `${date.getMonth() + 1}/${date.getDate()}\n${String(date.getHours()).padStart(2, '0')}:${String(date.getMinutes()).padStart(2, '0')}`
        }
      }
    },
    yAxis: {
      type: 'value',
      name: normalizeCoords.value 
        ? `${props.axis.toUpperCase()}坐标 (归一化 0-1)` 
        : `${props.axis.toUpperCase()}坐标 (m)`,
      nameLocation: 'middle',
      nameGap: normalizeCoords.value ? 60 : 45,
      min: normalizeCoords.value ? 0 : undefined,
      max: normalizeCoords.value ? 1 : undefined
    },
    series: [
      {
        type: 'scatter',
        data: chartData,
        symbolSize: (data: number[]) => {
          const energy = data[2]
          // 应用能量变换后映射到半径（5-50像素）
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
        return typeof value === 'number' ? value.toFixed(2) : String(value)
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
  link.download = `microseism_${props.axis}_t_${energyTransform.value}_${timestamp}.png`
  link.click()
}

// 监听数据变化
watch(() => props.data, () => {
  nextTick(() => updateChart())
}, { deep: true })

// 监听能量缩放和变换方式
watch([energyScale, energyTransform], () => {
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
.timeseries-chart {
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
</style>