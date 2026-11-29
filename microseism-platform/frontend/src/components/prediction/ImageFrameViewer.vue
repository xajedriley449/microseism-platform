<template>
  <div class="image-frame-viewer">
    <div class="viewer-header">
      <h3>{{ title }}</h3>
      <el-space wrap>
        <el-tag :type="currentFrame?.frame_type === 'original' ? 'success' : 'warning'">
          {{ currentFrame?.frame_type === 'original' ? '原始图像' : '预测图像' }}
        </el-tag>
        <el-tag type="info">{{ currentFrame?.date }}</el-tag>
        <el-tag>{{ currentFrame?.filename }}</el-tag>
        
        <el-divider direction="vertical" />
        <span style="font-size: 14px; color: #606266;">缩放:</span>
        <el-button-group size="small">
          <el-button @click="zoomOut" :disabled="zoomLevel <= 0.5">
            <el-icon><ZoomOut /></el-icon>
          </el-button>
          <el-button @click="resetZoom">
            {{ Math.round(zoomLevel * 100) }}%
          </el-button>
          <el-button @click="zoomIn" :disabled="zoomLevel >= 3">
            <el-icon><ZoomIn /></el-icon>
          </el-button>
        </el-button-group>
        
        <!-- ✅ 颜色映射切换 -->
        <template v-if="enableColormap">
          <el-divider direction="vertical" />
          <span style="font-size: 14px; color: #606266;">颜色映射:</span>
          <el-radio-group v-model="colormapType" size="small">
            <el-radio-button value="gray">灰度</el-radio-button>
            <el-radio-button value="magma">Magma</el-radio-button>
            <el-radio-button value="turbo">Turbo</el-radio-button>
            <el-radio-button value="viridis">Viridis</el-radio-button>
          </el-radio-group>
          <el-switch v-model="enableCDF" active-text="增强" style="margin-left: 12px;"/>
        </template>
      </el-space>
    </div>

    <!-- 空状态 -->
    <el-empty v-if="frames.length === 0" description="暂无图像数据" :image-size="200" />

    <template v-else>
      <div class="image-container" ref="imageContainer" 
           @wheel.prevent="handleWheel" 
           @mousedown="handleMouseDown" 
           @mousemove="handleMouseMove" 
           @mouseup="handleMouseUp" 
           @mouseleave="handleMouseLeave">
        <div v-if="imageLoading" class="loading-overlay">
          <el-icon class="is-loading"><Loading /></el-icon>
          <span>加载中...</span>
        </div>
        
        <!-- 原来的底层图像渲染 Canvas -->
        <canvas 
          ref="displayCanvas" class="frame-canvas"
          :style="{ display: canvasReady ? 'block' : 'none', transform: `scale(${zoomLevel}) translate(${panX}px, ${panY}px)`, cursor: isDragging ? 'grabbing' : (zoomLevel > 1 ? 'grab' : 'crosshair') }"
        ></canvas>
        
        <!-- 新增：顶层透明十字准星画布 -->
        <canvas
          ref="crosshairCanvas" class="crosshair-canvas"
          :style="{ display: canvasReady ? 'block' : 'none', transform: `scale(${zoomLevel}) translate(${panX}px, ${panY}px)`, pointerEvents: 'none' }"
        ></canvas>

        <img ref="sourceImage" :src="currentImageUrl" :key="currentImageUrl" alt="源图像" @load="onImageLoad" @error="onImageError" style="display: none;" crossorigin="anonymous" />
      </div>

      <div class="slider-container">
        <el-slider v-model="currentIndex" :min="0" :max="Math.max(0, frames.length - 1)" :marks="sliderMarks" :format-tooltip="formatTooltip" @input="onSliderInput" />
        <div class="frame-info">
          <span>帧: {{ currentIndex + 1 }} / {{ frames.length }}</span>
          <span v-if="boundaryIndex >= 0">分界点: {{ boundaryIndex + 1 }}</span>
          <span v-if="zoomLevel !== 1">缩放: {{ Math.round(zoomLevel * 100) }}%</span>
        </div>
      </div>

      <div class="controls">
        <el-button-group>
          <el-button :disabled="currentIndex === 0" @click="prevFrame"><el-icon><ArrowLeft /></el-icon>上一帧</el-button>
          <el-button @click="togglePlay"><el-icon><VideoPlay v-if="!isPlaying" /><VideoPause v-else /></el-icon>{{ isPlaying ? '暂停' : '播放' }}</el-button>
          <el-button :disabled="currentIndex === frames.length - 1" @click="nextFrame">下一帧<el-icon><ArrowRight /></el-icon></el-button>
        </el-button-group>
        
        <el-select v-model="playSpeed" style="width: 120px" size="small">
          <el-option label="0.5x" :value="2000" />
          <el-option label="1x" :value="1000" />
          <el-option label="2x" :value="500" />
          <el-option label="4x" :value="250" />
        </el-select>
      </div>
    </template>
  </div>
</template>

<script setup lang="ts">
import { ref, computed, watch, onUnmounted, nextTick } from 'vue'
import { ElMessage } from 'element-plus'
import { Loading, ArrowLeft, ArrowRight, VideoPlay, VideoPause, ZoomIn, ZoomOut } from '@element-plus/icons-vue'
import type { ImageFrameInfo } from '@/services/predictionApi'

interface Props {
  frames: ImageFrameInfo[]
  title?: string
  boundaryIndex?: number
  enableColormap?: boolean
  defaultColormap?: 'gray' | 'magma' | 'turbo' | 'viridis'
  viewKey?: string         // 标识当前是哪个视图 (xy, xz 等)
  crosshairX?: number | null  // 父组件传来的 X 准星比例 (0-1)
  crosshairY?: number | null  // 父组件传来的 Y 准星比例 (0-1)
  globalSyncIndex?: number | null // 父组件强制同步的帧索引
}

const props = withDefaults(defineProps<Props>(), {
  title: '图像序列',
  boundaryIndex: -1,
  enableColormap: false,
  defaultColormap: 'turbo',
  viewKey: '',
  crosshairX: null,
  crosshairY: null,
  globalSyncIndex: null
})

// 向父组件报告鼠标位置和帧切换
const emit = defineEmits<{
  (e: 'hover', viewKey: string, percentX: number | null, percentY: number | null): void,
  (e: 'frameChange', newIndex: number): void
}>()

const currentIndex = ref(0)
const imageLoading = ref(false)
const isPlaying = ref(false)
const playSpeed = ref(1000)

const colormapType = ref<'gray' | 'magma' | 'turbo' | 'viridis'>(props.defaultColormap)
const enableCDF = ref(false)

const canvasReady = ref(false)

const zoomLevel = ref(1.5)
const panX = ref(0)
const panY = ref(0)
const isDragging = ref(false)
const dragStartX = ref(0)
const dragStartY = ref(0)
const dragStartPanX = ref(0)
const dragStartPanY = ref(0)

const sourceImage = ref<HTMLImageElement>()
const displayCanvas = ref<HTMLCanvasElement>()
const crosshairCanvas = ref<HTMLCanvasElement>()
const imageContainer = ref<HTMLDivElement>()

let playTimer: number | null = null

const currentFrame = computed(() => {
  if (props.frames.length === 0) return null
  return props.frames[currentIndex.value] || null
})

const API_BASE = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000'

const currentImageUrl = computed(() => {
  if (!currentFrame.value) return ''
  const timestamp = new Date().getTime()
  return `${API_BASE}${currentFrame.value.url}?t=${timestamp}`
})

const sliderMarks = computed(() => {
  if (props.boundaryIndex < 0 || props.frames.length === 0) return {}
  return { [props.boundaryIndex]: { style: { color: '#f56c6c' }, label: '分界点' } }
})

const emitFrameChange = () => { emit('frameChange', currentIndex.value) }

const zoomIn = () => { zoomLevel.value = Math.min(3, zoomLevel.value + 0.25) }
const zoomOut = () => { zoomLevel.value = Math.max(0.5, zoomLevel.value - 0.25); if (zoomLevel.value === 1) { panX.value = 0; panY.value = 0 } }
const resetZoom = () => { zoomLevel.value = 1.5; panX.value = 0; panY.value = 0 }

const handleWheel = (e: WheelEvent) => {
  const delta = e.deltaY > 0 ? -0.1 : 0.1
  const newZoom = Math.max(0.5, Math.min(3, zoomLevel.value + delta))
  if (newZoom !== zoomLevel.value) {
    zoomLevel.value = newZoom
    if (zoomLevel.value <= 1.5) { panX.value = 0; panY.value = 0 }
  }
}

const handleMouseDown = (e: MouseEvent) => {
  if (zoomLevel.value > 1.5) {
    isDragging.value = true
    dragStartX.value = e.clientX
    dragStartY.value = e.clientY
    dragStartPanX.value = panX.value
    dragStartPanY.value = panY.value
  }
}

const handleMouseMove = (e: MouseEvent) => {
  if (isDragging.value && zoomLevel.value > 1) {
    panX.value = dragStartPanX.value + (e.clientX - dragStartX.value) / zoomLevel.value
    panY.value = dragStartPanY.value + (e.clientY - dragStartY.value) / zoomLevel.value
  } else {
    // 计算鼠标悬停比例并传给父组件
    const rect = displayCanvas.value?.getBoundingClientRect()
    if (rect && props.viewKey) {
      let percentX = (e.clientX - rect.left) / rect.width
      let percentY = (e.clientY - rect.top) / rect.height
      percentX = Math.max(0, Math.min(1, percentX))
      percentY = Math.max(0, Math.min(1, percentY))
      emit('hover', props.viewKey, percentX, percentY)
    }
  }
}

const handleMouseUp = () => { isDragging.value = false }

const handleMouseLeave = () => {
  handleMouseUp()
  if (props.viewKey) {
    emit('hover', props.viewKey, null, null)
  }
}

// 绘制十字线逻辑
const drawCrosshair = () => {
  const canvas = crosshairCanvas.value
  const imgCanvas = displayCanvas.value
  if (!canvas || !imgCanvas || imgCanvas.width === 0) return
  
  canvas.width = imgCanvas.width
  canvas.height = imgCanvas.height
  const ctx = canvas.getContext('2d')
  if (!ctx) return

  ctx.clearRect(0, 0, canvas.width, canvas.height)

  // 只要 X 或 Y 其中一个有值，我们就画线
  if (props.crosshairX !== null || props.crosshairY !== null) {
    ctx.strokeStyle = 'rgba(255, 0, 0, 0.8)'
    ctx.lineWidth = Math.max(1, canvas.width / 500)
    ctx.setLineDash([5, 5])
    
    ctx.beginPath()

    // 如果已知 X 坐标，画垂直线
    if (props.crosshairX !== null) {
      const x = props.crosshairX * canvas.width
      ctx.moveTo(x, 0)
      ctx.lineTo(x, canvas.height)
    }

    // 如果已知 Y 坐标，画水平线
    if (props.crosshairY !== null) {
      const y = props.crosshairY * canvas.height
      ctx.moveTo(0, y)
      ctx.lineTo(canvas.width, y)
    }

    ctx.stroke()
  }
}


watch([() => props.crosshairX, () => props.crosshairY], () => {
  if(canvasReady.value) drawCrosshair()
})

watch(() => props.globalSyncIndex, (newVal) => {
  if (newVal !== null && newVal !== currentIndex.value && newVal >= 0 && newVal < props.frames.length) {
    currentIndex.value = newVal
  }
})

// ✅ 提取标准的 Matplotlib 颜色节点
const MAGMA_STOPS: Array<[number, [number, number, number]]> = [
  [0.00, [0, 0, 4]],       [0.10, [24, 15, 61]],
  [0.20, [68, 15, 118]],   [0.30, [114, 31, 129]],
  [0.40, [158, 47, 127]],  [0.50, [205, 64, 113]],
  [0.60, [241, 96, 93]],   [0.70, [253, 150, 104]],
  [0.80, [254, 202, 141]], [0.90, [252, 253, 191]],
  [1.00, [252, 253, 191]]
];

const VIRIDIS_STOPS: Array<[number, [number, number, number]]> = [
  [0.00, [68, 1, 84]],     [0.10, [72, 40, 120]],
  [0.20, [62, 74, 137]],   [0.30, [49, 104, 142]],
  [0.40, [38, 130, 142]],  [0.50, [33, 155, 135]],
  [0.60, [53, 183, 121]],  [0.70, [109, 205, 89]],
  [0.80, [180, 222, 44]],  [0.90, [253, 231, 37]],
  [1.00, [253, 231, 37]]
];

const TURBO_STOPS: Array<[number, [number, number, number]]> = [
  [0.0, [48, 18, 59]],    [0.1, [70, 96, 238]],
  [0.2, [50, 168, 234]],  [0.3, [36, 219, 164]],
  [0.4, [78, 253, 105]],  [0.5, [164, 255, 60]],
  [0.6, [232, 226, 46]],  [0.7, [254, 168, 40]],
  [0.8, [238, 93, 21]],   [0.9, [194, 35, 3]],
  [1.0, [122, 4, 3]]
];

const interpolateColor = (stops: Array<[number, [number, number, number]]>, t: number): [number, number, number] => {
  if (t <= 0) return stops[0][1];
  if (t >= 1) return stops[stops.length - 1][1];
  for (let i = 0; i < stops.length - 1; i++) {
    if (t >= stops[i][0] && t <= stops[i+1][0]) {
      const range = stops[i+1][0] - stops[i][0];
      const ratio = (t - stops[i][0]) / range;
      const c1 = stops[i][1];
      const c2 = stops[i+1][1];
      return [
        Math.round(c1[0] + ratio * (c2[0] - c1[0])),
        Math.round(c1[1] + ratio * (c2[1] - c1[1])),
        Math.round(c1[2] + ratio * (c2[2] - c1[2]))
      ];
    }
  }
  return stops[0][1];
}

const createColormap = (type: string): Uint8ClampedArray => {
  const lut = new Uint8ClampedArray(256 * 3)
  for (let i = 0; i < 256; i++) {
    const t = i / 255
    let r = 0, g = 0, b = 0
    switch (type) {
      case 'gray':
        r = g = b = i; break
      case 'magma': {
        const c = interpolateColor(MAGMA_STOPS, t);
        r = c[0]; g = c[1]; b = c[2]; break
      }
      case 'viridis': {
        const c = interpolateColor(VIRIDIS_STOPS, t);
        r = c[0]; g = c[1]; b = c[2]; break
      }
      case 'turbo': {
        const c = interpolateColor(TURBO_STOPS, t);
        r = c[0]; g = c[1]; b = c[2]; break
      }
    }
    lut[i * 3] = Math.max(0, Math.min(255, r))
    lut[i * 3 + 1] = Math.max(0, Math.min(255, g))
    lut[i * 3 + 2] = Math.max(0, Math.min(255, b))
  }
  return lut
}

const applyCDFMapping = (data: Uint8ClampedArray) => {
  const histogram = new Array(256).fill(0)
  let totalValidPixels = 0
  for (let i = 0; i < data.length; i += 4) {
    const gray = data[i]
    if (gray > 0) { histogram[gray]++; totalValidPixels++ }
  }
  if (totalValidPixels < 10) return data
  const cdf = new Array(256).fill(0)
  let sum = 0
  for (let i = 1; i < 256; i++) {
    sum += histogram[i]
    cdf[i] = sum / totalValidPixels
  }
  for (let i = 0; i < data.length; i += 4) {
    const gray = data[i]
    if (gray > 0) {
      data[i] = data[i + 1] = data[i + 2] = Math.max(1, Math.floor(cdf[gray] * 255))
    }
  }
}

const processImage = () => {
  const img = sourceImage.value
  const canvas = displayCanvas.value
  
  if (!img || !canvas || !img.complete || img.naturalWidth === 0) {
    canvasReady.value = false; return
  }
  
  try {
    const ctx = canvas.getContext('2d', { willReadFrequently: true })
    if (!ctx) return
    
    canvas.width = img.naturalWidth
    canvas.height = img.naturalHeight
    ctx.drawImage(img, 0, 0)
    
    const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height)
    
    if (enableCDF.value) {
      applyCDFMapping(imageData.data)
    }

    if (props.enableColormap && colormapType.value !== 'gray') {
      const colormap = createColormap(colormapType.value)
      const data = imageData.data
      for (let i = 0; i < data.length; i += 4) {
        const gray = data[i] 
        const idx = gray * 3
        data[i] = colormap[idx]
        data[i + 1] = colormap[idx + 1]
        data[i + 2] = colormap[idx + 2]
      }
    }
    
    ctx.putImageData(imageData, 0, 0)
    canvasReady.value = true
    imageLoading.value = false
    drawCrosshair() // 画完图像后立刻画十字线
  } catch (error) {
    console.error('图像处理失败:', error)
    canvasReady.value = false; imageLoading.value = false
  }
}

const formatTooltip = (index: number) => {
  const frame = props.frames[index]
  return frame ? `${frame.date} (${frame.frame_type === 'original' ? '原始' : '预测'})` : ''
}

const onImageLoad = () => { nextTick(() => { processImage() }) }
const onImageError = () => { imageLoading.value = false; canvasReady.value = false }
const onSliderInput = () => { imageLoading.value = true; canvasReady.value = false; resetZoom(); emitFrameChange() }

const prevFrame = () => { if (currentIndex.value > 0) { imageLoading.value = true; canvasReady.value = false; currentIndex.value--; resetZoom(); emitFrameChange() } }
const nextFrame = () => { 
  if (currentIndex.value < props.frames.length - 1) { imageLoading.value = true; canvasReady.value = false; currentIndex.value++; resetZoom(); emitFrameChange() } 
  else if (isPlaying.value) { stopPlay() }
}

const togglePlay = () => { isPlaying.value ? stopPlay() : startPlay() }
const startPlay = () => { isPlaying.value = true; playTimer = window.setInterval(nextFrame, playSpeed.value) }
const stopPlay = () => { isPlaying.value = false; if (playTimer) { clearInterval(playTimer); playTimer = null } }

watch(playSpeed, () => { if (isPlaying.value) { stopPlay(); startPlay() } })
watch([colormapType, enableCDF], () => { if (sourceImage.value?.complete) processImage() })

watch(() => props.frames, () => {
  currentIndex.value = 0; imageLoading.value = false; canvasReady.value = false; stopPlay(); resetZoom()
}, { deep: true })

onUnmounted(() => { stopPlay() })
</script>

<style scoped>
.image-frame-viewer { background: white; border-radius: 8px; padding: 20px; box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1); }
.viewer-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px; flex-wrap: wrap; gap: 12px; }
.viewer-header h3 { margin: 0; font-size: 18px; color: #303133; }
.image-container { position: relative; width: 100%; min-height: 400px; max-height: 700px; background: #f5f7fa; border-radius: 4px; display: flex; justify-content: center; align-items: center; overflow: hidden; user-select: none; }
.loading-overlay { position: absolute; top: 0; left: 0; right: 0; bottom: 0; display: flex; flex-direction: column; justify-content: center; align-items: center; background: rgba(255, 255, 255, 0.9); z-index: 10; gap: 12px; }
.frame-canvas { max-width: 100%; max-height: 100%; object-fit: contain; transition: transform 0.2s ease-out; transform-origin: center center; }
.crosshair-canvas { position: absolute; top: 0; left: 0; width: 100%; height: 100%; max-width: 100%; max-height: 100%; object-fit: contain; transition: transform 0.2s ease-out; transform-origin: center center; z-index: 5; pointer-events: none; }
.slider-container { margin: 20px 0; }
.frame-info { display: flex; justify-content: space-between; margin-top: 8px; font-size: 14px; color: #606266; flex-wrap: wrap; gap: 8px; }
.controls { display: flex; justify-content: space-between; align-items: center; gap: 16px; flex-wrap: wrap; }
:deep(.el-slider__marks-text) { white-space: nowrap; }
</style>
