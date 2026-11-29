<template>
  <div class="spatial-3d">
    <div class="chart-header">
      <h3>{{ title }}</h3>
      <div class="controls">
        <el-radio-group v-model="viewType" size="small">
          <el-radio-button value="xy-t">XY-T 视图</el-radio-button>
          <el-radio-button value="xz-t">XZ-T 视图</el-radio-button>
          <el-radio-button value="yz-t">YZ-T 视图</el-radio-button>
          <el-radio-button value="xyz">XYZ 视图</el-radio-button>
        </el-radio-group>
        <el-button size="small" @click="resetCamera">
          <el-icon><RefreshRight /></el-icon>
          重置视角
        </el-button>
        <el-button size="small" @click="toggleAutoRotate">
          <el-icon><VideoPlay v-if="!autoRotate" /><VideoPause v-else /></el-icon>
          {{ autoRotate ? '停止旋转' : '自动旋转' }}
        </el-button>
        <el-select v-model="energyScale" size="small" style="width: 130px">
          <el-option label="能量缩放 ×1" :value="1" />
          <el-option label="能量缩放 ×2" :value="2" />
          <el-option label="能量缩放 ×5" :value="5" />
          <el-option label="能量缩放 ×10" :value="10" />
        </el-select>
        <el-checkbox v-model="showAxes" @change="toggleAxes">显示坐标轴</el-checkbox>
        <el-checkbox v-model="showGrid" @change="toggleGrid">显示网格</el-checkbox>
        <el-select 
          v-if="showGrid" 
          v-model="gridAxis" 
          size="small" 
          style="width: 120px"
          @change="updateGrid"
        >
          <el-option label="垂直于 X/T 轴" value="x" />
          <el-option label="垂直于 Y 轴" value="y" />
          <el-option label="垂直于 Z 轴" value="z" />
        </el-select>
      </div>
    </div>
    <div ref="containerRef" class="chart-container">
      <div v-if="loading" class="loading-overlay">
        <el-icon class="is-loading"><Loading /></el-icon>
        <span>渲染中...</span>
      </div>
    </div>
    <div class="chart-info">
      <el-space wrap>
        <el-tag type="primary">{{ viewTypeLabel }}</el-tag>
        <el-tag type="success">数据点数: {{ data.length }}</el-tag>
        <el-tag type="info">{{ viewTypeHint }}</el-tag>
        <el-tag type="warning" v-if="energyRange.min !== energyRange.max">
          能量范围: {{ energyRange.min.toFixed(2) }} ~ {{ energyRange.max.toFixed(2) }}
        </el-tag>
      </el-space>
    </div>
    <!-- 能量图例 -->
    <div class="energy-legend">
      <span class="legend-title">能量分布：</span>
      <div class="legend-gradient"></div>
      <span class="legend-label">低</span>
      <span class="legend-label" style="margin-left: auto;">高</span>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted, onUnmounted, watch, computed, nextTick } from 'vue'
import { ElMessage } from 'element-plus'
import { RefreshRight, VideoPlay, VideoPause, Loading } from '@element-plus/icons-vue'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import type { MicroseismData } from '@/services/dataApi'

interface Props {
  data: MicroseismData[]
  title?: string
}

const props = withDefaults(defineProps<Props>(), {
  title: '微震 3D 空间分布'
})

const containerRef = ref<HTMLDivElement>()
const viewType = ref<'xy-t' | 'xz-t' | 'yz-t' | 'xyz'>('xyz')
const autoRotate = ref(false)
const energyScale = ref(2)
const showAxes = ref(true)
const showGrid = ref(true)
const gridAxis = ref<'x' | 'y' | 'z'>('y')  // 默认垂直于Y轴（水平网格）
const loading = ref(false)

// Three.js 核心对象
let scene: THREE.Scene
let camera: THREE.PerspectiveCamera
let renderer: THREE.WebGLRenderer
let controls: OrbitControls
let particleSystem: THREE.Points
let axesHelper: THREE.AxesHelper
let gridHelper: THREE.GridHelper
let axisLabels: THREE.Sprite[] = []
let animationId: number

// 能量范围
const energyRange = computed(() => {
  if (props.data.length === 0) return { min: 0, max: 0 }
  const energies = props.data.map(d => d.energy)
  return {
    min: Math.min(...energies),
    max: Math.max(...energies)
  }
})

// 视图类型标签
const viewTypeLabel = computed(() => {
  const labels = {
    'xy-t': 'XY-时间投影 (俯视图)',
    'xz-t': 'XZ-时间投影 (正视图)',
    'yz-t': 'YZ-时间投影 (侧视图)',
    'xyz': 'XYZ 空间分布 (3D)'
  }
  return labels[viewType.value]
})

// 视图提示
const viewTypeHint = computed(() => {
  const hints = {
    'xy-t': '时间轴映射到Z轴（垂直方向）',
    'xz-t': '时间轴映射到Y轴（垂直方向）',
    'yz-t': '时间轴映射到X轴（水平方向）',
    'xyz': '真实XYZ空间分布'
  }
  return hints[viewType.value]
})

// 初始化场景
const initScene = () => {
  if (!containerRef.value) return

  // 创建场景
  scene = new THREE.Scene()
  scene.background = new THREE.Color(0xf5f7fa)

  // 创建相机
  const width = containerRef.value.clientWidth
  const height = containerRef.value.clientHeight
  camera = new THREE.PerspectiveCamera(60, width / height, 0.1, 1000)
  camera.position.set(1.5, 1.5, 1.5)

  // 创建渲染器
  renderer = new THREE.WebGLRenderer({ 
    antialias: true,
    alpha: true 
  })
  renderer.setSize(width, height)
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
  containerRef.value.appendChild(renderer.domElement)

  // 创建控制器 - 允许全方向自由旋转
  controls = new OrbitControls(camera, renderer.domElement)
  controls.enableDamping = true
  controls.dampingFactor = 0.05
  controls.autoRotate = autoRotate.value
  controls.autoRotateSpeed = 2.0
  controls.minDistance = 0.5
  controls.maxDistance = 10
  
  // 移除所有旋转限制，允许全方向自由旋转
  controls.minPolarAngle = 0
  controls.maxPolarAngle = Math.PI
  controls.minAzimuthAngle = -Infinity
  controls.maxAzimuthAngle = Infinity

  // 添加坐标轴
  if (showAxes.value) {
    addAxes()
  }

  // 添加网格
  if (showGrid.value) {
    addGrid()
  }

  // 添加光源
  const ambientLight = new THREE.AmbientLight(0xffffff, 0.6)
  scene.add(ambientLight)

  const directionalLight = new THREE.DirectionalLight(0xffffff, 0.8)
  directionalLight.position.set(1, 1, 1)
  scene.add(directionalLight)
}

// 添加坐标轴
const addAxes = () => {
  axesHelper = new THREE.AxesHelper(1.2)
  scene.add(axesHelper)

  // 添加轴标签
  const axisConfig = [
    { label: 'X', position: new THREE.Vector3(1.3, 0, 0), color: 0xff0000 },
    { label: 'Y', position: new THREE.Vector3(0, 1.3, 0), color: 0x00ff00 },
    { label: 'Z', position: new THREE.Vector3(0, 0, 1.3), color: 0x0000ff }
  ]

  // 根据视图类型调整标签
  if (viewType.value === 'xy-t') {
    axisConfig[2].label = 'T'
  } else if (viewType.value === 'xz-t') {
    axisConfig[1].label = 'T'
  } else if (viewType.value === 'yz-t') {
    axisConfig[0].label = 'T'
  }

  axisConfig.forEach(({ label, position, color }) => {
    const sprite = createTextSprite(label, color)
    sprite.position.copy(position)
    scene.add(sprite)
    axisLabels.push(sprite)
  })
}

// 创建文字精灵
const createTextSprite = (text: string, color: number): THREE.Sprite => {
  const canvas = document.createElement('canvas')
  const context = canvas.getContext('2d')!
  canvas.width = 128
  canvas.height = 128
  
  context.fillStyle = `#${color.toString(16).padStart(6, '0')}`
  context.font = 'Bold 72px Arial'
  context.textAlign = 'center'
  context.textBaseline = 'middle'
  context.fillText(text, 64, 64)

  const texture = new THREE.CanvasTexture(canvas)
  const material = new THREE.SpriteMaterial({ map: texture })
  const sprite = new THREE.Sprite(material)
  sprite.scale.set(0.2, 0.2, 1)
  return sprite
}

// 添加网格
const addGrid = () => {
  // 移除旧网格
  if (gridHelper) {
    scene.remove(gridHelper)
  }

  // 创建网格（尺寸2x2，分20格）
  gridHelper = new THREE.GridHelper(2, 20, 0x888888, 0xcccccc)
  
  // 根据选择的轴向旋转网格
  switch (gridAxis.value) {
    case 'x':
      // 垂直于X轴（YZ平面）- 旋转90度到侧面
      gridHelper.rotation.z = Math.PI / 2
      break
    case 'y':
      // 垂直于Y轴（XZ平面）- 默认水平面，不需要旋转
      gridHelper.rotation.x = 0
      gridHelper.rotation.z = 0
      break
    case 'z':
      // 垂直于Z轴（XY平面）- 旋转90度到垂直
      gridHelper.rotation.x = Math.PI / 2
      break
  }
  
  scene.add(gridHelper)
}

// 切换坐标轴显示
const toggleAxes = () => {
  if (showAxes.value) {
    addAxes()
  } else {
    if (axesHelper) {
      scene.remove(axesHelper)
    }
    axisLabels.forEach(sprite => scene.remove(sprite))
    axisLabels = []
  }
}

// 切换网格显示
const toggleGrid = () => {
  if (showGrid.value) {
    addGrid()
  } else {
    if (gridHelper) {
      scene.remove(gridHelper)
      gridHelper = null as any
    }
  }
}

// 更新网格方向
const updateGrid = () => {
  if (showGrid.value) {
    addGrid()
  }
}

// 更新相机位置（根据视图类型）
const updateCameraPosition = () => {
  switch (viewType.value) {
    case 'xy-t':
      // 俯视图视角
      camera.position.set(0, 0, 2.5)
      camera.lookAt(0, 0, 0)
      // 自动调整网格为垂直于Z轴
      gridAxis.value = 'z'
      updateGrid()
      break

    case 'xz-t':
      // 正视图视角
      camera.position.set(0, 2.5, 0)
      camera.lookAt(0, 0, 0)
      // 自动调整网格为垂直于Y轴
      gridAxis.value = 'y'
      updateGrid()
      break

    case 'yz-t':
      // 侧视图视角
      camera.position.set(2.5, 0, 0)
      camera.lookAt(0, 0, 0)
      // 自动调整网格为垂直于X轴
      gridAxis.value = 'x'
      updateGrid()
      break

    case 'xyz':
      // 等轴测视角
      camera.position.set(1.5, 1.5, 1.5)
      camera.lookAt(0, 0, 0)
      // 默认水平网格
      gridAxis.value = 'y'
      updateGrid()
      break
  }

  controls.update()
}

// 创建粒子系统
const createParticleSystem = async () => {
  loading.value = true
  
  await nextTick()
  
  if (particleSystem) {
    scene.remove(particleSystem)
    particleSystem.geometry.dispose()
    ;(particleSystem.material as THREE.Material).dispose()
  }

  if (props.data.length === 0) {
    loading.value = false
    return
  }

  try {
    // 归一化数据
    const xValues = props.data.map(d => d.x)
    const yValues = props.data.map(d => d.y)
    const zValues = props.data.map(d => d.z)
    const energies = props.data.map(d => d.energy)
    const timestamps = props.data.map(d => new Date(d.timestamp).getTime())

    const minX = Math.min(...xValues)
    const maxX = Math.max(...xValues)
    const minY = Math.min(...yValues)
    const maxY = Math.max(...yValues)
    const minZ = Math.min(...zValues)
    const maxZ = Math.max(...zValues)
    const minE = Math.min(...energies)
    const maxE = Math.max(...energies)
    const minT = Math.min(...timestamps)
    const maxT = Math.max(...timestamps)

    const normalize = (val: number, min: number, max: number) => {
      const range = max - min
      return range === 0 ? 0.5 : (val - min) / range
    }

    // 创建几何体
    const geometry = new THREE.BufferGeometry()
    const positions: number[] = []
    const colors: number[] = []

    props.data.forEach((item) => {
      let x, y, z

      // 根据视图类型映射坐标
      const normX = normalize(item.x, minX, maxX) * 2 - 1
      const normY = normalize(item.y, minY, maxY) * 2 - 1
      const normZ = normalize(item.z, minZ, maxZ) * 2 - 1
      const normT = normalize(new Date(item.timestamp).getTime(), minT, maxT) * 2 - 1

      switch (viewType.value) {
        case 'xy-t':
          x = normX
          y = normY
          z = normT  // 时间轴映射到Z
          break
        case 'xz-t':
          x = normX
          y = normT  // 时间轴映射到Y
          z = normZ
          break
        case 'yz-t':
          x = normT  // 时间轴映射到X
          y = normY
          z = normZ
          break
        case 'xyz':
        default:
          x = normX
          y = normY
          z = normZ
          break
      }

      positions.push(x, y, z)

      // 能量归一化到 0-1
      const energyNorm = normalize(item.energy, minE, maxE)
      
      // 能量映射到颜色（蓝色→青色→绿色→黄色→红色）
      const color = new THREE.Color()
      // 使用HSL颜色空间：色相从240°(蓝)到0°(红)
      const hue = (1 - energyNorm) * 0.67  // 0.67 ≈ 240°/360°
      color.setHSL(hue, 0.85, 0.5)
      colors.push(color.r, color.g, color.b)
    })

    geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3))
    geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3))

    // 创建材质
    const material = new THREE.PointsMaterial({
      size: 0.03 * energyScale.value,
      vertexColors: true,
      transparent: false,
      opacity: 1.0,
      sizeAttenuation: true,
      depthWrite: true,
      depthTest: true
    })

    // 创建粒子系统
    particleSystem = new THREE.Points(geometry, material)
    scene.add(particleSystem)

    ElMessage.success(`成功渲染 ${props.data.length} 个微震点`)
  } catch (error) {
    console.error('创建粒子系统失败:', error)
    ElMessage.error('渲染失败，请重试')
  } finally {
    loading.value = false
  }
}

// 动画循环
const animate = () => {
  animationId = requestAnimationFrame(animate)
  controls.update()
  renderer.render(scene, camera)
}

// 重置相机
const resetCamera = () => {
  updateCameraPosition()
  ElMessage.success('视角已重置')
}

// 切换自动旋转
const toggleAutoRotate = () => {
  autoRotate.value = !autoRotate.value
  controls.autoRotate = autoRotate.value
}

// 处理窗口大小变化
const handleResize = () => {
  if (!containerRef.value) return

  const width = containerRef.value.clientWidth
  const height = containerRef.value.clientHeight

  camera.aspect = width / height
  camera.updateProjectionMatrix()

  renderer.setSize(width, height)
}

// 监听视图类型变化
watch(viewType, async () => {
  // 清除旧的坐标轴标签
  axisLabels.forEach(sprite => scene.remove(sprite))
  axisLabels = []
  
  // 重新添加坐标轴（更新标签）
  if (axesHelper) {
    scene.remove(axesHelper)
  }
  if (showAxes.value) {
    addAxes()
  }
  
  updateCameraPosition()
  await createParticleSystem()
})

// 监听数据变化
watch(() => props.data, async () => {
  await createParticleSystem()
}, { deep: true })

// 监听能量缩放
watch(energyScale, async () => {
  await createParticleSystem()
})

// 监听自动旋转
watch(autoRotate, () => {
  controls.autoRotate = autoRotate.value
})

onMounted(() => {
  initScene()
  createParticleSystem()
  updateCameraPosition()
  animate()
  window.addEventListener('resize', handleResize)
})

onUnmounted(() => {
  window.removeEventListener('resize', handleResize)
  cancelAnimationFrame(animationId)
  
  if (renderer) {
    renderer.dispose()
    containerRef.value?.removeChild(renderer.domElement)
  }
  
  if (particleSystem) {
    particleSystem.geometry.dispose()
    ;(particleSystem.material as THREE.Material).dispose()
  }
  
  if (controls) {
    controls.dispose()
  }
})
</script>

<style scoped>
.spatial-3d {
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
  flex-wrap: wrap;
  gap: 12px;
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
  flex-wrap: wrap;
}

.chart-container {
  width: 100%;
  height: 600px;
  position: relative;
  border-radius: 4px;
  overflow: hidden;
  background: linear-gradient(180deg, #f5f7fa 0%, #e4e7ed 100%);
}

.loading-overlay {
  position: absolute;
  top: 0;
  left: 0;
  right: 0;
  bottom: 0;
  display: flex;
  flex-direction: column;
  justify-content: center;
  align-items: center;
  background: rgba(255, 255, 255, 0.9);
  z-index: 10;
  gap: 12px;
  font-size: 16px;
  color: #409eff;
}

.loading-overlay .el-icon {
  font-size: 32px;
}

.chart-info {
  margin-top: 12px;
  padding: 12px;
  background: #f5f7fa;
  border-radius: 4px;
  text-align: center;
}

.energy-legend {
  margin-top: 12px;
  padding: 12px;
  background: white;
  border: 1px solid #e4e7ed;
  border-radius: 4px;
  display: flex;
  align-items: center;
  gap: 8px;
}

.legend-title {
  font-weight: 500;
  color: #303133;
  white-space: nowrap;
}

.legend-gradient {
  flex: 1;
  height: 20px;
  border-radius: 4px;
  background: linear-gradient(
    to right,
    hsl(240, 85%, 50%),  /* 蓝色 - 低能量 */
    hsl(180, 85%, 50%),  /* 青色 */
    hsl(120, 85%, 50%),  /* 绿色 */
    hsl(60, 85%, 50%),   /* 黄色 */
    hsl(0, 85%, 50%)     /* 红色 - 高能量 */
  );
  box-shadow: inset 0 1px 3px rgba(0, 0, 0, 0.2);
}

.legend-label {
  font-size: 12px;
  color: #909399;
  white-space: nowrap;
}

:deep(.el-radio-button__inner) {
  padding: 8px 12px;
}
</style>