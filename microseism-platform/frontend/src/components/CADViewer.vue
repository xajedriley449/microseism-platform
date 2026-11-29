<script setup lang="ts">
import { ref, onMounted, onUnmounted, watch, computed, nextTick } from 'vue'
import L from 'leaflet'
import 'leaflet/dist/leaflet.css'
import 'leaflet-rotate'  // 🔑 新增

// 🔑 扩展 Leaflet 类型定义以支持旋转
declare module 'leaflet' {
  interface MapOptions {
    rotate?: boolean
    bearing?: number
    touchRotate?: boolean
    rotateControl?: boolean
  }
  
  interface Map {
    setBearing(angle: number): this
    getBearing(): number
  }
}

// 接口定义
interface FeatureInfo {
  id: string
  name: string
  type: string
  visible: boolean
  layer?: any
  feature: any
}

interface LayerInfo {
  name: string
  count: number
  visible: boolean
  layer: any
  features: any[]
  featureList: FeatureInfo[]
}

interface EntityTypeInfo {
  type: string
  count: number
  visible: boolean
  color: string
}

const props = defineProps<{
  geojsonData: any
  workfaceId: number
}>()

const mapContainer = ref<HTMLElement>()
let map: L.Map | null = null

const activePanel = ref(['layers'])
const layers = ref<LayerInfo[]>([])
const currentBounds = ref<L.LatLngBounds | null>(null)
const textMarkers = ref<Map<string, L.Marker[]>>(new Map())

// 控制模式
const controlMode = ref<'layer' | 'tree' | 'type'>('layer')
const expandedLayers = ref<Set<string>>(new Set())
const entityTypes = ref<EntityTypeInfo[]>([])

// 🔑 新增：地图旋转角度
const mapRotation = ref(0)  // 单位：度
const showRotationDialog = ref(false)

// 🔑 新增：临时旋转角度和输入框显示状态
const tempRotation = ref(0)
const showRotationInput = ref(false)
const rotationInput = ref<any>(null)

const totalFeatures = computed(() => props.geojsonData?.features?.length || 0)

// 🔑 修复：计算实际可见的要素数量
const displayedFeatures = computed(() => {
  let count = 0
  layers.value.forEach(layer => {
    if (layer.visible) {
      layer.featureList.forEach(feature => {
        if (feature.visible) {
          count++
        }
      })
    }
  })
  return count
})

const boundsInfo = computed(() => {
  if (!currentBounds.value) return 'N/A'
  const sw = currentBounds.value.getSouthWest()
  const ne = currentBounds.value.getNorthEast()
  return `X: ${sw.lng.toFixed(2)} ~ ${ne.lng.toFixed(2)}, Y: ${sw.lat.toFixed(2)} ~ ${ne.lat.toFixed(2)}`
})

// 旋转相关函数
const rotateMap = (angle: number) => {
  if (!map) return
  mapRotation.value = angle
  map.setBearing(angle)
  console.log(`🔄 旋转地图到 ${angle}°`)
}

const rotateLeft = () => {
  const newAngle = mapRotation.value - 1  // ✅ 每次逆时针旋转 1度
  rotateMap(newAngle)
}

const rotateRight = () => {
  const newAngle = mapRotation.value + 1  // ✅ 每次顺时针旋转 1度
  rotateMap(newAngle)
}

const resetRotation = () => {
  rotateMap(0)
}

// 🔑 新增：获取当前旋转角度
const getCurrentRotation = () => {
  if (!map) return 0
  return map.getBearing()
}

// 🔑 新增：应用旋转角度
const applyRotation = () => {
  // 限制角度范围 -360 到 360
  let angle = tempRotation.value
  if (angle < -360) angle = -360
  if (angle > 360) angle = 360
  
  rotateMap(angle)
  showRotationInput.value = false
}

// 🔑 修复：onMounted 中添加安全检查
onMounted(() => {
  console.log('📦 组件已挂载')
  
  // 使用 nextTick 确保 DOM 完全就绪
  setTimeout(() => {
    if (mapContainer.value) {
      initMap()
    } else {
      console.error('❌ 地图容器不存在')
    }
  }, 100)
})

// 🔑 修复：watch 中避免重复初始化
watch(() => props.geojsonData, (newData) => {
  console.log('📊 GeoJSON 数据变化')
  if (newData && map) {
    // 如果地图已存在，只渲染数据
    renderGeoJSON(newData)
  } else if (newData && mapContainer.value && !map) {
    // 如果数据有但地图不存在，初始化地图
    initMap()
  }
}, { immediate: false }) // 🔑 改为 false，避免立即执行

// 🔑 修复：切换控制模式时同步所有要素的可见性
watch(controlMode, (newMode, oldMode) => {
  console.log(`🔄 控制模式切换: ${oldMode} -> ${newMode}`)
  if (map) {
    syncAllFeaturesVisibility()
  }
})

// 🔑 修改：打开输入框时同步当前角度
watch(showRotationInput, (visible) => {
  if (visible) {
    tempRotation.value = mapRotation.value
    nextTick(() => {
      rotationInput.value?.focus()
      rotationInput.value?.select()
    })
  }
})

// 🔑 修复：onUnmounted 中彻底清理
onUnmounted(() => {
  console.log('🗑️ 组件即将卸载，清理地图')
  
  // 清理文字标记
  textMarkers.value.forEach(markers => {
    markers.forEach(marker => {
      try {
        marker.remove()
      } catch (e) {
        console.warn('清理标记失败:', e)
      }
    })
  })
  textMarkers.value.clear()

  // 清理图层
  layers.value.forEach(layerInfo => {
    if (layerInfo.layer && map) {
      try {
        map.removeLayer(layerInfo.layer)
      } catch (e) {
        console.warn('清理图层失败:', e)
      }
    }
  })
  layers.value = []

  // 移除地图
  if (map) {
    try {
      map.remove()
      map = null
    } catch (error) {
      console.error('移除地图失败:', error)
    }
  }

  // 清理容器
  if (mapContainer.value) {
    const container = mapContainer.value as any
    if (container._leaflet_id) {
      delete container._leaflet_id
    }
  }
})

// 🔑 修复：初始化地图
const initMap = () => {
  if (!mapContainer.value) {
    console.warn('⚠️ 地图容器未就绪')
    return
  }

  // 清理已存在的地图
  if (map) {
    console.log('🗑️ 清理已存在的地图实例')
    try {
      // 🔑 先移除所有事件监听
      map.off()
      map.remove()
      map = null
    } catch (error) {
      console.error('清理地图失败:', error)
    }
  }

  // 清理容器
  const container = mapContainer.value as any
  if (container._leaflet_id) {
    delete container._leaflet_id
  }
  while (container.firstChild) {
    container.removeChild(container.firstChild)
  }

  console.log('🗺️ 初始化 Leaflet 地图')

  try {
    map = L.map(mapContainer.value, {
    crs: L.CRS.Simple,
    center: [0, 0],
    zoom: 0,
    minZoom: -10,
    maxZoom: 10,
    zoomControl: false,
    attributionControl: false,
    preferCanvas: false,
    rotate: true,           // 🔑 启用旋转
    bearing: 0,             // 🔑 初始旋转角度
    touchRotate: true,      // 🔑 启用触摸旋转
    rotateControl: false,   // 🔑 禁用默认旋转控件
    zoomAnimation: true,
    markerZoomAnimation: false
  })

    // 🔑 使用防抖优化事件处理
    let updateTimeout: any = null
    const debouncedUpdate = () => {
      if (updateTimeout) clearTimeout(updateTimeout)
      updateTimeout = setTimeout(() => {
        if (map) {
          updateAllTextMarkers()
        }
      }, 150)
    }

    map.on('zoomend', debouncedUpdate)
    map.on('moveend', debouncedUpdate)

    console.log('✅ 地图初始化完成')

    if (props.geojsonData) {
      renderGeoJSON(props.geojsonData)
    }
  } catch (error) {
    console.error('❌ 地图初始化失败:', error)
  }
}

// 🔑 关键修复：同步所有要素的可见性到地图
const syncAllFeaturesVisibility = () => {
  console.log('🔄 同步所有要素的可见性状态')
  
  layers.value.forEach(layerInfo => {
    layerInfo.featureList.forEach(featureInfo => {
      if (featureInfo.layer) {
        applyFeatureVisibility(featureInfo)
      }
    })
  })
}

// 🔑 新增：应用单个要素的可见性
const applyFeatureVisibility = (featureInfo: FeatureInfo) => {
  if (!featureInfo.layer) return

  try {
    const isText = featureInfo.feature.properties?.is_text || 
                  featureInfo.feature.properties?.entity_type === 'TEXT'
    
    if (isText && 'setOpacity' in featureInfo.layer) {
      const newOpacity = featureInfo.visible ? 1 : 0
      ;(featureInfo.layer as any).setOpacity(newOpacity)
      
      // 隐藏时移除缩放动画事件
      if (!featureInfo.visible && featureInfo.layer.off) {
        featureInfo.layer.off('zoomanim')
      }
    } else if ('setStyle' in featureInfo.layer) {
      if (featureInfo.visible) {
        const geomType = featureInfo.feature.geometry?.type
        if (geomType === 'Point') {
          ;(featureInfo.layer as any).setStyle({
            opacity: 1,
            fillOpacity: 0.8
          })
        } else {
          ;(featureInfo.layer as any).setStyle({
            opacity: 0.9,
            fillOpacity: 0.3
          })
        }
      } else {
        ;(featureInfo.layer as any).setStyle({
          opacity: 0,
          fillOpacity: 0
        })
      }
    }
  } catch (error) {
    console.error('应用要素可见性失败:', error)
  }
}

const updateAllTextMarkers = () => {
  if (!map) return
  
  const zoom = map.getZoom()
  const scale = Math.pow(2, zoom) / 10
  
  textMarkers.value.forEach((markers) => {
    markers.forEach((marker: any) => {
      if (marker.update) {
        marker.update()
      }
      
      if (marker._icon && map) {
        const pos = map.latLngToLayerPoint(marker.getLatLng())
        L.DomUtil.setPosition(marker._icon, pos)
      }
    })
  })
  
  updateTextLabelSizes()
}

const updateTextLabelSizes = () => {
  if (!map) return
  
  const zoom = map.getZoom()
  const scale = Math.pow(2, zoom) / 10
  
  const labels = document.querySelectorAll('.cad-text-label div[data-base-size]')
  
  labels.forEach((textDiv: any) => {
    const baseSize = parseFloat(textDiv.dataset.baseSize || '14')
    const newSize = Math.max(8, Math.min(baseSize * scale, 48))
    textDiv.style.fontSize = `${newSize}px`
  })
}

const renderGeoJSON = (data: any) => {
  if (!map) {
    console.warn('⚠️ 地图未初始化')
    return
  }

  console.log('🎨 开始渲染 GeoJSON 数据:', data)

  // 清除旧图层
  layers.value.forEach(layerInfo => {
    if (layerInfo.layer && map) {
      map.removeLayer(layerInfo.layer)
    }
  })
  layers.value = []
  entityTypes.value = []

  const layerGroups: Record<string, any[]> = {}
  const typeMap = new Map<string, number>()
  
  if (data.features && Array.isArray(data.features)) {
    data.features.forEach((feature: any) => {
      const layerName = feature.properties?.layer || '默认图层'
      if (!layerGroups[layerName]) {
        layerGroups[layerName] = []
      }
      layerGroups[layerName].push(feature)

      const entityType = feature.properties?.entity_type || feature.geometry?.type || 'UNKNOWN'
      typeMap.set(entityType, (typeMap.get(entityType) || 0) + 1)
    })
  }

  // 生成实体类型列表
  entityTypes.value = Array.from(typeMap.entries()).map(([type, count]) => ({
    type,
    count,
    // ✅ TEXT 和 MTEXT 默认不可见
    visible: type !== 'TEXT' && type !== 'MTEXT',
    color: getColorForEntityType(type)
  }))

  console.log('📊 图层统计:', Object.keys(layerGroups))

  let bounds: L.LatLngBounds | null = null

  Object.entries(layerGroups).forEach(([layerName, features]) => {
    // ✅ 新增：要素的初始可见性也要同步
    const featureList: FeatureInfo[] = features.map((feature, index) => ({
      id: `${layerName}-feature-${index}`,
      name: feature.properties?.text || 
            feature.properties?.name || 
            `${feature.properties?.entity_type || feature.geometry?.type} ${index + 1}`,
      type: feature.properties?.entity_type || feature.geometry?.type || 'UNKNOWN',
      // ✅ TEXT 和 MTEXT 默认不可见
      visible: (feature.properties?.entity_type !== 'TEXT' && 
                feature.properties?.entity_type !== 'MTEXT'),
      feature: feature
    }))

    const layerGeoJSON = createGeoJSONLayer(layerName, features, featureList)

    if (map && layerGeoJSON) {
      layerGeoJSON.addTo(map)

      const layerBounds = layerGeoJSON.getBounds()
      
      if (layerBounds.isValid()) {
        bounds = bounds ? bounds.extend(layerBounds) : layerBounds
      }

      layers.value.push({
        name: layerName,
        count: features.length,
        visible: true,
        layer: layerGeoJSON,
        features: features,
        featureList: featureList
      })
    }
  })

  if (bounds !== null && map) {
    currentBounds.value = bounds
    
    map.fitBounds(bounds, { 
      padding: [30, 30],
      animate: false
    })
    
    // ✅ 渲染完成后立即同步可见性
    setTimeout(() => {
      syncAllFeaturesVisibility()
    }, 200)
  }

  console.log(`✅ 渲染完成，共 ${data.features?.length || 0} 个要素`)
}

const createGeoJSONLayer = (layerName: string, features: any[], featureList: FeatureInfo[]) => {
  if (!map) return null

  textMarkers.value.set(layerName, [])

  return L.geoJSON({
    type: 'FeatureCollection',
    features
  } as any, {
    coordsToLatLng: (coords: any): L.LatLng => {
      if (Array.isArray(coords) && coords.length >= 2) {
        return L.latLng(coords[1], coords[0])
      }
      return L.latLng(0, 0)
    },
    style: (feature?: any): L.PathOptions => {
      const color = getColorForLayer(layerName)
      const geometryType = feature?.geometry?.type
      
      if (geometryType === 'Point') {
        return {
          color: color,
          fillColor: color,
          fillOpacity: 0.8,
          opacity: 1
        }
      }
      
      return {
        color: color,
        weight: 3,
        opacity: 0.9,
        fillColor: color,
        fillOpacity: 0.3
      }
    },
    pointToLayer: (feature: any, latlng: L.LatLng) => {
      const isText = feature.properties?.is_text || feature.properties?.entity_type === 'TEXT'
      
      if (isText) {
        const textContent = feature.properties?.text || ''
        const height = feature.properties?.height || 1
        const rotation = feature.properties?.rotation || 0
        
        const baseFontSize = Math.max(12, Math.min(height * 2, 24))
        const zoom = map?.getZoom() || 0
        const scale = Math.pow(2, zoom) / 10
        const fontSize = Math.max(8, Math.min(baseFontSize * scale, 48))
        
        const markerId = `text-${Date.now()}-${Math.random()}`
        
        const icon = L.divIcon({
          html: `
            <div 
              data-marker-id="${markerId}"
              data-base-size="${baseFontSize}"
              style="
                color: ${getColorForLayer(layerName)};
                font-size: ${fontSize}px;
                font-family: Arial, sans-serif;
                white-space: nowrap;
                transform: rotate(${rotation}deg);
                transform-origin: left center;
                text-shadow: 1px 1px 2px rgba(255,255,255,0.8);
                font-weight: 500;
                transition: all 0.3s ease;
              "
            >
              ${textContent}
            </div>
          `,
          className: 'cad-text-label',
          iconSize: undefined,
          iconAnchor: [0, fontSize / 2]
        })
        
        const marker = L.marker(latlng, { icon, opacity: 1 })
        
        const markers = textMarkers.value.get(layerName) || []
        markers.push(marker)
        textMarkers.value.set(layerName, markers)
        
        return marker
      } else {
        return L.circleMarker(latlng, {
          radius: 8,
          fillColor: getColorForLayer(layerName),
          color: '#000',
          weight: 1,
          opacity: 1,
          fillOpacity: 0.8
        })
      }
    },
    onEachFeature: (feature: any, layer: L.Layer) => {
      const currentIndex = features.findIndex(f => f === feature)
      
      if (currentIndex >= 0 && featureList[currentIndex]) {
        featureList[currentIndex].layer = layer
      }
      
      const props = feature.properties || {}
      const geom = feature.geometry
      const isText = props.is_text || props.entity_type === 'TEXT'
      
      let coordsInfo = ''
      if (geom.type === 'Point' && Array.isArray(geom.coordinates)) {
        if (isText) {
          coordsInfo = `文字: "${props.text || ''}"`
        } else {
          coordsInfo = `CAD坐标: (${geom.coordinates[0].toFixed(2)}, ${geom.coordinates[1].toFixed(2)})`
        }
      } else if (geom.type === 'LineString' && Array.isArray(geom.coordinates)) {
        coordsInfo = `点数: ${geom.coordinates.length}`
      } else if (geom.type === 'Polygon' && Array.isArray(geom.coordinates)) {
        coordsInfo = `顶点数: ${geom.coordinates[0]?.length || 0}`
      }
      
      // 🔑 修复：添加要素名称到弹窗
      const featureName = props.text || props.name || `${props.entity_type || geom.type} ${currentIndex + 1}`
      const popupContent = `
        <div style="font-size: 12px; min-width: 200px;">
          <div style="font-weight: bold; margin-bottom: 8px; padding-bottom: 8px; border-bottom: 2px solid ${getColorForLayer(layerName)}; color: ${getColorForLayer(layerName)};">
            📁 ${layerName}
          </div>
          
          <div style="margin-bottom: 8px; padding: 6px; background: #f5f7fa; border-radius: 4px;">
            <strong style="color: #606266;">📝 名称:</strong> 
            <span style="color: #303133; font-weight: 500;">${featureName}</span>
          </div>
          
          <div style="margin-bottom: 6px;">
            <strong>🏷️ 类型:</strong> 
            <span style="
              background: ${getColorForEntityType(props.entity_type || geom.type)};
              color: white;
              padding: 2px 8px;
              border-radius: 3px;
              font-size: 11px;
              margin-left: 4px;
              font-weight: 500;
            ">
              ${props.entity_type || geom.type}
            </span>
          </div>
          
          <div style="margin-bottom: 6px; color: #666;">
            📍 ${coordsInfo}
          </div>
          
          ${props.layer ? `
          <div style="margin-top: 8px; padding-top: 6px; border-top: 1px solid #e4e7ed; font-size: 11px; color: #909399;">
            原始图层: ${props.layer}
          </div>
          ` : ''}
        </div>
      `
      if ('bindPopup' in layer) {
        (layer as any).bindPopup(popupContent, {
          maxWidth: 300,
          className: 'cad-feature-popup'
        })
      }
      
      if (!isText) {
        layer.on('mouseover', function(this: any) {
          if (feature.geometry.type !== 'Point' && this.setStyle) {
            const currentOpacity = this.options.opacity || 0
            if (currentOpacity > 0.1) {
              this.setStyle({
                weight: 5,
                opacity: 1,
                fillOpacity: 0.5
              })
            }
          }
        })
        
        layer.on('mouseout', function(this: any) {
          if (feature.geometry.type !== 'Point' && this.setStyle) {
            const currentIndex = features.findIndex(f => f === feature)
            const featureInfo = featureList[currentIndex]
            
            if (featureInfo && featureInfo.visible) {
              this.setStyle({
                weight: 3,
                opacity: 0.9,
                fillOpacity: 0.3
              })
            } else {
              this.setStyle({
                opacity: 0,
                fillOpacity: 0
              })
            }
          }
        })
      }
    }
  })
}

// 🔑 修复：切换实体类型可见性
const toggleEntityType = (typeInfo: EntityTypeInfo) => {
  console.log(`🔄 切换类型: ${typeInfo.type}, 可见性: ${typeInfo.visible}`)
  
  let updatedCount = 0
  
  layers.value.forEach(layerInfo => {
    if (!layerInfo.visible) return
    
    layerInfo.featureList.forEach(featureInfo => {
      if (featureInfo.type === typeInfo.type) {
        // 🔑 更新要素的可见性状态
        featureInfo.visible = typeInfo.visible
        
        if (featureInfo.layer) {
          applyFeatureVisibility(featureInfo)
          updatedCount++
        }
      }
    })
  })
  
  console.log(`✅ 已更新 ${updatedCount} 个 ${typeInfo.type} 类型的要素`)
}

// 🔑 修复：切换单个要素可见性
const toggleFeature = (layerInfo: LayerInfo, featureInfo: FeatureInfo) => {
  console.log(`🔄 切换要素: ${featureInfo.name}, 可见性: ${featureInfo.visible}`)
  
  if (!featureInfo.layer) {
    console.warn('⚠️ 要素的 layer 引用不存在')
    return
  }

  applyFeatureVisibility(featureInfo)
  
  // 🔑 同步更新 entityTypes 的状态
  syncEntityTypeVisibility(featureInfo.type)
}

// 🔑 新增：同步实体类型的可见性状态
const syncEntityTypeVisibility = (type: string) => {
  const typeInfo = entityTypes.value.find(t => t.type === type)
  if (!typeInfo) return
  
  // 检查该类型的所有要素是否都可见
  let allVisible = true
  let anyVisible = false
  
  layers.value.forEach(layerInfo => {
    layerInfo.featureList.forEach(featureInfo => {
      if (featureInfo.type === type) {
        if (featureInfo.visible) {
          anyVisible = true
        } else {
          allVisible = false
        }
      }
    })
  })
  
  // 如果所有要素都可见，类型为可见；如果都不可见，类型为不可见
  typeInfo.visible = allVisible
}

// 🔑 添加调试函数：检查图层引用
const debugLayerReferences = () => {
  console.log('🔍 调试图层引用:')
  layers.value.forEach(layerInfo => {
    console.log(`\n📁 图层: ${layerInfo.name}`)
    console.log(`  可见: ${layerInfo.visible}`)
    console.log(`  要素数量: ${layerInfo.featureList.length}`)
    
    let hasLayerCount = 0
    let noLayerCount = 0
    
    layerInfo.featureList.forEach((feature, index) => {
      if (feature.layer) {
        hasLayerCount++
        if (index < 3) { // 只显示前3个
          console.log(`  ✅ [${index}] ${feature.name}: 有 layer 引用`)
          console.log(`     类型: ${feature.type}`)
          console.log(`     可见: ${feature.visible}`)
          console.log(`     setStyle: ${'setStyle' in feature.layer}`)
          console.log(`     setOpacity: ${'setOpacity' in feature.layer}`)
        }
      } else {
        noLayerCount++
        if (index < 3) {
          console.log(`  ❌ [${index}] ${feature.name}: 无 layer 引用`)
        }
      }
    })
    
    console.log(`  总计: ${hasLayerCount} 个有引用, ${noLayerCount} 个无引用`)
  })
}

// 在 onMounted 中添加调试
onMounted(() => {
  initMap()
  
  // 🔑 数据加载后延迟执行调试
  setTimeout(() => {
    if (layers.value.length > 0) {
      debugLayerReferences()
    }
  }, 2000)
})

// 刷新所有图层
const refreshAllLayers = () => {
  console.log('🔄 刷新所有图层')
  layers.value.forEach(layerInfo => {
    if (layerInfo.visible) {
      refreshLayer(layerInfo)
    }
  })
}

// 刷新单个图层
const refreshLayer = (layerInfo: LayerInfo) => {
  if (!map) return

  console.log(`🔄 刷新图层: ${layerInfo.name}`)

  if (layerInfo.layer) {
    map.removeLayer(layerInfo.layer)
    
    const markers = textMarkers.value.get(layerInfo.name) || []
    markers.forEach(marker => {
      try {
        if (marker.off) marker.off('zoomanim')
        marker.remove()
      } catch (e) {}
    })
    textMarkers.value.delete(layerInfo.name)
  }
  
  const newLayer = createGeoJSONLayer(layerInfo.name, layerInfo.features, layerInfo.featureList)
  
  if (newLayer) {
    newLayer.addTo(map)
    layerInfo.layer = newLayer
    
    // 🔑 刷新后重新应用可见性状态
    setTimeout(() => {
      syncAllFeaturesVisibility()
      updateAllTextMarkers()
    }, 150)
  }
}

// 切换图层可见性
const toggleLayer = (layerInfo: LayerInfo) => {
  if (!map) return

  console.log(`🔄 切换图层: ${layerInfo.name}, 可见性: ${layerInfo.visible}`)

  if (layerInfo.visible) {
    if (layerInfo.layer) {
      map.removeLayer(layerInfo.layer)
      
      const markers = textMarkers.value.get(layerInfo.name) || []
      markers.forEach(marker => {
        try {
          if (marker.off) marker.off('zoomanim')
          marker.remove()
        } catch (e) {}
      })
      textMarkers.value.delete(layerInfo.name)
    }
    
    const newLayer = createGeoJSONLayer(layerInfo.name, layerInfo.features, layerInfo.featureList)
    
    if (newLayer) {
      newLayer.addTo(map)
      layerInfo.layer = newLayer
      
      // 🔑 图层显示后，恢复之前的要素可见性状态
      setTimeout(() => {
        syncAllFeaturesVisibility()
        updateAllTextMarkers()
      }, 150)
    }
  } else {
    if (layerInfo.layer) {
      map.removeLayer(layerInfo.layer)
      
      const markers = textMarkers.value.get(layerInfo.name) || []
      markers.forEach(marker => {
        try {
          if (marker.off) marker.off('zoomanim')
          marker.remove()
        } catch (e) {}
      })
      textMarkers.value.delete(layerInfo.name)
    }
  }
}


const zoomIn = () => {
  map?.zoomIn()
}

const zoomOut = () => {
  map?.zoomOut()
}

const fitBounds = () => {
  if (currentBounds.value && map) {
    map.fitBounds(currentBounds.value, { padding: [30, 30] })
  }
}

const getColorForLayer = (layerName: string): string => {
  const colors = [
    '#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', 
    '#98D8C8', '#F7DC6F', '#BB8FCE', '#85C1E2',
    '#F39C12', '#16A085', '#8E44AD', '#C0392B'
  ]
  
  let hash = 0
  for (let i = 0; i < layerName.length; i++) {
    hash = layerName.charCodeAt(i) + ((hash << 5) - hash)
  }
  
  return colors[Math.abs(hash) % colors.length]
}

const getColorForEntityType = (type: string): string => {
  const typeColors: Record<string, string> = {
    'LINE': '#3498db',
    'LWPOLYLINE': '#2ecc71',
    'POLYLINE': '#27ae60',
    'CIRCLE': '#e74c3c',
    'ARC': '#e67e22',
    'TEXT': '#9b59b6',
    'MTEXT': '#8e44ad',
    'POINT': '#f39c12',
    'Point': '#f39c12',
    'LineString': '#3498db',
    'Polygon': '#2ecc71',
    'UNKNOWN': '#95a5a6'
  }
  
  return typeColors[type] || '#34495e'
}

const toggleLayerExpand = (layerName: string) => {
  if (expandedLayers.value.has(layerName)) {
    expandedLayers.value.delete(layerName)
  } else {
    expandedLayers.value.add(layerName)
  }
}
</script>

<template>
  <div class="cad-viewer">
    <div ref="mapContainer" :key="workfaceId" class="map-container"></div>
    
    <div class="layer-control" v-if="layers.length > 0">
      <el-tabs v-model="controlMode" type="card">
        <!-- 按图层 -->
        <el-tab-pane label="按图层" name="layer">
          <div v-for="layer in layers" :key="layer.name" class="layer-item">
            <el-checkbox 
              v-model="layer.visible" 
              @change="() => toggleLayer(layer)"
            >
              <span :style="{ color: getColorForLayer(layer.name) }">●</span>
              {{ layer.name }} ({{ layer.count }})
            </el-checkbox>
          </div>
        </el-tab-pane>

        <!-- 树状图 -->
        <el-tab-pane label="树状图" name="tree">
          <div v-for="layer in layers" :key="layer.name" class="tree-layer">
            <div class="tree-layer-header" @click="toggleLayerExpand(layer.name)">
              <span class="expand-icon">
                {{ expandedLayers.has(layer.name) ? '▼' : '▶' }}
              </span>
              <el-checkbox 
                v-model="layer.visible" 
                @change="() => toggleLayer(layer)"
                @click.stop
              >
                <span :style="{ color: getColorForLayer(layer.name) }">●</span>
                {{ layer.name }}
              </el-checkbox>
              <span class="count">
                ({{ layer.featureList.filter(f => f.visible).length }}/{{ layer.count }})
              </span>
            </div>
            
            <div v-if="expandedLayers.has(layer.name)" class="tree-features">
              <div 
                v-for="feature in layer.featureList" 
                :key="feature.id" 
                class="tree-feature-item"
              >
                <el-checkbox 
                  v-model="feature.visible"
                  @change="() => toggleFeature(layer, feature)"
                  size="small"
                >
                  <span class="feature-type" :style="{ color: getColorForEntityType(feature.type) }">
                    {{ feature.type }}
                  </span>
                  <span class="feature-name">{{ feature.name }}</span>
                </el-checkbox>
              </div>
            </div>
          </div>
        </el-tab-pane>

        <!-- 按类型 -->
        <el-tab-pane label="按类型" name="type">
          <div v-for="typeInfo in entityTypes" :key="typeInfo.type" class="type-item">
            <el-checkbox 
              v-model="typeInfo.visible"
              @change="() => toggleEntityType(typeInfo)"
            >
              <span :style="{ color: typeInfo.color }">●</span>
              {{ typeInfo.type }} ({{ typeInfo.count }})
            </el-checkbox>
          </div>
        </el-tab-pane>
      </el-tabs>
    </div>

    <div class="stats-panel">
      <div class="stat-item">
        <span class="label">要素总数:</span>
        <span class="value">{{ totalFeatures }}</span>
      </div>
      <div class="stat-item">
        <span class="label">已显示:</span>
        <span class="value">{{ displayedFeatures }}</span>
      </div>
      <div class="stat-item">
        <span class="label">坐标范围:</span>
        <span class="value small">{{ boundsInfo }}</span>
      </div>
    </div>

    <div class="control-buttons">
      <el-button-group>
        <el-button size="small" @click="zoomIn">🔍 放大</el-button>
        <el-button size="small" @click="zoomOut">🔍 缩小</el-button>
        <el-button size="small" @click="fitBounds">🎯 适应</el-button>
        <el-button size="small" @click="rotateLeft">↺ 左转</el-button>
        <el-button size="small" @click="rotateRight">↻ 右转</el-button>
        
        <!-- 🔑 新增：精确旋转按钮 -->
        <el-popover
          placement="bottom"
          :width="200"
          trigger="click"
          v-model:visible="showRotationInput"
        >
          <template #reference>
            <el-button size="small" :type="mapRotation !== 0 ? 'primary' : 'default'">
              🎛️ {{ mapRotation.toFixed(0) }}°
            </el-button>
          </template>
          
          <div class="rotation-input-panel">
            <el-input
              v-model.number="tempRotation"
              type="number"
              placeholder="输入角度"
              size="small"
              @keyup.enter="applyRotation"
              ref="rotationInput"
            >
              <template #append>°</template>
            </el-input>
            
            <div class="rotation-actions">
              <el-button size="small" @click="resetRotation">复位</el-button>
              <el-button size="small" type="primary" @click="applyRotation">
                确定
              </el-button>
            </div>
          </div>
        </el-popover>
      </el-button-group>
    </div>
  </div>
</template>

<style scoped>
.cad-viewer {
  width: 100%;
  height: 600px;
  position: relative;
}

.map-container {
  width: 100%;
  height: 100%;
  border: 2px solid #dcdfe6;
  border-radius: 4px;
  background: #f5f5f5;
}

.layer-control {
  position: absolute;
  top: 10px;
  right: 10px;
  background: white;
  border-radius: 4px;
  box-shadow: 0 2px 12px rgba(0,0,0,0.15);
  width: 320px;
  max-height: 500px;
  overflow-y: auto;
  z-index: 1000;
}

.layer-control :deep(.el-tabs__content) {
  padding: 8px;
  max-height: 420px;
  overflow-y: auto;
}

.layer-item, .type-item {
  padding: 8px 12px;
  border-bottom: 1px solid #f0f0f0;
}

.layer-item:last-child, .type-item:last-child {
  border-bottom: none;
}

.tree-layer {
  margin-bottom: 4px;
  border: 1px solid #e4e7ed;
  border-radius: 4px;
  overflow: hidden;
}

.tree-layer-header {
  display: flex;
  align-items: center;
  padding: 8px 12px;
  background: #f5f7fa;
  cursor: pointer;
  user-select: none;
}

.tree-layer-header:hover {
  background: #e4e7ed;
}

.expand-icon {
  margin-right: 8px;
  font-size: 12px;
  color: #909399;
  width: 16px;
  display: inline-block;
}

.count {
  margin-left: auto;
  font-size: 12px;
  color: #909399;
}

.tree-features {
  padding: 4px 0;
  background: white;
  max-height: 300px;
  overflow-y: auto;
}

.tree-feature-item {
  padding: 6px 12px 6px 36px;
  border-bottom: 1px solid #f0f0f0;
}

.tree-feature-item:last-child {
  border-bottom: none;
}

.tree-feature-item:hover {
  background: #f5f7fa;
}

.feature-type {
  font-size: 11px;
  font-weight: 600;
  margin-right: 6px;
}

.feature-name {
  font-size: 12px;
  color: #606266;
  max-width: 180px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  display: inline-block;
  vertical-align: middle;
}

.stats-panel {
  position: absolute;
  bottom: 10px;
  left: 10px;
  background: white;
  padding: 12px 16px;
  border-radius: 4px;
  box-shadow: 0 2px 8px rgba(0,0,0,0.15);
  z-index: 1000;
}

.stat-item {
  margin-bottom: 6px;
  font-size: 12px;
}

.stat-item:last-child {
  margin-bottom: 0;
}

.stat-item .label {
  color: #606266;
  margin-right: 4px;
}

.stat-item .value {
  color: #409EFF;
  font-weight: bold;
  font-size: 13px;
}

.stat-item .value.small {
  font-size: 11px;
}

.control-buttons {
  position: absolute;
  top: 10px;
  left: 10px;
  z-index: 1000;
}

:deep(.leaflet-control-zoom) {
  display: none;
}

:deep(.cad-text-label) {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  pointer-events: auto;
}

:deep(.cad-text-label div) {
  cursor: pointer;
  transition: opacity 0.3s ease;
}

:deep(.cad-text-label div:hover) {
  text-shadow: 2px 2px 4px rgba(255,255,255,1);
}

:deep(.leaflet-interactive) {
  transition: opacity 0.3s ease, fill-opacity 0.3s ease;
}

.control-buttons {
  position: absolute;
  top: 10px;
  left: 10px;
  z-index: 1000;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.rotation-indicator {
  background: white;
  padding: 4px 8px;
  border-radius: 4px;
  box-shadow: 0 2px 4px rgba(0,0,0,0.15);
  font-size: 12px;
  color: #606266;
  text-align: center;
}

/* 🔑 确保旋转时文字标签也旋转 */
:deep(.leaflet-map-pane) {
  transform-origin: center center;
}

.rotation-input-panel {
  padding: 8px;
}

.rotation-actions {
  display: flex;
  gap: 8px;
  margin-top: 8px;
  justify-content: flex-end;
}
</style>