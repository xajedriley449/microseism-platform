import axios from 'axios'

const API_BASE = import.meta.env.VITE_API_URL || 'http://localhost:8000'

export interface CADFile {
  id: number
  filename: string
  file_size: number
  upload_time: string
  layer_count: number
  entity_count: number
  conversion_status: string
}

export interface CADLayer {
  name: string
  count: number
  color?: string
}

export interface GeoJSONMetadata {
  total: number
  limit: number
  offset: number
  has_more: boolean
}

export interface GeoJSONResponse {
  type: string
  features: any[]
  metadata: GeoJSONMetadata
}

// 获取所有 CAD 文件列表
export const getWorkfaceList = async (skip: number = 0, limit: number = 100): Promise<CADFile[]> => {
  const response = await axios.get(`${API_BASE}/api/v1/cad/files`, {
    params: { skip, limit }
  })
  return response.data
}

// 获取指定文件的所有图层
export const getFileLayersInfo = async (fileId: number): Promise<CADLayer[]> => {
  const response = await axios.get(`${API_BASE}/api/v1/cad/files/${fileId}/layers`)
  return response.data.layers
}

// 获取指定图层的 GeoJSON 数据（分页）
export const getLayerGeoJSON = async (
  fileId: number, 
  layerName: string,
  limit: number = 1000,
  offset: number = 0
): Promise<GeoJSONResponse> => {
  const response = await axios.get(
    `${API_BASE}/api/v1/cad/files/${fileId}/layers/${encodeURIComponent(layerName)}`,
    { params: { limit, offset } }
  )
  return response.data
}

// 获取文件边界信息
export const getFileBounds = async (fileId: number) => {
  const response = await axios.get(`${API_BASE}/api/v1/cad/files/${fileId}/bounds`)
  return response.data
}

// 获取文件的完整 GeoJSON（合并所有图层，支持大文件分批加载）
export const getWorkfaceGeoJSON = async (
  fileId: number,
  onProgress?: (progress: number, message: string) => void
): Promise<any> => {
  try {
    // 1. 获取所有图层
    onProgress?.(10, '正在获取图层信息...')
    const layers = await getFileLayersInfo(fileId)
    
    if (layers.length === 0) {
      return {
        type: 'FeatureCollection',
        features: []
      }
    }
    
    // 2. 合并所有图层的 GeoJSON
    const allFeatures: any[] = []
    let totalLayers = layers.length
    let processedLayers = 0
    
    for (const layer of layers) {
      let offset = 0
      const limit = 1000
      let hasMore = true
      
      onProgress?.(
        10 + (processedLayers / totalLayers) * 80,
        `正在加载图层: ${layer.name} (${layer.count} 个实体)...`
      )
      
      while (hasMore) {
        const geojson = await getLayerGeoJSON(fileId, layer.name, limit, offset)
        allFeatures.push(...geojson.features)
        
        hasMore = geojson.metadata.has_more
        offset += limit
        
        // 更新进度
        const layerProgress = Math.min((offset / layer.count) * 100, 100)
        onProgress?.(
          10 + (processedLayers / totalLayers) * 80 + (layerProgress / totalLayers / 100) * 80,
          `正在加载图层: ${layer.name} (${Math.min(offset, layer.count)}/${layer.count})...`
        )
        
        // 防止死循环和内存溢出
        if (offset > 50000 || allFeatures.length > 50000) {
          console.warn(`图层 ${layer.name} 数据过多，已截断`)
          break
        }
      }
      
      processedLayers++
    }
    
    onProgress?.(100, '加载完成！')
    
    return {
      type: 'FeatureCollection',
      features: allFeatures,
      metadata: {
        total_features: allFeatures.length,
        layers: layers.map(l => l.name)
      }
    }
  } catch (err) {
    console.error('获取 GeoJSON 失败:', err)
    throw err
  }
}

// 上传 CAD 文件
export const uploadCADFile = async (
  file: File,
  onProgress?: (progress: number) => void
): Promise<any> => {
  const formData = new FormData()
  formData.append('file', file)
  
  const response = await axios.post(`${API_BASE}/api/v1/cad/upload`, formData, {
    headers: {
      'Content-Type': 'multipart/form-data'
    },
    timeout: 300000, // 5分钟超时
    onUploadProgress: (progressEvent) => {
      if (progressEvent.total) {
        const percentCompleted = Math.round((progressEvent.loaded * 100) / progressEvent.total)
        onProgress?.(percentCompleted)
      }
    }
  })
  
  return response.data
}