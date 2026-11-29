import request from '../utils/request'

// ==================== 类型定义 ====================

export interface ListDataParams {
  page?: number
  page_size?: number
}

// ✅ 添加分页响应接口
export interface PaginatedResponse {
  total: number
  page: number
  page_size: number
  total_pages: number
  data: MicroseismData[]
}

export interface MicroseismData {
  id: number
  timestamp: string
  energy: number
  magnitude: number
  x: number
  y: number
  z: number
  source?: string
}

export interface UploadResponse {
  message: string
  count: number
  format_detected: string
}

export interface StatsResponse {
  total: number
  avg_energy: number
  max_energy: number
  min_energy: number
}

// ==================== API 方法 ====================

/**
 * 分页查询微震数据
 */
export const listData = (params?: ListDataParams): Promise<PaginatedResponse> => {
  return request({
    url: '/data',
    method: 'get',
    params: {
      page: params?.page || 1,
      page_size: params?.page_size || 100
    }
  })
}

/**
 * 上传数据文件
 */
export const uploadData = (file: File): Promise<UploadResponse> => {
  const formData = new FormData()
  formData.append('file', file)
  
  return request({
    url: '/data/upload',
    method: 'post',
    data: formData,
    headers: {
      'Content-Type': 'multipart/form-data'
    }
  })
}

/**
 * 获取单条数据
 */
export const getData = (id: number): Promise<MicroseismData> => {
  return request({
    url: `/data/${id}`,
    method: 'get'
  })
}

/**
 * 删除数据
 */
export const deleteData = (id: number): Promise<{ message: string }> => {
  return request({
    url: `/data/${id}`,
    method: 'delete'
  })
}

/**
 * 批量删除数据
 */
export const deleteBatch = (ids: number[]): Promise<{ message: string }> => {
  return request({
    url: '/data/batch',
    method: 'delete',
    data: ids
  })
}

/**
 * 获取统计信息
 */
export const getStats = (): Promise<StatsResponse> => {
  return request({
    url: '/data/stats',
    method: 'get'
  })
}